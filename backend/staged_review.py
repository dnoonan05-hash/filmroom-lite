"""Staged AI clip review: narrow single-question passes on each Stage 1 candidate clip.

Pass 2 (verify)  : is this a real play? who has the ball (Offense/Defense/Special Teams)? snap/whistle times.
Pass 3 (tag)     : Run/Pass/RPO/Screen/Special Teams + result/direction/yards (high-fps, visual-proof prompt).
Pass 4 (D&D)     : down & distance from sideline markers (optional, opt-in per game).

Every pass is ONE static `generate_content` call per clip with an explicit `video_metadata.fps`
(Gemini defaults to ~1 FPS, which is far too sparse for wide-angle Veo footage).
Files API upload/polling happens OUTSIDE the generation hard-timeout so it never eats inference time.
Gemini 3.x rules: no temperature/top_p/top_k/candidate_count (see build_gemini_generation_config).
"""

from __future__ import annotations

import gc
import json
import logging
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel

logger = logging.getLogger(__name__)
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    )
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)

STAGED_GENERATE_TIMEOUT_SEC = 180.0
STAGED_MAX_RETRIES = 2
STAGED_MAX_OUTPUT_TOKENS = 4096
STAGE4_WINDOW_SEC = 8.0
STAGE2_START_LEAD_BUFFER_SEC = 3.5
STAGE2_END_TRAIL_BUFFER_SEC = 2.0
STAGE2_LATE_SNAP_RESCUE_MIN_SEC = 18.0
STAGE2_LATE_SNAP_TAIL_SEC = 15.0
STAGE3_LONG_CLIP_FPS_CAP_SEC = 18.0
STAGE3_LONG_CLIP_MAX_FPS = 4
STAGE_LABELS = {2: "Verify", 3: "Tag", 4: "Down & Distance"}
SPECIAL_TEAMS_PLAY_TYPES = {"Special Teams", "Kickoff", "Punt", "PAT", "Kick"}


class BudgetLimitReachedError(RuntimeError):
    """Raised when a staged review job reaches its configured STAGED_MAX_JOB_COST_USD ceiling."""


def estimate_call_cost_usd(
    model_name: str,
    usage: dict[str, Any] | None,
    *,
    batch_discount: bool = False,
) -> float:
    """Conservative estimated USD cost for one Gemini call using standard paid-tier per-1M rates."""
    if not usage:
        return 0.0
    low = str(model_name or "").lower()
    if "lite" in low:
        in_rate, out_rate = 0.30, 2.50
    elif "pro" in low:
        in_rate, out_rate = 2.50, 15.00
    else:
        # Conservative standard-tier pricing for 3.8-flash / 3.6-flash (actual intro pricing is 50% lower)
        in_rate, out_rate = 1.50, 7.50
    inp = int(usage.get("input_tokens") or 0)
    out = int(usage.get("output_tokens") or 0) + int(usage.get("thought_tokens") or 0)
    if inp == 0 and out == 0 and usage.get("total_tokens"):
        inp = int(usage["total_tokens"])
    cost = (inp * in_rate + out * out_rate) / 1_000_000.0
    return cost * 0.5 if batch_discount else cost


# ---------------------------------------------------------------- schemas


class VerifySchema(BaseModel):
    jersey_check: str = ""
    is_real_play: bool
    phase: str
    snap_in_sec: Optional[float] = None
    whistle_out_sec: Optional[float] = None
    confidence: float = 0.5
    notes: str = ""


class TagSchema(BaseModel):
    visual_check: str = ""
    is_dead_ball: bool = False
    pre_snap_set: str = "unknown"
    ol_jersey_color: str = ""
    phase: str = ""
    play_type: str
    result: str
    direction: str = "Middle"
    yards_gained: int = 0
    jersey_number: str = ""
    formation: str = ""
    concept: str = ""
    hash: str = ""
    field_zone: str = ""
    quarter: str = ""
    confidence: float = 0.5
    notes: str = ""


class DownDistanceSchema(BaseModel):
    evidence: str = ""
    down: Optional[int] = None
    distance: Optional[int] = None
    confidence: str = "none"


# ---------------------------------------------------------------- prompts


def _colors(team_profile: dict[str, Any] | None, game_context: dict[str, Any] | None) -> tuple[str, str, str, str]:
    profile = team_profile or {}
    g = game_context or {}
    team = str(profile.get("team_name") or "").strip() or "Our team"
    opp = str(g.get("opponent") or "").strip() or "Opponent"
    home = str(profile.get("home_jersey_color") or "").strip()
    away = str(profile.get("away_jersey_color") or "").strip()
    ours = (away if str(g.get("home_away") or "Home").lower() == "away" else home) or home or away
    theirs = str(g.get("opponent_jersey_color") or "").strip()
    return team, ours or "not configured", opp, theirs or "not configured (opposite of ours)"


def build_verify_prompt(
    team_profile: dict[str, Any] | None,
    game_context: dict[str, Any] | None,
    clip_sec: float,
    *,
    is_tail_rescue: bool = False,
) -> str:
    team, ours, opp, theirs = _colors(team_profile, game_context)
    late_snap_hint = (
        "This is the final window of a longer clip — check carefully whether a live snap occurs anywhere inside it. "
        if is_tail_rescue
        else "Stage 1 often includes 15-25s of huddle/walk-up BEFORE a real snap occurs near the end of a long clip. "
    )
    return (
        "You verify ONE short American football clip cut by an automatic motion/whistle detector. "
        "It may be a FALSE POSITIVE (huddle break, walk-up, timeout, warmup, players jogging on/off the field between plays, "
        "ref spotting the ball, camera pan, sideline movement).\n"
        f"Clip length: {clip_sec:.1f}s. Wide-angle footage; ignore tiny details, judge team alignment and movement.\n"
        f"Jersey colors: {team} (US) = {ours}; {opp} (OPPONENT) = {theirs}.\n\n"
        "Answer ONLY these questions:\n"
        f"1. is_real_play: WATCH THE ENTIRE CLIP FROM 0.0s ALL THE WAY TO {clip_sec:.1f}s before deciding! "
        f"{late_snap_hint}"
        "Set true if both units line up and a live snap, kickoff, punt, field goal or PAT actually happens ANYWHERE "
        "in this clip (followed by live play action), OR if both teams line up and a referee whistle/flag stops a "
        "pre-snap penalty (false start, offsides, neutral zone infraction, delay of game) — for pre-snap penalties set "
        "is_real_play=true and write \"pre-snap penalty\" in notes so down & distance stays accurate. "
        "Otherwise set is_real_play=false (huddles, walk-ups, timeouts, warmups, players jogging on/off field between plays, "
        "or camera pans with no snap and no penalty whistle; write \"no snap\" in notes).\n"
        "2. jersey_check (max 12 words) then phase:\n"
        "   - Check SPECIAL TEAMS FIRST: if players are spread across the full width of the field in a kickoff line "
        "running downfield toward deep returners (NO scrimmage line / NO OL set, often with a fast wide camera pan "
        "across 30+ yards following a kick), OR a player deep behind the center (7-15 yds, traditional or rollout/rugby "
        "punt) drops the ball and kicks it with their leg downfield (often with tight shield blockers, no WRs running "
        "routes, or a lone deep returner), OR a FG/PAT kick happens, set phase=\"Special Teams\".\n"
        f"   - Otherwise (scrimmage play with OL/center/QB on the ball): which jersey color is over the ball at the snap? "
        f"{ours} on the ball -> \"Offense\"; {theirs} on the ball -> \"Defense\". "
        "If the colors cannot be told apart, phase=\"Unknown\" (never default to Offense).\n"
        "3. snap_in_sec and whistle_out_sec: exact seconds from the START of this clip when the ball is snapped or kicked "
        "(do NOT subtract lead-in yourself; the system adds pre-snap formation lead-in automatically), and the exact "
        "whistle/tackle moment (do NOT add post-play trail yourself; the system adds trail automatically). "
        "Use null if not a real play or unsure.\n"
        "4. confidence 0-1 and notes (max 8 words).\n"
        "Do not invent plays. If unsure whether a snap occurred, say is_real_play=false with low confidence.\n"
        "Return compact JSON only."
    )


def build_tag_prompt(
    team_profile: dict[str, Any] | None,
    game_context: dict[str, Any] | None,
    phase: str = "",
    prev_play_context: str = "",
    playbook_items: list[dict[str, Any]] | None = None,
    roster: list[dict[str, Any]] | None = None,
) -> str:
    from backend import gemini_analyzer as ga

    _ = phase  # Intentionally omit low-fps Pass 2 phase guess so Pass 3 reads jersey colors cold without anchoring bias.
    team, ours, opp, theirs = _colors(team_profile, game_context)
    ctx_line = (
        f"Previous live play context (note: a Punt/FG often follows 3 Offense or 3 Defense snaps, and turnovers/kicks flip possession — always verify jerseys visually): {prev_play_context}\n"
        if prev_play_context
        else ""
    )
    prof = team_profile or {}
    pb_block = ""
    if playbook_items or prof.get("custom_formations") or prof.get("playbook_text") or roster:
        compact_full = ga.build_compact_playbook_dictionary(prof, roster, playbook_items, game_context)
        parts = compact_full.split("\n\n")
        extra_sections = parts[1:] if len(parts) > 1 else []
        if extra_sections:
            pb_block = "\n\n" + "\n\n".join(extra_sections)
    return (
        "You tag ONE already-verified live football play clip (wide-angle footage, shown at high frame rate).\n"
        f"Jersey colors (CRITICAL for Offense vs Defense): {team} (US) = {ours}; {opp} (OPPONENT) = {theirs}.\n"
        f"{ctx_line}\n"
        "WHO HAS THE BALL (when the football is tiny/blurry): follow where MULTIPLE DEFENDERS converge, pursue, "
        "and make the tackle (or chase out of bounds). Ignore decoy/eye-candy motion — only treat a player as the "
        "ball carrier if defenders actually rally to tackle or chase THAT player.\n\n"
        "Work through this visual check in order and write it in `visual_check` (max 30 words):\n"
        "0. DEAD BALL CHECK: if NO live snap, kick, or pre-snap penalty whistle occurs in this clip (just huddle, walk-up, "
        "timeout, or players jogging between plays), set is_dead_ball=true, play_type=\"Unknown\", and explain briefly in notes. "
        "A PRE-SNAP PENALTY (false start, offsides, neutral zone infraction, delay of game with referee whistle/flag) is NOT "
        "a dead ball: keep is_dead_ball=false, set play_type=\"Unknown\", result=\"Penalty\", yards_gained=0, and write \"Pre-snap penalty\" in notes.\n"
        "1. PRE-SNAP ALIGNMENT FIRST (`pre_snap_set`, look at seconds 0–3.5s BEFORE the snap!):\n"
        "   - `kickoff_line`: players spread across the full width of the field (NO compact 5-man OL / no LOS).\n"
        "   - `punt_deep`: count the painted 5-yard field stripes between the LOS and the lone deep backfield player — "
        "a punt snap puts ONE player 2 to 3 full 5-yard stripes (10-15 yds) deep behind the center with NO running back "
        "beside him, a compact 7-8 man protection/shield with upbacks, gunners pressed wide 1-on-1/2-on-1 near the numbers, "
        "and a lone deep returner downfield (vs. a `shotgun` QB who is only 1 five-yard stripe / 4-5 yds deep).\n"
        "   - `fg_pat`: tight line + kneeling holder ~7 yds behind center + kicker aiming at uprights.\n"
        "   - `shotgun`: QB standing 4-6 yds behind center with standard offensive formation.\n"
        "   - `under_center`: QB directly behind center with hands under center.\n"
        "   - `unknown`: snap already underway or alignment obscured.\n"
        "2. UNIT / PHASE CHECK (read `ol_jersey_color` from the isolated QB, running back, or punter standing alone in open green grass behind the line of scrimmage — do NOT squint at the tangled OL/DL trench!):\n"
        f"   - First write `ol_jersey_color` (e.g. \"{ours}\" or \"{theirs}\") from the isolated QB/RB/Punter in open grass, then set `phase`:\n"
        f"   - If {ours} ({team}) is on the ball snapping/driving -> phase=\"Offense\".\n"
        f"   - If {theirs} ({opp}) is on the ball snapping/driving -> phase=\"Defense\".\n"
        "   - On Kickoff, Punt, PAT, or Field Goal -> phase=\"Special Teams\".\n"
        "   - If jerseys are truly unreadable -> phase=\"Unknown\". If the opponent's jersey color snaps the ball, phase MUST be \"Defense\".\n"
        "   - Use the crisp full-resolution PRE-SNAP, ACTION, and END-OF-PLAY stills (when attached) to verify jersey color of the isolated QB/RB/Punter, punter depth (2-3 painted 5-yard stripes vs 1 stripe shotgun), play progression, and tackle pile / ball location / referee signal.\n"
        "VEO CAMERA CUES (auto-panning tripod camera tracks where the ball goes — use alongside player/OL action):\n"
        "   - Fast sustained whip-pan (30-50+ yds) with no tackle near the LOS -> strongly consider `Punt`, `Kickoff`, or `Deep Pass`.\n"
        "   - Camera parked tight on the box / LOS -> strongly consider `Inside Run`, `Sack`, or short in-the-box action.\n"
        "   - Immediate fast lateral pan right off the snap -> strongly consider `WR Screen`, `Swing/Flat Pass`, `Outside Toss`, or `Rollout`.\n"
        "3. SPECIAL TEAMS FIRST (check BEFORE Pass/Run!):\n"
        "   - `Kickoff`: `kickoff_line` sprinting 20+ yds downfield in coverage lanes toward deep returners. NEVER tag a kick return as `Run`.\n"
        "   - `Punt`: even when the football is tiny/invisible, wide-angle Veo footage gives unmistakable cues — check ALL of these:\n"
        "     (a) `pre_snap_set=\"punt_deep\"` (lone player 2-3 painted 5-yard stripes / 10-15 yds deep behind the LOS, NO RB beside him);\n"
        "     (b) mass downfield release: all ~10 kicking-team players immediately sprint 25-40 yds downfield together while defenders "
        "turn their backs to the kicker and run downfield with them (NO backfield handoff, NO pocket/pass rush);\n"
        "     (c) no tackle pile + possession-swap cues: nobody gets tackled (a player slows/slides on a bouncing ball, fair-catch wave, "
        "or ball bounces OOB), sideline players raise both hands / point downfield, and both units start jogging off to swap Offense <-> Defense;\n"
        "     (d) long snap 12-15 yds back, leg swing (including rugby/rollout punter moving laterally under pressure), high-arcing ball, or "
        "sustained 25-50 yd camera pan with no LOS tackle.\n"
        "     If those cues match = `Punt`, NEVER `Pass / Incomplete`, and NEVER hallucinate a 'handoff / Run' when a lone deep player "
        "2+ five-yard stripes behind the LOS kicks the ball and both teams sprint 25-40 yds downfield with NO backfield handoff and NO tackle!\n"
        "   - `PAT` / `Special Teams`: `fg_pat` kick toward uprights.\n"
        "4. TACKLE & OUTCOME CHECK (prevents labelling Incomplete Passes or Sacks as Runs!):\n"
        "   - `Sack`: OL retreats to pass-block + QB drops back looking downfield to throw, and defenders tackle the QB "
        "BEHIND the original line of scrimmage before any throw -> `play_type=\"Pass\"`, `result=\"Sack\"`, negative yards (NEVER `Run`).\n"
        "   - `Incomplete Pass`: if OL pass-sets/retreats (or QB drops/rolls to throw) and NOBODY is physically tackled "
        "downfield — players simply slow down, stop running, peel back toward the huddle/LOS, an official waves arms "
        "horizontally, or everyone walks straight back to the exact same yard line (LOS) without chains moving -> "
        "`play_type=\"Pass\"`, `result=\"Incomplete\"`, `yards_gained=0`. NEVER invent a 3-8 yd `Run / Gain` "
        "when no ball carrier was actually tackled!\n"
        "   - `Turnover (INT / Fumble)`: sudden reversal of field movement followed by sidelines swapping Offense <-> Defense "
        "on the next play; tag `INT` or `Fumble` accordingly.\n"
        "5. PERIMETER & SCREEN vs. RUN (check WHERE the tackled/chased ball carrier started):\n"
        "   - `Screen` (WR Screen): ball carrier started WIDE near the numbers/sideline (10-20 yds laterally from QB) "
        "and defenders rally to tackle THAT wide receiver upfield (other WRs stalk-block; OL may block forward/release) -> `Screen`, NEVER `Run`.\n"
        "   - `Screen` (RB Screen): OL pass-sets 1-2s then 2-3 OL visibly release laterally ahead of an RB catching short.\n"
        "   - Decoy motion vs. Jet Sweep: if a WR motions across in front of the QB, ONLY tag `Run` (sweep) if defenders "
        "actually chase & tackle THAT motion WR on the edge; if defenders converge on an RB inside or a downfield WR, the motion was a fake.\n"
        "6. PASS vs. RPO vs. RUN:\n"
        "   - `Pass`: OL pass-sets vertically (retreating) + WRs run routes downfield (includes play-action bootleg where "
        "the QB fakes one way and rolls hard the opposite way with eyes downfield).\n"
        "   - `RPO`: OL fires forward (run-blocking) + belly mesh, then QB pulls and throws quick (if RB keeps it = `Run`).\n"
        "   - `Run`: interior OL pulling laterally behind the line into a hole (Power/Counter) = `Run`, NEVER `Pass`. "
        "Also RB starts in the backfield next to the QB and takes handoff/toss (or QB scrambles/keeps past LOS, "
        "or confirmed jet sweep) and is physically tackled/pushed OOB with NO pass thrown.\n"
        "NEVER default to Run when unclear: use play_type=\"Unknown\".\n\n"
        "Then output:\n"
        "- pre_snap_set: under_center | shotgun | punt_deep | kickoff_line | fg_pat | unknown\n"
        "- ol_jersey_color: short jersey color on the ball (e.g. \"White\", \"Maroon\", or \"Unknown\")\n"
        "- phase: Offense | Defense | Special Teams | Unknown\n"
        "- play_type: Run | Pass | RPO | Screen | Kickoff | Punt | PAT | Special Teams | Unknown\n"
        "- result: Gain | Loss | Complete | Incomplete | TD | Sack | INT | Fumble | Penalty\n"
        "  (Use ref signals & convergence: no tackle / horizontal arm-wave / players peeling back to LOS = Incomplete & yards_gained=0; "
        "receiver tackled/pushed OOB downfield = Complete; opposite-jersey defender catches & reverses field = INT; "
        "QB tackled behind LOS = Sack; ONLY tag TD if you clearly see BOTH a catch/crossing into the endzone AND an official "
        "raising BOTH arms straight up vertically (or unmistakable TD celebration) — a deep pass falling in the endzone without "
        "a clear catch and ref TD signal is Incomplete (yards_gained=0); yellow flag = Penalty.)\n"
        "- direction: Left | Middle | Right RELATIVE TO OFFENSE (check driving direction on screen first: if offense "
        "drives left-to-right, Left=top/far sideline & Right=bottom/near sideline; if right-to-left, Left=bottom/near & Right=top/far).\n"
        "- yards_gained: integer estimated from yard lines (MUST be 0 if Incomplete; negative if Sack/Loss); jersey_number: ONLY if legible, else \"\"\n"
        "- formation: exact matching playbook formation for resolved phase (else generic e.g. Shotgun/Under Center/Special, or \"\"); concept: exact matching playbook concept/front for resolved phase (else \"\")\n"
        "- hash: L | M | R (if visible, else \"\"); field_zone: Backed Up | Own Half | Midfield | Red Zone | Goal Line (else \"\"); quarter: 1 | 2 | 3 | 4 | OT (only if scoreboard legible, else \"\")\n"
        "- confidence 0-1, notes max 8 words. Do not invent specific play names (e.g. \"44 Power\") not listed in the playbook. Return compact JSON only."
        + pb_block
    )


def build_dd_prompt() -> str:
    return (
        "Read the DOWN and DISTANCE from the sideline markers in this pre-snap football footage.\n"
        "Look at the near sideline for the down box (flip-card showing 1, 2, 3 or 4), the orange chain sticks / "
        "first-down marker, and any scoreboard or referee signal that is legible.\n"
        "Put what you actually see in `evidence` (max 15 words).\n"
        "ONLY output `down` (1-4) and `distance` (yards to go) when a marker is clearly legible. "
        "NEVER guess: if cropped out, too far away or obscured, set down=null, distance=null, confidence=\"none\". "
        "Kickoffs, PATs and 2-point tries have no down.\n"
        "confidence: high | medium | low | none. Return compact JSON only."
    )


# ---------------------------------------------------------------- model call


def extract_clip_keyframes_jpeg(
    clip_path: Path,
    clip_dur_sec: float,
    *,
    num_stills: int = 2,
) -> list[tuple[str, bytes]]:
    """Extract crisp full-res JPEG stills locally via ffmpeg (-threads 1).

    With num_stills <= 2: extracts PRE-SNAP + END-OF-PLAY (-sseof -1.2 with -ss fallback).
    With num_stills >= 5: extracts PRE-SNAP, EARLY-ACTION, MID-ACTION, LATE-ACTION, and END-OF-PLAY.
    Gracefully returns [] if ffmpeg is missing or the clip cannot be decoded.
    """
    if not shutil.which("ffmpeg"):
        return []
    path = Path(clip_path)
    if not path.is_file() or path.stat().st_size < 1024 or clip_dur_sec <= 0.5:
        return []

    def _grab_at(ts: float) -> bytes | None:
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-ss",
            f"{max(0.0, ts):.2f}",
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-q:v",
            "3",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-",
        ]
        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10.0)
        except Exception:  # noqa: BLE001
            return None
        if proc.returncode == 0 and proc.stdout.startswith(b"\xff\xd8"):
            return proc.stdout
        return None

    if num_stills >= 5:
        t_pre = round(min(2.0, max(0.3, clip_dur_sec * 0.20)), 2)
        t_act_start = min(clip_dur_sec - 1.0, max(t_pre + 0.6, min(3.5, clip_dur_sec * 0.35)))
        t_act_end = max(t_act_start + 0.8, clip_dur_sec - 1.4)
        span = max(0.5, t_act_end - t_act_start)
        mid_targets = [
            ("[PRE-SNAP FULL-RES STILL]", t_pre),
            ("[EARLY-ACTION FULL-RES STILL]", round(t_act_start + 0.20 * span, 2)),
            ("[MID-ACTION FULL-RES STILL]", round(t_act_start + 0.52 * span, 2)),
            ("[LATE-ACTION FULL-RES STILL]", round(t_act_start + 0.84 * span, 2)),
        ]
        t_end = round(max(t_act_end, clip_dur_sec - 1.2), 2)
    else:
        t_pre = round(min(2.0, max(0.3, clip_dur_sec * 0.22)), 2)
        t_end = round(max(t_pre + 0.8, min(clip_dur_sec - 1.5, clip_dur_sec * 0.78)), 2)
        mid_targets = [("[PRE-SNAP FULL-RES STILL]", t_pre)]

    if t_end >= clip_dur_sec:
        t_end = round(max(t_pre + 0.2, clip_dur_sec - 0.3), 2)

    stills: list[tuple[str, bytes]] = []
    for label, ts in mid_targets:
        jpg = _grab_at(ts)
        if jpg:
            stills.append((label, jpg))

    # Prefer -sseof -1.2 so keyframe-copied MP4s that run 1-2s past (end_sec - start_sec)
    # still capture the true end-of-play still instead of mid-flight.
    sseof_cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-sseof",
        "-1.2",
        "-i",
        str(path),
        "-frames:v",
        "1",
        "-q:v",
        "3",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-",
    ]
    end_jpg: bytes | None = None
    try:
        proc = subprocess.run(sseof_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10.0)
        if proc.returncode == 0 and proc.stdout.startswith(b"\xff\xd8"):
            end_jpg = proc.stdout
    except Exception:  # noqa: BLE001
        end_jpg = None
    if end_jpg is None:
        end_jpg = _grab_at(t_end)
    if end_jpg:
        stills.append(("[END-OF-PLAY FULL-RES STILL]", end_jpg))
    return stills


def transcode_clip_for_inline_upload(
    clip_path: Path,
    *,
    max_height: int = 720,
    max_bytes: int | None = None,
) -> Path | None:
    """Transcode an oversized clip locally to a compact 720p temp MP4 for inline Gemini upload.

    Original saved clips stay 1080p for human playback and keyframe extraction. Caps ffmpeg to
    2 CPU threads so Home Assistant / Frigate keep headroom. Returns None if ffmpeg is unavailable,
    fails, or the transcoded file still exceeds max_bytes.
    """
    if not shutil.which("ffmpeg"):
        return None
    src = Path(clip_path)
    if not src.is_file() or src.stat().st_size < 1024:
        return None
    fd, tmp_name = tempfile.mkstemp(prefix="filmroom_inline_", suffix=".mp4")
    tmp_path = Path(tmp_name)
    try:
        # Close raw fd before ffmpeg writes to the path.
        import os

        os.close(fd)
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "2",
            "-i",
            str(src),
            "-vf",
            f"scale=-2:'min(ih,{int(max_height)})'",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "28",
            "-c:a",
            "aac",
            "-b:a",
            "64k",
            "-movflags",
            "+faststart",
            str(tmp_path),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30.0)
        if proc.returncode != 0 or not tmp_path.is_file():
            tmp_path.unlink(missing_ok=True)
            return None
        size = tmp_path.stat().st_size
        if size < 1024 or (max_bytes is not None and size > int(max_bytes)):
            tmp_path.unlink(missing_ok=True)
            return None
        return tmp_path
    except Exception:  # noqa: BLE001
        tmp_path.unlink(missing_ok=True)
        return None


def compute_horizontal_pan_metrics(frames: Any) -> dict[str, float]:
    """Estimate horizontal camera pan from grayscale frames (N, H, W) via phase-normalized 1D FFT.

    Uses the upper-field / horizon band (y=18%..48%) so near-sideline bench players cannot corrupt
    the shift with foreground movement/parallax, plus parabolic sub-pixel peak interpolation.
    Sign convention: positive `cam_pan_dx` means the camera panned RIGHT (image content shifted LEFT).
    """
    import numpy as np

    arr = np.asarray(frames, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] < 2 or arr.shape[2] < 8:
        return {"frames": float(arr.shape[0]) if arr.ndim == 3 else 0.0, "net_pan_pct": 0.0, "total_abs_pan_pct": 0.0, "max_step_pct": 0.0}
    n_frames, height, width = arr.shape
    y0 = int(height * 0.18)
    y1 = max(y0 + 1, int(height * 0.48))
    prof = arr[:, y0:y1, :].mean(axis=1)
    prof = prof - prof.mean(axis=1, keepdims=True)
    max_lag = max(4, width // 4)
    pos = np.arange(0, max_lag + 1)
    neg = np.arange(-max_lag, 0)
    cand_idx = np.concatenate([pos, width + neg])
    cand_lags = np.concatenate([pos, neg])

    pan_steps: list[float] = []
    for i in range(n_frames - 1):
        p0, p1 = prof[i], prof[i + 1]
        if float(p0.std()) < 1e-3 or float(p1.std()) < 1e-3:
            pan_steps.append(0.0)
            continue
        cps = np.fft.rfft(p1) * np.conj(np.fft.rfft(p0))
        cps = cps / np.maximum(np.abs(cps), 1e-6)
        corr = np.fft.irfft(cps, n=width)
        best_pos = int(np.argmax(corr[cand_idx]))
        best_idx = int(cand_idx[best_pos])
        dx = float(cand_lags[best_pos])
        c_m1 = float(corr[(best_idx - 1) % width])
        c_0 = float(corr[best_idx])
        c_p1 = float(corr[(best_idx + 1) % width])
        denom = c_m1 - 2.0 * c_0 + c_p1
        sub = 0.0
        if abs(denom) > 1e-9:
            sub = max(-0.5, min(0.5, 0.5 * (c_m1 - c_p1) / denom))
        pan_steps.append(-(dx + sub) / float(width))

    net_pan_pct = float(sum(pan_steps))
    total_abs_pan_pct = float(sum(abs(s) for s in pan_steps))
    max_step_pct = float(max((abs(s) for s in pan_steps), default=0.0))
    return {
        "frames": float(n_frames),
        "net_pan_pct": round(net_pan_pct, 4),
        "total_abs_pan_pct": round(total_abs_pan_pct, 4),
        "max_step_pct": round(max_step_pct, 4),
    }


def format_camera_pan_hint(metrics: dict[str, float]) -> str:
    """Format local camera-pan telemetry into a short contextual cue for Pass 3."""
    if not metrics or metrics.get("frames", 0.0) < 2:
        return ""
    net_pan = float(metrics.get("net_pan_pct", 0.0))
    total_abs = float(metrics.get("total_abs_pan_pct", 0.0))
    abs_net = abs(net_pan)
    direction = "right" if net_pan > 0.08 else ("left" if net_pan < -0.08 else "minimal")
    if abs_net >= 0.38:
        return (
            f"[LOCAL CAMERA PAN TELEMETRY: fast sustained pan {direction} "
            f"(net={net_pan:+.2f}x frame width, total={total_abs:.2f}x). "
            "Consistent with Punt, Kickoff, or Deep Pass — verify visually!]"
        )
    if total_abs <= 0.14:
        return (
            f"[LOCAL CAMERA PAN TELEMETRY: camera parked near LOS "
            f"(net={net_pan:+.2f}x frame width, total={total_abs:.2f}x). "
            "Consistent with Inside Run, Sack, or short/no-gain pass — verify visually!]"
        )
    if abs_net >= 0.22 or total_abs >= 0.28:
        return (
            f"[LOCAL CAMERA PAN TELEMETRY: moderate/sustained pan {direction} "
            f"(net={net_pan:+.2f}x frame width, total={total_abs:.2f}x). "
            "Check for Punt (short/angled/OOB), Deep/Flat Pass, WR Screen, Outside Run, or Rollout — verify visually!]"
        )
    return (
        f"[LOCAL CAMERA PAN TELEMETRY: slight pan {direction} "
        f"(net={net_pan:+.2f}x frame width, total={total_abs:.2f}x).]"
    )


def extract_clip_camera_pan_hint(
    clip_path: Path,
    *,
    fps: int = 2,
    width: int = 240,
    height: int = 135,
) -> str:
    """Decode tiny grayscale frames locally via ffmpeg (-threads 1) and return a camera-pan cue."""
    if not shutil.which("ffmpeg"):
        return ""
    path = Path(clip_path)
    if not path.is_file() or path.stat().st_size < 1024:
        return ""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-i",
        str(path),
        "-vf",
        f"fps={int(fps)},scale={int(width)}:{int(height)},format=gray",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10.0)
    except Exception:  # noqa: BLE001
        return ""
    frame_size = int(width) * int(height)
    if proc.returncode != 0 or len(proc.stdout) < frame_size * 2:
        return ""
    import numpy as np

    n_frames = len(proc.stdout) // frame_size
    raw = np.frombuffer(proc.stdout[: n_frames * frame_size], dtype=np.uint8)
    frames = raw.reshape((n_frames, int(height), int(width)))
    return format_camera_pan_hint(compute_horizontal_pan_metrics(frames))


def call_stage_model(
    *,
    api_key: str,
    model_name: str,
    clip_path: Path,
    prompt: str,
    schema: type[BaseModel],
    thinking_level: str,
    fps: float,
    start_offset_sec: float | None = None,
    end_offset_sec: float | None = None,
    attach_keyframes: bool = False,
    keyframe_count: int = 2,
    clip_dur_sec: float | None = None,
    precomputed_stills: list[tuple[str, bytes]] | None = None,
    precomputed_pan_hint: str | None = None,
    timeout_sec: float = STAGED_GENERATE_TIMEOUT_SEC,
    usage_out: dict[str, Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    on_retry: Callable[[int, int, float, Exception], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """One static generate_content call on a single clip with explicit video fps. Returns validated dict."""
    from google import genai
    from google.genai import types

    from backend import gemini_analyzer as ga

    path = Path(clip_path)
    uploaded: list[str] = []
    temp_upload_path: Path | None = None
    client: Any = None
    video_part: Any = None
    contents: list[Any] | None = None
    stills: list[tuple[str, bytes]] | None = None
    try:
        vm_kwargs: dict[str, Any] = {"fps": float(fps)}
        if start_offset_sec is not None:
            vm_kwargs["start_offset"] = f"{max(0.0, float(start_offset_sec)):.2f}s"
        if end_offset_sec is not None:
            vm_kwargs["end_offset"] = f"{max(0.0, float(end_offset_sec)):.2f}s"
        meta = types.VideoMetadata(**vm_kwargs)

        orig_size = path.stat().st_size
        upload_path = path
        if orig_size > ga.INLINE_CLIP_MAX_BYTES:
            resized = transcode_clip_for_inline_upload(
                path, max_height=720, max_bytes=ga.INLINE_CLIP_MAX_BYTES
            )
            if resized is not None:
                temp_upload_path = resized
                upload_path = resized
                logger.info(
                    "Staged review: resized %s for inline upload (%.1f MB -> %.1f MB)",
                    path.name,
                    orig_size / (1024 * 1024),
                    resized.stat().st_size / (1024 * 1024),
                )

        if upload_path.stat().st_size <= ga.INLINE_CLIP_MAX_BYTES:
            video_part = types.Part(
                inline_data=types.Blob(data=upload_path.read_bytes(), mime_type="video/mp4"),
                video_metadata=meta,
            )
        else:
            # Upload + ACTIVE polling happen here, outside the generation timeout.
            t_up = time.monotonic()
            up = ga.call_with_rate_limit_backoff(
                lambda: ga.resumable_upload_to_gemini_files(
                    path, api_key=api_key, display_name=path.name, mime_type="video/mp4"
                ),
                sleep_fn=sleep_fn,
                on_retry=on_retry,
                cancel_check=cancel_check,
            )
            uploaded.append(up["name"])
            active = ga.wait_for_gemini_file_active(
                up["name"], api_key=api_key, cancel_check=cancel_check
            )
            uri = active.get("uri") or up.get("uri", "")
            logger.info("Staged review: uploaded %s in %.1fs", path.name, time.monotonic() - t_up)
            video_part = types.Part(
                file_data=types.FileData(file_uri=uri, mime_type="video/mp4"),
                video_metadata=meta,
            )

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(timeout_sec * 1000)),
        )
        config = ga.build_gemini_generation_config(
            thinking_level=thinking_level,
            response_schema=schema,
            max_output_tokens=STAGED_MAX_OUTPUT_TOKENS,
            model_name=model_name,
        )
        contents: list[Any] = []
        prompt_to_send = prompt
        if attach_keyframes and clip_dur_sec and clip_dur_sec > 0.5:
            # Always extract crisp 1080p stills from the original clip (not the 720p inline copy).
            stills = (
                precomputed_stills
                if precomputed_stills is not None
                else extract_clip_keyframes_jpeg(
                    path, float(clip_dur_sec), num_stills=max(2, int(keyframe_count or 2))
                )
            )
            for lbl, jpg_bytes in stills:
                contents.append(lbl)
                contents.append(types.Part.from_bytes(data=jpg_bytes, mime_type="image/jpeg"))
            if stills:
                logger.info("Staged review: attached %d full-res JPEG keyframe(s) for %s", len(stills), path.name)
            pan_hint = (
                precomputed_pan_hint
                if precomputed_pan_hint is not None
                else extract_clip_camera_pan_hint(path)
            )
            if pan_hint:
                prompt_to_send = f"{prompt_to_send}\n{pan_hint}"
                logger.info("Staged review: %s %s", path.name, pan_hint)
        contents.extend([video_part, prompt_to_send])
        t0 = time.monotonic()
        response = ga.call_with_rate_limit_backoff(
            lambda: ga._run_with_hard_timeout(
                lambda: client.models.generate_content(
                    model=model_name, contents=contents, config=config
                ),
                timeout_sec=timeout_sec + 15.0,
                label=f"staged review {schema.__name__}",
            ),
            sleep_fn=sleep_fn,
            on_retry=on_retry,
            cancel_check=cancel_check,
        )
        usage = ga.extract_usage_tokens(response)
        if usage_out is not None:
            usage_out.update(usage)
        logger.info(
            "Staged review %s %s done in %.1fs (fps=%s, thinking=%s, %s)",
            schema.__name__,
            path.name,
            time.monotonic() - t0,
            fps,
            thinking_level,
            ga.format_token_usage_log(usage),
        )
        text = ga.strip_markdown_fences(response.text or "")
        return schema.model_validate(json.loads(text)).model_dump()
    finally:
        video_part = None
        contents = None
        stills = None
        if client is not None and hasattr(client, "close"):
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass
        if temp_upload_path is not None:
            try:
                temp_upload_path.unlink(missing_ok=True)
            except Exception:
                pass
        for name in uploaded:
            try:
                ga.delete_gemini_file(name, api_key=api_key)
            except Exception:
                pass


# ---------------------------------------------------------------- DB writers (pure, testable)


def _add_stage(existing: str, stage: int) -> str:
    have = {t for t in str(existing or "").split(",") if t.strip()}
    have.add(str(stage))
    return ",".join(sorted(have))


_STAGE_ERR_RE = re.compile(r"\s*\[stage\d_error:[^\]]*\]")
_DEAD_BALL_NOTE_RE = re.compile(r"\s*\[DEAD BALL\][^\n\[]*", re.IGNORECASE)
_CHECK_OFF_DEF_RE = re.compile(r"\s*\[Check Off/Def:[^\]]*\]", re.IGNORECASE)
_CHECK_POSS_FLIP_RE = re.compile(r"\s*\[Check possession flip:[^\]]*\]", re.IGNORECASE)
_CHECK_TD_RE = re.compile(r"\s*\[Check TD:[^\]]*\]", re.IGNORECASE)
_LONG_CLIP_NOTE_RE = re.compile(
    r"\s*Long clip \(>\d+s\) - (?:verify boundaries|possible merged plays)\s*\|?",
    re.IGNORECASE,
)


def _strip_errors(notes: str) -> str:
    return _STAGE_ERR_RE.sub("", notes or "").strip()


def _strip_dead_ball_note(notes: str) -> str:
    return re.sub(r"\s{2,}", " ", _DEAD_BALL_NOTE_RE.sub(" ", notes or "")).strip()


def _strip_check_off_def_note(notes: str) -> str:
    return re.sub(r"\s{2,}", " ", _CHECK_OFF_DEF_RE.sub(" ", notes or "")).strip()


def _strip_check_poss_flip_note(notes: str) -> str:
    return re.sub(r"\s{2,}", " ", _CHECK_POSS_FLIP_RE.sub(" ", notes or "")).strip()


def _strip_check_td_note(notes: str) -> str:
    return re.sub(r"\s{2,}", " ", _CHECK_TD_RE.sub(" ", notes or "")).strip()


def strip_long_clip_note(notes: str) -> str:
    cleaned = _LONG_CLIP_NOTE_RE.sub(" ", notes or "")
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" |")
    return cleaned


def _append_note(existing: str, note: str) -> str:
    existing = (existing or "").strip()
    note = note.strip()
    if not note or note in existing:
        return existing
    return f"{existing} {note}".strip()


def _clamp_conf(val: Any, default: float = 0.5) -> float:
    try:
        return max(0.0, min(1.0, round(float(val), 2)))
    except (TypeError, ValueError):
        return default


def apply_verify_result(
    play: dict[str, Any],
    res: dict[str, Any],
    *,
    max_end_sec: float | None = None,
) -> dict[str, Any]:
    """Map a verify-pass result onto DB fields (dead-ball, unit/phase, tightened bounds)."""
    from backend import gemini_analyzer as ga

    fields: dict[str, Any] = {"review_stages": _add_stage(play.get("review_stages", ""), 2)}
    conf = _clamp_conf(res.get("confidence"))
    notes = _strip_errors(str(play.get("notes") or ""))
    if not res.get("is_real_play"):
        fields["stage2_status"] = "dead_ball"
        fields["needs_review"] = 1
        fields["ai_confidence"] = min(conf, 0.25)
        reason = str(res.get("notes") or "").strip()[:80]
        dead_tag = f"[DEAD BALL] {reason}" if reason else "[DEAD BALL] DEAD BALL no snap"
        fields["notes"] = _append_note(notes, dead_tag)
        return fields

    phase = ga._pick_valid(res.get("phase"), ga.VALID_PHASES, "Unknown")
    fields["notes"] = _strip_dead_ball_note(notes)
    fields["phase"] = phase
    fields["ai_confidence"] = conf
    if str(play.get("stage2_status") or "").strip().lower() in ("", "stage2_error", "dead_ball"):
        fields["stage2_status"] = "pending"
    if phase == "Unknown":
        fields["needs_review"] = 1
    else:
        fields["needs_review"] = 0
    tightened = ga._tighten_bounds_from_stage2(
        play["start_sec"],
        play["end_sec"],
        res,
        start_lead_buffer_sec=STAGE2_START_LEAD_BUFFER_SEC,
        allow_pre_roll_expand=True,
        end_trail_buffer_sec=STAGE2_END_TRAIL_BUFFER_SEC,
        allow_post_roll_expand=True,
        max_end_sec=max_end_sec,
    )
    if tightened:
        fields["start_sec"], fields["end_sec"] = tightened
        if (tightened[1] - tightened[0]) <= ga.MAX_RAW_PLAY_DURATION_SEC:
            fields["notes"] = strip_long_clip_note(fields["notes"])
            if phase != "Unknown":
                fields["needs_review"] = 0
    return fields


def apply_tag_result(
    play: dict[str, Any],
    res: dict[str, Any],
    playbook_items: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    from backend import gemini_analyzer as ga
    from backend.playbook_extractor import normalize_field_zone, resolve_playbook_match

    note = str(res.get("notes") or "").strip()[:120]
    existing_notes = _strip_errors(str(play.get("notes") or ""))
    if res.get("is_dead_ball"):
        conf = _clamp_conf(res.get("confidence"))
        dead_tag = f"[DEAD BALL] {note}" if note else "[DEAD BALL] no live snap"
        return {
            "stage2_status": "dead_ball",
            "needs_review": 1,
            "play_type": "",
            "result": "",
            "ai_confidence": min(conf, 0.25),
            "review_stages": _add_stage(play.get("review_stages", ""), 3),
            "notes": _append_note(existing_notes, dead_tag),
        }

    play_type = ga._pick_valid(res.get("play_type"), ga.VALID_PLAY_TYPES, "Unknown")
    result = ga._pick_valid(res.get("result"), ga.VALID_RESULTS, "Gain")
    try:
        yards = int(res.get("yards_gained") or 0)
    except (TypeError, ValueError):
        yards = 0
    if result == "Incomplete":
        yards = 0
    elif result in ("Sack", "Loss") and yards > 0:
        yards = -yards
    fields: dict[str, Any] = {
        "play_type": play_type,
        "result": result,
        "direction": ga._pick_valid(res.get("direction"), ga.VALID_DIRECTIONS, "Middle"),
        "yards_gained": yards,
        "jersey_number": str(res.get("jersey_number") or "").replace("#", "").strip()[:8],
        "ai_confidence": _clamp_conf(res.get("confidence")),
        "review_stages": _add_stage(play.get("review_stages", ""), 3),
        "stage2_status": "done",
    }
    raw_phase = str(res.get("phase") or "").strip()
    parsed_phase = ga._pick_valid(raw_phase, ga.VALID_PHASES, "Unknown") if raw_phase else ""
    if parsed_phase and parsed_phase != "Unknown":
        fields["phase"] = parsed_phase
    if play_type in SPECIAL_TEAMS_PLAY_TYPES:
        fields["phase"] = "Special Teams"
    resolved_phase = str(fields.get("phase") or play.get("phase") or "Unknown")

    # Optional context tags (hash, field_zone, quarter)
    raw_hash = str(res.get("hash") or "").strip().upper()
    if raw_hash in ga.VALID_HASHES:
        fields["hash"] = raw_hash
    raw_zone = normalize_field_zone(res.get("field_zone"))
    if raw_zone:
        fields["field_zone"] = raw_zone
    raw_qtr = str(res.get("quarter") or "").strip().upper()
    if raw_qtr in ga.VALID_QUARTERS:
        fields["quarter"] = raw_qtr

    # Normalize pre_snap_set aliases and auto-populate generic formation when blank
    raw_pre = str(res.get("pre_snap_set") or "").strip().lower().replace("-", "_").replace(" ", "_")
    pre_alias = {
        "shotgun": "shotgun",
        "under_center": "under_center",
        "punt_deep": "punt_deep",
        "punt": "punt_deep",
        "kickoff_line": "kickoff_line",
        "kickoff": "kickoff_line",
        "fg_pat": "fg_pat",
        "fg": "fg_pat",
        "pat": "fg_pat",
        "field_goal": "fg_pat",
    }
    pre_set = pre_alias.get(raw_pre, "unknown")
    pre_set_map = {
        "shotgun": "Shotgun",
        "under_center": "Under Center",
        "punt_deep": "Special",
        "kickoff_line": "Special",
        "fg_pat": "Special",
    }
    pb_list = playbook_items or []
    raw_form = str(res.get("formation") or "").strip()
    if raw_form:
        canon_f, f_src = resolve_playbook_match(
            raw_form, "formation", pb_list, default_value="Shotgun", phase=resolved_phase
        )
        fields["formation"] = canon_f
        fields["formation_source"] = f_src
    else:
        existing_form = str(play.get("formation") or "").strip()
        if not existing_form and pre_set in pre_set_map:
            fields["formation"] = pre_set_map[pre_set]
            fields["formation_source"] = "generic"

    raw_concept = str(res.get("concept") or "").strip()
    if raw_concept:
        canon_c, c_src = resolve_playbook_match(
            raw_concept, "concept", pb_list, default_value="", phase=resolved_phase
        )
        fields["concept"] = canon_c
        fields["concept_source"] = c_src

    clean_existing = _strip_check_td_note(_strip_check_poss_flip_note(_strip_check_off_def_note(_strip_dead_ball_note(existing_notes))))
    if _has(play, 3):
        # On Force re-run, keep Stage 1 / system bracket tags and long-clip notice, replacing the stale Pass 3 text.
        prefixes = re.findall(r"\[[^\]]+\]", clean_existing)
        long_match = _LONG_CLIP_NOTE_RE.search(clean_existing)
        if long_match:
            prefixes.append(long_match.group(0).strip(" |"))
        base_notes = " ".join(p.strip() for p in prefixes if p.strip())
        fields["notes"] = _append_note(base_notes, note)
    else:
        fields["notes"] = _append_note(clean_existing, note)
    effective_phase = str(fields.get("phase") or play.get("phase") or "").strip().lower()
    st_contradiction = (
        (pre_set in ("punt_deep", "kickoff_line", "fg_pat") and play_type in ("Run", "Pass"))
        or (effective_phase == "special teams" and play_type in ("Run", "Pass"))
        or (result == "Sack" and play_type == "Run")
    )
    if (
        play_type == "Unknown"
        or (parsed_phase == "Unknown" and play_type not in SPECIAL_TEAMS_PLAY_TYPES)
        or effective_phase in ("", "unknown")
        or st_contradiction
    ):
        fields["needs_review"] = 1
    else:
        fields["needs_review"] = 0
    return fields


def apply_dd_result(play: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
    from backend import gemini_analyzer as ga

    fields: dict[str, Any] = {
        "review_stages": _add_stage(play.get("review_stages", ""), 4),
        "notes": _strip_errors(str(play.get("notes") or "")),
    }
    conf = ga._pick_valid(res.get("confidence"), ga.VALID_DD_CONFIDENCE, "none")
    down = ga._parse_optional_down(res.get("down"))
    dist = ga._parse_optional_distance(res.get("distance"))
    if conf == "none" or down is None or dist is None:
        fields.update({"ai_dd_confidence": "none"})
        return fields
    fields.update({"ai_down": down, "ai_distance": dist, "ai_dd_confidence": conf})
    if not play.get("dd_locked"):
        fields.update({"down": down, "distance": dist})
    return fields


# ---------------------------------------------------------------- runner


def parse_stages(raw: str | list[int] | tuple[int, ...]) -> list[int]:
    if isinstance(raw, str):
        vals = [t.strip() for t in raw.split(",")]
    else:
        vals = [str(t) for t in raw]
    return sorted({int(v) for v in vals if v in {"2", "3", "4"}})


def _has(play: dict[str, Any], stage: int) -> bool:
    return str(stage) in {t.strip() for t in str(play.get("review_stages") or "").split(",")}


def _stage_skip_reason(play: dict[str, Any], stage: int, force: bool = False) -> str | None:
    """Return None if `play` is eligible for `stage`, otherwise a machine-readable reason."""
    confirmed = str(play.get("status") or "").strip().lower() == "confirmed"
    s2_status = str(play.get("stage2_status") or "").strip().lower()
    dead = s2_status == "dead_ball"
    errored = s2_status == "stage2_error"
    has_stage = _has(play, stage)
    # A play counts as verified for Passes 3/4 if human-confirmed, Pass 2 succeeded, or legacy Stage 2 completed.
    verified = confirmed or _has(play, 2) or s2_status == "done"

    if stage == 2:
        if force or errored:
            return None
        if confirmed:
            return "confirmed"
        if has_stage:
            return "already_done"
        return None

    # Passes 3/4: confirmed plays count as verified (and override a dead-ball tag).
    if not confirmed:
        if dead:
            return "dead_ball"
        if not verified:
            return "needs_pass2"
    if stage == 4 and str(play.get("phase") or "").strip().lower() == "special teams":
        return "special_teams"
    if not force and has_stage:
        return "already_done"
    return None


def eligible_for_stage(play: dict[str, Any], stage: int, force: bool = False) -> bool:
    """Whether `play` should run `stage` (2 gates 3 and 4; dead balls skipped unless confirmed)."""
    return _stage_skip_reason(play, stage, force=force) is None


def explain_stage_ineligibility(
    plays: list[dict[str, Any]], stage: int, force: bool = False
) -> tuple[str, bool]:
    """Build a clear human-readable explanation for why 0 clips are eligible for `stage`.

    Returns `(detail_message, can_force_rerun)`.
    """
    label = STAGE_LABELS.get(stage, f"Stage {stage}")
    if not plays:
        return (
            f"No clips eligible for Pass {stage} ({label}): this game has 0 plays. "
            "Run Stage 1 analysis or add plays first.",
            False,
        )

    counts: dict[str, int] = {}
    for p in plays:
        reason = _stage_skip_reason(p, stage, force=force)
        if reason:
            counts[reason] = counts.get(reason, 0) + 1

    reason_labels = {
        "already_done": f"already completed Pass {stage}",
        "confirmed": "already human-confirmed",
        "needs_pass2": "need Pass 2 (Verify) first",
        "dead_ball": "marked dead_ball (confirm to override)",
        "special_teams": "Special Teams (no down & distance)",
    }
    parts = [
        f"{counts[k]} {reason_labels[k]}"
        for k in ("already_done", "confirmed", "needs_pass2", "dead_ball", "special_teams")
        if counts.get(k)
    ]
    breakdown = ", ".join(parts) if parts else "none matched eligibility rules"

    can_force = (not force) and any(eligible_for_stage(p, stage, force=True) for p in plays)
    if can_force:
        hint = "Enable 'Force re-run' (force=true) to re-run."
    elif counts.get("needs_pass2"):
        hint = "Run Pass 2 first or confirm the plays you want to tag."
    elif counts.get("dead_ball"):
        hint = "Confirm plays in Review to override dead-ball status."
    elif counts.get("special_teams"):
        hint = "Pass 4 only applies to Offense/Defense plays."
    else:
        hint = "Use force=true to re-run."

    detail = f"No clips eligible for Pass {stage} ({label}) out of {len(plays)} play(s): {breakdown}. {hint}"
    return detail, can_force


_MODEL_COOLDOWN_UNTIL: dict[str, float] = {}


def clear_model_quota_cooldowns() -> None:
    """Clear in-memory model quota cooldowns (primarily for tests)."""
    _MODEL_COOLDOWN_UNTIL.clear()


def is_model_on_cooldown(model_name: str, *, now: float | None = None) -> bool:
    """Return True if `model_name` is temporarily benched due to daily quota exhaustion or 404."""
    cur = time.monotonic() if now is None else now
    until = _MODEL_COOLDOWN_UNTIL.get(model_name)
    if until is None:
        return False
    if cur >= until:
        _MODEL_COOLDOWN_UNTIL.pop(model_name, None)
        return False
    return True


def mark_model_cooldown(model_name: str, cooldown_sec: float, reason: str = "") -> None:
    """Bench `model_name` in memory for `cooldown_sec` seconds so subsequent clips/jobs skip it."""
    secs = max(60.0, float(cooldown_sec))
    _MODEL_COOLDOWN_UNTIL[model_name] = time.monotonic() + secs
    logger.warning(
        "Staged review: benching %s for %.0fm (%s)",
        model_name,
        secs / 60.0,
        reason or "quota/unavailable",
    )


def _normalize_model_name(name: str) -> str:
    cleaned = str(name or "").strip()
    if cleaned and not cleaned.startswith("models/"):
        cleaned = f"models/{cleaned}"
    return cleaned


def resolve_stage_model_chain(settings: Any, stage: int, fallback_model: str) -> list[str]:
    """Resolve the ordered fallback ladder of Gemini models for a staged pass (2/3/4)."""
    attr = {2: "staged_model_s2", 3: "staged_model_s3", 4: "staged_model_s4"}.get(stage)
    raw = str(getattr(settings, attr, "") or "").strip() if attr else ""
    source = raw or str(fallback_model or "").strip()
    chain: list[str] = []
    for part in source.split(","):
        norm = _normalize_model_name(part)
        if norm and norm not in chain:
            chain.append(norm)
    if not chain:
        fb = _normalize_model_name(fallback_model)
        if fb:
            chain.append(fb)
    return chain


def resolve_stage_model(settings: Any, stage: int, fallback_model: str) -> str:
    """Resolve the primary Gemini model for a specific staged pass (2/3/4), falling back to `fallback_model`."""
    chain = resolve_stage_model_chain(settings, stage, fallback_model)
    return chain[0] if chain else ""


def resolve_tag_mode_config(mode: str | None, settings: Any) -> dict[str, Any]:
    """Resolve Pass 3 preset configuration for baseline | hybrid | hybrid_pro | hybrid_pro_batch."""
    from backend.config import DEFAULT_STAGED_TAG_MODE, VALID_STAGED_TAG_MODES

    raw = str(mode or "").strip().lower()
    norm = raw if raw in VALID_STAGED_TAG_MODES else DEFAULT_STAGED_TAG_MODE
    base_fps = int(getattr(settings, "staged_fps_s3", 5) or 5)
    if norm == "hybrid":
        return {"mode": norm, "fps_s3": 2, "keyframe_count": 5, "use_pro_escalation": False, "use_batch_api": False}
    if norm == "hybrid_pro":
        return {"mode": norm, "fps_s3": base_fps, "keyframe_count": 2, "use_pro_escalation": True, "use_batch_api": False}
    if norm == "hybrid_pro_batch":
        return {"mode": norm, "fps_s3": base_fps, "keyframe_count": 2, "use_pro_escalation": True, "use_batch_api": True}
    return {"mode": "baseline", "fps_s3": base_fps, "keyframe_count": 2, "use_pro_escalation": False, "use_batch_api": False}


def resolve_escalation_model_chain(settings: Any, fallback_chain: list[str] | None = None) -> list[str]:
    """Resolve ordered Pro-first model ladder for escalating hard clips & possession flips."""
    from backend.config import DEFAULT_STAGED_MODEL_S3_ESCALATE, read_dotenv_pair

    raw = ""
    try:
        proj_root = getattr(settings, "project_root", None)
        data_dir = getattr(settings, "data_dir", None)
        if proj_root is not None and data_dir is not None:
            try:
                Path(data_dir).resolve().relative_to(Path(proj_root).resolve())
                env_path = Path(proj_root) / ".env"
            except ValueError:
                env_path = Path(data_dir).parent / ".env"
            raw = read_dotenv_pair(
                env_path,
                "STAGED_MODEL_S3_ESCALATE",
                str(getattr(settings, "staged_model_s3_escalate", DEFAULT_STAGED_MODEL_S3_ESCALATE) or ""),
            )
    except Exception:  # noqa: BLE001
        raw = ""
    if not raw:
        raw = str(getattr(settings, "staged_model_s3_escalate", DEFAULT_STAGED_MODEL_S3_ESCALATE) or "").strip()
    source = raw or DEFAULT_STAGED_MODEL_S3_ESCALATE
    chain: list[str] = []
    for part in source.split(","):
        norm = _normalize_model_name(part)
        if norm and norm not in chain:
            chain.append(norm)
    for fb in fallback_chain or []:
        norm = _normalize_model_name(fb)
        if norm and norm not in chain:
            chain.append(norm)
    return chain


def find_hard_escalation_candidates(
    plays: list[dict[str, Any]],
    *,
    exclude_ids: set[int] | None = None,
    conf_threshold: float = 0.75,
) -> list[dict[str, Any]]:
    """Select unconfirmed live plays that merit a second-opinion Pro pass."""
    skip = exclude_ids or set()
    hard: list[dict[str, Any]] = []
    for p in sorted(plays, key=lambda x: (float(x.get("start_sec") or 0.0), int(x.get("id") or 0))):
        pid = int(p.get("id") or 0)
        if pid in skip:
            continue
        if str(p.get("stage2_status") or "").strip().lower() == "dead_ball":
            continue
        if str(p.get("status") or "").strip().lower() == "confirmed":
            continue
        ptype = str(p.get("play_type") or "").strip()
        res = str(p.get("result") or "").strip()
        phase = str(p.get("phase") or "").strip()
        conf_val = p.get("ai_confidence")
        low_conf = False
        if conf_val is not None:
            try:
                low_conf = float(conf_val) < float(conf_threshold)
            except (TypeError, ValueError):
                low_conf = False
        is_unknown_non_penalty = ptype in ("", "Unknown") and res != "Penalty"
        is_unknown_phase = phase in ("", "Unknown")
        is_flagged = bool(p.get("needs_review"))
        if is_unknown_non_penalty or is_unknown_phase or low_conf or is_flagged:
            hard.append(p)
    return hard


def build_pro_escalation_addendum(play: dict[str, Any]) -> str:
    """Build a focused second-opinion addendum for Pro escalation on an ambiguous clip."""
    reasons: list[str] = []
    ptype = str(play.get("play_type") or "Unknown")
    res = str(play.get("result") or "")
    phase = str(play.get("phase") or "Unknown")
    conf = play.get("ai_confidence")
    if ptype in ("", "Unknown") and res != "Penalty":
        reasons.append("play_type=Unknown")
    if phase in ("", "Unknown"):
        reasons.append("phase=Unknown")
    if conf is not None:
        try:
            if float(conf) < 0.75:
                reasons.append(f"low confidence ({float(conf):.2f})")
        except (TypeError, ValueError):
            pass
    if play.get("needs_review"):
        reasons.append("flagged for review")
    why = ", ".join(reasons) or "borderline play"
    return (
        f"PRO SECOND-OPINION ESCALATION ({why}): The initial Flash tag was `{phase} / {ptype} / {res}`. "
        "Re-examine the full-resolution stills and video carefully:\n"
        "1. Verify jersey color of the isolated QB/RB/Punter in open grass (do NOT guess from the trench).\n"
        "2. Count painted 5-yard stripes pre-snap for Punt (2-3 stripes deep, no RB beside punter, mass downfield sprint, no tackle).\n"
        "3. Follow defender convergence to confirm the true ball carrier (distinguish WR Screen, Zone Read keep, Incomplete, Sack, and Run).\n"
        "4. Check referee signals and end-of-play yard line before setting result and yards_gained."
    )


def _active_batch_setting_key(game_id: int) -> str:
    return f"active_staged_batch_game_{int(game_id)}"


def _load_active_batch_state(db: Any, game_id: int) -> dict[str, Any] | None:
    if not hasattr(db, "get_setting"):
        return None
    raw = str(db.get_setting(_active_batch_setting_key(game_id), "") or "").strip()
    if not raw:
        return None
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) and data.get("batch_name") else None
    except Exception:  # noqa: BLE001
        return None


def _save_active_batch_state(db: Any, game_id: int, payload: dict[str, Any]) -> None:
    if hasattr(db, "set_setting"):
        db.set_setting(_active_batch_setting_key(game_id), json.dumps(payload))


def _clear_active_batch_state(db: Any, game_id: int) -> None:
    if hasattr(db, "set_setting"):
        db.set_setting(_active_batch_setting_key(game_id), "")


def _to_jsonable(obj: Any) -> Any:
    import base64
    from enum import Enum

    if isinstance(obj, bytes):
        return base64.b64encode(obj).decode("ascii")
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, BaseModel):
        return _to_jsonable(obj.model_dump(by_alias=True, exclude_none=True))
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


def _serialize_batch_jsonl_line(key: str, contents: list[Any], config: Any, api_client: Any) -> str:
    """Serialize one Gemini Batch API JSONL line matching mldev REST wire format (RFC 4648 base64)."""
    from google.genai import batches as gbatches
    from google.genai import types

    req = types.InlinedRequest(contents=contents, config=config)
    wire = gbatches._InlinedRequest_to_mldev(api_client, req)
    payload = _to_jsonable({"key": str(key), "request": wire["request"]})
    return json.dumps(payload, separators=(",", ":"))


def _extract_batch_text_and_usage(resp_dict: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    candidates = resp_dict.get("candidates") or []
    parts_txt: list[str] = []
    if candidates:
        content = candidates[0].get("content") or {}
        for part in content.get("parts") or []:
            if isinstance(part, dict) and part.get("text"):
                parts_txt.append(str(part["text"]))
    um = resp_dict.get("usageMetadata") or {}
    inp = int(um.get("promptTokenCount") or um.get("inputTokenCount") or 0)
    out = int(um.get("candidatesTokenCount") or um.get("outputTokenCount") or 0)
    thought = int(um.get("thoughtsTokenCount") or 0)
    total = int(um.get("totalTokenCount") or (inp + out + thought))
    usage = {"total_tokens": total, "input_tokens": inp, "output_tokens": out, "thought_tokens": thought}
    return "".join(parts_txt), usage


def run_stage3_batch_pass(
    *,
    db: Any,
    settings: Any,
    game_id: int,
    job_id: int,
    work: list[tuple[dict[str, Any], Path]],
    model_name: str,
    thinking_level: str,
    fps: float,
    keyframe_count: int,
    team_profile: dict[str, Any],
    game_context: dict[str, Any],
    playbook_items: list[dict[str, Any]] | None = None,
    roster: list[dict[str, Any]] | None = None,
    tracker: Any = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    poll_interval_sec: float = 30.0,
) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]], dict[int, str]]:
    """Submit (or resume) a 50%-off Gemini Batch API job for Pass 3 and poll until completion."""
    from google import genai
    from google.genai import types

    from backend import gemini_analyzer as ga

    def cancelled() -> bool:
        return bool(tracker and hasattr(tracker, "is_cancelled") and tracker.is_cancelled())

    client = genai.Client(api_key=settings.gemini_api_key)
    saved_state = _load_active_batch_state(db, game_id)
    uploaded_files: list[str] = list((saved_state or {}).get("uploaded_files") or [])
    batch_name = str((saved_state or {}).get("batch_name") or "")
    batch_model = str((saved_state or {}).get("model_name") or model_name)
    jsonl_path: Path | None = None

    try:
        if not batch_name:
            fd, jsonl_name = tempfile.mkstemp(prefix=f"filmroom_batch_g{game_id}_", suffix=".jsonl")
            import os

            os.close(fd)
            jsonl_path = Path(jsonl_name)
            config = ga.build_gemini_generation_config(
                thinking_level=thinking_level,
                response_schema=TagSchema,
                max_output_tokens=STAGED_MAX_OUTPUT_TOKENS,
                model_name=batch_model,
            )
            lines_written = 0
            with jsonl_path.open("w", encoding="utf-8") as fh:
                for idx, (play, clip) in enumerate(work, start=1):
                    if cancelled():
                        raise ga._JobCancelledError("Job cancelled while preparing overnight batch.")
                    pid = int(play["id"])
                    clip_sec = max(0.5, float(play["end_sec"]) - float(play["start_sec"]))
                    clip_fps = min(fps, STAGE3_LONG_CLIP_MAX_FPS) if clip_sec > STAGE3_LONG_CLIP_FPS_CAP_SEC else fps
                    msg = f"Pass 3 Batch: preparing clip {idx}/{len(work)} (uploading video + {keyframe_count} stills)..."
                    db.update_analysis_job(job_id, status="uploading", progress_pct=55 + int(idx / max(1, len(work)) * 10), message=msg)
                    if tracker:
                        tracker.update(stage="uploading", clips=(idx - 1, len(work)), plays_detected=len(work), message=msg)

                    temp_720: Path | None = None
                    video_part: Any = None
                    contents: list[Any] | None = None
                    stills: list[tuple[str, bytes]] | None = None
                    try:
                        upload_path = clip
                        if clip.is_file() and clip.stat().st_size > ga.INLINE_CLIP_MAX_BYTES:
                            resized = transcode_clip_for_inline_upload(clip, max_height=720, max_bytes=ga.INLINE_CLIP_MAX_BYTES)
                            if resized is not None:
                                temp_720 = resized
                                upload_path = resized
                        up = ga.resumable_upload_to_gemini_files(
                            upload_path,
                            api_key=settings.gemini_api_key,
                            display_name=clip.name,
                            mime_type="video/mp4",
                        )
                        uploaded_files.append(up["name"])
                        active = ga.wait_for_gemini_file_active(
                            up["name"], api_key=settings.gemini_api_key, cancel_check=cancelled
                        )
                        uri = active.get("uri") or up.get("uri", "")
                        video_part = types.Part(
                            file_data=types.FileData(file_uri=uri, mime_type="video/mp4"),
                            video_metadata=types.VideoMetadata(fps=float(clip_fps)),
                        )
                        contents = []
                        stills = extract_clip_keyframes_jpeg(clip, clip_sec, num_stills=keyframe_count)
                        for lbl, jpg_bytes in stills:
                            contents.append(lbl)
                            contents.append(types.Part.from_bytes(data=jpg_bytes, mime_type="image/jpeg"))
                        prompt_txt = build_tag_prompt(team_profile, game_context, str(play.get("phase") or "Unknown"), playbook_items=playbook_items, roster=roster)
                        pan_hint = extract_clip_camera_pan_hint(clip)
                        if pan_hint:
                            prompt_txt = f"{prompt_txt}\n{pan_hint}"
                        contents.extend([video_part, prompt_txt])
                        fh.write(_serialize_batch_jsonl_line(f"play_{pid}", contents, config, client._api_client) + "\n")
                        lines_written += 1
                    finally:
                        stills = None
                        contents = None
                        video_part = None
                        if temp_720 is not None:
                            temp_720.unlink(missing_ok=True)
                        if idx % 20 == 0:
                            gc.collect()

            if lines_written == 0:
                raise RuntimeError("No clips could be serialized into batch JSONL.")

            jsonl_file = client.files.upload(file=str(jsonl_path), config={"mime_type": "application/jsonl"})
            if getattr(jsonl_file, "name", None):
                uploaded_files.append(jsonl_file.name)
            batch_job = client.batches.create(
                model=batch_model,
                src=jsonl_file.name,
                config={"display_name": f"filmroom-game-{game_id}-job-{job_id}"},
            )
            batch_name = str(batch_job.name or "")
            if not batch_name:
                raise RuntimeError("Gemini Batch API returned empty job name.")
            _save_active_batch_state(
                db,
                game_id,
                {
                    "batch_name": batch_name,
                    "model_name": batch_model,
                    "uploaded_files": uploaded_files,
                    "submitted_play_ids": [int(p["id"]) for p, _ in work],
                },
            )
            logger.info("Staged pass 3 Batch submitted: %s (%d clips, model=%s)", batch_name, lines_written, batch_model)
        else:
            logger.info("Staged pass 3 Batch resuming active job: %s (model=%s)", batch_name, batch_model)

        done_states = {
            "JOB_STATE_SUCCEEDED",
            "JOB_STATE_PARTIALLY_SUCCEEDED",
            "JOB_STATE_FAILED",
            "JOB_STATE_CANCELLED",
            "JOB_STATE_EXPIRED",
        }
        job_obj = None
        consecutive_poll_errors = 0
        while True:
            if cancelled():
                try:
                    client.batches.cancel(name=batch_name)
                except Exception as c_exc:  # noqa: BLE001
                    logger.warning("Failed to cancel remote batch %s: %s", batch_name, c_exc)
                _clear_active_batch_state(db, game_id)
                raise ga._JobCancelledError(f"Cancelled overnight Gemini batch {batch_name}.")

            try:
                job_obj = client.batches.get(name=batch_name)
                consecutive_poll_errors = 0
            except Exception as poll_exc:  # noqa: BLE001
                consecutive_poll_errors += 1
                if cancelled() or consecutive_poll_errors > 10:
                    raise
                logger.warning(
                    "Pass 3 Batch poll transient error (%d/10) for %s: %s; retrying in %.0fs",
                    consecutive_poll_errors,
                    batch_name,
                    str(poll_exc)[:120],
                    max(1.0, float(poll_interval_sec)),
                )
                ga._sleep_with_cancel(max(1.0, float(poll_interval_sec)), sleep_fn, tracker=tracker)
                continue
            state_val = str(getattr(job_obj.state, "value", job_obj.state) or "JOB_STATE_PENDING")
            stats = getattr(job_obj, "completion_stats", None)
            stats_txt = ""
            if stats is not None:
                s_done = getattr(stats, "successful_count", None)
                s_fail = getattr(stats, "failed_count", None)
                if s_done is not None or s_fail is not None:
                    stats_txt = f" (ok={s_done or 0}, fail={s_fail or 0})"
            poll_msg = f"Pass 3 Overnight Batch ({batch_name}): {state_val}{stats_txt} (50% off tokens; safe to restart)..."
            db.update_analysis_job(job_id, status="analyzing", progress_pct=75, message=poll_msg)
            if tracker:
                tracker.update(stage="analyzing", progress_pct=75, message=poll_msg)
            if state_val in done_states:
                break
            ga._sleep_with_cancel(max(1.0, float(poll_interval_sec)), sleep_fn, tracker=tracker)

        final_state = str(getattr(job_obj.state, "value", job_obj.state) or "")
        if final_state in ("JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"):
            err_detail = str(getattr(job_obj, "error", "") or final_state)
            _clear_active_batch_state(db, game_id)
            raise RuntimeError(f"Gemini batch {batch_name} ended with {final_state}: {err_detail}")

        results_by_pid: dict[int, dict[str, Any]] = {}
        usage_by_pid: dict[int, dict[str, Any]] = {}
        errors_by_pid: dict[int, str] = {}

        dest = getattr(job_obj, "dest", None)
        dest_file_name = getattr(dest, "file_name", None) if dest else None
        if dest_file_name:
            raw_bytes = client.files.download(file=dest_file_name)
            text_blob = raw_bytes.decode("utf-8", errors="replace") if isinstance(raw_bytes, (bytes, bytearray)) else str(raw_bytes or "")
            del raw_bytes
            for line in text_blob.splitlines():
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                key = str(obj.get("key") or "")
                m = re.search(r"(\d+)$", key)
                if not m:
                    continue
                pid = int(m.group(1))
                if obj.get("error"):
                    errors_by_pid[pid] = str(obj["error"])[:120]
                    continue
                resp_dict = obj.get("response") or {}
                txt, usage = _extract_batch_text_and_usage(resp_dict)
                usage_by_pid[pid] = usage
                try:
                    parsed = TagSchema.model_validate(json.loads(ga.strip_markdown_fences(txt))).model_dump()
                    results_by_pid[pid] = parsed
                except Exception as p_exc:  # noqa: BLE001
                    errors_by_pid[pid] = f"invalid batch json: {str(p_exc)[:90]}"
            del text_blob
        elif dest and getattr(dest, "inlined_responses", None):
            for idx, ir in enumerate(dest.inlined_responses):
                pid = int(work[idx][0]["id"]) if idx < len(work) else idx
                if getattr(ir, "error", None):
                    errors_by_pid[pid] = str(ir.error)[:120]
                    continue
                resp = getattr(ir, "response", None)
                txt = str(getattr(resp, "text", "") or "")
                usage_by_pid[pid] = ga.extract_usage_tokens(resp) if resp else {}
                try:
                    results_by_pid[pid] = TagSchema.model_validate(
                        json.loads(ga.strip_markdown_fences(txt))
                    ).model_dump()
                except Exception as p_exc:  # noqa: BLE001
                    errors_by_pid[pid] = f"invalid batch json: {str(p_exc)[:90]}"

        _clear_active_batch_state(db, game_id)
        return results_by_pid, usage_by_pid, errors_by_pid
    finally:
        if hasattr(client, "close"):
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass
        if jsonl_path is not None:
            jsonl_path.unlink(missing_ok=True)
        # Only delete uploaded Gemini Files once the batch is no longer persisted/active
        if not _load_active_batch_state(db, game_id):
            for fname in uploaded_files:
                try:
                    ga.delete_gemini_file(fname, api_key=settings.gemini_api_key)
                except Exception:  # noqa: BLE001
                    pass
        gc.collect()


def find_unverified_int_candidates(
    plays: list[dict[str, Any]],
    *,
    exclude_ids: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Find unconfirmed non-Special-Teams INT tags so Pass 3 can double-check INT vs. Punt."""
    skip = exclude_ids or set()
    return [
        p
        for p in sorted(plays, key=lambda x: (float(x.get("start_sec") or 0.0), int(x.get("id") or 0)))
        if int(p.get("id") or 0) not in skip
        and str(p.get("stage2_status") or "").strip().lower() != "dead_ball"
        and str(p.get("status") or "").strip().lower() != "confirmed"
        and str(p.get("result") or "").strip() == "INT"
        and str(p.get("play_type") or "").strip() not in SPECIAL_TEAMS_PLAY_TYPES
    ]


def build_int_vs_punt_addendum(play: dict[str, Any]) -> str:
    """Build a targeted Pass 3 re-check addendum to distinguish wide-angle Punts from real INTs."""
    phase = str(play.get("phase") or "Unknown")
    ptype = str(play.get("play_type") or "Pass")
    return (
        f"INT vs. PUNT RE-CHECK (CRITICAL): This play was initially tagged `{phase} / {ptype} / INT`. "
        "On wide-angle Veo footage, a Punt and an Interception look very similar (deep ball, wide camera pan, "
        "opposite-jersey player catching it, possession swap).\n"
        "Re-examine the PRE-SNAP alignment and downfield release carefully:\n"
        "1. PUNT: lone deep player standing 2 to 3 painted 5-yard stripes (10-15 yds) behind the LOS behind a compact "
        "7-8 man protection shield (NO RB beside him), gunners pressed wide, NO WRs running normal pass routes, "
        "and ~10 kicking-team players immediately sprinting downfield in coverage lanes -> "
        "set phase=\"Special Teams\", play_type=\"Punt\", result=\"Gain\".\n"
        "2. REAL INT: standard 1-stripe shotgun or under-center offense with WRs running routes and a defender "
        "breaking on a thrown pass before reversing field -> keep result=\"INT\"."
    )


def find_unverified_td_candidates(
    plays: list[dict[str, Any]],
    *,
    max_gap_sec: float = 150.0,
    exclude_ids: set[int] | None = None,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Find unconfirmed TD tags NOT followed by a PAT, 2-pt try, or Kickoff (likely endzone Incomplete)."""
    skip = exclude_ids or set()
    live = sorted(
        [
            p
            for p in plays
            if str(p.get("stage2_status") or "").strip().lower() != "dead_ball"
            and str(p.get("phase") or "").strip() in ("Offense", "Defense", "Special Teams")
        ],
        key=lambda x: (float(x.get("start_sec") or 0.0), int(x.get("id") or 0)),
    )
    candidates: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for i in range(len(live) - 1):
        cur_p, next_p = live[i], live[i + 1]
        cid = int(cur_p.get("id") or 0)
        if cid in skip:
            continue
        if str(cur_p.get("status") or "").strip().lower() == "confirmed":
            continue
        if str(cur_p.get("result") or "").strip() != "TD":
            continue
        gap = float(next_p.get("start_sec") or 0.0) - float(cur_p.get("end_sec") or 0.0)
        if gap > max_gap_sec:
            continue
        next_ptype = str(next_p.get("play_type") or "").strip()
        next_phase = str(next_p.get("phase") or "").strip()
        if next_ptype not in SPECIAL_TEAMS_PLAY_TYPES and next_phase in ("Offense", "Defense"):
            candidates.append((cur_p, next_p))
    return candidates


def build_unverified_td_addendum(cur_p: dict[str, Any], next_p: dict[str, Any]) -> str:
    """Build a targeted Pass 3 re-check addendum when a TD is followed by a regular scrimmage play."""
    cur_phase = str(cur_p.get("phase") or "Unknown")
    cur_ptype = str(cur_p.get("play_type") or "Pass")
    next_phase = str(next_p.get("phase") or "Unknown")
    next_ptype = str(next_p.get("play_type") or "Unknown")
    return (
        f"UNVERIFIED TD RE-CHECK (CRITICAL): This play was tagged `{cur_phase} / {cur_ptype} / TD`, "
        f"yet the very next live play is a regular scrimmage play (`{next_phase} / {next_ptype}`) with NO PAT or Kickoff in between! "
        "In football, a real TD is followed by a PAT/2-pt try or Kickoff — NOT a normal scrimmage snap.\n"
        "Re-examine the end of this clip carefully:\n"
        "1. Was this actually an INCOMPLETE pass in the endzone (no clear catch, no ref raising BOTH arms straight up, "
        "or ref waving arms horizontally)? If so, set play_type=\"Pass\", result=\"Incomplete\", yards_gained=0.\n"
        "2. Was the ball carrier tackled short of the goal line (Complete/Gain, not TD)?\n"
        "3. Only keep result=\"TD\" if you unmistakably see the ball caught/carried into the endzone AND the referee signaling TD."
    )


def find_possession_flip_candidates(
    plays: list[dict[str, Any]],
    *,
    max_gap_sec: float = 180.0,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Find unexplained sustained Offense <-> Defense flips so Pass 3 can re-verify Punts/Turnovers.

    Skips Special Teams plays, turnovers/scores/penalties, confirmed plays, long gaps (>max_gap_sec),
    and 1-play isolated blips (which are handled by `flag_isolated_phase_flips()`).
    """
    live = sorted(
        [
            p
            for p in plays
            if str(p.get("stage2_status") or "").strip().lower() != "dead_ball"
            and str(p.get("phase") or "").strip() in ("Offense", "Defense", "Special Teams")
        ],
        key=lambda x: (float(x.get("start_sec") or 0.0), int(x.get("id") or 0)),
    )
    explaining_results = {"INT", "Fumble", "TD", "Penalty"}
    candidates: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for i in range(len(live) - 1):
        cur_p, next_p = live[i], live[i + 1]
        if str(cur_p.get("status") or "").strip().lower() == "confirmed":
            continue
        cur_phase = str(cur_p.get("phase") or "").strip()
        next_phase = str(next_p.get("phase") or "").strip()
        if cur_phase not in ("Offense", "Defense") or next_phase not in ("Offense", "Defense"):
            continue
        if cur_phase == next_phase:
            continue
        gap = float(next_p.get("start_sec") or 0.0) - float(cur_p.get("end_sec") or 0.0)
        if gap > max_gap_sec:
            continue
        if str(cur_p.get("play_type") or "") in SPECIAL_TEAMS_PLAY_TYPES:
            continue
        if str(cur_p.get("result") or "") in explaining_results:
            continue
        # Skip 1-play isolated blips (leave to flag_isolated_phase_flips)
        if i > 0 and str(live[i - 1].get("phase") or "").strip() == next_phase:
            continue
        if i + 2 < len(live) and str(live[i + 2].get("phase") or "").strip() == cur_phase:
            continue
        candidates.append((cur_p, next_p))
    return candidates


def build_possession_flip_addendum(cur_phase: str, next_phase: str, play_type: str, result: str) -> str:
    """Build a targeted Pass 3 re-check addendum for an unexplained possession-flip boundary."""
    return (
        f"POSSESSION-FLIP RE-CHECK (CRITICAL): This play was initially tagged `{cur_phase} / {play_type} / {result}`, "
        f"yet the very next live play flips possession to `{next_phase}`. In American football, possession almost only flips "
        "on a PUNT, TURNOVER (INT/Fumble), 4TH-DOWN TURNOVER ON DOWNS (including a 4th-down Incomplete Pass or stop), "
        "or SCORE (or if Offense/Defense jersey colors were misread).\n"
        "Re-examine this clip carefully from 0.0s to the end:\n"
        "1. Is this actually a PUNT? Count the painted 5-yard stripes pre-snap (lone deep player 2-3 stripes / 10-15 yds back, "
        "NO RB beside him), watch for all ~10 players sprinting 25-40 yds downfield with NO backfield handoff and NO tackle pile, "
        "sideline raising hands/pointing, and both units jogging off to swap sides -> tag phase=\"Special Teams\", play_type=\"Punt\".\n"
        "2. Is this a 4th-down Incomplete Pass? If the play is a shotgun/spread pass with WRs running routes (especially into the endzone) "
        "and NO lone punter standing 2-3 five-yard stripes deep behind a tight shield, KEEP it as `Pass / Incomplete` — "
        "NEVER force a normal Incomplete Pass into a `Punt`!\n"
        "3. Is this a TURNOVER (INT or Fumble)? Check for field-direction reversal and celebration.\n"
        "4. Could it be a genuine 4th-down stop or Off/Def jersey misread? Only keep the original tag if you clearly see "
        "a real handoff/pass and tackle."
    )


def build_next_play_flip_addendum(prev_phase: str, cur_phase: str, play_type: str, result: str) -> str:
    """Build a targeted Pass 3 re-check addendum for the play RIGHT AFTER an unexplained flip boundary."""
    return (
        f"BOUNDARY-NEXT RE-CHECK (CRITICAL): The immediately preceding live play stayed `{prev_phase}` with a normal Gain/Complete, "
        f"yet this play was initially tagged `{cur_phase} / {play_type} / {result}` and marks the start of the `{cur_phase}` drive. "
        "Because possession flipped RIGHT here, check whether THIS clip itself was actually the transition play:\n"
        "1. Was this actually a `Punt` or `Kickoff` whose jersey color was misread as `" + cur_phase + "`? "
        "Count the painted 5-yard stripes pre-snap (lone deep player 2-3 stripes / 10-15 yds back, NO RB beside him), "
        "look for all ~10 players sprinting 25-40 yds downfield with NO backfield handoff and NO tackle pile -> "
        "tag phase=\"Special Teams\", play_type=\"Punt\" (or \"Kickoff\").\n"
        "2. Only keep the original `" + cur_phase + "` scrimmage tag if you clearly see a standard 1-stripe shotgun/under-center snap "
        "and normal run/pass play."
    )


def _compute_isolated_phase_flips(
    plays: list[dict[str, Any]],
    max_gap_sec: float = 120.0,
) -> dict[int, str]:
    """Return `{play_id: warning_note}` for unconfirmed single-snap Offense/Defense phase flips."""
    live = sorted(
        [
            p
            for p in plays
            if str(p.get("stage2_status") or "").strip().lower() != "dead_ball"
            and str(p.get("phase") or "").strip() in ("Offense", "Defense", "Special Teams")
        ],
        key=lambda x: (float(x.get("start_sec") or 0.0), int(x.get("id") or 0)),
    )
    turnover_results = {"INT", "Fumble", "TD"}
    isolated_tags: dict[int, str] = {}
    for i in range(1, len(live) - 1):
        prev_p, cur_p, next_p = live[i - 1], live[i], live[i + 1]
        if str(cur_p.get("status") or "").strip().lower() == "confirmed":
            continue
        p_phase, c_phase, n_phase = prev_p.get("phase"), cur_p.get("phase"), next_p.get("phase")
        if p_phase not in ("Offense", "Defense") or c_phase not in ("Offense", "Defense"):
            continue
        if p_phase != n_phase or c_phase == p_phase:
            continue
        if str(prev_p.get("result") or "") in turnover_results or str(cur_p.get("result") or "") in turnover_results:
            continue
        if str(prev_p.get("play_type") or "") in SPECIAL_TEAMS_PLAY_TYPES or str(cur_p.get("play_type") or "") in SPECIAL_TEAMS_PLAY_TYPES:
            continue
        gap_before = float(cur_p.get("start_sec") or 0) - float(prev_p.get("end_sec") or 0)
        gap_after = float(next_p.get("start_sec") or 0) - float(cur_p.get("end_sec") or 0)
        if gap_before > max_gap_sec or gap_after > max_gap_sec:
            continue
        isolated_tags[int(cur_p["id"])] = f"[Check Off/Def: isolated {c_phase} between {p_phase} plays]"
    return isolated_tags


def count_stage35_candidates(plays: list[dict[str, Any]]) -> dict[str, int]:
    """Count Pass 3.5 (Second Look) candidates across already-Stage-3-tagged live plays without mutating DB."""
    s3_ids = {
        int(p["id"])
        for p in plays
        if _has(p, 3)
        and str(p.get("stage2_status") or "").strip().lower() != "dead_ball"
        and str(p.get("status") or "").strip().lower() != "confirmed"
    }
    if not s3_ids:
        return {"s3_live": 0, "flips": 0, "tds": 0, "ints": 0, "hard": 0, "total": 0}
    flips = [pair for pair in find_possession_flip_candidates(plays) if int(pair[0]["id"]) in s3_ids]
    seen_ids = {int(pair[0]["id"]) for pair in flips}
    tds = [pair for pair in find_unverified_td_candidates(plays, exclude_ids=seen_ids) if int(pair[0]["id"]) in s3_ids]
    seen_ids.update(int(pair[0]["id"]) for pair in tds)
    ints = [p for p in find_unverified_int_candidates(plays, exclude_ids=seen_ids) if int(p["id"]) in s3_ids]
    seen_ids.update(int(p["id"]) for p in ints)
    iso = _compute_isolated_phase_flips(plays)
    sim_plays = [
        ({**p, "needs_review": 1} if int(p["id"]) in iso else p)
        for p in plays
        if int(p["id"]) in s3_ids
    ]
    hard = find_hard_escalation_candidates(sim_plays, exclude_ids=seen_ids)
    total = len(flips) + len(tds) + len(ints) + len(hard)
    return {
        "s3_live": len(s3_ids),
        "flips": len(flips),
        "tds": len(tds),
        "ints": len(ints),
        "hard": len(hard),
        "total": total,
    }


def flag_isolated_phase_flips(db: Any, game_id: int, max_gap_sec: float = 120.0) -> list[int]:
    """Flag unconfirmed plays whose Offense/Defense phase flips for a single snap between two same-phase neighbors.

    Clears stale `[Check Off/Def: ...]` notes on plays that are no longer isolated.
    Skips transitions across turnovers (INT/Fumble), scores (TD/PAT), Special Teams kicks, or long gaps (>120s).
    Returns list of flagged play IDs.
    """
    if not hasattr(db, "list_plays"):
        return []
    live = sorted(
        [
            p
            for p in db.list_plays(game_id)
            if str(p.get("stage2_status") or "").strip().lower() != "dead_ball"
            and str(p.get("phase") or "").strip() in ("Offense", "Defense", "Special Teams")
        ],
        key=lambda x: (float(x.get("start_sec") or 0.0), int(x.get("id") or 0)),
    )
    isolated_tags = _compute_isolated_phase_flips(live, max_gap_sec=max_gap_sec)

    flagged: list[int] = []
    for p in live:
        pid = int(p["id"])
        existing_notes = str(p.get("notes") or "")
        cleaned = _strip_check_off_def_note(existing_notes)
        if pid in isolated_tags:
            tag = isolated_tags[pid]
            new_notes = _append_note(cleaned, tag)
            if new_notes != existing_notes or not p.get("needs_review"):
                db.update_play(pid, {"needs_review": 1, "notes": new_notes})
            flagged.append(pid)
        elif cleaned != existing_notes:
            # Clear stale warning once the play is no longer an isolated flip
            db.update_play(pid, {"notes": cleaned})
    return flagged


def _format_prev_play_context(prev_play: dict[str, Any] | None, cur_start_sec: float) -> str:
    """Build a compact 1-line drive-continuity summary of the preceding live play for Pass 3."""
    if not prev_play:
        return ""
    gap = max(0.0, float(cur_start_sec) - float(prev_play.get("end_sec") or prev_play.get("start_sec") or 0.0))
    if gap > 300.0:
        return ""
    phase = str(prev_play.get("phase") or "Unknown")
    ptype = str(prev_play.get("play_type") or "Unknown")
    res = str(prev_play.get("result") or "")
    yds = prev_play.get("yards_gained")
    yds_txt = f" ({yds:+d} yd)" if isinstance(yds, int) and yds != 0 else ""
    return f"{gap:.0f}s ago: {phase} — {ptype} {res}{yds_txt}".strip()


def run_staged_review(
    *,
    db: Any,
    settings: Any,
    game_id: int,
    job_id: int,
    entries: list[tuple[dict[str, Any], Path]],
    stages: list[int],
    model_name: str,
    rpm_delay_sec: float,
    team_profile: dict[str, Any],
    game_context: dict[str, Any],
    playbook_items: list[dict[str, Any]] | None = None,
    roster: list[dict[str, Any]] | None = None,
    tracker: Any = None,
    manage_tracker_lifecycle: bool = True,
    sleep_fn: Callable[[float], None] = time.sleep,
    force: bool = False,
    escalate_only: bool = False,
    staged_tag_mode: str | None = None,
    stage_call_fn: Callable[..., dict[str, Any]] | None = None,
    batch_runner_fn: Callable[..., tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]], dict[int, str]]] | None = None,
    batch_poll_interval_sec: float = 30.0,
    tokens_summary_out: dict[str, Any] | None = None,
) -> list[int]:
    """Run the requested passes stage-by-stage across all clips. Returns play_ids that errored."""
    import inspect

    from backend import gemini_analyzer as ga
    from backend.config import DEFAULT_STAGED_TAG_MODE, read_dotenv_pair
    from backend.video import slice_play_clip

    effective_mode = str(staged_tag_mode or "").strip().lower()
    if not effective_mode:
        try:
            proj_root = getattr(settings, "project_root", None)
            data_dir = getattr(settings, "data_dir", None)
            if proj_root is not None and data_dir is not None:
                try:
                    Path(data_dir).resolve().relative_to(Path(proj_root).resolve())
                    env_path = Path(proj_root) / ".env"
                except ValueError:
                    env_path = Path(data_dir).parent / ".env"
                effective_mode = read_dotenv_pair(
                    env_path,
                    "STAGED_TAG_MODE",
                    str(getattr(settings, "staged_tag_mode", DEFAULT_STAGED_TAG_MODE) or DEFAULT_STAGED_TAG_MODE),
                ).strip().lower()
        except Exception:  # noqa: BLE001
            effective_mode = ""
    if not effective_mode:
        effective_mode = str(getattr(settings, "staged_tag_mode", DEFAULT_STAGED_TAG_MODE) or DEFAULT_STAGED_TAG_MODE)
    mode_cfg = resolve_tag_mode_config(effective_mode, settings)

    call_fn = stage_call_fn or call_stage_model
    stages = sorted(set(stages))
    failed: list[int] = []
    total_tokens = 0
    tokens_seen = False
    est_cost_usd = 0.0
    max_job_cost_usd = max(0.0, float(getattr(settings, "staged_max_job_cost_usd", 0.0) or 0.0))
    models_used_by_stage: dict[int, list[str]] = {}
    escalation_stopped_reason = ""
    escalations_rechecked = 0
    last_call: float | None = None
    pb_items: list[dict[str, Any]] = list(playbook_items) if playbook_items is not None else (db.list_playbook_items() if hasattr(db, "list_playbook_items") else [])
    roster_list: list[dict[str, Any]] = list(roster) if roster is not None else (db.list_roster() if hasattr(db, "list_roster") else [])
    game_row = db.get_game(game_id) if hasattr(db, "get_game") else None
    source_video_path = Path(game_row["video_path"]) if game_row and game_row.get("video_path") else None
    game_duration_sec: float | None = None
    if game_row and game_row.get("duration_sec"):
        try:
            dur_val = float(game_row["duration_sec"])
            if dur_val > 0:
                game_duration_sec = dur_val
        except (TypeError, ValueError):
            game_duration_sec = None

    def cancelled() -> bool:
        return bool(tracker and hasattr(tracker, "is_cancelled") and tracker.is_cancelled())

    def cancellable_sleep(secs: float) -> None:
        ga._sleep_with_cancel(secs, sleep_fn, tracker=tracker)

    call_fn_accepts_cancel = call_fn is call_stage_model
    call_fn_accepts_keyframe_count = call_fn_accepts_cancel
    if not call_fn_accepts_keyframe_count:
        try:
            sig = inspect.signature(call_fn).parameters
            call_fn_accepts_keyframe_count = "keyframe_count" in sig or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.values()
            )
        except (TypeError, ValueError):
            call_fn_accepts_keyframe_count = False

    def _call_with_model_ladder(
        *,
        chain: list[str],
        start_idx: int,
        clip_path: Path,
        prompt_txt: str,
        schema_cls: type[BaseModel],
        thinking_lvl: str,
        fps_val: float,
        usage_dict: dict[str, Any],
        extra_kwargs: dict[str, Any],
        stage_num: int,
        stage_label: str,
        play_id: int,
        progress_pct: int,
        clip_idx_label: str,
        used_list: list[str],
    ) -> tuple[dict[str, Any], str, int]:
        res_out: dict[str, Any] | None = None
        last_exc: Exception | None = None
        model_idx = min(start_idx, max(0, len(chain) - 1))
        chosen_model = chain[model_idx]
        call_extra = dict(extra_kwargs)
        pre_stills: list[tuple[str, bytes]] | None = None
        pre_pan_hint: str | None = None
        if (
            call_fn is call_stage_model
            and call_extra.get("attach_keyframes")
            and float(call_extra.get("clip_dur_sec") or 0.0) > 0.5
            and "precomputed_stills" not in call_extra
        ):
            kf_n = max(2, int(call_extra.get("keyframe_count") or 2))
            pre_stills = extract_clip_keyframes_jpeg(
                clip_path, float(call_extra["clip_dur_sec"]), num_stills=kf_n
            )
            pre_pan_hint = extract_clip_camera_pan_hint(clip_path)
            call_extra["precomputed_stills"] = pre_stills
            call_extra["precomputed_pan_hint"] = pre_pan_hint
        try:
            while model_idx < len(chain):
                chosen_model = chain[model_idx]
                step_down_reason: str | None = None
                for attempt in range(1, STAGED_MAX_RETRIES + 2):
                    if cancelled():
                        raise ga._JobCancelledError("Job cancelled by user during staged review.")
                    try:
                        ck = dict(call_extra)
                        if call_fn_accepts_cancel:
                            ck["cancel_check"] = cancelled
                        res_out = call_fn(
                            api_key=settings.gemini_api_key,
                            model_name=chosen_model,
                            clip_path=clip_path,
                            prompt=prompt_txt,
                            schema=schema_cls,
                            thinking_level=thinking_lvl,
                            fps=fps_val,
                            usage_out=usage_dict,
                            sleep_fn=cancellable_sleep if tracker is not None else sleep_fn,
                            **ck,
                        )
                        break
                    except ga._JobCancelledError:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        last_exc = exc
                        if ga.is_project_billing_or_spending_cap_error(exc):
                            raise ga.DailyQuotaExhaustedError(
                                f"Gemini API project spending/billing cap reached (429): {exc}"
                            ) from exc
                        if ga.is_daily_quota_exhausted_error(exc):
                            mark_model_cooldown(
                                chosen_model,
                                ga.extract_daily_quota_cooldown_sec(exc),
                                reason="daily quota exhausted",
                            )
                            start_idx = max(start_idx, model_idx + 1)
                            if model_idx + 1 < len(chain):
                                step_down_reason = "daily quota exhausted"
                                break
                            raise ga.DailyQuotaExhaustedError(str(exc)) from exc
                        if ga.is_model_unavailable_error(exc):
                            mark_model_cooldown(chosen_model, 86400.0, reason="model unavailable (404)")
                            start_idx = max(start_idx, model_idx + 1)
                            if model_idx + 1 < len(chain):
                                step_down_reason = "model unavailable (404)"
                                break
                            break
                        if attempt > STAGED_MAX_RETRIES or not ga.is_retryable_stage2_error(exc):
                            if ga.is_retryable_stage2_error(exc) and model_idx + 1 < len(chain):
                                step_down_reason = f"transient error ({str(exc)[:60]})"
                            break
                        hint = ga.extract_retry_after_sec(exc)
                        backoff = (
                            max(rpm_delay_sec, hint)
                            if hint is not None
                            else min(60.0, max(rpm_delay_sec, 4.0 * 2 ** (attempt - 1)))
                        )
                        logger.warning(
                            "Staged pass %d play_id=%s (%s) attempt %d failed (%s); retry in %.0fs",
                            stage_num,
                            play_id,
                            chosen_model,
                            attempt,
                            str(exc)[:100],
                            backoff,
                        )
                        ga._sleep_with_cancel(backoff, sleep_fn, tracker=tracker)
                        last_call = time.monotonic()
                if res_out is not None:
                    if chosen_model not in used_list:
                        used_list.append(chosen_model)
                    break
                if step_down_reason and model_idx + 1 < len(chain):
                    next_model = chain[model_idx + 1]
                    step_msg = (
                        f"Pass {stage_num} ({stage_label}): {chosen_model} {step_down_reason} -> "
                        f"stepping down to {next_model} ({clip_idx_label})..."
                    )
                    logger.warning(step_msg)
                    db.update_analysis_job(job_id, status="analyzing", progress_pct=min(93, progress_pct), message=step_msg)
                    if tracker:
                        tracker.update(
                            stage="analyzing",
                            plays_detected=len(entries),
                            message=step_msg,
                        )
                    model_idx += 1
                    continue
                break
        finally:
            call_extra.pop("precomputed_stills", None)
            call_extra.pop("precomputed_pan_hint", None)
            pre_stills = None
            pre_pan_hint = None
        if res_out is None:
            raise last_exc or RuntimeError("no result")
        return res_out, chosen_model, start_idx

    for stage in stages:
        label = STAGE_LABELS[stage]
        stage_escalate_only = bool(stage == 3 and escalate_only)
        stage_use_pro_escalation = bool(mode_cfg["use_pro_escalation"] or stage_escalate_only)
        stage_use_batch_api = False if stage_escalate_only else bool(mode_cfg["use_batch_api"])
        # Re-read each play so earlier passes' results (dead balls, review_stages) gate this pass.
        work: list[tuple[dict[str, Any], Path]] = []
        processed_ids: set[int] = set()
        if stage_escalate_only:
            for p, _clip in entries:
                fresh = db.get_play(p["id"]) or p
                if (
                    _has(fresh, 3)
                    and str(fresh.get("stage2_status") or "").strip().lower() != "dead_ball"
                    and str(fresh.get("status") or "").strip().lower() != "confirmed"
                ):
                    processed_ids.add(int(fresh["id"]))
            logger.info(
                "Staged review pass 3.5 (Second Look, escalate_only=True): scanning %d Stage-3 live play(s)",
                len(processed_ids),
            )
        else:
            for p, clip in entries:
                fresh = db.get_play(p["id"]) or p
                if eligible_for_stage(fresh, stage, force=force):
                    work.append((fresh, clip))
            logger.info(
                "Staged review pass %d (%s, tag_mode=%s): %d/%d clip(s) eligible",
                stage,
                label,
                mode_cfg["mode"],
                len(work),
                len(entries),
            )
        fps = mode_cfg["fps_s3"] if stage == 3 else {2: settings.staged_fps_s2, 4: settings.staged_fps_s4}[stage]
        keyframe_count = int(mode_cfg["keyframe_count"]) if stage == 3 else 2
        thinking = {2: settings.staged_thinking_s2, 3: settings.staged_thinking_s3, 4: settings.staged_thinking_s4}[stage]
        full_chain = resolve_stage_model_chain(settings, stage, model_name)
        skipped_cool = [m for m in full_chain if is_model_on_cooldown(m)]
        active_chain = [m for m in full_chain if not is_model_on_cooldown(m)] or [full_chain[-1]]
        if skipped_cool:
            logger.info(
                "Staged pass %d (%s): skipping cooled-down model(s) %s; starting at %s",
                stage,
                label,
                skipped_cool,
                active_chain[0],
            )
        chain_idx = 0
        used_for_stage = models_used_by_stage.setdefault(stage, [])
        # Load all non-dead-ball plays in the game sorted chronologically so Pass 3 subset/resume runs
        # always anchor on the true immediately preceding play (never skipping intervening turnovers/kicks).
        game_live_by_id: dict[int, dict[str, Any]] = {}
        if stage == 3 and hasattr(db, "list_plays"):
            for gp in db.list_plays(game_id):
                if str(gp.get("stage2_status") or "").strip().lower() != "dead_ball":
                    game_live_by_id[int(gp["id"])] = gp

        def _find_prev_live_play(cur_play: dict[str, Any]) -> dict[str, Any] | None:
            cur_id = int(cur_play["id"])
            cur_start = float(cur_play.get("start_sec") or 0.0)
            candidates = [
                gp
                for pid, gp in game_live_by_id.items()
                if pid != cur_id
                and str(gp.get("stage2_status") or "").strip().lower() != "dead_ball"
                and (float(gp.get("start_sec") or 0.0) < cur_start or (float(gp.get("start_sec") or 0.0) == cur_start and pid < cur_id))
                and (gp.get("play_type") or gp.get("phase"))
            ]
            if not candidates:
                return None
            return max(candidates, key=lambda gp: (float(gp.get("start_sec") or 0.0), int(gp["id"])))

        # Optional 50%-off overnight Gemini Batch API sweep for Pass 3 (hybrid_pro_batch)
        batch_completed = stage_escalate_only
        if stage == 3 and stage_use_batch_api and (work or _load_active_batch_state(db, game_id)):
            runner = batch_runner_fn or run_stage3_batch_pass
            try:
                batch_model = active_chain[chain_idx]
                br_params = inspect.signature(runner).parameters
                br_has_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in br_params.values())
                br_extra: dict[str, Any] = {}
                if "playbook_items" in br_params or br_has_kw:
                    br_extra["playbook_items"] = pb_items
                if "roster" in br_params or br_has_kw:
                    br_extra["roster"] = roster_list
                results_by_pid, usage_by_pid, errors_by_pid = runner(
                    db=db,
                    settings=settings,
                    game_id=game_id,
                    job_id=job_id,
                    work=work,
                    model_name=batch_model,
                    thinking_level=thinking,
                    fps=fps,
                    keyframe_count=keyframe_count,
                    team_profile=team_profile,
                    game_context=game_context,
                    tracker=tracker,
                    sleep_fn=cancellable_sleep if tracker is not None else sleep_fn,
                    poll_interval_sec=batch_poll_interval_sec,
                    **br_extra,
                )
                if batch_model not in used_for_stage:
                    used_for_stage.append(batch_model)
                for pid_done, b_res in results_by_pid.items():
                    fresh = db.get_play(pid_done)
                    if not fresh:
                        continue
                    b_usage = usage_by_pid.get(pid_done) or {}
                    if b_usage.get("total_tokens") is not None:
                        total_tokens += int(b_usage["total_tokens"])
                        tokens_seen = True
                    est_cost_usd += estimate_call_cost_usd(batch_model, b_usage, batch_discount=True)
                    fields = apply_tag_result(fresh, b_res, playbook_items=pb_items)
                    db.update_play(pid_done, fields)
                    processed_ids.add(int(pid_done))
                    if fields.get("stage2_status") == "dead_ball":
                        game_live_by_id.pop(int(pid_done), None)
                    else:
                        game_live_by_id[int(pid_done)] = {**fresh, **fields}
                for pid_err, err_txt in errors_by_pid.items():
                    failed.append(int(pid_err))
                    fresh = db.get_play(pid_err)
                    if fresh:
                        db.update_play(
                            pid_err,
                            {
                                "needs_review": 1,
                                "notes": _append_note(str(fresh.get("notes") or ""), f"[stage3_error: {err_txt[:100]}]"),
                            },
                        )
                logger.info(
                    "Staged pass 3 batch applied %d clip(s), %d error(s) (est_cost=$%.3f w/ 50%% batch discount)",
                    len(results_by_pid),
                    len(errors_by_pid),
                    est_cost_usd,
                )
                batch_completed = True
                gc.collect()
            except (ga._JobCancelledError, BudgetLimitReachedError, ga.DailyQuotaExhaustedError):
                raise
            except Exception as batch_exc:  # noqa: BLE001
                logger.warning(
                    "Staged pass 3 Batch API failed (%s); falling back cleanly to live hybrid_pro loop.",
                    str(batch_exc)[:160],
                )
                batch_completed = False

        if not batch_completed:
            for idx, (play, clip) in enumerate(work, start=1):
                if cancelled():
                    raise ga._JobCancelledError("Job cancelled by user during staged review.")
                if max_job_cost_usd > 0.0 and est_cost_usd >= max_job_cost_usd:
                    remaining = len(work) - idx + 1
                    stop_msg = (
                        f"Pass {stage} ({label}) stopped at budget cap "
                        f"(est. ${est_cost_usd:.2f} / ${max_job_cost_usd:.2f}; {remaining} clip(s) left, "
                        f"all completed clips saved in SQLite)."
                    )
                    logger.warning("Staged review budget cap reached: %s", stop_msg)
                    if tokens_summary_out is not None:
                        tokens_summary_out["total_tokens"] = total_tokens
                        tokens_summary_out["seen"] = tokens_seen
                        tokens_summary_out["models_used"] = models_used_by_stage
                        tokens_summary_out["est_cost_usd"] = round(est_cost_usd, 4)
                        tokens_summary_out["staged_tag_mode"] = mode_cfg["mode"]
                    raise BudgetLimitReachedError(stop_msg)
                if last_call is not None and rpm_delay_sec > 0:
                    wait = rpm_delay_sec - (time.monotonic() - last_call)
                    if wait > 0.05:
                        ga._sleep_with_cancel(wait, sleep_fn, tracker=tracker)
                clip_sec = max(0.5, float(play["end_sec"]) - float(play["start_sec"]))
                clip_fps = (
                    min(fps, STAGE3_LONG_CLIP_MAX_FPS)
                    if stage == 3 and clip_sec > STAGE3_LONG_CLIP_FPS_CAP_SEC
                    else fps
                )
                stage_model = active_chain[chain_idx]
                cost_tag = f", est=${est_cost_usd:.2f}" if tokens_seen else ""
                still_tag = f", stills={keyframe_count}" if stage == 3 else ""
                msg = f"Pass {stage} ({label}): clip {idx} of {len(work)} via {stage_model} (fps={clip_fps}{still_tag}, thinking={thinking}{cost_tag})..."
                logger.info(msg)
                pct = 55 + int((stages.index(stage) + idx / max(1, len(work))) / len(stages) * 38)
                db.update_analysis_job(job_id, status="analyzing", progress_pct=min(93, pct), message=msg)
                if tracker:
                    tracker.update(stage="analyzing", clips=(idx - 1, len(work)), plays_detected=len(entries), message=msg)

                kwargs: dict[str, Any] = {}
                if stage == 2:
                    prompt = build_verify_prompt(team_profile, game_context, clip_sec)
                    schema = VerifySchema
                elif stage == 3:
                    # Intentionally do NOT pass prev_play_context so one misread play (e.g. a missed punt)
                    # cannot poison Off/Def across an entire drive. flag_isolated_phase_flips() handles QA post-pass.
                    prompt = build_tag_prompt(
                        team_profile,
                        game_context,
                        str(play.get("phase") or "Unknown"),
                        playbook_items=pb_items,
                        roster=roster_list,
                    )
                    schema = TagSchema
                    if call_fn_accepts_cancel:
                        kwargs = {"attach_keyframes": True, "keyframe_count": keyframe_count, "clip_dur_sec": clip_sec}
                    elif call_fn_accepts_keyframe_count:
                        kwargs = {"keyframe_count": keyframe_count}
                else:
                    prompt = build_dd_prompt()
                    schema = DownDistanceSchema
                    kwargs = {"start_offset_sec": 0.0, "end_offset_sec": min(clip_sec, STAGE4_WINDOW_SEC)}
                usage: dict[str, Any] = {}
                last_call = time.monotonic()
                try:
                    with ga._HeartbeatLogger(
                        f"Staged pass {stage}", stage="analyzing", item_label=f"play_id={play['id']}"
                    ):
                        try:
                            res, stage_model, chain_idx = _call_with_model_ladder(
                                chain=active_chain,
                                start_idx=chain_idx,
                                clip_path=clip,
                                prompt_txt=prompt,
                                schema_cls=schema,
                                thinking_lvl=thinking,
                                fps_val=clip_fps,
                                usage_dict=usage,
                                extra_kwargs=kwargs,
                                stage_num=stage,
                                stage_label=label,
                                play_id=int(play["id"]),
                                progress_pct=pct,
                                clip_idx_label=f"clip {idx}/{len(work)}",
                                used_list=used_for_stage,
                            )
                        except ga.DailyQuotaExhaustedError:
                            raise
                    if usage.get("total_tokens") is not None:
                        total_tokens += int(usage["total_tokens"])
                        tokens_seen = True
                    est_cost_usd += estimate_call_cost_usd(stage_model, usage)

                    # Late-snap rescue: long (>=18s) Stage 1 clips often start with 15-25s of huddle walk-up
                    # before a real snap near the end. If Pass 2 called it dead_ball, do one cheap tail check
                    # on the final 15s so late snaps (like #9) aren't accidentally dropped.
                    if (
                        stage == 2
                        and not res.get("is_real_play")
                        and clip_sec >= STAGE2_LATE_SNAP_RESCUE_MIN_SEC
                        and not cancelled()
                        and (max_job_cost_usd <= 0.0 or est_cost_usd < max_job_cost_usd)
                    ):
                        if last_call is not None and rpm_delay_sec > 0:
                            t_wait = rpm_delay_sec - (time.monotonic() - last_call)
                            if t_wait > 0.05:
                                ga._sleep_with_cancel(t_wait, sleep_fn, tracker=tracker)
                        tail_start = round(max(0.0, clip_sec - STAGE2_LATE_SNAP_TAIL_SEC), 2)
                        tail_dur = max(1.0, clip_sec - tail_start)
                        tail_prompt = build_verify_prompt(team_profile, game_context, tail_dur, is_tail_rescue=True)
                        tail_usage: dict[str, Any] = {}
                        last_call = time.monotonic()
                        try:
                            tail_kwargs: dict[str, Any] = {
                                "start_offset_sec": tail_start,
                                "end_offset_sec": round(clip_sec, 2),
                            }
                            if call_fn_accepts_cancel:
                                tail_kwargs["cancel_check"] = cancelled
                            tail_res = call_fn(
                                api_key=settings.gemini_api_key,
                                model_name=stage_model,
                                clip_path=clip,
                                prompt=tail_prompt,
                                schema=VerifySchema,
                                thinking_level=thinking,
                                fps=clip_fps,
                                usage_out=tail_usage,
                                sleep_fn=cancellable_sleep if tracker is not None else sleep_fn,
                                **tail_kwargs,
                            )
                            if tail_usage.get("total_tokens") is not None:
                                total_tokens += int(tail_usage["total_tokens"])
                                tokens_seen = True
                            est_cost_usd += estimate_call_cost_usd(stage_model, tail_usage)
                            if tail_res and tail_res.get("is_real_play"):
                                rescued = dict(tail_res)
                                if rescued.get("snap_in_sec") is not None:
                                    rescued["snap_in_sec"] = round(float(rescued["snap_in_sec"]) + tail_start, 2)
                                else:
                                    # Default to tail_start so we still trim off the 15-20s huddle walk-up
                                    rescued["snap_in_sec"] = tail_start
                                if rescued.get("whistle_out_sec") is not None:
                                    rescued["whistle_out_sec"] = round(float(rescued["whistle_out_sec"]) + tail_start, 2)
                                logger.info(
                                    "Staged pass 2 tail rescue found late snap on play_id=%s (tail %.1fs–%.1fs -> snap=%.1fs)",
                                    play["id"],
                                    tail_start,
                                    clip_sec,
                                    float(rescued.get("snap_in_sec") or tail_start),
                                )
                                res = rescued
                        except ga._JobCancelledError:
                            raise
                        except Exception as tail_exc:  # noqa: BLE001
                            if ga.is_daily_quota_exhausted_error(tail_exc):
                                mark_model_cooldown(
                                    stage_model,
                                    ga.extract_daily_quota_cooldown_sec(tail_exc),
                                    reason="daily quota exhausted (tail rescue)",
                                )
                                raise ga.DailyQuotaExhaustedError(str(tail_exc)) from tail_exc
                            logger.warning(
                                "Staged pass 2 tail rescue skipped on play_id=%s: %s",
                                play["id"],
                                str(tail_exc)[:100],
                            )
                    fresh = db.get_play(play["id"]) or play
                    if stage == 2:
                        fields = apply_verify_result(fresh, res, max_end_sec=game_duration_sec)
                    elif stage == 3:
                        fields = apply_tag_result(fresh, res, playbook_items=pb_items)
                    else:
                        fields = apply_dd_result(fresh, res)
                    db.update_play(play["id"], fields)
                    if stage == 3:
                        pid_int = int(play["id"])
                        processed_ids.add(pid_int)
                        if fields.get("stage2_status") == "dead_ball":
                            game_live_by_id.pop(pid_int, None)
                        else:
                            game_live_by_id[pid_int] = {**fresh, **fields}
                    if stage == 2 and "start_sec" in fields and "end_sec" in fields:
                        moved = (
                            abs(float(fields["start_sec"]) - float(fresh["start_sec"])) > 0.5
                            or abs(float(fields["end_sec"]) - float(fresh["end_sec"])) > 0.5
                        )
                        if moved and source_video_path and source_video_path.is_file():
                            try:
                                slice_play_clip(
                                    source_video_path,
                                    float(fields["start_sec"]),
                                    float(fields["end_sec"]),
                                    clip,
                                    accurate=False,
                                )
                                logger.info(
                                    "Staged pass 2 re-sliced %s to tightened %.1fs–%.1fs (%.1fs)",
                                    clip.name,
                                    float(fields["start_sec"]),
                                    float(fields["end_sec"]),
                                    float(fields["end_sec"]) - float(fields["start_sec"]),
                                )
                            except Exception as slice_exc:  # noqa: BLE001
                                logger.warning(
                                    "Staged pass 2 re-slice skipped for play_id=%s: %s",
                                    play["id"],
                                    slice_exc,
                                )
                        elif moved:
                            clips_root = Path(settings.clips_dir).resolve()
                            old_raw = str(fresh.get("clip_path") or "").strip()
                            cands = [clips_root / f"game_{game_id}" / f"play_{play['id']}.mp4"]
                            if old_raw:
                                cands.append(Path(old_raw))
                            for cp in cands:
                                try:
                                    resolved = cp.resolve()
                                    resolved.relative_to(clips_root)
                                    resolved.unlink(missing_ok=True)
                                except (ValueError, OSError):
                                    pass
                            db.update_play(play["id"], {"clip_path": ""})
                    check_key = {2: "jersey_check", 3: "visual_check", 4: "evidence"}[stage]
                    check_val = str(res.get(check_key) or "").strip()
                    check_log = f" [{check_key}={check_val!r}]" if check_val else ""
                    logger.info(
                        "Staged pass %d saved play_id=%s (est_cost=$%.3f)%s: %s",
                        stage,
                        play["id"],
                        est_cost_usd,
                        check_log,
                        {k: v for k, v in fields.items() if k != "review_stages"},
                    )
                except (ga._JobCancelledError, BudgetLimitReachedError):
                    raise
                except ga.DailyQuotaExhaustedError as exc:
                    failed.append(int(play["id"]))
                    remaining = len(work) - idx
                    err = f"[stage{stage}_error: Daily quota exhausted on {stage_model}]"
                    fresh = db.get_play(play["id"]) or play
                    db.update_play(
                        play["id"],
                        {"needs_review": 1, "notes": _append_note(str(fresh.get("notes") or ""), err),
                         **({"stage2_status": "stage2_error"} if stage == 2 else {})},
                    )
                    tried_models = " -> ".join(full_chain)
                    stop_msg = (
                        f"Pass {stage} ({label}) stopped early: daily Gemini API quota exhausted across {tried_models} "
                        f"({remaining} remaining clip(s) skipped; completed clips saved). "
                        f"Add another model to STAGED_MODEL_S{stage} in .env or wait for daily quota reset, "
                        f"then re-run Pass {stage}."
                    )
                    logger.error("Staged pass %d aborted on play_id=%s: %s", stage, play["id"], stop_msg)
                    if tokens_summary_out is not None:
                        tokens_summary_out["total_tokens"] = total_tokens
                        tokens_summary_out["seen"] = tokens_seen
                        tokens_summary_out["models_used"] = models_used_by_stage
                        tokens_summary_out["est_cost_usd"] = round(est_cost_usd, 4)
                        tokens_summary_out["staged_tag_mode"] = mode_cfg["mode"]
                    raise ga.DailyQuotaExhaustedError(stop_msg) from exc
                except Exception as exc:  # noqa: BLE001
                    failed.append(int(play["id"]))
                    err = f"[stage{stage}_error: {str(exc)[:100]}]"
                    logger.error("Staged pass %d failed for play_id=%s: %s", stage, play["id"], exc)
                    fresh = db.get_play(play["id"]) or play
                    db.update_play(
                        play["id"],
                        {"needs_review": 1, "notes": _append_note(str(fresh.get("notes") or ""), err),
                         **({"stage2_status": "stage2_error"} if stage == 2 else {})},
                    )

        if stage == 2:
            gc.collect()

        if stage == 3:
            if hasattr(db, "list_plays"):
                clip_by_id = {int(p["id"]): clip for p, clip in entries}
                esc_full_chain = (
                    resolve_escalation_model_chain(settings, active_chain)
                    if stage_use_pro_escalation
                    else active_chain
                )
                esc_active_chain = [m for m in esc_full_chain if not is_model_on_cooldown(m)] or [esc_full_chain[-1]]
                esc_chain_idx = 0
                rechecked_ids: set[int] = set()

                try:
                    flip_candidates = find_possession_flip_candidates(db.list_plays(game_id))
                    for cur_p, next_p in flip_candidates:
                        cid = int(cur_p["id"])
                        if cid not in processed_ids or cid not in clip_by_id:
                            continue
                        if cancelled():
                            raise ga._JobCancelledError("Job cancelled by user during possession-flip re-check.")
                        if max_job_cost_usd > 0.0 and est_cost_usd >= max_job_cost_usd:
                            raise BudgetLimitReachedError(
                                f"Pass 3.5 stopped at budget cap (est. ${est_cost_usd:.2f} / ${max_job_cost_usd:.2f})."
                            )
                        if last_call is not None and rpm_delay_sec > 0:
                            w_sec = rpm_delay_sec - (time.monotonic() - last_call)
                            if w_sec > 0.05:
                                ga._sleep_with_cancel(w_sec, sleep_fn, tracker=tracker)
                        fresh = db.get_play(cid) or cur_p
                        cur_phase = str(fresh.get("phase") or "")
                        next_phase = str(next_p.get("phase") or "")
                        old_ptype = str(fresh.get("play_type") or "")
                        old_res = str(fresh.get("result") or "")
                        clip_sec = max(0.5, float(fresh["end_sec"]) - float(fresh["start_sec"]))
                        re_fps = min(fps, STAGE3_LONG_CLIP_MAX_FPS) if clip_sec > STAGE3_LONG_CLIP_FPS_CAP_SEC else fps
                        re_prompt = (
                            build_tag_prompt(team_profile, game_context, cur_phase, playbook_items=pb_items, roster=roster_list)
                            + "\n\n"
                            + build_possession_flip_addendum(cur_phase, next_phase, old_ptype, old_res)
                        )
                        esc_thinking = "high" if stage_use_pro_escalation else thinking
                        esc_keyframes = 5 if stage_use_pro_escalation else keyframe_count
                        re_kwargs: dict[str, Any] = {}
                        if call_fn_accepts_cancel:
                            re_kwargs = {"attach_keyframes": True, "keyframe_count": esc_keyframes, "clip_dur_sec": clip_sec}
                        elif call_fn_accepts_keyframe_count:
                            re_kwargs = {"keyframe_count": esc_keyframes}
                        re_usage: dict[str, Any] = {}
                        last_call = time.monotonic()
                        try:
                            if stage_use_pro_escalation:
                                re_res, used_re_model, esc_chain_idx = _call_with_model_ladder(
                                    chain=esc_active_chain,
                                    start_idx=esc_chain_idx,
                                    clip_path=clip_by_id[cid],
                                    prompt_txt=re_prompt,
                                    schema_cls=TagSchema,
                                    thinking_lvl=esc_thinking,
                                    fps_val=re_fps,
                                    usage_dict=re_usage,
                                    extra_kwargs=re_kwargs,
                                    stage_num=3,
                                    stage_label="Flip-Escalate",
                                    play_id=cid,
                                    progress_pct=90,
                                    clip_idx_label=f"flip play_id={cid}",
                                    used_list=used_for_stage,
                                )
                            else:
                                used_re_model = active_chain[chain_idx]
                                re_res, used_re_model, chain_idx = _call_with_model_ladder(
                                    chain=active_chain,
                                    start_idx=chain_idx,
                                    clip_path=clip_by_id[cid],
                                    prompt_txt=re_prompt,
                                    schema_cls=TagSchema,
                                    thinking_lvl=thinking,
                                    fps_val=re_fps,
                                    usage_dict=re_usage,
                                    extra_kwargs=re_kwargs,
                                    stage_num=3,
                                    stage_label="Flip-Recheck",
                                    play_id=cid,
                                    progress_pct=90,
                                    clip_idx_label=f"flip play_id={cid}",
                                    used_list=used_for_stage,
                                )
                            rechecked_ids.add(cid)
                            if re_usage.get("total_tokens") is not None:
                                total_tokens += int(re_usage["total_tokens"])
                                tokens_seen = True
                            est_cost_usd += estimate_call_cost_usd(used_re_model, re_usage)
                            fields = apply_tag_result(fresh, re_res, playbook_items=pb_items)
                            new_phase = str(fields.get("phase") or fresh.get("phase") or "")
                            new_ptype = str(fields.get("play_type") or "")
                            new_res = str(fields.get("result") or "")
                            still_unexplained = (
                                new_phase == cur_phase
                                and new_ptype not in SPECIAL_TEAMS_PLAY_TYPES
                                and new_res in ("Gain", "Complete")
                            )
                            if still_unexplained:
                                fields["needs_review"] = 1
                                fields["notes"] = _append_note(
                                    str(fields.get("notes") or ""),
                                    "[Check possession flip: verify Punt/Turnover]",
                                )
                            db.update_play(cid, fields)
                            logger.info(
                                "Staged pass 3 possession-flip re-check play_id=%s via %s (est_cost=$%.3f): %s/%s/%s -> %s/%s/%s",
                                cid,
                                used_re_model,
                                est_cost_usd,
                                cur_phase,
                                old_ptype,
                                old_res,
                                new_phase,
                                new_ptype,
                                new_res,
                            )
                            # If cur_p stayed a normal Gain/Complete, also check next_p in case the Punt itself
                            # was misread as the incoming team's phase (e.g. #10 misread as Offense after #09 Defense).
                            nid = int(next_p["id"])
                            if (
                                still_unexplained
                                and nid in processed_ids
                                and nid in clip_by_id
                                and nid not in rechecked_ids
                                and str(next_p.get("status") or "").strip().lower() != "confirmed"
                                and not cancelled()
                            ):
                                if max_job_cost_usd > 0.0 and est_cost_usd >= max_job_cost_usd:
                                    raise BudgetLimitReachedError(
                                        f"Pass 3.5 stopped at budget cap (est. ${est_cost_usd:.2f} / ${max_job_cost_usd:.2f})."
                                    )
                                if last_call is not None and rpm_delay_sec > 0:
                                    nw_sec = rpm_delay_sec - (time.monotonic() - last_call)
                                    if nw_sec > 0.05:
                                        ga._sleep_with_cancel(nw_sec, sleep_fn, tracker=tracker)
                                n_fresh = db.get_play(nid) or next_p
                                n_old_phase = str(n_fresh.get("phase") or "")
                                n_old_ptype = str(n_fresh.get("play_type") or "")
                                n_old_res = str(n_fresh.get("result") or "")
                                n_clip_sec = max(0.5, float(n_fresh["end_sec"]) - float(n_fresh["start_sec"]))
                                n_fps = min(fps, STAGE3_LONG_CLIP_MAX_FPS) if n_clip_sec > STAGE3_LONG_CLIP_FPS_CAP_SEC else fps
                                n_prompt = (
                                    build_tag_prompt(team_profile, game_context, n_old_phase, playbook_items=pb_items, roster=roster_list)
                                    + "\n\n"
                                    + build_next_play_flip_addendum(cur_phase, n_old_phase, n_old_ptype, n_old_res)
                                )
                                n_kwargs: dict[str, Any] = {}
                                if call_fn_accepts_cancel:
                                    n_kwargs = {"attach_keyframes": True, "keyframe_count": esc_keyframes, "clip_dur_sec": n_clip_sec}
                                elif call_fn_accepts_keyframe_count:
                                    n_kwargs = {"keyframe_count": esc_keyframes}
                                n_usage: dict[str, Any] = {}
                                last_call = time.monotonic()
                                try:
                                    if stage_use_pro_escalation:
                                        n_res, used_n_model, esc_chain_idx = _call_with_model_ladder(
                                            chain=esc_active_chain,
                                            start_idx=esc_chain_idx,
                                            clip_path=clip_by_id[nid],
                                            prompt_txt=n_prompt,
                                            schema_cls=TagSchema,
                                            thinking_lvl=esc_thinking,
                                            fps_val=n_fps,
                                            usage_dict=n_usage,
                                            extra_kwargs=n_kwargs,
                                            stage_num=3,
                                            stage_label="Flip-Next-Escalate",
                                            play_id=nid,
                                            progress_pct=90,
                                            clip_idx_label=f"flip-next play_id={nid}",
                                            used_list=used_for_stage,
                                        )
                                    else:
                                        n_res, used_n_model, chain_idx = _call_with_model_ladder(
                                            chain=active_chain,
                                            start_idx=chain_idx,
                                            clip_path=clip_by_id[nid],
                                            prompt_txt=n_prompt,
                                            schema_cls=TagSchema,
                                            thinking_lvl=thinking,
                                            fps_val=n_fps,
                                            usage_dict=n_usage,
                                            extra_kwargs=n_kwargs,
                                            stage_num=3,
                                            stage_label="Flip-Next-Recheck",
                                            play_id=nid,
                                            progress_pct=90,
                                            clip_idx_label=f"flip-next play_id={nid}",
                                            used_list=used_for_stage,
                                        )
                                    rechecked_ids.add(nid)
                                    if n_usage.get("total_tokens") is not None:
                                        total_tokens += int(n_usage["total_tokens"])
                                        tokens_seen = True
                                    est_cost_usd += estimate_call_cost_usd(used_n_model, n_usage)
                                    n_fields = apply_tag_result(n_fresh, n_res, playbook_items=pb_items)
                                    db.update_play(nid, n_fields)
                                    n_new_phase = str(n_fields.get("phase") or n_old_phase)
                                    n_new_ptype = str(n_fields.get("play_type") or "")
                                    n_new_res = str(n_fields.get("result") or "")
                                    if (
                                        n_new_ptype in SPECIAL_TEAMS_PLAY_TYPES
                                        or n_new_res in ("INT", "Fumble", "TD")
                                    ):
                                        cur_after = db.get_play(cid) or {}
                                        cleaned_cur_notes = _strip_check_poss_flip_note(str(cur_after.get("notes") or ""))
                                        cur_upd: dict[str, Any] = {"notes": cleaned_cur_notes}
                                        if (
                                            str(cur_after.get("play_type") or "") != "Unknown"
                                            and "[Check Off/Def:" not in cleaned_cur_notes
                                            and "[Check TD:" not in cleaned_cur_notes
                                        ):
                                            cur_upd["needs_review"] = 0
                                        db.update_play(cid, cur_upd)
                                    logger.info(
                                        "Staged pass 3 boundary-next re-check play_id=%s via %s (est_cost=$%.3f): %s/%s/%s -> %s/%s/%s",
                                        nid,
                                        used_n_model,
                                        est_cost_usd,
                                        n_old_phase,
                                        n_old_ptype,
                                        n_old_res,
                                        n_new_phase,
                                        n_new_ptype,
                                        n_new_res,
                                    )
                                except (ga._JobCancelledError, ga.DailyQuotaExhaustedError, BudgetLimitReachedError):
                                    raise
                                except Exception as n_exc:  # noqa: BLE001
                                    logger.warning(
                                        "Staged pass 3 boundary-next re-check skipped on play_id=%s: %s",
                                        nid,
                                        str(n_exc)[:120],
                                    )
                        except (ga._JobCancelledError, ga.DailyQuotaExhaustedError, BudgetLimitReachedError):
                            raise
                        except Exception as re_exc:  # noqa: BLE001
                            logger.warning(
                                "Staged pass 3 possession-flip re-check skipped on play_id=%s: %s",
                                cid,
                                str(re_exc)[:120],
                            )

                    td_candidates = find_unverified_td_candidates(
                        db.list_plays(game_id), exclude_ids=rechecked_ids
                    )
                    for cur_p, next_p in td_candidates:
                        tid = int(cur_p["id"])
                        if tid not in processed_ids or tid not in clip_by_id:
                            continue
                        if cancelled():
                            raise ga._JobCancelledError("Job cancelled by user during unverified-TD re-check.")
                        if max_job_cost_usd > 0.0 and est_cost_usd >= max_job_cost_usd:
                            raise BudgetLimitReachedError(
                                f"Pass 3.5 stopped at budget cap (est. ${est_cost_usd:.2f} / ${max_job_cost_usd:.2f})."
                            )
                        if last_call is not None and rpm_delay_sec > 0:
                            w_sec = rpm_delay_sec - (time.monotonic() - last_call)
                            if w_sec > 0.05:
                                ga._sleep_with_cancel(w_sec, sleep_fn, tracker=tracker)
                        fresh = db.get_play(tid) or cur_p
                        old_phase = str(fresh.get("phase") or "")
                        old_ptype = str(fresh.get("play_type") or "")
                        old_res = str(fresh.get("result") or "")
                        clip_sec = max(0.5, float(fresh["end_sec"]) - float(fresh["start_sec"]))
                        td_fps = min(fps, STAGE3_LONG_CLIP_MAX_FPS) if clip_sec > STAGE3_LONG_CLIP_FPS_CAP_SEC else fps
                        td_prompt = (
                            build_tag_prompt(team_profile, game_context, old_phase, playbook_items=pb_items, roster=roster_list)
                            + "\n\n"
                            + build_unverified_td_addendum(fresh, next_p)
                        )
                        td_esc_thinking = "high" if stage_use_pro_escalation else thinking
                        td_esc_keyframes = 5 if stage_use_pro_escalation else keyframe_count
                        td_kwargs: dict[str, Any] = {}
                        if call_fn_accepts_cancel:
                            td_kwargs = {"attach_keyframes": True, "keyframe_count": td_esc_keyframes, "clip_dur_sec": clip_sec}
                        elif call_fn_accepts_keyframe_count:
                            td_kwargs = {"keyframe_count": td_esc_keyframes}
                        td_usage: dict[str, Any] = {}
                        last_call = time.monotonic()
                        try:
                            if stage_use_pro_escalation:
                                td_res, used_td_model, esc_chain_idx = _call_with_model_ladder(
                                    chain=esc_active_chain,
                                    start_idx=esc_chain_idx,
                                    clip_path=clip_by_id[tid],
                                    prompt_txt=td_prompt,
                                    schema_cls=TagSchema,
                                    thinking_lvl=td_esc_thinking,
                                    fps_val=td_fps,
                                    usage_dict=td_usage,
                                    extra_kwargs=td_kwargs,
                                    stage_num=3,
                                    stage_label="TD-Escalate",
                                    play_id=tid,
                                    progress_pct=91,
                                    clip_idx_label=f"td play_id={tid}",
                                    used_list=used_for_stage,
                                )
                            else:
                                td_res, used_td_model, chain_idx = _call_with_model_ladder(
                                    chain=active_chain,
                                    start_idx=chain_idx,
                                    clip_path=clip_by_id[tid],
                                    prompt_txt=td_prompt,
                                    schema_cls=TagSchema,
                                    thinking_lvl=thinking,
                                    fps_val=td_fps,
                                    usage_dict=td_usage,
                                    extra_kwargs=td_kwargs,
                                    stage_num=3,
                                    stage_label="TD-Recheck",
                                    play_id=tid,
                                    progress_pct=91,
                                    clip_idx_label=f"td play_id={tid}",
                                    used_list=used_for_stage,
                                )
                            rechecked_ids.add(tid)
                            if td_usage.get("total_tokens") is not None:
                                total_tokens += int(td_usage["total_tokens"])
                                tokens_seen = True
                            est_cost_usd += estimate_call_cost_usd(used_td_model, td_usage)
                            fields = apply_tag_result(fresh, td_res, playbook_items=pb_items)
                            if str(fields.get("result") or "") == "TD":
                                fields["needs_review"] = 1
                                fields["notes"] = _append_note(
                                    str(fields.get("notes") or ""),
                                    "[Check TD: no PAT/Kickoff followed]",
                                )
                            db.update_play(tid, fields)
                            logger.info(
                                "Staged pass 3 unverified-TD re-check play_id=%s via %s (est_cost=$%.3f): %s/%s/%s -> %s/%s/%s",
                                tid,
                                used_td_model,
                                est_cost_usd,
                                old_phase,
                                old_ptype,
                                old_res,
                                fields.get("phase") or old_phase,
                                fields.get("play_type") or "",
                                fields.get("result") or "",
                            )
                        except (ga._JobCancelledError, ga.DailyQuotaExhaustedError, BudgetLimitReachedError):
                            raise
                        except Exception as td_exc:  # noqa: BLE001
                            logger.warning(
                                "Staged pass 3 unverified-TD re-check skipped on play_id=%s: %s",
                                tid,
                                str(td_exc)[:120],
                            )

                    int_candidates = find_unverified_int_candidates(
                        db.list_plays(game_id), exclude_ids=rechecked_ids
                    )
                    for cur_p in int_candidates:
                        iid = int(cur_p["id"])
                        if iid not in processed_ids or iid not in clip_by_id:
                            continue
                        if cancelled():
                            raise ga._JobCancelledError("Job cancelled by user during INT-vs-Punt re-check.")
                        if max_job_cost_usd > 0.0 and est_cost_usd >= max_job_cost_usd:
                            raise BudgetLimitReachedError(
                                f"Pass 3.5 stopped at budget cap (est. ${est_cost_usd:.2f} / ${max_job_cost_usd:.2f})."
                            )
                        if last_call is not None and rpm_delay_sec > 0:
                            iw_sec = rpm_delay_sec - (time.monotonic() - last_call)
                            if iw_sec > 0.05:
                                ga._sleep_with_cancel(iw_sec, sleep_fn, tracker=tracker)
                        fresh = db.get_play(iid) or cur_p
                        old_phase = str(fresh.get("phase") or "")
                        old_ptype = str(fresh.get("play_type") or "")
                        old_res = str(fresh.get("result") or "")
                        clip_sec = max(0.5, float(fresh["end_sec"]) - float(fresh["start_sec"]))
                        int_fps = min(fps, STAGE3_LONG_CLIP_MAX_FPS) if clip_sec > STAGE3_LONG_CLIP_FPS_CAP_SEC else fps
                        int_prompt = (
                            build_tag_prompt(team_profile, game_context, old_phase, playbook_items=pb_items, roster=roster_list)
                            + "\n\n"
                            + build_int_vs_punt_addendum(fresh)
                        )
                        int_esc_thinking = "high" if stage_use_pro_escalation else thinking
                        int_esc_keyframes = 5 if stage_use_pro_escalation else keyframe_count
                        int_kwargs: dict[str, Any] = {}
                        if call_fn_accepts_cancel:
                            int_kwargs = {"attach_keyframes": True, "keyframe_count": int_esc_keyframes, "clip_dur_sec": clip_sec}
                        elif call_fn_accepts_keyframe_count:
                            int_kwargs = {"keyframe_count": int_esc_keyframes}
                        int_usage: dict[str, Any] = {}
                        last_call = time.monotonic()
                        try:
                            if stage_use_pro_escalation:
                                int_res, used_int_model, esc_chain_idx = _call_with_model_ladder(
                                    chain=esc_active_chain,
                                    start_idx=esc_chain_idx,
                                    clip_path=clip_by_id[iid],
                                    prompt_txt=int_prompt,
                                    schema_cls=TagSchema,
                                    thinking_lvl=int_esc_thinking,
                                    fps_val=int_fps,
                                    usage_dict=int_usage,
                                    extra_kwargs=int_kwargs,
                                    stage_num=3,
                                    stage_label="INT-Escalate",
                                    play_id=iid,
                                    progress_pct=91,
                                    clip_idx_label=f"int play_id={iid}",
                                    used_list=used_for_stage,
                                )
                            else:
                                int_res, used_int_model, chain_idx = _call_with_model_ladder(
                                    chain=active_chain,
                                    start_idx=chain_idx,
                                    clip_path=clip_by_id[iid],
                                    prompt_txt=int_prompt,
                                    schema_cls=TagSchema,
                                    thinking_lvl=thinking,
                                    fps_val=int_fps,
                                    usage_dict=int_usage,
                                    extra_kwargs=int_kwargs,
                                    stage_num=3,
                                    stage_label="INT-Recheck",
                                    play_id=iid,
                                    progress_pct=91,
                                    clip_idx_label=f"int play_id={iid}",
                                    used_list=used_for_stage,
                                )
                            rechecked_ids.add(iid)
                            if int_usage.get("total_tokens") is not None:
                                total_tokens += int(int_usage["total_tokens"])
                                tokens_seen = True
                            est_cost_usd += estimate_call_cost_usd(used_int_model, int_usage)
                            fields = apply_tag_result(fresh, int_res, playbook_items=pb_items)
                            db.update_play(iid, fields)
                            logger.info(
                                "Staged pass 3 INT-vs-Punt re-check play_id=%s via %s (est_cost=$%.3f): %s/%s/%s -> %s/%s/%s",
                                iid,
                                used_int_model,
                                est_cost_usd,
                                old_phase,
                                old_ptype,
                                old_res,
                                fields.get("phase") or old_phase,
                                fields.get("play_type") or "",
                                fields.get("result") or "",
                            )
                        except (ga._JobCancelledError, ga.DailyQuotaExhaustedError, BudgetLimitReachedError):
                            raise
                        except Exception as int_exc:  # noqa: BLE001
                            logger.warning(
                                "Staged pass 3 INT-vs-Punt re-check skipped on play_id=%s: %s",
                                iid,
                                str(int_exc)[:120],
                            )

                    if stage_use_pro_escalation:
                        flag_isolated_phase_flips(db, game_id)
                        hard_plays = find_hard_escalation_candidates(
                            db.list_plays(game_id), exclude_ids=rechecked_ids
                        )
                        for hp in hard_plays:
                            hid = int(hp["id"])
                            if hid not in processed_ids or hid not in clip_by_id:
                                continue
                            if cancelled():
                                raise ga._JobCancelledError("Job cancelled by user during Pro escalation.")
                            if max_job_cost_usd > 0.0 and est_cost_usd >= max_job_cost_usd:
                                raise BudgetLimitReachedError(
                                    f"Pass 3.5 stopped at budget cap (est. ${est_cost_usd:.2f} / ${max_job_cost_usd:.2f})."
                                )
                            if last_call is not None and rpm_delay_sec > 0:
                                w_sec = rpm_delay_sec - (time.monotonic() - last_call)
                                if w_sec > 0.05:
                                    ga._sleep_with_cancel(w_sec, sleep_fn, tracker=tracker)
                            fresh = db.get_play(hid) or hp
                            old_phase = str(fresh.get("phase") or "")
                            old_ptype = str(fresh.get("play_type") or "")
                            old_res = str(fresh.get("result") or "")
                            clip_sec = max(0.5, float(fresh["end_sec"]) - float(fresh["start_sec"]))
                            h_fps = min(fps, STAGE3_LONG_CLIP_MAX_FPS) if clip_sec > STAGE3_LONG_CLIP_FPS_CAP_SEC else fps
                            h_prompt = (
                                build_tag_prompt(
                                    team_profile,
                                    game_context,
                                    old_phase,
                                    playbook_items=pb_items,
                                    roster=roster_list,
                                )
                                + "\n\n"
                                + build_pro_escalation_addendum(fresh)
                            )
                            h_esc_keyframes = 5
                            h_kwargs: dict[str, Any] = {}
                            if call_fn_accepts_cancel:
                                h_kwargs = {"attach_keyframes": True, "keyframe_count": h_esc_keyframes, "clip_dur_sec": clip_sec}
                            elif call_fn_accepts_keyframe_count:
                                h_kwargs = {"keyframe_count": h_esc_keyframes}
                            h_usage: dict[str, Any] = {}
                            last_call = time.monotonic()
                            try:
                                h_res, used_h_model, esc_chain_idx = _call_with_model_ladder(
                                    chain=esc_active_chain,
                                    start_idx=esc_chain_idx,
                                    clip_path=clip_by_id[hid],
                                    prompt_txt=h_prompt,
                                    schema_cls=TagSchema,
                                    thinking_lvl="high",
                                    fps_val=h_fps,
                                    usage_dict=h_usage,
                                    extra_kwargs=h_kwargs,
                                    stage_num=3,
                                    stage_label="Pro-Escalate",
                                    play_id=hid,
                                    progress_pct=92,
                                    clip_idx_label=f"escalate play_id={hid}",
                                    used_list=used_for_stage,
                                )
                                rechecked_ids.add(hid)
                                if h_usage.get("total_tokens") is not None:
                                    total_tokens += int(h_usage["total_tokens"])
                                    tokens_seen = True
                                est_cost_usd += estimate_call_cost_usd(used_h_model, h_usage)
                                fields = apply_tag_result(fresh, h_res, playbook_items=pb_items)
                                db.update_play(hid, fields)
                                logger.info(
                                    "Staged pass 3 Pro escalation play_id=%s via %s (est_cost=$%.3f): %s/%s/%s -> %s/%s/%s",
                                    hid,
                                    used_h_model,
                                    est_cost_usd,
                                    old_phase,
                                    old_ptype,
                                    old_res,
                                    fields.get("phase") or old_phase,
                                    fields.get("play_type") or "",
                                    fields.get("result") or "",
                                )
                            except (ga._JobCancelledError, ga.DailyQuotaExhaustedError, BudgetLimitReachedError):
                                raise
                            except Exception as h_exc:  # noqa: BLE001
                                logger.warning(
                                    "Staged pass 3 Pro escalation skipped on play_id=%s: %s",
                                    hid,
                                    str(h_exc)[:120],
                                )
                except (ga.DailyQuotaExhaustedError, BudgetLimitReachedError) as esc_stop_exc:
                    escalation_stopped_reason = str(esc_stop_exc)[:220]
                    logger.warning(
                        "Staged pass 3.5 stopped early after %d re-check(s): %s",
                        len(rechecked_ids),
                        escalation_stopped_reason,
                    )
                    if stage_escalate_only and len(rechecked_ids) == 0:
                        flag_isolated_phase_flips(db, game_id)
                        escalations_rechecked = len(rechecked_ids)
                        gc.collect()
                        if tokens_summary_out is not None:
                            tokens_summary_out["total_tokens"] = total_tokens
                            tokens_summary_out["seen"] = tokens_seen
                            tokens_summary_out["models_used"] = models_used_by_stage
                            tokens_summary_out["est_cost_usd"] = round(est_cost_usd, 4)
                            tokens_summary_out["staged_tag_mode"] = mode_cfg["mode"]
                            tokens_summary_out["escalation_stopped_reason"] = escalation_stopped_reason
                            tokens_summary_out["escalations_rechecked"] = escalations_rechecked
                        raise
                finally:
                    escalations_rechecked = len(rechecked_ids)
                    flagged_flips = flag_isolated_phase_flips(db, game_id)
                    if flagged_flips:
                        logger.info(
                            "Staged pass 3 drive check flagged %d isolated Off/Def flip(s): %s",
                            len(flagged_flips),
                            flagged_flips,
                        )
                    gc.collect()

    if tokens_summary_out is not None:
        tokens_summary_out["total_tokens"] = total_tokens
        tokens_summary_out["seen"] = tokens_seen
        tokens_summary_out["models_used"] = models_used_by_stage
        tokens_summary_out["est_cost_usd"] = round(est_cost_usd, 4)
        tokens_summary_out["staged_tag_mode"] = mode_cfg["mode"]
        if escalation_stopped_reason:
            tokens_summary_out["escalation_stopped_reason"] = escalation_stopped_reason
        if escalations_rechecked or escalation_stopped_reason:
            tokens_summary_out["escalations_rechecked"] = escalations_rechecked
    return failed


def run_staged_review_job(
    db: Any,
    settings: Any,
    game_id: int,
    job_id: int,
    stages: list[int],
    *,
    force: bool = False,
    escalate_only: bool = False,
    staged_tag_mode: str | None = None,
    tracker: Any = None,
    manage_tracker_lifecycle: bool = True,
    sleep_fn: Callable[[float], None] = time.sleep,
    stage_call_fn: Callable[..., dict[str, Any]] | None = None,
    batch_runner_fn: Callable[..., tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]], dict[int, str]]] | None = None,
) -> dict[str, Any]:
    """Standalone job: run one or more passes on a game's existing clips (no Stage 1 re-run)."""
    import traceback

    from backend import gemini_analyzer as ga
    from backend.video import slice_play_clip

    is_esc_only = bool(escalate_only and 3 in stages)
    stage_txt = "3.5 (Second Look)" if is_esc_only else "+".join(str(s) for s in stages)
    game = db.get_game(game_id)
    try:
        if not game:
            raise RuntimeError("Game not found.")
        if not settings.gemini_api_key and stage_call_fn is None:
            raise RuntimeError("GEMINI_API_KEY is not configured in .env.")
        gcfg = ga.resolve_two_stage_gemini_config(settings)
        team_profile = db.get_team_profile()
        game_context = {
            "home_away": game.get("home_away") or "Home",
            "opponent_jersey_color": game.get("opponent_jersey_color") or "",
            "opponent": game.get("opponent") or "",
        }
        video_path = Path(game["video_path"]) if game.get("video_path") else None
        entries: list[tuple[dict[str, Any], Path]] = []
        for play in db.list_plays(game_id):
            clip = (
                Path(play["clip_path"])
                if play.get("clip_path")
                else settings.clips_dir / f"game_{game_id}" / f"play_{play['id']}.mp4"
            )
            if not clip.is_file():
                if not video_path or not video_path.is_file():
                    continue
                slice_play_clip(video_path, play["start_sec"], play["end_sec"], clip, accurate=False)
                db.update_play(play["id"], {"clip_path": str(clip)})
            entries.append((play, clip))
        if is_esc_only:
            counts = count_stage35_candidates([p for p, _ in entries])
            if counts["total"] == 0:
                msg = (
                    f"Pass {stage_txt}: no candidates found across {counts['s3_live']} Stage-3 live play(s)."
                )
                logger.warning("Staged review job #%d game_id=%s skipped: %s", job_id, game_id, msg)
                db.update_analysis_job(job_id, status="completed", progress_pct=100, message=msg)
                if tracker and manage_tracker_lifecycle:
                    tracker.complete(message=msg, plays_detected=len(entries))
                return db.get_analysis_job(job_id)
        else:
            todo = {s: sum(1 for p, _ in entries if eligible_for_stage(p, s, force)) for s in stages}
            has_active_batch = 3 in stages and bool(_load_active_batch_state(db, game_id))
            if not any(todo.values()) and not has_active_batch:
                if len(stages) == 1:
                    msg, _ = explain_stage_ineligibility([p for p, _ in entries], stages[0], force=force)
                else:
                    msg = f"Pass {stage_txt}: nothing eligible (run Pass 2 first, or use force=true)."
                logger.warning("Staged review job #%d game_id=%s skipped: %s", job_id, game_id, msg)
                db.update_analysis_job(job_id, status="completed", progress_pct=100, message=msg)
                if tracker and manage_tracker_lifecycle:
                    tracker.complete(message=msg, plays_detected=len(entries))
                return db.get_analysis_job(job_id)
        effective_mode = "hybrid_pro" if is_esc_only else (staged_tag_mode or gcfg.get("staged_tag_mode") or "baseline")
        db.update_analysis_job(job_id, status="analyzing", progress_pct=55, plays_detected=len(entries),
                               message=f"Pass {stage_txt} [{effective_mode}]: starting on {len(entries)} clip(s)...")
        tok: dict[str, Any] = {}
        pb_items = db.list_playbook_items() if hasattr(db, "list_playbook_items") else []
        roster_list = db.list_roster() if hasattr(db, "list_roster") else []
        failed = run_staged_review(
            db=db, settings=settings, game_id=game_id, job_id=job_id, entries=entries, stages=stages,
            model_name=gcfg["analysis_model"], rpm_delay_sec=gcfg["analysis_rpm_delay_sec"],
            team_profile=team_profile, game_context=game_context,
            playbook_items=pb_items, roster=roster_list, tracker=tracker,
            manage_tracker_lifecycle=manage_tracker_lifecycle, sleep_fn=sleep_fn, force=force,
            escalate_only=is_esc_only, staged_tag_mode=effective_mode, stage_call_fn=stage_call_fn,
            batch_runner_fn=batch_runner_fn, tokens_summary_out=tok,
        )
        if 4 in stages:
            from backend.down_distance import recompute_all_calculated_dd

            recompute_all_calculated_dd(db, game_id, update_unlocked_active=True)
        tok_note = f", total_tokens={tok['total_tokens']}" if tok.get("seen") else ""
        if tok.get("seen") and tok.get("est_cost_usd") is not None:
            tok_note += f", est_cost=${float(tok['est_cost_usd']):.2f}"
        models_used = tok.get("models_used") or {}

        def _stage_model_label(st: int) -> str:
            used = models_used.get(st) or []
            if used:
                return " -> ".join(used)
            return resolve_stage_model(settings, st, gcfg["analysis_model"])

        model_label = (
            _stage_model_label(stages[0])
            if len(stages) == 1
            else ", ".join(f"S{s}={_stage_model_label(s)}" for s in stages)
        )
        recheck_note = f", rechecked={tok['escalations_rechecked']}" if is_esc_only and tok.get("escalations_rechecked") is not None else ""
        esc_stop_note = f" [Pass 3.5 stopped early: {tok['escalation_stopped_reason']}]" if tok.get("escalation_stopped_reason") else ""
        final = f"Pass {stage_txt} complete via {model_label}{recheck_note}{tok_note}" + (
            f" ({len(failed)} clip(s) flagged: {failed})." if failed else "."
        ) + esc_stop_note
        db.update_analysis_job(job_id, status="completed", progress_pct=100, message=final)
        if tracker and manage_tracker_lifecycle:
            tracker.complete(message=final, plays_detected=len(entries))
    except ga._JobCancelledError as exc:
        msg = f"{exc} (Completed clips saved.)"
        db.update_analysis_job(job_id, status="cancelled", error="", message=msg)
        if tracker and manage_tracker_lifecycle:
            tracker.cancel(message=msg)
    except Exception as exc:  # noqa: BLE001
        logger.error("Staged review job #%d failed:\n%s", job_id, traceback.format_exc())
        db.update_analysis_job(job_id, status="failed", error=str(exc), message=f"Pass {stage_txt} failed: {exc}")
        if tracker and manage_tracker_lifecycle:
            tracker.fail(str(exc), message=f"Pass {stage_txt} failed: {exc}")
    return db.get_analysis_job(job_id)
