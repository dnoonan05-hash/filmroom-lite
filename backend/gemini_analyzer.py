"""Gemini Video API play detection & pre-tagging via 5-min 720p/5fps resumable proxy uploads."""

from __future__ import annotations

import base64
import json
import logging
import re
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
from pydantic import BaseModel, TypeAdapter

from backend.config import (
    DEFAULT_AGENTIC_STAGE2_BATCH_SIZE,
    DEFAULT_GEMINI_ANALYSIS_MODEL,
    DEFAULT_GEMINI_ANALYSIS_RPM_DELAY_SEC,
    DEFAULT_GEMINI_ANALYSIS_THINKING_LEVEL,
    DEFAULT_GEMINI_SEGMENTATION_MODEL,
    DEFAULT_GEMINI_SEGMENTATION_THINKING_LEVEL,
    DEFAULT_GEMINI_THINKING_LEVEL,
    DEFAULT_LOCAL_STAGE1_HWACCEL,
    DEFAULT_LOCAL_STAGE1_WORKERS,
    DEFAULT_MAX_TRIAL_SECONDS,
    DEFAULT_STAGE1_DETECTOR,
    DEFAULT_STAGE2_BATCH_SIZE,
    DEFAULT_STAGED_MODEL_S3_ESCALATE,
    DEFAULT_STAGED_TAG_MODE,
    DEFAULT_VIDEO_PROCESSING_MODE,
    VALID_LOCAL_STAGE1_HWACCELS,
    VALID_STAGE1_DETECTORS,
    VALID_STAGED_TAG_MODES,
    VALID_VIDEO_PROCESSING_MODES,
    Settings,
    read_dotenv_pair,
)
from backend.database import Database
from backend.video import (
    ProxySegment,
    cleanup_proxy_dir,
    create_proxy_segments,
    slice_play_clip,
)

logger = logging.getLogger(__name__)
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    )
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)
logger.propagate = False

PLAY_PAD_BEFORE_SEC = 2.0
PLAY_PAD_AFTER_SEC = 3.5
MIN_RAW_PLAY_DURATION_SEC = 2.0
MAX_RAW_PLAY_DURATION_SEC = 22.0
LONG_CLIP_NOTE = "Long clip (>22s) - possible merged plays"
STAGE1_DEDUP_IOU_THRESHOLD = 0.35
STAGE1_FILE_ACTIVE_TIMEOUT_SEC = 90
STAGE1_GENERATE_TIMEOUT_SEC = 90
STAGE2_FILE_ACTIVE_TIMEOUT_SEC = 90
STAGE2_GENERATE_TIMEOUT_SEC = 120
STAGE2_BATCH_TIMEOUT_SEC = 150
STAGE2_AGENTIC_GENERATE_TIMEOUT_SEC = 240
STAGE2_AGENTIC_BATCH_TIMEOUT_SEC = 300
STAGE2_BATCH_MAX_RETRIES = 2  # Up to 2 retries (3 total attempts) on timeout/429/503/JSON errors
STAGE2_BATCH_VIDEO_FPS = 4.0
STAGE2_MAX_OUTPUT_TOKENS = 4096
GEMINI_UPLOAD_URL = "https://generativelanguage.googleapis.com/upload/v1beta/files"
GEMINI_FILES_BASE = "https://generativelanguage.googleapis.com/v1beta"
UPLOAD_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB resumable upload chunks
INLINE_CLIP_MAX_BYTES = 15 * 1024 * 1024  # 15 MiB inline threshold for sliced play clips
INLINE_BATCH_TOTAL_MAX_BYTES = 15 * 1024 * 1024  # 15 MiB inline threshold for multi-part batches
DEFAULT_MAX_OUTPUT_TOKENS = 4096
SEGMENT_MAX_RETRIES = 2  # Up to 2 retries (3 total attempts) per segment on parse/transient failures
FALLBACK_GEMINI_MODEL = "models/gemini-3.5-flash-lite"
VALID_THINKING_LEVELS = {"minimal", "low", "medium", "high"}

_DEAD_BALL_RE = re.compile(
    r"\b(no\s+snap|dead[\s-]?ball|not\s+a\s+play|no\s+live\s+play|huddle\s+only|time\s*out\s+only|warm[\s-]?up)\b",
    re.IGNORECASE,
)


class _JobCancelledError(Exception):
    """Internal control-flow signal when user cancels an active pipeline job."""


class DailyQuotaExhaustedError(RuntimeError):
    """Raised when Gemini returns a 429 daily quota exhaustion that retrying cannot fix."""

VALID_QUARTERS = {"1", "2", "3", "4", "OT"}
VALID_PHASES = {"Offense", "Defense", "Special Teams", "Unknown"}
VALID_HASHES = {"L", "M", "R"}
VALID_PLAY_TYPES = {
    "Run",
    "Pass",
    "RPO",
    "Screen",
    "Special Teams",
    "Unknown",
    "Kick",
    "Punt",
    "Kickoff",
    "PAT",
}
VALID_DIRECTIONS = {"Left", "Middle", "Right"}
VALID_RESULTS = {
    "Gain",
    "Loss",
    "Complete",
    "Incomplete",
    "TD",
    "Sack",
    "INT",
    "Fumble",
    "Penalty",
}


class SegmentationPlaySchema(BaseModel):
    start_sec: float
    end_sec: float
    confidence: float


class SegmentationResponseSchema(BaseModel):
    plays: list[SegmentationPlaySchema]


class SingleClipPlaySchema(BaseModel):
    quarter: str
    jersey_check: str = ""
    phase: str
    ai_down: Optional[int] = None
    ai_distance: Optional[int] = None
    ai_dd_confidence: str
    down: Optional[int] = None
    distance: Optional[int] = None
    hash: str
    field_zone: str = ""
    visual_check: str = ""
    play_type: str
    formation: str
    formation_source: str = "generic"  # "playbook" | "generic"
    concept: str = ""
    concept_source: str = "generic"  # "playbook" | "generic"
    direction: str
    result: str
    yards_gained: int
    jersey_number: str
    notes: str
    confidence: float
    is_dead_ball: bool = False
    is_real_play: bool = True
    snap_in_sec: Optional[float] = None
    whistle_out_sec: Optional[float] = None


class SingleClipResponseSchema(BaseModel):
    play: SingleClipPlaySchema


class BatchClipPlaySchema(SingleClipPlaySchema):
    play_id: int


class FullPlayTagSchema(SingleClipPlaySchema):
    start_sec: float
    end_sec: float


class PlayExtractionResponseSchema(BaseModel):
    plays: list[FullPlayTagSchema]


STAGE2_LOCAL_CANDIDATE_RULES = (
    "LOCAL CANDIDATE VERIFICATION & BOUNDARY TIGHTENING (REQUIRED): "
    "This clip/window was detected by a fast local motion+whistle Stage 1 pass and may include dead time, "
    "huddle breaks, timeouts, or pregame warmups. "
    "1) Set `is_real_play`: true ONLY if a live snap, kickoff, punt, field goal, PAT, or 2-pt try occurs; "
    "if it is a huddle break, pregame warmup, timeout, referee ball spot, or dead ball, set `is_real_play`: false "
    "AND `is_dead_ball`: true (notes: \"DEAD BALL no snap\"). "
    "2) Tighten `snap_in_sec` and `whistle_out_sec` (seconds relative to the START of this clip/window, inside its bounds) "
    "to the exact snap/kickoff moment (with ~1.5s pre-snap alignment if present) through the whistle/tackle (+~1.5s)."
)


COMPACT_JSON_OUTPUT_RULES = (
    "OUTPUT FORMAT RULES (STRICT): Emit ONLY compact minified JSON on a single line with NO pretty-printing whitespace, "
    "NO indentation, and NO markdown fences. Keep every `notes` string ultra-short (max 10 words, plain text, no quotes or newlines)."
)

STAGE2_PLAY_TYPE_PROOF_RULES = (
    "VISUAL PROOF REQUIRED BEFORE `play_type` (WIDE-ANGLE VEO FOOTAGE): "
    "Because the ball is small and hard to see in wide-angle 1 FPS frames, complete `visual_check` (10-15 words) BEFORE assigning `play_type`: "
    "1) OL first step: firing forward / down-blocking / pulling = Run; vertical pass-set / retreating / holding pocket = Pass. "
    "2) QB action & routes: mesh / handoff / QB keeper = Run; dropback / rollout / throw / receivers running routes downfield = Pass; "
    "mesh followed by throw = RPO; RB/WR catching behind LOS with OL releasing = Screen; punt/kickoff/FG/PAT = Special Teams. "
    "NEVER default to \"Run\" when the ball or action isn't clearly visible — output \"Unknown\" (and Python will flag needs_review=1) if OL/QB movement is unclear. "
    "Stick to high-level categories (`Run`, `Pass`, `RPO`, `Screen`, `Special Teams`, `Unknown` — or `Punt`/`Kickoff`/`PAT` only when unmistakable) "
    "rather than guessing specific generic play names like \"44 Power\" unless clearly supported by what is on screen (leave `concept` empty \"\" if unsure)."
)

STAGE2_SIDELINE_DD_RULES = (
    "VISUAL DOWN & DISTANCE CHECK (NEAR SIDELINE MARKERS ONLY): "
    "Inspect the near sideline for the down box (flip-card showing 1, 2, 3, or 4) and the orange chain sticks / first-down marker "
    "(plus scoreboard/referee arm signals if visible). "
    "ONLY populate `down`, `distance`, `ai_down`, and `ai_distance` if the down box flip-card and/or orange chain sticks are actually legible in the clip. "
    "NEVER guess or invent numbers — if obscured, cropped out, or too far away to read clearly, set `down`: null, `distance`: null, `ai_down`: null, `ai_distance`: null, and `ai_dd_confidence`: \"none\"."
)


def build_stage2_unit_and_dd_rules(
    team_profile: dict[str, Any] | None = None,
    game_context: dict[str, Any] | None = None,
) -> str:
    """Inject active team & opponent jersey colors directly into Stage 2 unit-detection instructions."""
    profile = team_profile or {}
    g_ctx = game_context or {}
    team_name = str(profile.get("team_name") or "").strip() or "My Team"
    home_col = str(profile.get("home_jersey_color") or "").strip()
    away_col = str(profile.get("away_jersey_color") or "").strip()
    game_ha = str(g_ctx.get("home_away") or "Home").strip()
    opp_name = str(g_ctx.get("opponent") or "").strip() or "Opponent"
    opp_col = str(g_ctx.get("opponent_jersey_color") or "").strip()
    our_col = (away_col if game_ha.lower() == "away" else home_col) or home_col or away_col
    helmet_notes = str(profile.get("helmet_pants_notes") or "").strip()

    our_desc = f"{our_col}" if our_col else "NOT CONFIGURED (check helmets/team context)"
    opp_desc = f"{opp_col}" if opp_col else "NOT CONFIGURED (opposite color of our team)"
    extra = f" Helmet/pants cue: {helmet_notes}." if helmet_notes else ""

    return (
        f"OFFENSE / DEFENSE UNIT DETECTION (REQUIRED BEFORE `phase` / `side_of_ball`):\n"
        f"- Active game role: {game_ha}\n"
        f"- {team_name} jersey color (US): {our_desc}.{extra}\n"
        f"- {opp_name} jersey color (OPPONENT): {opp_desc}.\n"
        f"- Complete `jersey_check` (8-12 words) BEFORE setting `phase` (side_of_ball/unit): visually identify WHICH jersey color is lined up with the ball/center/QB at the snap.\n"
        f"  * {team_name} ({our_col or 'our jerseys'}) on the ball/center/QB -> phase=\"Offense\".\n"
        f"  * {opp_name} ({opp_col or 'opponent jerseys'}) on the ball/center/QB -> phase=\"Defense\".\n"
        f"  * Kicking/punting/kickoff/FG/PAT formation -> phase=\"Special Teams\".\n"
        f"  * If the jersey colors genuinely CANNOT be distinguished in this clip -> phase=\"Unknown\" (Python will set needs_review=1). NEVER default to \"Offense\"."
    )

PLAYBOOK_FIRST_RULES = (
    "PLAYBOOK-FIRST + GENERIC FALLBACK RULES: "
    "When tagging our team's snaps, match the EXACT playbook formation name (and playbook concept or defensive front) "
    "from the Team Playbook section whenever the pre-snap alignment fits, and set formation_source='playbook' (and concept_source='playbook'). "
    "If the alignment does not match any listed playbook item — or whenever tagging the opponent's alignment — "
    "fall back to a standard generic football term (e.g. Shotgun, Under Center, Pistol, Empty, I-Form, Trips, Bunch, Goal Line, Special; "
    "concepts like Inside Zone, Power, Mesh, 4-3 Over, Cover 3) and set formation_source='generic' / concept_source='generic'."
)

PLAY_SEGMENTATION_PROMPT = f"""
You are an American football film segmentation assistant processing a raw Veo sideline/endzone game video segment.
Your ONLY task in Stage 1 is to detect EVERY live snap-to-whistle football play in sequence and return accurate clip timestamps RELATIVE TO THE START OF THIS VIDEO SEGMENT (in seconds).

INCLUDE (REQUIRED):
- Every live offensive and defensive scrimmage play (including penalties/flags during live plays).
- ALL special teams live plays: kickoffs (especially the opening kickoff), punts, field goals, PAT extra-point kicks, and 2-point conversion tries.

HOW TO AVOID MISSED PLAYS & MERGED CLIPS:
- During active live drives, snaps typically happen every ~25-45 seconds. If you notice a long gap (roughly 60+ seconds) inside an active 2-minute chunk, double-check that gap carefully for any missed snap, kickoff, punt, field goal, or PAT — without forcing or hallucinating plays during genuine dead time.
- Each live play should be its own separate clip from snap/kickoff to whistle/tackle/dead ball (do NOT merge back-to-back plays into one long clip).
- Include clips where offense and defense line up and execute a live snap/kick, even if the whistle is quick or the angle is wide/distant.
- Skip obvious non-play intervals: pre-game warmups, halftime, timeouts, huddles, walking between plays, and referee ball spots.

For each live play, return:
- start_sec: float (the moment of the snap or kickoff approach; Python adds lead-in padding afterwards)
- end_sec: float (the whistle / tackle / ball dead; Python adds trailing padding afterwards)
- confidence: float between 0.0 and 1.0

{COMPACT_JSON_OUTPUT_RULES}
Return ONLY compact JSON matching:
{{"plays":[{{"start_sec":12.5,"end_sec":18.2,"confidence":0.92}}]}}
If no live football plays occur in this segment, return {{"plays":[]}}.
""".strip()

CLIP_ANALYSIS_PROMPT = f"""
You are an expert American football video coordinator analysing a single already-sliced snap-to-whistle play clip.

Allowed values (output strictly matches response_schema — omit extra prose):
- quarter: "1"|"2"|"3"|"4"|"OT" | phase: "Offense"|"Defense"|"Special Teams"|"Unknown"
- play_type: "Run"|"Pass"|"RPO"|"Screen"|"Special Teams"|"Unknown" (or "Punt"/"Kickoff"/"PAT" when unmistakable)
- direction: "Left"|"Middle"|"Right" | hash: "L"|"M"|"R"
- field_zone: "Backed Up"|"Own Half"|"Midfield"|"Red Zone"|"Goal Line"|""
- result: "Gain"|"Loss"|"Complete"|"Incomplete"|"TD"|"Sack"|"INT"|"Fumble"|"Penalty"
- ai_dd_confidence: "high"|"medium"|"low"|"none" (if "none", down/distance/ai_down/ai_distance must be null)
- formation_source / concept_source: "playbook" only on exact listed playbook match for the resolved phase, else "generic"
- snap_in_sec / whistle_out_sec: seconds from START of this clip (optional tightening)
- notes: max 10 words (use "DEAD BALL no snap" if no live play)

{STAGE2_LOCAL_CANDIDATE_RULES}
{STAGE2_SIDELINE_DD_RULES}
{STAGE2_PLAY_TYPE_PROOF_RULES}
{PLAYBOOK_FIRST_RULES}
{COMPACT_JSON_OUTPUT_RULES}
""".strip()

PLAY_EXTRACTION_PROMPT = f"""
You are an expert American football video coordinator breaking down raw Veo sideline/endzone game footage.
Watch this video segment carefully and detect EVERY live snap-to-whistle football play (including kickoffs, PAT extra-point kicks, and 2-point conversion tries near the goal line).

For each play, return accurate timestamps RELATIVE TO THE START OF THIS VIDEO SEGMENT (in seconds) and pre-tag all fields:
- start_sec: float (about 1.0s before the snap so coaches see alignment and motion)
- end_sec: float (about 1.0s after the whistle / tackle / ball dead)
- quarter: "1", "2", "3", "4", or "OT"
- phase: "Offense", "Defense", or "Special Teams"
- ai_down: integer 1, 2, 3, or 4 ONLY if visibly confirmed from sideline down markers, chains, scoreboard, or referee signals — NEVER guess when obscured or off-screen (return null when not visible or for kickoffs/PAT/2-pt tries)
- ai_distance: integer yards to go (e.g., 10, 4) ONLY if visibly confirmed from the chain crew/first-down marker or scoreboard — NEVER guess when obscured (return null when not visible)
- ai_dd_confidence: "high" (clear down box/chains/scoreboard), "medium" (partially visible marker or ref signal), "low" (brief/distant visual cue), or "none" (markers/chains/scoreboard not visible — ai_down and ai_distance must be null)
- down: same as ai_down (nullable integer 1-4)
- distance: same as ai_distance (nullable integer)
- hash: "L" (left hash), "M" (middle), or "R" (right hash)
- field_zone: "Backed Up", "Own Half", "Midfield", "Red Zone", "Goal Line", or "" if unclear
- play_type: "Run", "Pass", "Kick", "Punt", "Kickoff", or "PAT" (use "Kickoff" for kickoffs and "PAT" for extra-point kicks)
- formation: exact playbook formation name if matched on our team's snap, else standard generic formation ("Shotgun", "Under Center", "Pistol", "Empty", "I-Form", "Trips", "Bunch", "Goal Line", "Special")
- formation_source: "playbook" if matched our Team Playbook, else "generic"
- concept: exact playbook run/pass concept or defensive front if matched, else generic concept/front ("" if unclear)
- concept_source: "playbook" if matched our Team Playbook, else "generic"
- direction: "Left", "Middle", or "Right"
- result: one of "Gain", "Loss", "Complete", "Incomplete", "TD", "Sack", "INT", "Fumble", "Penalty"
- yards_gained: signed integer estimate of yards gained/lost
- jersey_number: string of ball carrier or primary pass target jersey number if visible ("" if unreadable)
- notes: ultra-short coaching observation (max 10 words, no quotes or newlines; note kickoff, PAT, or 2-pt try)
- confidence: float between 0.0 and 1.0

IMPORTANT ON DOWN & DISTANCE: Always check the sideline down box, chain crew, scoreboard, and referee arm/down signals in every clip. If those cues are obscured, out of frame, or unreadable, DO NOT GUESS — set ai_down: null, ai_distance: null, ai_dd_confidence: "none".

{PLAYBOOK_FIRST_RULES}
{COMPACT_JSON_OUTPUT_RULES}
Return ONLY compact JSON matching:
{{"plays":[{{"start_sec":12.5,"end_sec":18.2,"quarter":"1","phase":"Offense","ai_down":1,"ai_distance":10,"ai_dd_confidence":"high","down":1,"distance":10,"hash":"L","field_zone":"Own Half","play_type":"Run","formation":"Shotgun","formation_source":"generic","concept":"Inside Zone","concept_source":"generic","direction":"Right","result":"Gain","yards_gained":6,"jersey_number":"24","notes":"Inside zone bounce right","confidence":0.88}}]}}
If no football plays occur in this segment (e.g. halftime or warmups), return {{"plays":[]}}.
""".strip()

VALID_DD_CONFIDENCE = {"high", "medium", "low", "none"}


def _pick_valid(val: Any, valid: set[str], default: str) -> str:
    if val is None:
        return default
    s = str(val).strip()
    if s in valid:
        return s
    low = s.lower()
    for candidate in valid:
        if candidate.lower() == low:
            return candidate
    return default


def _parse_optional_down(val: Any) -> int | None:
    try:
        d = int(val) if val not in (None, "") else None
        return d if (d is not None and 1 <= d <= 4) else None
    except (TypeError, ValueError):
        return None


def _parse_optional_distance(val: Any) -> int | None:
    try:
        d = int(val) if val not in (None, "") else None
        return d if (d is not None and 0 <= d <= 99) else None
    except (TypeError, ValueError):
        return None


def normalize_play_record(
    raw: dict[str, Any],
    offset_sec: float = 0.0,
    playbook_items: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Normalize a single AI-detected play dict, resolving Playbook-First formation/concept matches."""
    from backend.playbook_extractor import normalize_field_zone, resolve_playbook_match

    try:
        start = float(raw.get("start_sec", 0.0)) + offset_sec
        end = float(raw.get("end_sec", start + 5.0)) + offset_sec
    except (TypeError, ValueError):
        return None
    if start < 0:
        start = 0.0
    if end <= start + 0.5:
        end = start + 4.5

    ai_down = _parse_optional_down(raw.get("ai_down", raw.get("down")))
    ai_distance = _parse_optional_distance(raw.get("ai_distance", raw.get("distance")))
    dd_conf_raw = raw.get("ai_dd_confidence")
    if dd_conf_raw is not None:
        ai_dd_confidence = _pick_valid(dd_conf_raw, VALID_DD_CONFIDENCE, "none")
    else:
        ai_dd_confidence = "medium" if (ai_down is not None and ai_distance is not None) else "none"

    if ai_dd_confidence == "none":
        ai_down = None
        ai_distance = None
        down = None
        distance = None
    else:
        down = _parse_optional_down(raw.get("down")) if raw.get("down") is not None else ai_down
        distance = _parse_optional_distance(raw.get("distance")) if raw.get("distance") is not None else ai_distance

    try:
        yards = int(raw.get("yards_gained") or 0)
    except (TypeError, ValueError):
        yards = 0

    try:
        conf = float(raw.get("confidence", 0.75))
        conf = max(0.0, min(1.0, round(conf, 2)))
    except (TypeError, ValueError):
        conf = 0.75

    raw_phase = raw.get("phase") or raw.get("side_of_ball") or raw.get("unit")
    resolved_phase = _pick_valid(raw_phase, VALID_PHASES, "Unknown")

    raw_formation = str(raw.get("formation") or "Shotgun").strip()[:60] or "Shotgun"
    raw_concept = str(raw.get("concept") or "").strip()[:60]
    pb_list = playbook_items or []
    formation, formation_source = resolve_playbook_match(
        raw_formation, "formation", pb_list, default_value="Shotgun", phase=resolved_phase
    )
    concept, concept_source = resolve_playbook_match(
        raw_concept, "concept", pb_list, default_value="", phase=resolved_phase
    )

    return {
        "start_sec": round(start, 2),
        "end_sec": round(end, 2),
        "quarter": _pick_valid(raw.get("quarter"), VALID_QUARTERS, "1"),
        "phase": resolved_phase,
        "down": down,
        "distance": distance,
        "ai_down": ai_down,
        "ai_distance": ai_distance,
        "ai_dd_confidence": ai_dd_confidence,
        "hash": _pick_valid(raw.get("hash"), VALID_HASHES, "M"),
        "field_zone": normalize_field_zone(raw.get("field_zone")),
        "play_type": _pick_valid(raw.get("play_type"), VALID_PLAY_TYPES, "Unknown"),
        "formation": formation,
        "formation_source": formation_source,
        "concept": concept,
        "concept_source": concept_source,
        "direction": _pick_valid(raw.get("direction"), VALID_DIRECTIONS, "Middle"),
        "result": _pick_valid(raw.get("result"), VALID_RESULTS, "Gain"),
        "yards_gained": yards,
        "jersey_number": str(raw.get("jersey_number") or "").replace("#", "").strip()[:8],
        "notes": str(raw.get("notes") or "").strip()[:500],
        "status": "ai_suggested",
        "ai_confidence": conf,
    }


def strip_markdown_fences(text: str) -> str:
    """Strip leading/trailing markdown code fences even when output was truncated before the closing fence."""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def _escape_control_chars_in_json_strings(text: str) -> str:
    """Escape raw newlines/tabs/control chars inside JSON string literals so json.loads succeeds."""
    out: list[str] = []
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                out.append(ch)
                escaped = False
            elif ch == "\\":
                out.append(ch)
                escaped = True
            elif ch == '"':
                out.append(ch)
                in_string = False
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            elif ord(ch) < 0x20:
                out.append(" ")
            else:
                out.append(ch)
        else:
            out.append(ch)
            if ch == '"':
                in_string = True
    return "".join(out)


def _repair_json_fragment(text: str) -> str:
    """Apply safe syntactic repairs (escape raw string control chars, strip trailing commas)."""
    fixed = _escape_control_chars_in_json_strings(text)
    fixed = re.sub(r",(\s*[}\]])", r"\1", fixed)
    return fixed


def _salvage_complete_json_objects_from_array(text: str) -> list[dict[str, Any]]:
    """Salvage every complete top-level JSON object from a truncated/malformed plays array."""
    # Prefer the array after `"plays"` if present; otherwise use the first `[` in the text.
    arr_idx = -1
    m_plays = re.search(r'"plays"\s*:\s*\[', text)
    if m_plays:
        arr_idx = m_plays.end() - 1
    else:
        arr_idx = text.find("[")
    if arr_idx == -1:
        return []

    salvaged: list[dict[str, Any]] = []
    in_string = False
    escaped = False
    depth = 0
    obj_start = -1

    for idx in range(arr_idx + 1, len(text)):
        ch = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                obj_start = idx
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and obj_start != -1:
                    chunk = text[obj_start : idx + 1]
                    obj_start = -1
                    parsed_obj: Any = None
                    try:
                        parsed_obj = json.loads(chunk)
                    except json.JSONDecodeError:
                        try:
                            parsed_obj = json.loads(_repair_json_fragment(chunk))
                        except json.JSONDecodeError:
                            parsed_obj = None
                    if isinstance(parsed_obj, dict):
                        salvaged.append(parsed_obj)
        elif ch == "]" and depth == 0:
            break

    return salvaged


def parse_gemini_plays_json(
    text: str,
    offset_sec: float = 0.0,
    playbook_items: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Parse Gemini JSON text defensively, salvaging complete play objects from truncated arrays."""
    cleaned = strip_markdown_fences(text)
    if not cleaned:
        raise json.JSONDecodeError("Empty Gemini JSON response", cleaned, 0)

    raw_plays: list[Any] | None = None
    first_err: json.JSONDecodeError | None = None
    try:
        data = json.loads(cleaned)
        raw_plays = data.get("plays", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
    except json.JSONDecodeError as exc:
        first_err = exc
        # 1. Try lightweight repair (escaped raw control chars + trailing commas)
        repaired = _repair_json_fragment(cleaned)
        try:
            data = json.loads(repaired)
            raw_plays = data.get("plays", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
        except json.JSONDecodeError:
            # 2. Salvage all complete play objects before a truncated or malformed tail
            salvaged = _salvage_complete_json_objects_from_array(cleaned)
            if salvaged:
                raw_plays = salvaged
            else:
                raise first_err

    results: list[dict[str, Any]] = []
    for item in raw_plays or []:
        if isinstance(item, dict):
            norm = normalize_play_record(item, offset_sec=offset_sec, playbook_items=playbook_items)
            if norm:
                results.append(norm)
    return results


def filter_valid_stage1_plays(
    plays: list[dict[str, Any]],
    min_duration_sec: float = MIN_RAW_PLAY_DURATION_SEC,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split Stage 1 plays into (valid, discarded), rejecting any play with end <= start or duration < min_duration_sec."""
    valid: list[dict[str, Any]] = []
    discarded: list[dict[str, Any]] = []
    for p in plays:
        try:
            start = float(p.get("start_sec"))  # type: ignore[arg-type]
            end = float(p.get("end_sec"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            discarded.append(p)
            continue
        raw_dur = end - start
        if end <= start or raw_dur < min_duration_sec:
            logger.warning(
                "Stage 1 discarding invalid/too-short clip: start_sec=%.2f end_sec=%.2f (raw duration=%.2fs < %.1fs)",
                start,
                end,
                raw_dur,
                min_duration_sec,
            )
            discarded.append(p)
            continue
        valid.append(p)
    return valid, discarded


def parse_stage1_segmentation_json(text: str, offset_sec: float = 0.0) -> list[dict[str, Any]]:
    """Parse Stage 1 segmentation JSON without placeholder tags, discarding clips with raw (end - start) < 2.0s."""
    cleaned = strip_markdown_fences(text)
    if not cleaned:
        raise json.JSONDecodeError("Empty Gemini Stage 1 JSON response", cleaned, 0)

    raw_plays: list[Any] | None = None
    first_err: json.JSONDecodeError | None = None
    try:
        data = json.loads(cleaned)
        raw_plays = data.get("plays", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
    except json.JSONDecodeError as exc:
        first_err = exc
        repaired = _repair_json_fragment(cleaned)
        try:
            data = json.loads(repaired)
            raw_plays = data.get("plays", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
        except json.JSONDecodeError:
            salvaged = _salvage_complete_json_objects_from_array(cleaned)
            if salvaged:
                raw_plays = salvaged
            else:
                raise first_err

    results: list[dict[str, Any]] = []
    for item in raw_plays or []:
        if not isinstance(item, dict):
            continue
        if item.get("start_sec") is None or item.get("end_sec") is None:
            logger.warning("Stage 1 discarding clip missing start_sec/end_sec: %s", item)
            continue
        try:
            raw_start = float(item["start_sec"])
            raw_end = float(item["end_sec"])
        except (TypeError, ValueError):
            logger.warning("Stage 1 discarding clip with non-numeric timestamps: %s", item)
            continue
        raw_dur = raw_end - raw_start
        if raw_end <= raw_start or raw_dur < MIN_RAW_PLAY_DURATION_SEC:
            logger.warning(
                "Stage 1 discarding invalid/too-short raw clip: raw_start=%.2f raw_end=%.2f (raw duration=%.2fs < %.1fs)",
                raw_start,
                raw_end,
                raw_dur,
                MIN_RAW_PLAY_DURATION_SEC,
            )
            continue
        start = max(0.0, raw_start + offset_sec)
        end = raw_end + offset_sec
        if end <= start or (end - start) < MIN_RAW_PLAY_DURATION_SEC:
            logger.warning(
                "Stage 1 discarding clamped clip: start=%.2f end=%.2f (duration=%.2fs < %.1fs)",
                start,
                end,
                end - start,
                MIN_RAW_PLAY_DURATION_SEC,
            )
            continue
        try:
            conf = float(item.get("confidence", 0.75))
            conf = max(0.0, min(1.0, round(conf, 2)))
        except (TypeError, ValueError):
            conf = 0.75
        is_long_clip = (end - start) > MAX_RAW_PLAY_DURATION_SEC
        if is_long_clip:
            logger.warning(
                "Stage 1 long clip flagged: start=%.2f end=%.2f (raw duration=%.2fs > %.1fs) — %s",
                start,
                end,
                end - start,
                MAX_RAW_PLAY_DURATION_SEC,
                LONG_CLIP_NOTE,
            )
        results.append(
            {
                "start_sec": round(start, 2),
                "end_sec": round(end, 2),
                "quarter": "",
                "phase": "",
                "down": None,
                "distance": None,
                "ai_down": None,
                "ai_distance": None,
                "ai_dd_confidence": "none",
                "hash": "",
                "field_zone": "",
                "play_type": "",
                "formation": "",
                "formation_source": "generic",
                "concept": "",
                "concept_source": "generic",
                "direction": "",
                "result": "",
                "yards_gained": 0,
                "jersey_number": "",
                "notes": LONG_CLIP_NOTE if is_long_clip else "",
                "status": "ai_suggested",
                "stage2_status": "pending",
                "needs_review": 1 if is_long_clip else 0,
                "ai_confidence": conf,
            }
        )
    return results


def _tighten_bounds_from_stage2(
    orig_start_sec: float,
    orig_end_sec: float,
    raw_item: dict[str, Any] | None,
    start_lead_buffer_sec: float = 0.0,
    allow_pre_roll_expand: bool = False,
    end_trail_buffer_sec: float = 0.0,
    allow_post_roll_expand: bool = False,
    max_end_sec: float | None = None,
) -> tuple[float, float] | None:
    """If Stage 2 returned valid snap_in_sec / whistle_out_sec relative to the clip start,
    return tightened absolute (start_sec, end_sec).

    - `start_lead_buffer_sec` shifts `snap_in_sec` earlier so plays include pre-snap formation lead-in.
    - `end_trail_buffer_sec` extends `whistle_out_sec` later so tackle piles, punts, and ref signals stay visible.
    - When `allow_pre_roll_expand` / `allow_post_roll_expand` are True, bounds may step outside
      `[orig_start_sec, orig_end_sec]` (clamped to `[0.0, max_end_sec]`) so Pass 2 can re-slice from the full-game MP4.
    """
    if not raw_item:
        return None
    raw_in = raw_item.get("snap_in_sec")
    raw_out = raw_item.get("whistle_out_sec")
    if raw_in is None and raw_out is None:
        return None
    clip_dur = float(orig_end_sec) - float(orig_start_sec)
    if clip_dur <= 2.0:
        return None
    try:
        rel_in = float(raw_in) if raw_in is not None else 0.0
        rel_out = float(raw_out) if raw_out is not None else clip_dur
    except (TypeError, ValueError):
        return None
    if raw_in is not None and start_lead_buffer_sec > 0:
        rel_in -= float(start_lead_buffer_sec)
    if raw_out is not None and end_trail_buffer_sec > 0:
        rel_out += float(end_trail_buffer_sec)
    min_rel_in = -float(orig_start_sec) if allow_pre_roll_expand else 0.0
    max_rel_out = (
        (float(max_end_sec) - float(orig_start_sec))
        if (allow_post_roll_expand and max_end_sec is not None and float(max_end_sec) > float(orig_start_sec))
        else (clip_dur + float(end_trail_buffer_sec) if allow_post_roll_expand else clip_dur)
    )
    rel_in = max(min_rel_in, min(clip_dur, rel_in))
    rel_out = max(0.0, min(max_rel_out, rel_out))
    if (rel_out - rel_in) < 2.0:
        return None
    new_start = round(max(0.0, float(orig_start_sec) + rel_in), 2)
    new_end = round(float(orig_start_sec) + rel_out, 2)
    if max_end_sec is not None and float(max_end_sec) > float(orig_start_sec):
        new_end = min(round(float(max_end_sec), 2), new_end)
    start_ok = new_start >= 0.0 if allow_pre_roll_expand else new_start >= orig_start_sec
    end_ok = (new_end > new_start) if allow_post_roll_expand else (new_end <= orig_end_sec)
    if start_ok and end_ok and (new_end - new_start) >= 2.0:
        return new_start, new_end
    return None


def _mark_dead_ball_if_detected(fields: dict[str, Any], raw_item: dict[str, Any] | None = None) -> dict[str, Any]:
    """Flag clip as needs_review=1 with a clear DEAD BALL tag when Stage 2 reports no snap / dead ball / is_real_play=False."""
    notes = str(fields.get("notes") or "").strip()
    raw = raw_item or {}
    not_real_play = ("is_real_play" in raw and raw.get("is_real_play") is False) or (
        "is_real_play" in fields and fields.get("is_real_play") is False
    )
    explicit_flag = bool(raw.get("is_dead_ball")) or bool(fields.get("is_dead_ball")) or not_real_play
    fields.pop("is_dead_ball", None)
    fields.pop("is_real_play", None)
    fields.pop("snap_in_sec", None)
    fields.pop("whistle_out_sec", None)
    if explicit_flag or _DEAD_BALL_RE.search(notes):
        if "DEAD BALL" not in notes.upper():
            notes = f"[DEAD BALL] {notes}".strip()
        fields["notes"] = notes
        fields["needs_review"] = 1
        fields["stage2_status"] = "dead_ball"
        fields["ai_confidence"] = min(float(fields.get("ai_confidence") or 0.0), 0.25)
    else:
        fields["stage2_status"] = "done"
        if (
            str(fields.get("play_type") or "").strip().lower() == "unknown"
            or str(fields.get("phase") or "").strip().lower() == "unknown"
        ):
            fields["needs_review"] = 1
    return fields


def interval_iou(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    """Intersection-over-Union of two [start, end] time intervals (0.0 if disjoint or degenerate)."""
    sa, ea = float(start_a), float(end_a)
    sb, eb = float(start_b), float(end_b)
    if ea <= sa or eb <= sb:
        return 0.0
    inter = max(0.0, min(ea, eb) - max(sa, sb))
    if inter <= 0.0:
        return 0.0
    union = max(ea, eb) - min(sa, sb)
    return (inter / union) if union > 0.0 else 0.0


def deduplicate_plays(
    plays: list[dict[str, Any]],
    iou_threshold: float = STAGE1_DEDUP_IOU_THRESHOLD,
    tolerance_sec: float | None = None,
) -> list[dict[str, Any]]:
    """Deduplicate plays captured twice across segment overlap windows using interval IoU."""
    _ = tolerance_sec  # kept for backwards-compatible signature
    if not plays:
        return []
    ordered = sorted(plays, key=lambda p: (float(p["start_sec"]), -(p.get("ai_confidence") or 0.0)))
    deduped: list[dict[str, Any]] = []
    for play in ordered:
        best_idx: int | None = None
        best_iou = 0.0
        for idx, ex in enumerate(deduped):
            iou = interval_iou(
                float(ex["start_sec"]),
                float(ex["end_sec"]),
                float(play["start_sec"]),
                float(play["end_sec"]),
            )
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx is not None:
            # Keep whichever detection has higher confidence
            if (play.get("ai_confidence") or 0.0) > (deduped[best_idx].get("ai_confidence") or 0.0):
                deduped[best_idx] = play
            continue
        deduped.append(play)
    return deduped


def pad_play_window(
    plays: list[dict[str, Any]],
    duration_sec: float | None = None,
    pad_before: float = PLAY_PAD_BEFORE_SEC,
    pad_after: float = PLAY_PAD_AFTER_SEC,
) -> list[dict[str, Any]]:
    """Pad each play: start = max(0, start - 2.0), end = end + 3.5.

    Clamped to video duration; a play's end never runs past the next play's original snap
    and its start never reaches back into the previous play's padded end.
    Returns new dicts sorted by start_sec.
    """
    ordered = sorted((dict(p) for p in plays), key=lambda p: p["start_sec"])
    out: list[dict[str, Any]] = []
    prev_end = 0.0
    for i, p in enumerate(ordered):
        orig_start = float(p["start_sec"])
        orig_end = float(p["end_sec"])
        start = min(max(0.0, orig_start - pad_before, prev_end), orig_start)
        end = orig_end + pad_after
        if i + 1 < len(ordered):
            next_snap = float(ordered[i + 1]["start_sec"])
            if next_snap > orig_end:
                end = min(end, next_snap)
        if duration_sec is not None and duration_sec > 0:
            end = min(end, float(duration_sec))
        end = max(end, min(orig_end, float(duration_sec))) if duration_sec else max(end, orig_end)
        p["start_sec"] = round(start, 2)
        p["end_sec"] = round(end, 2)
        prev_end = p["end_sec"]
        out.append(p)
    return out


def resumable_upload_to_gemini_files(
    file_path: Path,
    api_key: str,
    display_name: str,
    mime_type: str = "video/mp4",
    chunk_size: int = UPLOAD_CHUNK_BYTES,
    max_retries: int = 3,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Upload a proxy MP4 segment using the Gemini Files API resumable upload protocol."""
    path = Path(file_path)
    total_bytes = path.stat().st_size
    owns_client = client is None
    http = client or httpx.Client(timeout=httpx.Timeout(60.0, connect=15.0))

    try:
        # 1. Start resumable upload session
        start_headers = {
            "x-goog-api-key": api_key,
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(total_bytes),
            "X-Goog-Upload-Header-Content-Type": mime_type,
            "Content-Type": "application/json",
        }
        start_resp = http.post(
            GEMINI_UPLOAD_URL,
            headers=start_headers,
            json={"file": {"display_name": display_name}},
        )
        start_resp.raise_for_status()
        upload_url = start_resp.headers.get("x-goog-upload-url") or start_resp.headers.get("X-Goog-Upload-URL")
        if not upload_url:
            raise RuntimeError("Gemini Files API did not return an X-Goog-Upload-URL header.")

        # 2. Stream file in resumable chunks with retry on transient errors
        offset = 0
        final_payload: dict[str, Any] = {}
        with path.open("rb") as f:
            while offset < total_bytes:
                f.seek(offset)
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                is_last = (offset + len(chunk)) >= total_bytes
                command = "upload, finalize" if is_last else "upload"

                attempt = 0
                while True:
                    attempt += 1
                    try:
                        resp = http.post(
                            upload_url,
                            headers={
                                "Content-Length": str(len(chunk)),
                                "X-Goog-Upload-Offset": str(offset),
                                "X-Goog-Upload-Command": command,
                            },
                            content=chunk,
                        )
                        resp.raise_for_status()
                        if is_last:
                            data = resp.json()
                            final_payload = data.get("file", data)
                        offset += len(chunk)
                        break
                    except Exception:
                        if attempt >= max_retries:
                            raise
                        # Query server for last committed offset before resuming
                        try:
                            q = http.post(
                                upload_url,
                                headers={"X-Goog-Upload-Command": "query"},
                            )
                            received = q.headers.get("x-goog-upload-size-received")
                            if received is not None:
                                offset = int(received)
                        except Exception:
                            pass
                        time.sleep(min(2 * attempt, 6))

        if not final_payload.get("name"):
            raise RuntimeError("Gemini resumable upload finalized without returning file metadata.")
        return final_payload
    finally:
        if owns_client:
            http.close()


def wait_for_gemini_file_active(
    file_name: str,
    api_key: str,
    timeout_sec: int = STAGE2_FILE_ACTIVE_TIMEOUT_SEC,
    poll_interval: float = 3.0,
    client: httpx.Client | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Poll Gemini Files API until the uploaded video reaches ACTIVE state (hard timeout default 90s)."""
    owns_client = client is None
    http = client or httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0))
    t0 = time.monotonic()
    deadline = t0 + timeout_sec
    url = f"{GEMINI_FILES_BASE}/{file_name}"
    poll_num = 0
    logger.info("Polling Gemini file %s for ACTIVE state (timeout=%ds)", file_name, timeout_sec)
    try:
        while time.monotonic() < deadline:
            if cancel_check and cancel_check():
                raise _JobCancelledError("Job cancelled by user while waiting for Gemini file ACTIVE.")
            poll_num += 1
            resp = http.get(url, headers={"x-goog-api-key": api_key})
            resp.raise_for_status()
            meta = resp.json()
            state = meta.get("state")
            elapsed = time.monotonic() - t0
            logger.info("Gemini file %s poll #%d: state=%s (elapsed=%.1fs)", file_name, poll_num, state, elapsed)
            if state == "ACTIVE":
                return meta
            if state == "FAILED":
                raise RuntimeError(f"Gemini video processing failed for {file_name}: {meta.get('error')}")
            remaining = max(0.0, float(poll_interval))
            while remaining > 0 and time.monotonic() < deadline:
                if cancel_check and cancel_check():
                    raise _JobCancelledError("Job cancelled by user while waiting for Gemini file ACTIVE.")
                chunk = min(0.5, remaining)
                time.sleep(chunk)
                remaining -= chunk
        raise TimeoutError(
            f"Timed out after {timeout_sec}s waiting for Gemini file {file_name} to become ACTIVE."
        )
    finally:
        if owns_client:
            http.close()


def delete_gemini_file(file_name: str, api_key: str, client: httpx.Client | None = None) -> None:
    """Best-effort cleanup of uploaded remote Gemini file after tagging."""
    if not file_name:
        return
    owns_client = client is None
    http = client or httpx.Client(timeout=30.0)
    try:
        http.delete(f"{GEMINI_FILES_BASE}/{file_name}", headers={"x-goog-api-key": api_key})
    except Exception:
        pass
    finally:
        if owns_client:
            http.close()


INLINE_PLAYBOOK_MAX_BYTES = 15 * 1024 * 1024  # 15 MiB inline PDF/image threshold


def build_team_playbook_context(
    team_profile: dict[str, Any] | None = None,
    roster: list[dict[str, Any]] | None = None,
    playbook_files: list[dict[str, Any]] | None = None,
    playbook_items: list[dict[str, Any]] | None = None,
    game_context: dict[str, Any] | None = None,
) -> str:
    """Build structured Team Profile, Roster & Playbook-First instructions for Gemini."""
    profile = team_profile or {}
    roster_list = roster or []
    files_list = playbook_files or []
    items_list = playbook_items or []
    g_ctx = game_context or {}

    sections: list[str] = []

    team_name = str(profile.get("team_name") or "").strip()
    home_col = str(profile.get("home_jersey_color") or "").strip()
    away_col = str(profile.get("away_jersey_color") or "").strip()
    helmet_notes = str(profile.get("helmet_pants_notes") or "").strip()
    game_ha = str(g_ctx.get("home_away") or "").strip()
    opp_col = str(g_ctx.get("opponent_jersey_color") or "").strip()
    opp_name = str(g_ctx.get("opponent") or "").strip()

    if any((team_name, home_col, away_col, helmet_notes, game_ha, opp_col)):
        lines = ["TEAM IDENTITY & UNIFORM COLORS (use these to identify our Offense vs Defense):"]
        if team_name:
            lines.append(f"- Team Name: {team_name}")
        if game_ha:
            active_col = away_col if game_ha.lower() == "away" else home_col
            lines.append(f"- Active Game Role: {game_ha}" + (f" (Our jerseys today: {active_col})" if active_col else ""))
        if home_col:
            lines.append(f"- Home Uniform: {home_col}")
        if away_col:
            lines.append(f"- Away Uniform: {away_col}")
        if opp_col or opp_name:
            lines.append(f"- Opponent: {opp_name or 'Opponent'}" + (f" — Opponent Jerseys: {opp_col}" if opp_col else ""))
        if helmet_notes:
            lines.append(f"- Helmet / Pants Cues: {helmet_notes}")
        sections.append("\n".join(lines))

    # Structured Playbook-First Formations, Concepts, and Defensive Fronts (with alignment cues)
    def _fmt_playbook_item(it: dict[str, Any]) -> str:
        nm = str(it.get("name") or "").strip()
        ph = str(it.get("phase") or "Offense").strip()
        als = str(it.get("aliases") or "").strip()
        desc = str(it.get("alignment_description") or "").strip()
        line = f"- {nm} [{ph}]"
        if als:
            line += f" (aliases: {als})"
        if desc:
            line += f" — {desc}"
        return line

    pb_formations = [it for it in items_list if str(it.get("category") or "formation").lower() == "formation"]
    pb_concepts = [it for it in items_list if str(it.get("category") or "").lower() == "concept"]
    pb_fronts = [it for it in items_list if str(it.get("category") or "").lower() == "front"]

    if pb_formations:
        f_lines = [
            "TEAM PLAYBOOK FORMATIONS (Playbook-First: match these EXACT names and set formation_source='playbook' when our team's pre-snap alignment fits; otherwise fall back to generic formation names and set formation_source='generic'):"
        ]
        f_lines.extend(_fmt_playbook_item(it) for it in pb_formations[:80])
        sections.append("\n".join(f_lines))

    if pb_concepts:
        c_lines = [
            "TEAM PLAYBOOK RUN / PASS CONCEPTS (match EXACT concept name and set concept_source='playbook' when our snap matches; otherwise fall back to generic concept terms with concept_source='generic'):"
        ]
        c_lines.extend(_fmt_playbook_item(it) for it in pb_concepts[:80])
        sections.append("\n".join(c_lines))

    if pb_fronts:
        d_lines = [
            "TEAM DEFENSIVE FRONTS / COVERAGES (match EXACT front/coverage name in 'concept' with concept_source='playbook' on our defensive snaps; else fall back to generic defensive terms with concept_source='generic'):"
        ]
        d_lines.extend(_fmt_playbook_item(it) for it in pb_fronts[:60])
        sections.append("\n".join(d_lines))

    custom_formations_raw = str(profile.get("custom_formations") or "").strip()
    if custom_formations_raw:
        formations = [f.strip() for f in custom_formations_raw.replace("\n", ",").split(",") if f.strip()]
        if formations:
            sections.append(
                "PREFERRED FORMATION NAMES (use these exact names in the 'formation' field whenever they match):\n- "
                + ", ".join(formations)
            )

    if roster_list:
        roster_lines = [
            "TEAM ROSTER (cross-check jersey numbers & positions when tagging ball carrier / target):"
        ]
        for r in roster_list[:120]:
            j = str(r.get("jersey_number") or "").strip()
            name = str(r.get("player_name") or "").strip()
            pos = str(r.get("position") or "").strip()
            desc = f"#{j}"
            if name:
                desc += f" {name}"
            if pos:
                desc += f" ({pos})"
            roster_lines.append(f"- {desc}")
        sections.append("\n".join(roster_lines))

    playbook_text = str(profile.get("playbook_text") or "").strip()
    if playbook_text:
        sections.append(
            "TEAM PLAYBOOK & CONCEPT TERMINOLOGY (match play concepts & notes to our exact terminology):\n"
            + playbook_text[:12000]
        )

    existing_files = [f for f in files_list if f.get("stored_path") and Path(f["stored_path"]).is_file()]
    if existing_files:
        file_lines = [
            "ATTACHED PLAYBOOK REFERENCE DOCUMENTS & DIAGRAMS (inspect these attached PDF/image files to match exact formations and concepts):"
        ]
        for f in existing_files:
            label = f.get("label") or f.get("original_name") or "Playbook Attachment"
            file_lines.append(f"- {label} ({f.get('mime_type', 'file')})")
        sections.append("\n".join(file_lines))

    if not sections:
        return ""

    return (
        "\n\n=== TEAM PROFILE & PLAYBOOK CONTEXT ===\n"
        + "\n\n".join(sections)
        + "\n=== END TEAM CONTEXT ==="
    )


def build_compact_playbook_dictionary(
    team_profile: dict[str, Any] | None = None,
    roster: list[dict[str, Any]] | None = None,
    playbook_items: list[dict[str, Any]] | None = None,
    game_context: dict[str, Any] | None = None,
) -> str:
    """Build compact Jersey Identity + phase-gated Playbook Dictionary for Stage 2 (no raw PDFs or 12k text)."""
    from backend.playbook_extractor import parse_playbook_items_from_text

    profile = team_profile or {}
    roster_list = roster or []
    items_list = list(playbook_items or [])

    if not items_list:
        pb_text = str(profile.get("playbook_text") or "").strip()
        if pb_text:
            items_list = parse_playbook_items_from_text(pb_text)

    custom_formations_raw = str(profile.get("custom_formations") or "").strip()
    if custom_formations_raw:
        existing_off_forms = {
            str(it.get("name") or "").strip().lower()
            for it in items_list
            if str(it.get("category") or "").lower() == "formation"
            and str(it.get("phase") or "Offense").lower().startswith("off")
        }
        for tok in custom_formations_raw.replace("\n", ",").split(","):
            nm = tok.strip()
            if nm and nm.lower() not in existing_off_forms:
                items_list.append(
                    {
                        "category": "formation",
                        "name": nm,
                        "phase": "Offense",
                        "aliases": "",
                        "personnel": "",
                        "play_family": "",
                        "alignment_description": "",
                    }
                )
                existing_off_forms.add(nm.lower())

    sections: list[str] = [build_stage2_unit_and_dd_rules(team_profile, game_context)]

    def _row(it: dict[str, Any]) -> str:
        nm = str(it.get("name") or "").strip()[:48]
        cat = str(it.get("category") or "formation").strip().lower()
        pers = str(it.get("personnel") or "").strip()[:16] or "-"
        fam = str(it.get("play_family") or "").strip()[:16] or "-"
        als = str(it.get("aliases") or "").strip()[:48] or "-"
        cue = str(it.get("alignment_description") or "").strip()[:90] or "-"
        return f"{nm} | {cat} | {pers} | {fam} | {als} | {cue}"

    off_items = [
        it for it in items_list
        if str(it.get("phase") or "Offense").strip().lower().startswith("off")
    ]
    def_items = [
        it for it in items_list
        if str(it.get("phase") or "").strip().lower().startswith("def")
    ]
    st_items = [
        it for it in items_list
        if str(it.get("phase") or "").strip().lower().startswith(("spec", "st"))
    ]

    if off_items:
        lines = [
            "PLAYBOOK OFFENSE TABLE (only match when phase=\"Offense\"; Name | Cat | Pers | Family | Aliases | Visual Cue):"
        ]
        lines.extend(_row(it) for it in off_items[:40])
        sections.append("\n".join(lines))

    if def_items:
        lines = [
            "PLAYBOOK DEFENSE TABLE (only match when phase=\"Defense\"; Name | Cat | Pers | Family | Aliases | Visual Cue):"
        ]
        lines.extend(_row(it) for it in def_items[:40])
        sections.append("\n".join(lines))

    if st_items:
        lines = [
            "PLAYBOOK SPECIAL TEAMS TABLE (only match when phase=\"Special Teams\"; Name | Cat | Pers | Family | Aliases | Visual Cue):"
        ]
        lines.extend(_row(it) for it in st_items[:20])
        sections.append("\n".join(lines))

    if roster_list:
        r_tokens: list[str] = []
        for r in roster_list[:80]:
            j = str(r.get("jersey_number") or "").replace("#", "").strip()
            pos = str(r.get("position") or "").strip().upper()
            nm = str(r.get("player_name") or "").strip().split(" ")[0][:14]
            if j:
                r_tokens.append(f"#{j} {nm}({pos})" if pos and nm else f"#{j} {nm or pos}".strip())
        if r_tokens:
            sections.append("ROSTER: " + ", ".join(r_tokens))

    if off_items or def_items or st_items:
        sections.append(
            "ANTI-HALLUCINATION RULE: Match playbook names STRICTLY within the table matching the clip's resolved `phase` "
            "(never tag Defense plays with Offense items or vice versa). Set `formation_source`/`concept_source` to \"playbook\" "
            "ONLY on an exact listed match; otherwise use a generic term (or \"\") with source=\"generic\"."
        )

    return "\n\n".join(sections)


def build_play_extraction_prompt(
    team_profile: dict[str, Any] | None = None,
    roster: list[dict[str, Any]] | None = None,
    playbook_files: list[dict[str, Any]] | None = None,
    playbook_items: list[dict[str, Any]] | None = None,
    game_context: dict[str, Any] | None = None,
) -> str:
    """Return full Gemini play extraction prompt including any configured team/playbook context."""
    ctx = build_team_playbook_context(team_profile, roster, playbook_files, playbook_items, game_context)
    return PLAY_EXTRACTION_PROMPT + ctx


def build_gemini_generation_config(
    thinking_level: str = DEFAULT_GEMINI_THINKING_LEVEL,
    response_schema: Any = None,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    model_name: str = "",
) -> Any:
    """Build a Gemini 3.x / 2.5-compatible GenerateContentConfig with compact structured JSON output.

    - Enforces response_mime_type="application/json" and strict Pydantic response_schema when supplied.
    - Sets max_output_tokens safely (default 4096) to avoid output truncation on dense segments.
    - Omits deprecated sampling parameters (temperature, top_p, top_k,
      frequency_penalty, presence_penalty, candidate_count).
    - Uses thinking_level ('minimal', 'low', 'medium', 'high') for Gemini 3.x, and maps it to
      thinking_budget for Gemini 2.5 models (e.g. models/gemini-2.5-pro) to avoid 400 INVALID_ARGUMENT.
    """
    from google.genai import types

    level = str(thinking_level or DEFAULT_GEMINI_THINKING_LEVEL).strip().lower()
    if level not in VALID_THINKING_LEVELS:
        level = DEFAULT_GEMINI_THINKING_LEVEL

    if "2.5" in str(model_name or "").lower():
        budget = {"minimal": 1024, "low": 1024, "medium": 2048, "high": 4096}.get(level, 2048)
        thinking_cfg = types.ThinkingConfig(thinking_budget=budget)
    else:
        thinking_cfg = types.ThinkingConfig(thinking_level=level)

    kwargs: dict[str, Any] = {
        "response_mime_type": "application/json",
        "max_output_tokens": max(1024, int(max_output_tokens or DEFAULT_MAX_OUTPUT_TOKENS)),
        "thinking_config": thinking_cfg,
    }
    if response_schema is not None:
        kwargs["response_schema"] = response_schema
    return types.GenerateContentConfig(**kwargs)


def normalize_video_processing_mode(val: Any) -> str:
    """Normalize VIDEO_PROCESSING_MODE to 'static', 'agentic', or 'auto' (defaulting safely to 'static')."""
    mode = str(val or DEFAULT_VIDEO_PROCESSING_MODE).strip().lower()
    return mode if mode in VALID_VIDEO_PROCESSING_MODES else DEFAULT_VIDEO_PROCESSING_MODE


def normalize_staged_tag_mode(val: Any) -> str:
    """Normalize STAGED_TAG_MODE to one of baseline | hybrid | hybrid_pro | hybrid_pro_batch."""
    mode = str(val or DEFAULT_STAGED_TAG_MODE).strip().lower()
    return mode if mode in VALID_STAGED_TAG_MODES else DEFAULT_STAGED_TAG_MODE


def normalize_interactions_model(model_name: str) -> str:
    """Strip optional 'models/' prefix for the Interactions API (e.g. 'models/gemini-3.8-flash' -> 'gemini-3.8-flash')."""
    name = str(model_name or DEFAULT_GEMINI_ANALYSIS_MODEL).strip()
    return name[7:] if name.startswith("models/") else name


def build_interactions_video_input(
    uri: str = "",
    mime_type: str = "video/mp4",
    processing_mode: str = DEFAULT_VIDEO_PROCESSING_MODE,
    data_b64: str | None = None,
) -> dict[str, Any]:
    """Build a video input item for client.interactions.create(...) without content_layers."""
    mode = normalize_video_processing_mode(processing_mode)
    item: dict[str, Any] = {
        "type": "video",
        "mime_type": mime_type or "video/mp4",
        "processing": mode,
    }
    if uri:
        item["uri"] = uri
    elif data_b64:
        item["data"] = data_b64
    else:
        raise ValueError("Interactions video input requires either a Files API uri or base64 data.")
    return item


def build_interactions_request_kwargs(
    model_name: str,
    input_items: list[dict[str, Any]],
    *,
    thinking_level: str = DEFAULT_GEMINI_THINKING_LEVEL,
    response_schema: Any = None,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    timeout_sec: float | None = None,
) -> dict[str, Any]:
    """Build Gemini 3.x-compatible kwargs for client.interactions.create(...).

    - Omits deprecated sampling parameters (temperature, top_p, top_k,
      frequency_penalty, presence_penalty, candidate_count).
    - Uses thinking_level inside generation_config (no thinking_budget).
    - Enforces JSON schema output via response_format when supplied.
    """
    level = str(thinking_level or DEFAULT_GEMINI_THINKING_LEVEL).strip().lower()
    if level not in VALID_THINKING_LEVELS:
        level = DEFAULT_GEMINI_THINKING_LEVEL

    kwargs: dict[str, Any] = {
        "model": normalize_interactions_model(model_name),
        "input": input_items,
        "generation_config": {
            "thinking_level": level,
            "max_output_tokens": max(1024, int(max_output_tokens or DEFAULT_MAX_OUTPUT_TOKENS)),
        },
    }
    if response_schema is not None:
        json_schema = TypeAdapter(response_schema).json_schema()
        kwargs["response_format"] = {
            "type": "text",
            "mime_type": "application/json",
            "schema": json_schema,
        }
    if timeout_sec is not None and timeout_sec > 0:
        kwargs["timeout"] = float(timeout_sec)
    return kwargs


def extract_interaction_output_text(interaction: Any) -> str:
    """Extract text output from an Interactions API response object."""
    out = getattr(interaction, "output_text", None)
    if isinstance(out, str) and out:
        return out
    steps = getattr(interaction, "steps", None) or []
    parts: list[str] = []
    for step in steps:
        content = getattr(step, "content", None)
        if isinstance(content, list):
            for c in content:
                txt = getattr(c, "text", None)
                if isinstance(txt, str) and txt:
                    parts.append(txt)
        else:
            txt = getattr(step, "text", None)
            if isinstance(txt, str) and txt:
                parts.append(txt)
    return "".join(parts)


def extract_usage_tokens(resp: Any) -> dict[str, int | None]:
    """Extract token usage counts from either Interaction.usage or generate_content usage_metadata."""
    if resp is None:
        return {"total_tokens": None, "input_tokens": None, "output_tokens": None, "thought_tokens": None}

    def _as_int(obj: Any, attr: str) -> int | None:
        val = getattr(obj, attr, None)
        if val is None and isinstance(obj, dict):
            val = obj.get(attr)
        try:
            return int(val) if val is not None else None
        except (TypeError, ValueError):
            return None

    usage = getattr(resp, "usage", None)
    if usage is not None:
        return {
            "total_tokens": _as_int(usage, "total_tokens"),
            "input_tokens": _as_int(usage, "total_input_tokens"),
            "output_tokens": _as_int(usage, "total_output_tokens"),
            "thought_tokens": _as_int(usage, "total_thought_tokens"),
        }

    meta = getattr(resp, "usage_metadata", None)
    if meta is not None:
        return {
            "total_tokens": _as_int(meta, "total_token_count"),
            "input_tokens": _as_int(meta, "prompt_token_count"),
            "output_tokens": _as_int(meta, "candidates_token_count"),
            "thought_tokens": _as_int(meta, "thoughts_token_count"),
        }

    return {"total_tokens": None, "input_tokens": None, "output_tokens": None, "thought_tokens": None}


def format_token_usage_log(usage: dict[str, int | None]) -> str:
    """Format extracted token counts cleanly for A/B comparison logs."""
    total = usage.get("total_tokens")
    if total is None:
        return "total_tokens=n/a"
    details: list[str] = []
    if usage.get("input_tokens") is not None:
        details.append(f"in={usage['input_tokens']}")
    if usage.get("output_tokens") is not None:
        details.append(f"out={usage['output_tokens']}")
    if usage.get("thought_tokens") is not None:
        details.append(f"thought={usage['thought_tokens']}")
    suffix = f" ({', '.join(details)})" if details else ""
    return f"total_tokens={total}{suffix}"


def _build_interactions_playbook_inputs(
    playbook_files: list[dict[str, Any]],
    *,
    uploader: Callable[..., dict[str, Any]],
    wait_fn: Callable[[str], dict[str, Any]],
    uploaded_remotes: list[str],
    sleep_fn: Callable[[float], None],
    on_retry: Callable[[int, int, float, Exception], None] | None = None,
    log_prefix: str = "Stage 2",
) -> list[dict[str, Any]]:
    """Convert playbook PDFs/images into Interactions API document/image input dicts."""
    items: list[dict[str, Any]] = []
    for pf in playbook_files or []:
        p_path = Path(pf.get("stored_path") or "")
        mime = str(pf.get("mime_type") or "")
        if not p_path.is_file() or not mime:
            continue
        item_type = "image" if mime.startswith("image/") else "document"
        size = p_path.stat().st_size
        if size <= INLINE_PLAYBOOK_MAX_BYTES:
            items.append(
                {
                    "type": item_type,
                    "data": base64.b64encode(p_path.read_bytes()).decode("ascii"),
                    "mime_type": mime,
                }
            )
        else:
            logger.info("%s: uploading playbook file %s (%.2f MB)", log_prefix, p_path.name, size / (1024 * 1024))
            up_pb = call_with_rate_limit_backoff(
                lambda p=p_path, m=mime, n=(pf.get("original_name") or p_path.name): uploader(
                    p,
                    display_name=n,
                    mime_type=m,
                ),
                sleep_fn=sleep_fn,
                on_retry=on_retry,
            )
            pb_name = up_pb["name"]
            uploaded_remotes.append(pb_name)
            pb_active = wait_fn(pb_name)
            pb_uri = pb_active.get("uri") or up_pb.get("uri", "")
            if pb_uri:
                items.append({"type": item_type, "uri": pb_uri, "mime_type": mime})
    return items


def is_rate_limit_error(exc: Exception) -> bool:
    """Return True if an exception represents an HTTP 429 / RESOURCE_EXHAUSTED rate limit."""
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if val == 429 or str(val) == "429":
            return True
    resp = getattr(exc, "response", None)
    if resp is not None and getattr(resp, "status_code", None) == 429:
        return True
    msg = str(exc).upper()
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg or "RATE LIMIT" in msg


def is_project_billing_or_spending_cap_error(exc: Exception) -> bool:
    """Return True when Gemini reports a project-wide billing/spending cap or quota exhaustion."""
    upper = str(exc).upper()
    is_quota_code = is_rate_limit_error(exc) or any(
        tok in upper for tok in ("429", "RESOURCE_EXHAUSTED", "403")
    )
    if not is_quota_code:
        return False
    return any(
        tok in upper
        for tok in (
            "SPENDING CAP",
            "EXCEEDED ITS SPENDING",
            "YOUR PROJECT HAS EXCEEDED",
            "CHECK YOUR PLAN AND BILLING",
            "BILLING ACCOUNT",
            "PROJECT QUOTA EXCEEDED",
            "EXCEEDED YOUR CURRENT QUOTA",
        )
    )


def is_daily_quota_exhausted_error(exc: Exception) -> bool:
    """Return True when a 429 error indicates daily quota exhaustion rather than a transient RPM spike."""
    if isinstance(exc, DailyQuotaExhaustedError) or is_project_billing_or_spending_cap_error(exc):
        return True
    msg = str(exc)
    upper = msg.upper()
    if any(
        tok in upper
        for tok in (
            "REQUESTS PER DAY",
            "GENERATEREQUESTSPERDAY",
            "PERDAY",
            "DAILY QUOTA",
        )
    ):
        return True
    if is_rate_limit_error(exc) and re.search(r"retry\s+in\s+\d+\s*h", msg, re.IGNORECASE):
        return True
    return False


def is_model_unavailable_error(exc: Exception) -> bool:
    """Return True when Gemini reports a model is 404 / not found / deprecated."""
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if val == 404 or str(val) == "404":
            return True
    resp = getattr(exc, "response", None)
    if resp is not None and getattr(resp, "status_code", None) == 404:
        return True
    upper = str(exc).upper()
    return any(
        tok in upper
        for tok in (
            "404 NOT_FOUND",
            "IS NOT FOUND FOR API VERSION",
            "MODEL NOT FOUND",
            "NOT SUPPORTED FOR GENERATECONTENT",
            "NO LONGER AVAILABLE",
            "HAS BEEN DEPRECATED",
        )
    )


def extract_daily_quota_cooldown_sec(exc: Exception, default_sec: float = 3600.0) -> float:
    """Parse hours/minutes/seconds retry delay from a daily 429 message for model cooldown."""
    msg = str(exc)
    m = re.search(
        r"retry\s+in\s+(?:(\d+)\s*h)?\s*(?:(\d+)\s*m(?!s))?\s*(?:(\d+(?:\.\d+)?)\s*s)?",
        msg,
        re.IGNORECASE,
    )
    if m and any(m.groups()):
        hrs = int(m.group(1) or 0)
        mins = int(m.group(2) or 0)
        secs = float(m.group(3) or 0.0)
        total = hrs * 3600.0 + mins * 60.0 + secs
        if total >= 60.0:
            return min(86400.0, total)
    return float(default_sec)


def is_retryable_stage2_error(exc: Exception) -> bool:
    """Return True for transient Stage 2 errors (timeout, 429, 503, JSON parse errors)."""
    if is_daily_quota_exhausted_error(exc) or is_model_unavailable_error(exc):
        return False
    if isinstance(exc, (TimeoutError, FuturesTimeoutError, httpx.TimeoutException, json.JSONDecodeError)):
        return True
    if is_rate_limit_error(exc):
        return True
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if val in (503, 502, 504, 429) or str(val) in ("503", "502", "504", "429"):
            return True
    resp = getattr(exc, "response", None)
    if resp is not None and getattr(resp, "status_code", None) in (503, 502, 504, 429):
        return True
    msg = str(exc).upper()
    return any(
        tok in msg
        for tok in ("TIMEOUT", "TIMED OUT", "503", "UNAVAILABLE", "OVERLOADED", "JSONDECODE", "EXPECTING ','", "EXPECTING VALUE")
    )


def _run_with_hard_timeout(fn: Callable[[], Any], timeout_sec: float, label: str = "operation") -> Any:
    """Run fn() in a worker thread with a hard wall-clock timeout without blocking on stuck threads."""
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    try:
        return future.result(timeout=timeout_sec)
    except FuturesTimeoutError as exc:
        future.cancel()
        raise TimeoutError(f"{label} exceeded hard timeout of {timeout_sec:.0f}s") from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


DEFAULT_HEARTBEAT_INTERVAL_SEC = 15.0


class _HeartbeatLogger:
    """Daemon thread emitting periodic info logs (stage, segment/batch label, elapsed seconds)."""

    def __init__(
        self,
        label: str,
        *,
        stage: str = "",
        item_label: str = "",
        interval_sec: float = DEFAULT_HEARTBEAT_INTERVAL_SEC,
        on_tick: Callable[[float], None] | None = None,
    ) -> None:
        self._label = label
        self._stage = stage
        self._item_label = item_label
        self._interval = max(0.05, float(interval_sec))
        self._on_tick = on_tick
        self._stop = threading.Event()
        self._t0 = 0.0
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            elapsed = time.monotonic() - self._t0
            logger.info(
                "[heartbeat] %s (stage=%s, item=%s, elapsed=%.1fs)",
                self._label,
                self._stage or "-",
                self._item_label or "-",
                elapsed,
            )
            if self._on_tick is not None:
                try:
                    self._on_tick(elapsed)
                except Exception:
                    pass

    def __enter__(self) -> "_HeartbeatLogger":
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


def _sleep_with_cancel(
    seconds: float,
    sleep_fn: Callable[[float], None],
    tracker: Any = None,
) -> None:
    """Sleep while checking tracker.is_cancelled() so Cancel / Stop Job aborts pacing immediately."""
    if seconds <= 0:
        return
    if tracker is None or sleep_fn is not time.sleep:
        if tracker is not None and hasattr(tracker, "is_cancelled") and tracker.is_cancelled():
            raise _JobCancelledError("Job cancelled by user.")
        sleep_fn(seconds)
        return
    remaining = float(seconds)
    while remaining > 0:
        if hasattr(tracker, "is_cancelled") and tracker.is_cancelled():
            raise _JobCancelledError("Job cancelled by user.")
        chunk = min(0.5, remaining)
        sleep_fn(chunk)
        remaining -= chunk


def extract_retry_after_sec(exc: Exception) -> float | None:
    """Extract Retry-After hint (in seconds) from HTTP headers or error text if present."""
    resp = getattr(exc, "response", None)
    if resp is not None:
        hdrs = getattr(resp, "headers", None) or {}
        raw_hdr = hdrs.get("retry-after") or hdrs.get("Retry-After")
        if raw_hdr:
            try:
                return max(1.0, min(120.0, float(raw_hdr)))
            except (TypeError, ValueError):
                pass
    m = re.search(r"retry\s+(?:in|after)\s+(\d+(?:\.\d+)?)\s*s", str(exc), re.IGNORECASE)
    if m:
        try:
            return max(1.0, min(120.0, float(m.group(1))))
        except (TypeError, ValueError):
            pass
    return None


def call_with_rate_limit_backoff(
    fn: Callable[[], Any],
    *,
    max_attempts: int = 4,
    base_delay_sec: float = 4.0,
    max_delay_sec: float = 45.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    on_retry: Callable[[int, int, float, Exception], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> Any:
    """Execute fn() with brief exponential backoff when Gemini returns transient 429 rate-limit errors."""
    attempt = 0
    while True:
        if cancel_check and cancel_check():
            raise _JobCancelledError("Job cancelled by user.")
        attempt += 1
        try:
            return fn()
        except _JobCancelledError:
            raise
        except Exception as exc:
            if not is_rate_limit_error(exc):
                raise
            if is_daily_quota_exhausted_error(exc):
                raise DailyQuotaExhaustedError(
                    f"Gemini API daily quota exhausted (429): {exc}"
                ) from exc
            if attempt >= max_attempts:
                raise RuntimeError(
                    f"Gemini API rate-limited (429) after {max_attempts} attempts: {exc}. "
                    f"Tip: set GEMINI_MODEL={FALLBACK_GEMINI_MODEL} in .env to fall back to the higher-quota Flash-Lite model."
                ) from exc
            if cancel_check and cancel_check():
                raise _JobCancelledError("Job cancelled by user.")
            hint = extract_retry_after_sec(exc)
            wait_sec = hint if hint is not None else min(max_delay_sec, base_delay_sec * (2 ** (attempt - 1)))
            if on_retry:
                on_retry(attempt, max_attempts, wait_sec, exc)
            sleep_fn(wait_sec)


def analyze_segment_with_gemini(
    segment: ProxySegment,
    api_key: str,
    model_name: str,
    prompt: str | None = None,
    playbook_files: list[dict[str, Any]] | None = None,
    thinking_level: str = DEFAULT_GEMINI_THINKING_LEVEL,
    uploader: Callable[..., dict[str, Any]] = resumable_upload_to_gemini_files,
    waiter: Callable[..., dict[str, Any]] = wait_for_gemini_file_active,
    remote_deleter: Callable[..., None] = delete_gemini_file,
    generator: Callable[..., str] | None = None,
    on_retry: Callable[[int, int, float, Exception], None] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[dict[str, Any]]:
    """Upload one 5-min proxy segment via resumable API, attach playbook PDFs/images, extract plays, and delete remote files."""
    active_prompt = prompt or PLAY_EXTRACTION_PROMPT
    uploaded = call_with_rate_limit_backoff(
        lambda: uploader(
            segment.path,
            api_key=api_key,
            display_name=f"filmroom_seg_{segment.index:03d}.mp4",
            mime_type="video/mp4",
        ),
        sleep_fn=sleep_fn,
        on_retry=on_retry,
    )
    file_name = uploaded["name"]
    file_uri = uploaded.get("uri", "")
    uploaded_playbook_remotes: list[str] = []

    try:
        active_meta = waiter(file_name, api_key=api_key)
        file_uri = active_meta.get("uri") or file_uri

        if generator is not None:
            raw_text = call_with_rate_limit_backoff(
                lambda: generator(file_uri, model_name, api_key, active_prompt, playbook_files or []),
                sleep_fn=sleep_fn,
                on_retry=on_retry,
            )
        else:
            from google import genai
            from google.genai import types

            contents: list[Any] = [
                types.Part.from_uri(file_uri=file_uri, mime_type="video/mp4"),
            ]

            # Attach uploaded playbook PDFs and diagram images as multimodal reference parts
            for pf in playbook_files or []:
                p_path = Path(pf.get("stored_path") or "")
                mime = str(pf.get("mime_type") or "")
                if not p_path.is_file() or not mime:
                    continue
                size = p_path.stat().st_size
                if size <= INLINE_PLAYBOOK_MAX_BYTES:
                    contents.append(types.Part.from_bytes(data=p_path.read_bytes(), mime_type=mime))
                else:
                    up_pb = uploader(
                        p_path,
                        api_key=api_key,
                        display_name=pf.get("original_name") or p_path.name,
                        mime_type=mime,
                    )
                    pb_name = up_pb["name"]
                    uploaded_playbook_remotes.append(pb_name)
                    pb_active = waiter(pb_name, api_key=api_key)
                    pb_uri = pb_active.get("uri") or up_pb.get("uri", "")
                    if pb_uri:
                        contents.append(types.Part.from_uri(file_uri=pb_uri, mime_type=mime))

            contents.append(active_prompt)

            genai_client = genai.Client(api_key=api_key)
            gen_config = build_gemini_generation_config(
                thinking_level=thinking_level,
                response_schema=PlayExtractionResponseSchema,
            )
            response = call_with_rate_limit_backoff(
                lambda: genai_client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=gen_config,
                ),
                sleep_fn=sleep_fn,
                on_retry=on_retry,
            )
            raw_text = response.text or '{"plays":[]}'

        return parse_gemini_plays_json(raw_text, offset_sec=segment.start_offset_sec)
    finally:
        remote_deleter(file_name, api_key=api_key)
        for pb_remote in uploaded_playbook_remotes:
            remote_deleter(pb_remote, api_key=api_key)


def build_clip_analysis_prompt(
    team_profile: dict[str, Any] | None = None,
    roster: list[dict[str, Any]] | None = None,
    playbook_files: list[dict[str, Any]] | None = None,
    playbook_items: list[dict[str, Any]] | None = None,
    game_context: dict[str, Any] | None = None,
) -> str:
    """Return Stage 2 single-clip Gemini analysis prompt with compact jersey+playbook dictionary (no raw PDFs/12k text)."""
    _ = playbook_files
    compact_ctx = build_compact_playbook_dictionary(team_profile, roster, playbook_items, game_context)
    return compact_ctx + "\n\n" + CLIP_ANALYSIS_PROMPT


def parse_clip_analysis_json(
    raw_text: str,
    start_sec: float,
    end_sec: float,
    playbook_items: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Parse Stage 2 single-clip Gemini JSON response defensively into a normalized play tag dict."""
    text = strip_markdown_fences(raw_text)

    parsed: Any = {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        repaired = _repair_json_fragment(text)
        try:
            parsed = json.loads(repaired)
        except json.JSONDecodeError:
            s_obj = repaired.find("{")
            e_obj = repaired.rfind("}")
            if s_obj != -1 and e_obj != -1 and e_obj > s_obj:
                parsed = json.loads(repaired[s_obj : e_obj + 1])

    raw_play: dict[str, Any] = {}
    if isinstance(parsed, dict):
        if isinstance(parsed.get("play"), dict):
            raw_play = dict(parsed["play"])
        elif isinstance(parsed.get("plays"), list) and parsed["plays"] and isinstance(parsed["plays"][0], dict):
            raw_play = dict(parsed["plays"][0])
        else:
            raw_play = dict(parsed)
    elif isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
        raw_play = dict(parsed[0])

    # Preserve exact sliced clip boundaries from Stage 1
    raw_play["start_sec"] = start_sec
    raw_play["end_sec"] = end_sec
    norm = normalize_play_record(raw_play, offset_sec=0.0, playbook_items=playbook_items)
    if norm is None:
        return {
            "start_sec": round(start_sec, 2),
            "end_sec": round(end_sec, 2),
            "status": "ai_suggested",
        }
    return norm


def segment_video_with_gemini(
    segment: ProxySegment,
    api_key: str,
    model_name: str = DEFAULT_GEMINI_SEGMENTATION_MODEL,
    prompt: str | None = None,
    thinking_level: str = DEFAULT_GEMINI_SEGMENTATION_THINKING_LEVEL,
    video_processing_mode: str = DEFAULT_VIDEO_PROCESSING_MODE,
    uploader: Callable[..., dict[str, Any]] = resumable_upload_to_gemini_files,
    waiter: Callable[..., dict[str, Any]] = wait_for_gemini_file_active,
    remote_deleter: Callable[..., None] = delete_gemini_file,
    generator: Callable[..., str] | None = None,
    on_retry: Callable[[int, int, float, Exception], None] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    cancel_check: Callable[[], bool] | None = None,
    usage_out: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Stage 1: Upload one proxy segment and detect play start/end timestamps with compact structured JSON."""
    import inspect

    mode = normalize_video_processing_mode(video_processing_mode)
    if cancel_check and cancel_check():
        raise _JobCancelledError("Job cancelled by user before Stage 1 upload.")

    active_prompt = prompt or PLAY_SEGMENTATION_PROMPT
    t_up = time.monotonic()
    logger.info(
        "Stage 1 segment #%d (%s): uploading to Gemini Files API (model=%s, processing=%s)...",
        segment.index,
        Path(segment.path).name,
        model_name,
        mode,
    )
    uploaded = call_with_rate_limit_backoff(
        lambda: uploader(
            segment.path,
            api_key=api_key,
            display_name=f"filmroom_seg_{segment.index:03d}.mp4",
            mime_type="video/mp4",
        ),
        sleep_fn=sleep_fn,
        on_retry=on_retry,
    )
    file_name = uploaded["name"]
    file_uri = uploaded.get("uri", "")
    logger.info(
        "Stage 1 segment #%d: upload complete (%s) in %.2fs",
        segment.index,
        file_name,
        time.monotonic() - t_up,
    )

    waiter_params = inspect.signature(waiter).parameters
    waiter_has_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in waiter_params.values())
    w_kwargs: dict[str, Any] = {}
    if "timeout_sec" in waiter_params or waiter_has_kw:
        w_kwargs["timeout_sec"] = STAGE1_FILE_ACTIVE_TIMEOUT_SEC
    if cancel_check is not None and ("cancel_check" in waiter_params or waiter_has_kw):
        w_kwargs["cancel_check"] = cancel_check

    try:
        if cancel_check and cancel_check():
            raise _JobCancelledError("Job cancelled by user before Stage 1 ACTIVE polling.")
        t_poll = time.monotonic()
        active_meta = waiter(file_name, api_key=api_key, **w_kwargs)
        file_uri = active_meta.get("uri") or file_uri
        logger.info(
            "Stage 1 segment #%d: remote file %s ACTIVE in %.2fs",
            segment.index,
            file_name,
            time.monotonic() - t_poll,
        )

        if cancel_check and cancel_check():
            raise _JobCancelledError("Job cancelled by user before Stage 1 inference.")

        t_gen = time.monotonic()
        usage_info: dict[str, int | None] = {
            "total_tokens": None,
            "input_tokens": None,
            "output_tokens": None,
            "thought_tokens": None,
        }
        if generator is not None:
            raw_text = call_with_rate_limit_backoff(
                lambda: generator(file_uri, model_name, api_key, active_prompt, thinking_level),
                sleep_fn=sleep_fn,
                on_retry=on_retry,
            )
        elif mode in ("agentic", "auto"):
            from google import genai
            from google.genai import types

            video_item = build_interactions_video_input(
                uri=file_uri,
                mime_type="video/mp4",
                processing_mode=mode,
            )
            input_items = [
                video_item,
                {"type": "text", "text": active_prompt},
            ]
            req_kwargs = build_interactions_request_kwargs(
                model_name,
                input_items,
                thinking_level=thinking_level,
                response_schema=SegmentationResponseSchema,
                timeout_sec=STAGE1_GENERATE_TIMEOUT_SEC,
            )
            http_opts = types.HttpOptions(timeout=STAGE1_GENERATE_TIMEOUT_SEC * 1000)
            genai_client = genai.Client(api_key=api_key, http_options=http_opts)
            logger.info(
                "Stage 1 segment #%d: calling interactions.create (model=%s, processing=%s, thinking=%s, timeout=%ds)",
                segment.index,
                req_kwargs["model"],
                mode,
                thinking_level,
                STAGE1_GENERATE_TIMEOUT_SEC,
            )
            interaction = call_with_rate_limit_backoff(
                lambda: _run_with_hard_timeout(
                    lambda: genai_client.interactions.create(**req_kwargs),
                    timeout_sec=STAGE1_GENERATE_TIMEOUT_SEC,
                    label=f"Stage 1 segment #{segment.index} interactions.create ({mode})",
                ),
                sleep_fn=sleep_fn,
                on_retry=on_retry,
            )
            usage_info = extract_usage_tokens(interaction)
            raw_text = extract_interaction_output_text(interaction) or '{"plays":[]}'
        else:
            from google import genai
            from google.genai import types

            contents: list[Any] = [
                types.Part.from_uri(file_uri=file_uri, mime_type="video/mp4"),
                active_prompt,
            ]
            http_opts = types.HttpOptions(timeout=STAGE1_GENERATE_TIMEOUT_SEC * 1000)
            genai_client = genai.Client(api_key=api_key, http_options=http_opts)
            gen_config = build_gemini_generation_config(
                thinking_level=thinking_level,
                response_schema=SegmentationResponseSchema,
            )
            response = call_with_rate_limit_backoff(
                lambda: _run_with_hard_timeout(
                    lambda: genai_client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=gen_config,
                    ),
                    timeout_sec=STAGE1_GENERATE_TIMEOUT_SEC,
                    label=f"Stage 1 segment #{segment.index} generate_content",
                ),
                sleep_fn=sleep_fn,
                on_retry=on_retry,
            )
            usage_info = extract_usage_tokens(response)
            raw_text = response.text or '{"plays":[]}'

        if usage_out is not None:
            usage_out.update(usage_info)
        logger.info(
            "Stage 1 segment #%d finished in %.2fs (model=%s, processing=%s, %s, %d chars)",
            segment.index,
            time.monotonic() - t_gen,
            model_name,
            mode,
            format_token_usage_log(usage_info),
            len(raw_text),
        )
        return parse_stage1_segmentation_json(raw_text, offset_sec=segment.start_offset_sec)
    finally:
        remote_deleter(file_name, api_key=api_key)


def analyze_clip_with_gemini(
    clip_path: Path,
    start_sec: float,
    end_sec: float,
    api_key: str,
    model_name: str = DEFAULT_GEMINI_ANALYSIS_MODEL,
    prompt: str | None = None,
    playbook_files: list[dict[str, Any]] | None = None,
    playbook_items: list[dict[str, Any]] | None = None,
    thinking_level: str = DEFAULT_GEMINI_ANALYSIS_THINKING_LEVEL,
    video_processing_mode: str = DEFAULT_VIDEO_PROCESSING_MODE,
    video_fps: float = STAGE2_BATCH_VIDEO_FPS,
    uploader: Callable[..., dict[str, Any]] = resumable_upload_to_gemini_files,
    waiter: Callable[..., dict[str, Any]] = wait_for_gemini_file_active,
    remote_deleter: Callable[..., None] = delete_gemini_file,
    generator: Callable[..., str] | None = None,
    on_retry: Callable[[int, int, float, Exception], None] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    usage_out: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stage 2: Run detailed play & stat analysis on a single sliced play clip at explicit fps (no raw playbook PDFs)."""
    _ = playbook_files  # raw PDFs/images are never re-attached on Stage 2 calls
    mode = normalize_video_processing_mode(video_processing_mode)
    active_prompt = prompt or CLIP_ANALYSIS_PROMPT
    path = Path(clip_path)
    if not path.is_file():
        raise FileNotFoundError(f"Sliced play clip not found on disk: {path}")

    uploaded_remotes: list[str] = []
    t_gen = time.monotonic()
    usage_info: dict[str, int | None] = {
        "total_tokens": None,
        "input_tokens": None,
        "output_tokens": None,
        "thought_tokens": None,
    }
    try:
        if generator is not None:
            raw_text = call_with_rate_limit_backoff(
                lambda: generator(path, model_name, api_key, active_prompt, [], thinking_level),
                sleep_fn=sleep_fn,
                on_retry=on_retry,
            )
        elif mode in ("agentic", "auto"):
            from google import genai
            from google.genai import types

            up_clip = call_with_rate_limit_backoff(
                lambda: uploader(
                    path,
                    api_key=api_key,
                    display_name=path.name,
                    mime_type="video/mp4",
                ),
                sleep_fn=sleep_fn,
                on_retry=on_retry,
            )
            c_name = up_clip["name"]
            uploaded_remotes.append(c_name)
            c_meta = waiter(c_name, api_key=api_key)
            c_uri = c_meta.get("uri") or up_clip.get("uri", "")
            input_items: list[dict[str, Any]] = [
                build_interactions_video_input(uri=c_uri, mime_type="video/mp4", processing_mode=mode),
                {"type": "text", "text": active_prompt},
            ]

            http_opts = types.HttpOptions(timeout=STAGE2_AGENTIC_GENERATE_TIMEOUT_SEC * 1000)
            genai_client = genai.Client(api_key=api_key, http_options=http_opts)
            req_kwargs = build_interactions_request_kwargs(
                model_name,
                input_items,
                thinking_level=thinking_level,
                response_schema=SingleClipResponseSchema,
                max_output_tokens=STAGE2_MAX_OUTPUT_TOKENS,
                timeout_sec=STAGE2_AGENTIC_GENERATE_TIMEOUT_SEC,
            )
            interaction = call_with_rate_limit_backoff(
                lambda: _run_with_hard_timeout(
                    lambda: genai_client.interactions.create(**req_kwargs),
                    timeout_sec=STAGE2_AGENTIC_GENERATE_TIMEOUT_SEC,
                    label=f"Stage 2 clip interactions.create ({mode})",
                ),
                sleep_fn=sleep_fn,
                on_retry=on_retry,
            )
            usage_info = extract_usage_tokens(interaction)
            raw_text = extract_interaction_output_text(interaction) or '{"play":{}}'
        else:
            from google import genai
            from google.genai import types

            meta = types.VideoMetadata(fps=float(video_fps))
            contents: list[Any] = []
            clip_size = path.stat().st_size
            if clip_size <= INLINE_CLIP_MAX_BYTES:
                contents.append(
                    types.Part(
                        inline_data=types.Blob(data=path.read_bytes(), mime_type="video/mp4"),
                        video_metadata=meta,
                    )
                )
            else:
                up_clip = call_with_rate_limit_backoff(
                    lambda: uploader(
                        path,
                        api_key=api_key,
                        display_name=path.name,
                        mime_type="video/mp4",
                    ),
                    sleep_fn=sleep_fn,
                    on_retry=on_retry,
                )
                c_name = up_clip["name"]
                uploaded_remotes.append(c_name)
                c_meta = waiter(c_name, api_key=api_key)
                c_uri = c_meta.get("uri") or up_clip.get("uri", "")
                contents.append(
                    types.Part(
                        file_data=types.FileData(file_uri=c_uri, mime_type="video/mp4"),
                        video_metadata=meta,
                    )
                )

            contents.append(active_prompt)

            genai_client = genai.Client(api_key=api_key)
            gen_config = build_gemini_generation_config(
                thinking_level=thinking_level,
                response_schema=SingleClipResponseSchema,
                max_output_tokens=STAGE2_MAX_OUTPUT_TOKENS,
                model_name=model_name,
            )
            response = call_with_rate_limit_backoff(
                lambda: genai_client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=gen_config,
                ),
                sleep_fn=sleep_fn,
                on_retry=on_retry,
            )
            usage_info = extract_usage_tokens(response)
            raw_text = response.text or '{"play":{}}'

        if usage_out is not None:
            usage_out.update(usage_info)
        logger.info(
            "Stage 2 clip %s finished in %.2fs (model=%s, processing=%s, fps=%.1f, %s)",
            path.name,
            time.monotonic() - t_gen,
            model_name,
            mode,
            float(video_fps),
            format_token_usage_log(usage_info),
        )
        return parse_clip_analysis_json(
            raw_text, start_sec=start_sec, end_sec=end_sec, playbook_items=playbook_items
        )
    finally:
        for r_name in uploaded_remotes:
            remote_deleter(r_name, api_key=api_key)


def build_batch_clip_analysis_prompt(
    batch_manifest: list[dict[str, Any]],
    team_profile: dict[str, Any] | None = None,
    roster: list[dict[str, Any]] | None = None,
    playbook_files: list[dict[str, Any]] | None = None,
    playbook_items: list[dict[str, Any]] | None = None,
    game_context: dict[str, Any] | None = None,
) -> str:
    """Build Stage 2 multi-part batch prompt (Jersey + compact playbook dictionary first, no raw PDFs/12k text)."""
    _ = playbook_files  # raw PDFs/images are never attached on Stage 2 batches
    windows_lines = []
    for idx, item in enumerate(batch_manifest, start=1):
        c_idx = int(item.get("clip_index") or idx)
        dur = float(item.get("duration_sec") or 0.0)
        windows_lines.append(f"- === CLIP {c_idx} (play_id={item['play_id']}, {dur:.1f}s) ===")
    expected_ids = [int(item["play_id"]) for item in batch_manifest]
    compact_ctx = build_compact_playbook_dictionary(team_profile, roster, playbook_items, game_context)
    return f"""{compact_ctx}

You are an expert American football video coordinator analysing {len(batch_manifest)} separate snap-to-whistle play clip Parts labeled in order above.

CLIPS IN THIS BATCH (return exactly one JSON object per play_id in {expected_ids}):
{chr(10).join(windows_lines)}

Allowed values (output strictly matches response_schema — omit extra prose):
- play_id: exact integer from {expected_ids}
- quarter: "1"|"2"|"3"|"4"|"OT" | phase: "Offense"|"Defense"|"Special Teams"|"Unknown"
- play_type: "Run"|"Pass"|"RPO"|"Screen"|"Special Teams"|"Unknown" (or "Punt"/"Kickoff"/"PAT" when unmistakable)
- direction: "Left"|"Middle"|"Right" | hash: "L"|"M"|"R"
- field_zone: "Backed Up"|"Own Half"|"Midfield"|"Red Zone"|"Goal Line"|""
- result: "Gain"|"Loss"|"Complete"|"Incomplete"|"TD"|"Sack"|"INT"|"Fumble"|"Penalty"
- ai_dd_confidence: "high"|"medium"|"low"|"none" (if "none", down/distance/ai_down/ai_distance must be null)
- formation_source / concept_source: "playbook" only on exact listed playbook match for the resolved phase, else "generic"
- snap_in_sec / whistle_out_sec: seconds from START of that individual clip (optional tightening)
- notes: max 10 words (use "DEAD BALL no snap" if no live play)

{STAGE2_LOCAL_CANDIDATE_RULES}
{STAGE2_SIDELINE_DD_RULES}
{STAGE2_PLAY_TYPE_PROOF_RULES}
{PLAYBOOK_FIRST_RULES}
{COMPACT_JSON_OUTPUT_RULES}""".strip()


def parse_batch_clip_analysis_json(
    raw_text: str,
    batch_plays_by_id: dict[int, dict[str, Any]],
    playbook_items: list[dict[str, Any]] | None = None,
) -> tuple[dict[int, dict[str, Any]], list[int]]:
    """Parse Stage 2 strict JSON array mapped by play_id defensively and return (mapped_by_id, missing_play_ids)."""
    text = strip_markdown_fences(raw_text)

    parsed: Any = []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        repaired = _repair_json_fragment(text)
        try:
            parsed = json.loads(repaired)
        except json.JSONDecodeError:
            salvaged = _salvage_complete_json_objects_from_array(text)
            if salvaged:
                parsed = salvaged
            else:
                s_arr = repaired.find("[")
                e_arr = repaired.rfind("]")
                if s_arr != -1 and e_arr != -1 and e_arr > s_arr:
                    parsed = json.loads(repaired[s_arr : e_arr + 1])
                else:
                    s_obj = repaired.find("{")
                    e_obj = repaired.rfind("}")
                    if s_obj != -1 and e_obj != -1 and e_obj > s_obj:
                        parsed = json.loads(repaired[s_obj : e_obj + 1])

    if isinstance(parsed, dict):
        items = parsed.get("plays") if isinstance(parsed.get("plays"), list) else []
    elif isinstance(parsed, list):
        items = parsed
    else:
        items = []

    mapped: dict[int, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_pid = item.get("play_id")
        try:
            pid = int(raw_pid) if raw_pid is not None else None
        except (TypeError, ValueError):
            pid = None
        if pid is None or pid not in batch_plays_by_id:
            continue
        orig = batch_plays_by_id[pid]
        candidate = dict(item)
        candidate["start_sec"] = orig["start_sec"]
        candidate["end_sec"] = orig["end_sec"]
        norm = normalize_play_record(candidate, offset_sec=0.0, playbook_items=playbook_items)
        if norm is not None:
            norm["play_id"] = pid
            tightened = _tighten_bounds_from_stage2(
                float(orig["start_sec"]), float(orig["end_sec"]), item
            )
            if tightened is not None:
                norm["start_sec"], norm["end_sec"] = tightened
                norm["_tightened_bounds"] = True
            _mark_dead_ball_if_detected(norm, raw_item=item)
            mapped[pid] = norm

    missing_ids = [pid for pid in batch_plays_by_id if pid not in mapped]
    return mapped, missing_ids


def analyze_clip_batch_with_gemini(
    batch_entries: list[tuple[dict[str, Any], Path]],
    api_key: str,
    model_name: str = DEFAULT_GEMINI_ANALYSIS_MODEL,
    temp_dir: Path | None = None,
    batch_index: int = 0,
    team_profile: dict[str, Any] | None = None,
    roster: list[dict[str, Any]] | None = None,
    playbook_files: list[dict[str, Any]] | None = None,
    playbook_items: list[dict[str, Any]] | None = None,
    game_context: dict[str, Any] | None = None,
    thinking_level: str = DEFAULT_GEMINI_ANALYSIS_THINKING_LEVEL,
    video_processing_mode: str = DEFAULT_VIDEO_PROCESSING_MODE,
    video_fps: float = STAGE2_BATCH_VIDEO_FPS,
    uploader: Callable[..., dict[str, Any]] = resumable_upload_to_gemini_files,
    waiter: Callable[..., dict[str, Any]] = wait_for_gemini_file_active,
    remote_deleter: Callable[..., None] = delete_gemini_file,
    generator: Callable[..., str] | None = None,
    on_retry: Callable[[int, int, float, Exception], None] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    uploaded_remotes_out: list[str] | None = None,
    reel_path_out: list[Path] | None = None,
    usage_out: dict[str, Any] | None = None,
) -> tuple[dict[int, dict[str, Any]], list[int]]:
    """Stage 2: Send up to STAGE2_BATCH_SIZE separate labelled play clip Parts at explicit fps (no mini-reel concat)."""
    import inspect

    _ = (temp_dir, playbook_files, reel_path_out)  # kept for backwards-compatible signature
    if not batch_entries:
        return {}, []

    mode = normalize_video_processing_mode(video_processing_mode)
    batch_plays_by_id = {int(play["id"]): play for play, _ in batch_entries}
    play_ids = list(batch_plays_by_id.keys())
    manifest: list[dict[str, Any]] = []
    for idx, (play, clip_path) in enumerate(batch_entries, start=1):
        c_path = Path(clip_path)
        if not c_path.is_file():
            raise FileNotFoundError(f"Sliced play clip not found on disk: {c_path}")
        dur = max(0.5, float(play.get("end_sec", 0.0)) - float(play.get("start_sec", 0.0)))
        manifest.append(
            {
                "clip_index": idx,
                "play_id": int(play["id"]),
                "clip_path": c_path,
                "duration_sec": round(dur, 2),
                "size_bytes": int(c_path.stat().st_size),
            }
        )

    total_bytes = sum(int(m["size_bytes"]) for m in manifest)
    logger.info(
        "Stage 2 batch #%d: prepared %d separate clip Part(s) for play_ids=%s (%.2f MB total, fps=%.1f, processing=%s)",
        batch_index,
        len(manifest),
        play_ids,
        total_bytes / (1024 * 1024),
        float(video_fps),
        mode,
    )
    batch_prompt = build_batch_clip_analysis_prompt(
        manifest, team_profile, roster, None, playbook_items, game_context
    )

    waiter_params = inspect.signature(waiter).parameters
    waiter_accepts_timeout = "timeout_sec" in waiter_params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in waiter_params.values()
    )

    def _wait_active(remote_name: str) -> dict[str, Any]:
        if waiter_accepts_timeout:
            return waiter(remote_name, api_key=api_key, timeout_sec=STAGE2_FILE_ACTIVE_TIMEOUT_SEC)
        return waiter(remote_name, api_key=api_key)

    uploaded_remotes: list[str] = uploaded_remotes_out if uploaded_remotes_out is not None else []
    usage_info: dict[str, int | None] = {
        "total_tokens": None,
        "input_tokens": None,
        "output_tokens": None,
        "thought_tokens": None,
    }
    try:
        if generator is not None:
            t_gen = time.monotonic()
            clip_paths = [m["clip_path"] for m in manifest]
            logger.info(
                "Stage 2 batch #%d: calling custom generator (model=%s, processing=%s, thinking=%s, play_ids=%s)",
                batch_index,
                model_name,
                mode,
                thinking_level,
                play_ids,
            )
            raw_text = call_with_rate_limit_backoff(
                lambda: generator(
                    clip_paths,
                    manifest,
                    model_name,
                    api_key,
                    batch_prompt,
                    [],
                    thinking_level,
                ),
                sleep_fn=sleep_fn,
                on_retry=on_retry,
            )
            logger.info(
                "Stage 2 batch #%d: custom generator finished in %.2fs (processing=%s, %s, %d chars)",
                batch_index,
                time.monotonic() - t_gen,
                mode,
                format_token_usage_log(usage_info),
                len(raw_text or ""),
            )
        elif mode in ("agentic", "auto"):
            from google import genai
            from google.genai import types

            input_items: list[dict[str, Any]] = []
            for m in manifest:
                c_path = m["clip_path"]
                t_up = time.monotonic()
                logger.info(
                    "Stage 2 batch #%d: uploading clip %d (play_id=%d, %.2f MB) to Gemini Files API for interactions (%s)...",
                    batch_index,
                    m["clip_index"],
                    m["play_id"],
                    m["size_bytes"] / (1024 * 1024),
                    mode,
                )
                up_clip = call_with_rate_limit_backoff(
                    lambda p=c_path: uploader(
                        p,
                        api_key=api_key,
                        display_name=p.name,
                        mime_type="video/mp4",
                    ),
                    sleep_fn=sleep_fn,
                    on_retry=on_retry,
                )
                r_name = up_clip["name"]
                uploaded_remotes.append(r_name)
                logger.info(
                    "Stage 2 batch #%d: upload complete (%s) in %.2fs",
                    batch_index,
                    r_name,
                    time.monotonic() - t_up,
                )
                t_poll = time.monotonic()
                r_meta = _wait_active(r_name)
                logger.info(
                    "Stage 2 batch #%d: remote file %s ACTIVE in %.2fs",
                    batch_index,
                    r_name,
                    time.monotonic() - t_poll,
                )
                r_uri = r_meta.get("uri") or up_clip.get("uri", "")
                label_txt = f"=== CLIP {m['clip_index']} (play_id={m['play_id']}, {m['duration_sec']:.1f}s) ==="
                input_items.append({"type": "text", "text": label_txt})
                input_items.append(
                    build_interactions_video_input(uri=r_uri, mime_type="video/mp4", processing_mode=mode)
                )
            input_items.append({"type": "text", "text": batch_prompt})

            http_opts = types.HttpOptions(timeout=STAGE2_AGENTIC_GENERATE_TIMEOUT_SEC * 1000)
            genai_client = genai.Client(api_key=api_key, http_options=http_opts)
            req_kwargs = build_interactions_request_kwargs(
                model_name,
                input_items,
                thinking_level=thinking_level,
                response_schema=list[BatchClipPlaySchema],
                max_output_tokens=STAGE2_MAX_OUTPUT_TOKENS,
                timeout_sec=STAGE2_AGENTIC_GENERATE_TIMEOUT_SEC,
            )
            t_gen = time.monotonic()
            logger.info(
                "Stage 2 batch #%d: calling interactions.create (model=%s, processing=%s, thinking=%s, play_ids=%s, timeout=%ds)",
                batch_index,
                req_kwargs["model"],
                mode,
                thinking_level,
                play_ids,
                STAGE2_AGENTIC_GENERATE_TIMEOUT_SEC,
            )
            interaction = call_with_rate_limit_backoff(
                lambda: _run_with_hard_timeout(
                    lambda: genai_client.interactions.create(**req_kwargs),
                    timeout_sec=STAGE2_AGENTIC_GENERATE_TIMEOUT_SEC,
                    label=f"Stage 2 batch #{batch_index} interactions.create ({mode})",
                ),
                max_attempts=1,  # outer batch loop handles retries with RPM pacing
                sleep_fn=sleep_fn,
                on_retry=on_retry,
            )
            usage_info = extract_usage_tokens(interaction)
            raw_text = extract_interaction_output_text(interaction) or "[]"
            logger.info(
                "Stage 2 batch #%d: interactions.create returned in %.2fs (processing=%s, %s, %d chars)",
                batch_index,
                time.monotonic() - t_gen,
                mode,
                format_token_usage_log(usage_info),
                len(raw_text),
            )
        else:
            from google import genai
            from google.genai import types

            contents: list[Any] = []
            send_inline = total_bytes <= INLINE_BATCH_TOTAL_MAX_BYTES and all(
                int(m["size_bytes"]) <= INLINE_CLIP_MAX_BYTES for m in manifest
            )
            meta = types.VideoMetadata(fps=float(video_fps))
            if send_inline:
                logger.info(
                    "Stage 2 batch #%d: sending %d clip Part(s) inline (%.2f MB <= 15 MB, fps=%.1f)",
                    batch_index,
                    len(manifest),
                    total_bytes / (1024 * 1024),
                    float(video_fps),
                )
            for m in manifest:
                c_path = m["clip_path"]
                label_txt = f"=== CLIP {m['clip_index']} (play_id={m['play_id']}, {m['duration_sec']:.1f}s) ==="
                contents.append(label_txt)
                if send_inline:
                    contents.append(
                        types.Part(
                            inline_data=types.Blob(data=c_path.read_bytes(), mime_type="video/mp4"),
                            video_metadata=meta,
                        )
                    )
                else:
                    t_up = time.monotonic()
                    logger.info(
                        "Stage 2 batch #%d: uploading clip %d (play_id=%d, %.2f MB) to Gemini Files API...",
                        batch_index,
                        m["clip_index"],
                        m["play_id"],
                        m["size_bytes"] / (1024 * 1024),
                    )
                    up_clip = call_with_rate_limit_backoff(
                        lambda p=c_path: uploader(
                            p,
                            api_key=api_key,
                            display_name=p.name,
                            mime_type="video/mp4",
                        ),
                        sleep_fn=sleep_fn,
                        on_retry=on_retry,
                    )
                    r_name = up_clip["name"]
                    uploaded_remotes.append(r_name)
                    logger.info(
                        "Stage 2 batch #%d: upload complete (%s) in %.2fs",
                        batch_index,
                        r_name,
                        time.monotonic() - t_up,
                    )
                    t_poll = time.monotonic()
                    r_meta = _wait_active(r_name)
                    logger.info(
                        "Stage 2 batch #%d: remote file %s ACTIVE in %.2fs",
                        batch_index,
                        r_name,
                        time.monotonic() - t_poll,
                    )
                    r_uri = r_meta.get("uri") or up_clip.get("uri", "")
                    contents.append(
                        types.Part(
                            file_data=types.FileData(file_uri=r_uri, mime_type="video/mp4"),
                            video_metadata=meta,
                        )
                    )

            contents.append(batch_prompt)

            http_opts = types.HttpOptions(timeout=STAGE2_GENERATE_TIMEOUT_SEC * 1000)
            genai_client = genai.Client(api_key=api_key, http_options=http_opts)
            gen_config = build_gemini_generation_config(
                thinking_level=thinking_level,
                response_schema=list[BatchClipPlaySchema],
                max_output_tokens=STAGE2_MAX_OUTPUT_TOKENS,
                model_name=model_name,
            )
            t_gen = time.monotonic()
            logger.info(
                "Stage 2 batch #%d: calling generate_content (model=%s, processing=%s, thinking=%s, fps=%.1f, play_ids=%s, timeout=%ds)",
                batch_index,
                model_name,
                mode,
                thinking_level,
                float(video_fps),
                play_ids,
                STAGE2_GENERATE_TIMEOUT_SEC,
            )
            response = call_with_rate_limit_backoff(
                lambda: _run_with_hard_timeout(
                    lambda: genai_client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=gen_config,
                    ),
                    timeout_sec=STAGE2_GENERATE_TIMEOUT_SEC,
                    label=f"Stage 2 batch #{batch_index} generate_content",
                ),
                max_attempts=1,  # outer batch loop handles retries with RPM pacing
                sleep_fn=sleep_fn,
                on_retry=on_retry,
            )
            usage_info = extract_usage_tokens(response)
            raw_text = response.text or "[]"
            logger.info(
                "Stage 2 batch #%d: generate_content returned in %.2fs (processing=%s, %s, %d chars)",
                batch_index,
                time.monotonic() - t_gen,
                mode,
                format_token_usage_log(usage_info),
                len(raw_text),
            )

        if usage_out is not None:
            usage_out.update(usage_info)
        return parse_batch_clip_analysis_json(raw_text, batch_plays_by_id, playbook_items=playbook_items)
    except Exception:
        logger.error(
            "Stage 2 batch #%d failed for play_ids=%s:\n%s",
            batch_index,
            play_ids,
            traceback.format_exc(),
        )
        raise
    finally:
        # Always clean up any remote Files API uploads
        for r_name in list(uploaded_remotes):
            try:
                remote_deleter(r_name, api_key=api_key)
                logger.info("Stage 2 batch #%d: deleted remote Gemini file %s", batch_index, r_name)
            except Exception as del_exc:
                logger.warning("Stage 2 batch #%d: failed deleting remote file %s: %s", batch_index, r_name, del_exc)
        if uploaded_remotes_out is not None:
            uploaded_remotes_out.clear()


def resolve_two_stage_gemini_config(settings: Settings) -> dict[str, Any]:
    """Read live Stage 1 & Stage 2 Gemini model/thinking/batching/pacing settings from .env (falling back to settings)."""
    try:
        settings.data_dir.resolve().relative_to(settings.project_root.resolve())
        env_path = settings.project_root / ".env"
    except ValueError:
        env_path = settings.data_dir.parent / ".env"

    seg_model = (
        read_dotenv_pair(env_path, "GEMINI_SEGMENTATION_MODEL", settings.gemini_segmentation_model)
        or settings.gemini_segmentation_model
        or DEFAULT_GEMINI_SEGMENTATION_MODEL
    )
    seg_thinking = (
        read_dotenv_pair(
            env_path, "GEMINI_SEGMENTATION_THINKING_LEVEL", settings.gemini_segmentation_thinking_level
        )
        or settings.gemini_segmentation_thinking_level
        or DEFAULT_GEMINI_SEGMENTATION_THINKING_LEVEL
    ).lower()
    if seg_thinking not in VALID_THINKING_LEVELS:
        seg_thinking = DEFAULT_GEMINI_SEGMENTATION_THINKING_LEVEL

    ana_model_env = read_dotenv_pair(env_path, "GEMINI_ANALYSIS_MODEL", "")
    legacy_model_env = read_dotenv_pair(env_path, "GEMINI_MODEL", "")
    ana_model = (
        ana_model_env
        or legacy_model_env
        or settings.gemini_analysis_model
        or settings.gemini_model
        or DEFAULT_GEMINI_ANALYSIS_MODEL
    )

    ana_thinking_env = read_dotenv_pair(env_path, "GEMINI_ANALYSIS_THINKING_LEVEL", "")
    legacy_thinking_env = read_dotenv_pair(env_path, "GEMINI_THINKING_LEVEL", "")
    ana_thinking = (
        ana_thinking_env
        or legacy_thinking_env
        or settings.gemini_analysis_thinking_level
        or settings.gemini_thinking_level
        or DEFAULT_GEMINI_ANALYSIS_THINKING_LEVEL
    ).lower()
    if ana_thinking not in VALID_THINKING_LEVELS:
        ana_thinking = DEFAULT_GEMINI_ANALYSIS_THINKING_LEVEL

    rpm_raw = read_dotenv_pair(
        env_path, "GEMINI_ANALYSIS_RPM_DELAY_SEC", str(settings.gemini_analysis_rpm_delay_sec)
    )
    try:
        rpm_delay_sec = max(0.0, float(rpm_raw))
    except (TypeError, ValueError):
        rpm_delay_sec = DEFAULT_GEMINI_ANALYSIS_RPM_DELAY_SEC

    batch_raw = read_dotenv_pair(env_path, "STAGE2_BATCH_SIZE", str(settings.stage2_batch_size))
    try:
        stage2_batch_size = max(1, int(batch_raw))
    except (TypeError, ValueError):
        stage2_batch_size = DEFAULT_STAGE2_BATCH_SIZE

    agentic_batch_raw = read_dotenv_pair(
        env_path,
        "AGENTIC_STAGE2_BATCH_SIZE",
        str(getattr(settings, "agentic_stage2_batch_size", DEFAULT_AGENTIC_STAGE2_BATCH_SIZE)),
    )
    try:
        agentic_stage2_batch_size = max(1, int(agentic_batch_raw))
    except (TypeError, ValueError):
        agentic_stage2_batch_size = DEFAULT_AGENTIC_STAGE2_BATCH_SIZE

    seg_sec_env = read_dotenv_pair(env_path, "PROXY_SEGMENT_SECONDS", "")
    if seg_sec_env:
        try:
            proxy_segment_seconds = max(30, min(1800, int(seg_sec_env)))
        except (TypeError, ValueError):
            proxy_segment_seconds = int(settings.proxy_segment_seconds)
    else:
        proxy_segment_seconds = int(settings.proxy_segment_seconds)

    vproc_raw = read_dotenv_pair(
        env_path, "VIDEO_PROCESSING_MODE", getattr(settings, "video_processing_mode", DEFAULT_VIDEO_PROCESSING_MODE)
    )
    video_processing_mode = normalize_video_processing_mode(vproc_raw)

    trial_raw = read_dotenv_pair(
        env_path, "MAX_TRIAL_SECONDS", str(getattr(settings, "max_trial_seconds", DEFAULT_MAX_TRIAL_SECONDS))
    )
    try:
        max_trial_seconds = max(0, int(trial_raw))
    except (TypeError, ValueError):
        max_trial_seconds = int(getattr(settings, "max_trial_seconds", DEFAULT_MAX_TRIAL_SECONDS) or 0)

    stage1_det_raw = read_dotenv_pair(
        env_path, "STAGE1_DETECTOR", getattr(settings, "stage1_detector", DEFAULT_STAGE1_DETECTOR)
    ).lower()
    stage1_detector = stage1_det_raw if stage1_det_raw in VALID_STAGE1_DETECTORS else DEFAULT_STAGE1_DETECTOR

    import os as _os

    cpu_cap = max(1, _os.cpu_count() or 1)
    workers_raw = read_dotenv_pair(
        env_path, "LOCAL_STAGE1_WORKERS", str(getattr(settings, "local_stage1_workers", DEFAULT_LOCAL_STAGE1_WORKERS))
    )
    try:
        local_stage1_workers = max(1, min(cpu_cap, int(workers_raw)))
    except (TypeError, ValueError):
        local_stage1_workers = max(1, min(cpu_cap, DEFAULT_LOCAL_STAGE1_WORKERS))

    hwaccel_raw = read_dotenv_pair(
        env_path, "LOCAL_STAGE1_HWACCEL", getattr(settings, "local_stage1_hwaccel", DEFAULT_LOCAL_STAGE1_HWACCEL)
    ).lower()
    local_stage1_hwaccel = hwaccel_raw if hwaccel_raw in VALID_LOCAL_STAGE1_HWACCELS else DEFAULT_LOCAL_STAGE1_HWACCEL

    tag_mode_raw = read_dotenv_pair(
        env_path, "STAGED_TAG_MODE", getattr(settings, "staged_tag_mode", DEFAULT_STAGED_TAG_MODE)
    )
    staged_tag_mode = normalize_staged_tag_mode(tag_mode_raw)
    staged_model_s3_escalate = (
        read_dotenv_pair(
            env_path,
            "STAGED_MODEL_S3_ESCALATE",
            getattr(settings, "staged_model_s3_escalate", DEFAULT_STAGED_MODEL_S3_ESCALATE),
        )
        or DEFAULT_STAGED_MODEL_S3_ESCALATE
    )
    staged_default = "true" if bool(getattr(settings, "staged_review", True)) else "false"
    staged_raw = read_dotenv_pair(env_path, "STAGED_REVIEW", staged_default).strip().lower()
    staged_review_on = staged_raw in {"1", "true", "yes", "on"}

    return {
        "segmentation_model": seg_model,
        "segmentation_thinking_level": seg_thinking,
        "analysis_model": ana_model,
        "analysis_thinking_level": ana_thinking,
        "analysis_rpm_delay_sec": rpm_delay_sec,
        "stage2_batch_size": stage2_batch_size,
        "agentic_stage2_batch_size": agentic_stage2_batch_size,
        "proxy_segment_seconds": proxy_segment_seconds,
        "video_processing_mode": video_processing_mode,
        "staged_tag_mode": staged_tag_mode,
        "staged_model_s3_escalate": staged_model_s3_escalate,
        "max_trial_seconds": max_trial_seconds,
        "stage1_detector": stage1_detector,
        "local_stage1_workers": local_stage1_workers,
        "local_stage1_hwaccel": local_stage1_hwaccel,
        "staged_review": staged_review_on,
    }


def resolve_active_gemini_config(settings: Settings) -> tuple[str, str]:
    """Return Stage 2 active (model, thinking_level) pair for backwards-compatible callers."""
    cfg = resolve_two_stage_gemini_config(settings)
    return cfg["analysis_model"], cfg["analysis_thinking_level"]


def run_gemini_analysis_job(
    db: Database,
    settings: Settings,
    game_id: int,
    job_id: int,
    replace_ai: bool = True,
    segment_analyzer: Callable[..., list[dict[str, Any]]] | None = None,
    clip_analyzer: Callable[..., dict[str, Any]] | None = None,
    batch_analyzer: Callable[..., tuple[dict[int, dict[str, Any]], list[int]]] | None = None,
    tracker: Any = None,
    manage_tracker_lifecycle: bool = True,
    sleep_fn: Callable[[float], None] = time.sleep,
    segment_seconds: int | None = None,
    segment_max_retries: int = SEGMENT_MAX_RETRIES,
    video_processing_mode: str | None = None,
    staged_tag_mode: str | None = None,
    max_trial_seconds: int | None = None,
    stage1_detector: str | None = None,
    local_detector_fn: Callable[..., tuple[list[dict[str, Any]], dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Two-stage Gemini 3.x pipeline with per-segment checkpointing, retry, and disk proxy reuse.

    Stage 1: Build (or reuse cached) proxy segments -> detect snap-to-whistle play timestamps
             via either Gemini (`STAGE1_DETECTOR=gemini`) or the zero-API-cost local motion+whistle
             detector (`STAGE1_DETECTOR=local`) -> slice individual play clips via ffmpeg.
    Stage 2: Run detailed play/stat + playbook analysis ONLY on sliced play clips
             via GEMINI_ANALYSIS_MODEL (default models/gemini-3.8-flash, thinking_level=high)
             with <= 5 RPM rate-limit pacing + 429 exponential backoff -> run D&D + 2-pt detection.
    """
    import inspect

    game = db.get_game(game_id)
    if not game:
        msg = "Game not found."
        db.update_analysis_job(job_id, status="failed", error=msg, message=msg)
        if tracker and manage_tracker_lifecycle:
            tracker.fail(msg)
        return db.get_analysis_job(job_id)  # type: ignore[return-value]

    if not settings.gemini_api_key:
        msg = "GEMINI_API_KEY is not configured in .env. Add your key and restart to run AI tagging."
        db.update_analysis_job(job_id, status="failed", error=msg, message=msg)
        if tracker and manage_tracker_lifecycle:
            tracker.fail(msg)
        return db.get_analysis_job(job_id)  # type: ignore[return-value]

    video_path = Path(game["video_path"])
    if not video_path.is_file():
        msg = "Raw video file is missing on disk; cannot run Gemini analysis."
        db.update_analysis_job(job_id, status="failed", error=msg, message=msg)
        if tracker and manage_tracker_lifecycle:
            tracker.fail(msg)
        return db.get_analysis_job(job_id)  # type: ignore[return-value]

    try:
        gcfg = resolve_two_stage_gemini_config(settings)
        seg_model: str = gcfg["segmentation_model"]
        seg_thinking: str = gcfg["segmentation_thinking_level"]
        ana_model: str = gcfg["analysis_model"]
        ana_thinking: str = gcfg["analysis_thinking_level"]
        rpm_delay_sec: float = gcfg["analysis_rpm_delay_sec"]
        raw_det = (
            stage1_detector
            if (stage1_detector is not None and str(stage1_detector).strip())
            else gcfg["stage1_detector"]
        )
        effective_stage1_detector: str = (
            str(raw_det).strip().lower() if str(raw_det).strip().lower() in VALID_STAGE1_DETECTORS else DEFAULT_STAGE1_DETECTOR
        )
        local_stage1_workers: int = int(gcfg["local_stage1_workers"])
        local_stage1_hwaccel: str = str(gcfg["local_stage1_hwaccel"])
        effective_vproc_mode: str = normalize_video_processing_mode(
            video_processing_mode if (video_processing_mode is not None and str(video_processing_mode).strip()) else gcfg["video_processing_mode"]
        )
        effective_staged_tag_mode: str = normalize_staged_tag_mode(
            staged_tag_mode if (staged_tag_mode is not None and str(staged_tag_mode).strip()) else gcfg["staged_tag_mode"]
        )
        stage2_batch_size: int = max(
            1,
            int(gcfg["agentic_stage2_batch_size"])
            if effective_vproc_mode in ("agentic", "auto")
            else int(gcfg["stage2_batch_size"]),
        )
        effective_max_trial: int = max(
            0,
            int(max_trial_seconds) if max_trial_seconds is not None else int(gcfg["max_trial_seconds"]),
        )
        effective_seg_sec: int = max(
            10,
            int(segment_seconds) if segment_seconds is not None else int(gcfg["proxy_segment_seconds"]),
        )
        seg_min_label = (
            f"{effective_seg_sec // 60}-min"
            if effective_seg_sec >= 60 and effective_seg_sec % 60 == 0
            else f"{effective_seg_sec}s"
        )

        # Determine whether we're running the full two-stage pipeline or a legacy single-stage test mock
        use_two_stage = (segment_analyzer is None) or (clip_analyzer is not None) or (batch_analyzer is not None)
        use_single_clip_override = (clip_analyzer is not None) and (batch_analyzer is None)
        active_stage1_fn = segment_analyzer or segment_video_with_gemini
        active_stage2_clip_fn = clip_analyzer or analyze_clip_with_gemini
        active_stage2_batch_fn = batch_analyzer or analyze_clip_batch_with_gemini

        # Automatically load Team Profile, Roster, structured Playbook Items & Playbook files for prompt & multimodal context
        team_profile = db.get_team_profile()
        roster = db.list_roster()
        playbook_items = db.list_playbook_items()
        playbook_files = [
            pf for pf in db.list_playbook_files() if pf.get("stored_path") and Path(pf["stored_path"]).is_file()
        ]
        game_context = {
            "home_away": game.get("home_away") or "Home",
            "opponent_jersey_color": game.get("opponent_jersey_color") or "",
            "opponent": game.get("opponent") or "",
        }
        stage2_prompt = build_clip_analysis_prompt(team_profile, roster, playbook_files, playbook_items, game_context)
        legacy_prompt = build_play_extraction_prompt(team_profile, roster, playbook_files, playbook_items, game_context)

        s1_params = inspect.signature(active_stage1_fn).parameters
        s1_has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in s1_params.values())
        s1_accepts_prompt = "prompt" in s1_params or s1_has_var_kw
        s1_accepts_playbook = "playbook_files" in s1_params or s1_has_var_kw
        s1_accepts_thinking = "thinking_level" in s1_params or s1_has_var_kw
        s1_accepts_vproc = "video_processing_mode" in s1_params or s1_has_var_kw
        s1_accepts_usage = "usage_out" in s1_params or s1_has_var_kw
        s1_accepts_on_retry = "on_retry" in s1_params or s1_has_var_kw
        s1_accepts_sleep = "sleep_fn" in s1_params or s1_has_var_kw
        s1_accepts_cancel = "cancel_check" in s1_params or s1_has_var_kw

        s2_params = inspect.signature(active_stage2_clip_fn).parameters
        s2_has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in s2_params.values())
        s2_accepts_prompt = "prompt" in s2_params or s2_has_var_kw
        s2_accepts_playbook = "playbook_files" in s2_params or s2_has_var_kw
        s2_accepts_thinking = "thinking_level" in s2_params or s2_has_var_kw
        s2_accepts_on_retry = "on_retry" in s2_params or s2_has_var_kw
        s2_accepts_sleep = "sleep_fn" in s2_params or s2_has_var_kw

        # Stable per-game + proxy-spec directory so retries reuse valid cached proxy segments on disk;
        # keep trial runs in a separate dir suffix so a 10-min A/B trial never invalidates full-game caches.
        trial_suffix = f"_trial{effective_max_trial}s" if effective_max_trial > 0 else ""
        proxy_dir = (
            settings.proxies_dir
            / f"cache_seg{effective_seg_sec}s_{settings.proxy_height}p_{settings.proxy_fps}fps_game_{game_id}{trial_suffix}"
        )
    except Exception as setup_exc:
        err_str = str(setup_exc)
        logger.error("Gemini analysis job #%d setup failed:\n%s", job_id, traceback.format_exc())
        fail_msg = f"Analysis setup failed: {err_str}"
        db.update_analysis_job(job_id, status="failed", error=err_str, message=fail_msg)
        if tracker:
            if manage_tracker_lifecycle:
                tracker.fail(err_str, message=fail_msg)
            else:
                tracker.update(add_error=err_str)
        return db.get_analysis_job(job_id)  # type: ignore[return-value]

    def _is_job_cancelled() -> bool:
        return bool(tracker and hasattr(tracker, "is_cancelled") and tracker.is_cancelled())

    def _raise_if_cancelled(where: str) -> None:
        if _is_job_cancelled():
            raise _JobCancelledError(f"Job cancelled by user ({where}).")

    checkpointed_plays: list[dict[str, Any]] = []
    stage1_tokens_total = 0
    stage1_tokens_seen = False
    stage2_tokens_summary: dict[str, Any] = {"total_tokens": 0, "seen": False}
    job_succeeded = False

    try:
        ctx_note = (
            f" + team playbook ({len(roster)} roster, {len(playbook_files)} files)"
            if (roster or playbook_files or team_profile.get("playbook_text"))
            else ""
        )
        trial_note = f", trial cap {effective_max_trial}s" if effective_max_trial > 0 else ""
        start_msg = (
            f"Stage 1: Preparing {settings.proxy_height}p/{settings.proxy_fps}fps "
            f"({settings.proxy_video_bitrate}) {seg_min_label} proxy segments "
            f"(processing={effective_vproc_mode}{trial_note}, reusing cache if present)..."
        )
        db.update_analysis_job(job_id, status="chunking", progress_pct=5, message=start_msg)
        if tracker:
            tracker.update(
                stage="proxying",
                game_id=game_id,
                progress_pct=8 if manage_tracker_lifecycle else 40,
                message=start_msg,
            )

        def _on_proxy_progress(seg_num: int, seg_total: int, win_s: float, win_e: float, done: bool) -> None:
            _raise_if_cancelled("during proxy segment creation")
            frac = (seg_num if done else (seg_num - 0.5)) / max(1, seg_total)
            job_pct = 5 + int(frac * 15)
            msg = (
                f"Stage 1: Ready proxy segment {seg_num} of {seg_total} ({win_s:.0f}s–{win_e:.0f}s)"
                if done
                else f"Stage 1: Building {seg_min_label} proxy segment {seg_num} of {seg_total} ({win_s:.0f}s–{win_e:.0f}s)..."
            )
            logger.info(msg)
            db.update_analysis_job(
                job_id,
                status="chunking",
                total_segments=seg_total,
                progress_pct=job_pct,
                message=msg,
            )
            if tracker:
                t_pct = job_pct if manage_tracker_lifecycle else (40 + int(frac * 12))
                tracker.update(
                    stage="proxying",
                    progress_pct=t_pct,
                    segments=(seg_num, seg_total),
                    message=msg,
                )

        segments = create_proxy_segments(
            source_video=video_path,
            output_dir=proxy_dir,
            segment_seconds=effective_seg_sec,
            overlap_seconds=settings.proxy_overlap_seconds,
            height=settings.proxy_height,
            fps=settings.proxy_fps,
            video_bitrate=settings.proxy_video_bitrate,
            progress_cb=_on_proxy_progress,
            reuse_existing=True,
            max_duration_sec=float(effective_max_trial) if effective_max_trial > 0 else None,
        )
        _raise_if_cancelled("after proxy creation")
        total_segs = max(1, len(segments))
        stage1_model_used = (
            "local" if (use_two_stage and effective_stage1_detector == "local") else (seg_model if use_two_stage else ana_model)
        )
        local_stats: dict[str, Any] | None = None

        if use_two_stage and effective_stage1_detector == "local" and segment_analyzer is None:
            up_msg = (
                f"Stage 1 (local): Extracting motion & whistle curves on {len(segments)} cached segment(s) "
                f"(workers={local_stage1_workers}, hwaccel={local_stage1_hwaccel})..."
            )
            logger.info(up_msg)
            db.update_analysis_job(
                job_id,
                status="analyzing",
                total_segments=len(segments),
                completed_segments=0,
                progress_pct=20,
                message=up_msg,
            )
            if tracker:
                tracker.update(
                    stage="analyzing",
                    mark_pill_done="proxy_clip",
                    segments=(0, len(segments)),
                    progress_pct=20 if manage_tracker_lifecycle else 52,
                    message=up_msg,
                )

            if replace_ai:
                db.bulk_insert_plays(game_id, [], replace_ai=True, clips_dir=settings.clips_dir)

            if local_detector_fn is None:
                from backend.local_stage1 import run_local_stage1_detection

                active_local_fn = run_local_stage1_detection
            else:
                active_local_fn = local_detector_fn

            def _on_local_progress(done_n: int, total_n: int, seg_name: str, elapsed_s: float) -> None:
                frac = done_n / max(1, total_n)
                l_pct = 20 + int(frac * 25)
                l_msg = f"Stage 1 (local): Processed {done_n}/{total_n} segment(s) (latest: {seg_name}, {elapsed_s:.1f}s)..."
                db.update_analysis_job(
                    job_id,
                    status="analyzing",
                    completed_segments=done_n,
                    total_segments=total_n,
                    progress_pct=l_pct,
                    message=l_msg,
                )
                if tracker:
                    t_pct = l_pct if manage_tracker_lifecycle else (52 + int(frac * 18))
                    tracker.update(
                        stage="analyzing",
                        segments=(done_n, total_n),
                        progress_pct=t_pct,
                        message=l_msg,
                    )

            loc_params = inspect.signature(active_local_fn).parameters
            loc_kwargs: dict[str, Any] = {
                "cache_dir": proxy_dir,
                "workers": local_stage1_workers,
                "hwaccel": local_stage1_hwaccel,
                "cancel_check": _is_job_cancelled,
            }
            if "progress_cb" in loc_params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in loc_params.values()
            ):
                loc_kwargs["progress_cb"] = _on_local_progress

            with _HeartbeatLogger(
                "Local Stage 1 extraction",
                stage="analyzing",
                item_label=f"{len(segments)} seg(s)",
            ):
                local_candidates, local_stats = active_local_fn(segments, **loc_kwargs)
            _raise_if_cancelled("after local Stage 1 detection")

            for play in sorted(local_candidates, key=lambda p: (float(p["start_sec"]), float(p["end_sec"]))):
                created_row = db.create_play(game_id, play)
                checkpointed_plays.append(created_row)
            db.renumber_plays(game_id)

            local_done_msg = (
                f"Stage 1 (local): {local_stats.get('candidate_count', len(checkpointed_plays))} candidate(s) "
                f"(whistle={local_stats.get('whistle_trimmed_count', 0)}, "
                f"motion={local_stats.get('motion_fallback_count', 0)}, "
                f"cache_hit={local_stats.get('cache_hit', False)}, "
                f"{float(local_stats.get('elapsed_sec', 0.0)):.2f}s)."
            )
            logger.info(local_done_msg)
            db.update_analysis_job(
                job_id,
                completed_segments=len(segments),
                plays_detected=len(checkpointed_plays),
                progress_pct=45,
                message=local_done_msg,
            )
            if tracker:
                tracker.update(
                    stage="analyzing",
                    segments=(len(segments), len(segments)),
                    plays_detected=len(checkpointed_plays),
                    progress_pct=45 if manage_tracker_lifecycle else 70,
                    message=local_done_msg,
                )
        else:
            up_msg = (
                f"Stage 1: Detecting play timestamps on {len(segments)} proxy segment(s) "
                f"via {stage1_model_used} (thinking={seg_thinking if use_two_stage else ana_thinking})..."
            )
            logger.info(up_msg)
            db.update_analysis_job(
                job_id,
                status="uploading",
                total_segments=len(segments),
                completed_segments=0,
                progress_pct=20,
                message=up_msg,
            )
            if tracker:
                tracker.update(
                    stage="uploading",
                    mark_pill_done="proxy_clip",
                    segments=(0, len(segments)),
                    progress_pct=20 if manage_tracker_lifecycle else 52,
                    message=up_msg,
                )

            # Clear previous AI-suggested plays once before checkpointing fresh segments (confirmed/manual plays are kept)
            if replace_ai:
                db.bulk_insert_plays(game_id, [], replace_ai=True, clips_dir=settings.clips_dir)

            max_seg_attempts = 1 + max(0, int(segment_max_retries))

            for idx, seg in enumerate(segments, start=1):
                _raise_if_cancelled(f"before Stage 1 segment {idx}/{len(segments)}")
                base_pct = 20 + int(((idx - 1) / total_segs) * (25 if use_two_stage else 70))
                seg_msg = (
                    f"Stage 1: Detecting plays on segment {idx} of {len(segments)} "
                    f"({seg.start_offset_sec:.0f}s–{seg.end_offset_sec:.0f}s) via {stage1_model_used}..."
                )
                logger.info(seg_msg)
                db.update_analysis_job(job_id, status="analyzing", progress_pct=base_pct, message=seg_msg)
                if tracker:
                    t_pct = base_pct if manage_tracker_lifecycle else (52 + int(((idx - 1) / total_segs) * 18))
                    tracker.update(
                        stage="analyzing",
                        segments=(idx, len(segments)),
                        plays_detected=len(checkpointed_plays),
                        progress_pct=t_pct,
                        message=seg_msg,
                    )

                def _on_s1_retry(attempt: int, max_attempts: int, wait_sec: float, _exc: Exception) -> None:
                    _raise_if_cancelled(f"during Stage 1 segment {idx} retry")
                    retry_msg = (
                        f"Stage 1 rate-limited (429) on segment {idx}/{len(segments)} — "
                        f"retrying in {wait_sec:.0f}s (attempt {attempt + 1}/{max_attempts})..."
                    )
                    logger.warning(retry_msg)
                    db.update_analysis_job(job_id, status="analyzing", message=retry_msg)
                    if tracker:
                        tracker.update(stage="analyzing", segments=(idx, len(segments)), message=retry_msg)

                s1_kwargs: dict[str, Any] = {}
                if use_two_stage:
                    if s1_accepts_prompt:
                        s1_kwargs["prompt"] = PLAY_SEGMENTATION_PROMPT
                    if s1_accepts_thinking:
                        s1_kwargs["thinking_level"] = seg_thinking
                else:
                    if s1_accepts_prompt:
                        s1_kwargs["prompt"] = legacy_prompt
                    if s1_accepts_playbook:
                        s1_kwargs["playbook_files"] = playbook_files
                    if s1_accepts_thinking:
                        s1_kwargs["thinking_level"] = ana_thinking
                if s1_accepts_vproc:
                    s1_kwargs["video_processing_mode"] = effective_vproc_mode
                seg_usage: dict[str, Any] = {}
                if s1_accepts_usage:
                    s1_kwargs["usage_out"] = seg_usage
                if s1_accepts_on_retry:
                    s1_kwargs["on_retry"] = _on_s1_retry
                if s1_accepts_sleep:
                    s1_kwargs["sleep_fn"] = sleep_fn
                if s1_accepts_cancel:
                    s1_kwargs["cancel_check"] = _is_job_cancelled

                # Retry a failed segment (JSON parse/truncation/transient error) up to segment_max_retries times
                seg_plays: list[dict[str, Any]] = []
                for seg_attempt in range(1, max_seg_attempts + 1):
                    _raise_if_cancelled(f"before Stage 1 segment {idx} attempt {seg_attempt}")
                    try:
                        seg_usage.clear()
                        with _HeartbeatLogger(
                            f"Stage 1 {stage1_model_used} ({effective_vproc_mode})",
                            stage="analyzing",
                            item_label=f"seg {idx}/{len(segments)}",
                        ):
                            seg_plays = active_stage1_fn(seg, settings.gemini_api_key, stage1_model_used, **s1_kwargs)
                        break
                    except _JobCancelledError:
                        raise
                    except Exception as seg_exc:
                        if seg_attempt >= max_seg_attempts:
                            raise RuntimeError(
                                f"Segment {idx}/{len(segments)} failed after {max_seg_attempts} attempt(s): {seg_exc}"
                            ) from seg_exc
                        wait_s = min(4.0, 1.5 * seg_attempt)
                        err_retry_msg = (
                            f"Stage 1: Segment {idx}/{len(segments)} error ({str(seg_exc)[:100]}) — "
                            f"retrying (attempt {seg_attempt + 1}/{max_seg_attempts})..."
                        )
                        logger.warning(err_retry_msg)
                        db.update_analysis_job(job_id, status="analyzing", message=err_retry_msg)
                        if tracker:
                            tracker.update(
                                stage="analyzing",
                                segments=(idx, len(segments)),
                                plays_detected=len(checkpointed_plays),
                                message=err_retry_msg,
                            )
                        _sleep_with_cancel(wait_s, sleep_fn, tracker=tracker)

                _raise_if_cancelled(f"after Stage 1 segment {idx}/{len(segments)}")

                if seg_usage.get("total_tokens") is not None:
                    stage1_tokens_total += int(seg_usage["total_tokens"])
                    stage1_tokens_seen = True

                if use_two_stage:
                    seg_plays, dropped_plays = filter_valid_stage1_plays(seg_plays, MIN_RAW_PLAY_DURATION_SEC)
                    if dropped_plays:
                        logger.info(
                            "Stage 1 segment %d/%d: discarded %d invalid/short (<%.1fs) clip(s)",
                            idx,
                            len(segments),
                            len(dropped_plays),
                            MIN_RAW_PLAY_DURATION_SEC,
                        )

                seg_len = float(getattr(seg, "end_offset_sec", 0) - getattr(seg, "start_offset_sec", 0))
                logger.info(
                    "Stage 1 segment %d/%d (%.0fs, processing=%s, %s): %d valid live play(s) detected",
                    idx,
                    len(segments),
                    seg_len,
                    effective_vproc_mode,
                    format_token_usage_log(seg_usage),
                    len(seg_plays),
                )

                # Checkpoint this segment's plays into SQLite immediately (deduplicating overlap windows by IoU)
                for play in sorted(seg_plays, key=lambda p: (p["start_sec"], -(p.get("ai_confidence") or 0.0))):
                    overlap_match: dict[str, Any] | None = None
                    best_iou = 0.0
                    for ex in checkpointed_plays:
                        iou = interval_iou(
                            float(ex["start_sec"]),
                            float(ex["end_sec"]),
                            float(play["start_sec"]),
                            float(play["end_sec"]),
                        )
                        if iou >= STAGE1_DEDUP_IOU_THRESHOLD and iou > best_iou:
                            best_iou = iou
                            overlap_match = ex
                    if overlap_match is not None:
                        if (play.get("ai_confidence") or 0.0) > (overlap_match.get("ai_confidence") or 0.0):
                            updated_row = db.update_play(overlap_match["id"], play)
                            if updated_row:
                                overlap_match.update(updated_row)
                    else:
                        created_row = db.create_play(game_id, play)
                        checkpointed_plays.append(created_row)
                db.renumber_plays(game_id)

                done_pct = 20 + int((idx / total_segs) * (25 if use_two_stage else 70))
                done_msg = (
                    f"Stage 1: Checkpointed segment {idx}/{len(segments)} ({len(checkpointed_plays)} plays saved in SQLite)."
                )
                db.update_analysis_job(
                    job_id,
                    completed_segments=idx,
                    plays_detected=len(checkpointed_plays),
                    progress_pct=done_pct,
                    message=done_msg,
                )
                if tracker:
                    t_pct = done_pct if manage_tracker_lifecycle else (52 + int((idx / total_segs) * 18))
                    tracker.update(
                        stage="analyzing",
                        segments=(idx, len(segments)),
                        plays_detected=len(checkpointed_plays),
                        progress_pct=t_pct,
                        message=done_msg,
                    )

                _raise_if_cancelled(f"end of Stage 1 segment {idx}/{len(segments)}")

        checkpointed_ids = {p["id"] for p in checkpointed_plays}
        target_plays = sorted(
            (p for p in db.list_plays(game_id) if p["id"] in checkpointed_ids),
            key=lambda p: (float(p["start_sec"]), float(p["end_sec"]), int(p["id"])),
        )
        # Re-verify duration >= 2.0s & end > start before numbering/padding/slicing
        if use_two_stage and target_plays:
            target_plays, bad_plays = filter_valid_stage1_plays(target_plays, MIN_RAW_PLAY_DURATION_SEC)
            for bp in bad_plays:
                db.delete_play(bp["id"])
            for tp in target_plays:
                raw_dur = float(tp["end_sec"]) - float(tp["start_sec"])
                if raw_dur > MAX_RAW_PLAY_DURATION_SEC:
                    prev_notes = str(tp.get("notes") or "").strip()
                    new_notes = (
                        prev_notes
                        if "long clip (>22s)" in prev_notes.lower()
                        else f"{prev_notes} {LONG_CLIP_NOTE}".strip()
                    )
                    logger.warning(
                        "Stage 1 long clip flagged pre-pad (play_id=%d, raw=%.2fs > %.1fs): %s",
                        tp["id"],
                        raw_dur,
                        MAX_RAW_PLAY_DURATION_SEC,
                        LONG_CLIP_NOTE,
                    )
                    db.update_play(tp["id"], {"needs_review": 1, "notes": new_notes})
                    tp["needs_review"] = 1
                    tp["notes"] = new_notes
        db.renumber_plays(game_id)
        valid_ids = {p["id"] for p in target_plays}
        target_plays = sorted(
            (p for p in db.list_plays(game_id) if p["id"] in valid_ids),
            key=lambda p: (float(p["start_sec"]), int(p["play_number"]), int(p["id"])),
        )
        deduped = target_plays

        # Stage 1c (Clip Slicing) + Stage 2 (Detailed Per-Clip Analysis via models/gemini-3.8-flash)
        if use_two_stage and target_plays:
            total_clips = len(target_plays)
            sliced_entries: list[tuple[dict[str, Any], Path]] = []

            # Pad Gemini Stage 1 windows (-2.0s / +3.5s); local Stage 1 already padded (-2.0s / +3.0s whistle or +2.0s calm)
            if local_stats is None:
                video_duration = max((float(sg.end_offset_sec) for sg in segments), default=0.0) or None
                padded_by_id = {pp["id"]: pp for pp in pad_play_window(target_plays, video_duration)}
                for tp in target_plays:
                    pp = padded_by_id.get(tp["id"])
                    if pp and (pp["start_sec"] != tp["start_sec"] or pp["end_sec"] != tp["end_sec"]):
                        db.update_play(tp["id"], {"start_sec": pp["start_sec"], "end_sec": pp["end_sec"]})
                        tp["start_sec"], tp["end_sec"] = pp["start_sec"], pp["end_sec"]
            # Final sort + sequential play_number (1, 2, 3...) strictly by start_sec before slicing
            db.renumber_plays(game_id)
            target_plays = sorted(
                (p for p in db.list_plays(game_id) if p["id"] in valid_ids),
                key=lambda p: (int(p["play_number"]), float(p["start_sec"]), int(p["id"])),
            )
            deduped = target_plays

            # Stage 1c: Slice individual play clips sequentially via fast lossless stream copy (-c copy)
            t_slice_all = time.monotonic()
            logger.info("Stage 1c: starting sequential lossless (-c copy) slicing for %d play(s)", total_clips)
            for c_idx, play in enumerate(target_plays, start=1):
                _raise_if_cancelled(f"before clip slice {c_idx}/{total_clips}")
                s_pct = 45 + int((c_idx / max(1, total_clips)) * 15)
                s_msg = f"Stage 1: Slicing play clip {c_idx} of {total_clips} ({play['start_sec']:.1f}s–{play['end_sec']:.1f}s)..."
                db.update_analysis_job(job_id, status="analyzing", progress_pct=s_pct, message=s_msg)
                if tracker:
                    t_pct = s_pct if manage_tracker_lifecycle else (70 + int((c_idx / max(1, total_clips)) * 8))
                    tracker.update(
                        stage="slicing",
                        clips=(c_idx, total_clips),
                        plays_detected=total_clips,
                        progress_pct=t_pct,
                        message=s_msg,
                    )
                clip_out = settings.clips_dir / f"game_{game_id}" / f"play_{play['id']}.mp4"
                slice_play_clip(video_path, play["start_sec"], play["end_sec"], clip_out, accurate=False)
                db.update_play(play["id"], {"clip_path": str(clip_out)})
                sliced_entries.append((play, clip_out))
                _raise_if_cancelled(f"after clip slice {c_idx}/{total_clips}")

            slice_elapsed_sec = time.monotonic() - t_slice_all
            logger.info(
                "Stage 1c: finished slicing %d clip(s) sequentially (-c copy) in %.2fs",
                len(sliced_entries),
                slice_elapsed_sec,
            )

            # Stage 2: Detailed play & stat analysis on sliced play clips with <= 5 RPM pacing + retries + hard timeout
            flagged_missing_play_ids = _run_stage2_analysis_entries(
                db=db,
                settings=settings,
                game_id=game_id,
                job_id=job_id,
                sliced_entries=sliced_entries,
                ana_model=ana_model,
                ana_thinking=ana_thinking,
                rpm_delay_sec=rpm_delay_sec,
                stage2_batch_size=stage2_batch_size,
                proxy_dir=proxy_dir,
                team_profile=team_profile,
                roster=roster,
                playbook_files=playbook_files,
                playbook_items=playbook_items,
                game_context=game_context,
                stage2_prompt=stage2_prompt,
                use_single_clip_override=use_single_clip_override,
                active_stage2_clip_fn=active_stage2_clip_fn,
                active_stage2_batch_fn=active_stage2_batch_fn,
                s2_accepts_prompt=s2_accepts_prompt,
                s2_accepts_playbook=s2_accepts_playbook,
                s2_accepts_thinking=s2_accepts_thinking,
                s2_accepts_on_retry=s2_accepts_on_retry,
                s2_accepts_sleep=s2_accepts_sleep,
                tracker=tracker,
                manage_tracker_lifecycle=manage_tracker_lifecycle,
                sleep_fn=sleep_fn,
                video_processing_mode=effective_vproc_mode,
                staged_tag_mode=effective_staged_tag_mode,
                tokens_summary_out=stage2_tokens_summary,
            )
        else:
            slice_elapsed_sec = 0.0
            flagged_missing_play_ids = []

        if tracker:
            tracker.update(
                stage="cleanup",
                mark_pill_done="analyze",
                progress_pct=95,
                plays_detected=len(deduped),
                message="Chaining D&D + 2-pt sequence flags & cleaning up temp proxies/batch reels...",
            )

        from backend.down_distance import recompute_all_calculated_dd

        recompute_all_calculated_dd(db, game_id, update_unlocked_active=True)

        stage2_tokens_total = int(stage2_tokens_summary.get("total_tokens") or 0)
        stage2_tokens_seen = bool(stage2_tokens_summary.get("seen"))
        combined_tokens_note = ""
        if stage1_tokens_seen or stage2_tokens_seen:
            combined_total = stage1_tokens_total + stage2_tokens_total
            combined_tokens_note = (
                f", total_tokens={combined_total} "
                f"(Stage1={stage1_tokens_total if stage1_tokens_seen else 'n/a'}, "
                f"Stage2={stage2_tokens_total if stage2_tokens_seen else 'n/a'})"
            )
            logger.info(
                "Gemini analysis job #%d token summary (processing=%s, trial=%ss): total_tokens=%d "
                "(stage1=%s, stage2=%s)",
                job_id,
                effective_vproc_mode,
                effective_max_trial,
                combined_total,
                stage1_tokens_total if stage1_tokens_seen else "n/a",
                stage2_tokens_total if stage2_tokens_seen else "n/a",
            )

        if use_two_stage:
            missing_note = (
                f" ({len(flagged_missing_play_ids)} play(s) flagged for manual review: play_id {flagged_missing_play_ids})"
                if flagged_missing_play_ids
                else ""
            )
            slice_note = f", sliced in {slice_elapsed_sec:.1f}s" if target_plays else ""
            trial_done_note = f", trial={effective_max_trial}s" if effective_max_trial > 0 else ""
            s1_label = (
                f"local (whistle={local_stats['whistle_trimmed_count']}, motion={local_stats['motion_fallback_count']}, cache_hit={local_stats['cache_hit']})"
                if local_stats is not None
                else seg_model
            )
            final_msg = (
                f"Detected, sliced & analysed {len(deduped)} play(s) "
                f"(Stage 1: {s1_label} → Stage 2: {ana_model}, processing={effective_vproc_mode}, "
                f"batch={stage2_batch_size}{trial_done_note}{slice_note}{combined_tokens_note}){ctx_note}{missing_note}. "
                "Temporary proxies cleaned up (multi-part play clips analysed)."
            )
        else:
            final_msg = (
                f"Detected {len(deduped)} plays via {ana_model} "
                f"(processing={effective_vproc_mode}{combined_tokens_note}){ctx_note}. "
                "Temporary proxy segments cleaned up."
            )

        esc_stop = str(stage2_tokens_summary.get("escalation_stopped_reason") or "").strip()
        if esc_stop:
            final_msg = f"{final_msg} [Pass 3.5 stopped early: {esc_stop}]"

        job_succeeded = True
        cleanup_proxy_dir(proxy_dir)
        db.update_analysis_job(
            job_id,
            status="completed",
            progress_pct=100,
            plays_detected=len(deduped),
            proxies_cleaned=1,
            message=final_msg,
        )
        if tracker and manage_tracker_lifecycle:
            tracker.complete(message=final_msg, plays_detected=len(deduped))
    except _JobCancelledError as cancel_exc:
        cancel_msg = (
            f"{cancel_exc} ({len(checkpointed_plays)} play(s) preserved in SQLite; cached proxies kept for resume.)"
        )
        logger.warning("Gemini analysis job #%d cancelled: %s", job_id, cancel_msg)
        db.update_analysis_job(
            job_id,
            status="cancelled",
            error="",
            plays_detected=len(checkpointed_plays),
            proxies_cleaned=0,
            message=cancel_msg,
        )
        if tracker and manage_tracker_lifecycle:
            tracker.cancel(message=cancel_msg)
    except Exception as exc:
        err_str = str(exc)
        logger.error("Gemini analysis job #%d failed:\n%s", job_id, traceback.format_exc())
        saved_note = (
            f" ({len(checkpointed_plays)} play(s) from earlier segments kept in SQLite; cached proxies preserved for fast retry.)"
            if checkpointed_plays
            else " (Cached proxy segments preserved on disk for fast retry.)"
        )
        fail_msg = f"Analysis failed: {err_str}{saved_note}"
        db.update_analysis_job(
            job_id,
            status="failed",
            error=err_str,
            plays_detected=len(checkpointed_plays),
            proxies_cleaned=0,
            message=fail_msg,
        )
        if tracker:
            if manage_tracker_lifecycle:
                tracker.fail(err_str, message=fail_msg)
            else:
                tracker.update(add_error=err_str)
    finally:
        if job_succeeded:
            cleanup_proxy_dir(proxy_dir)
            db.update_analysis_job(job_id, proxies_cleaned=1)
        elif proxy_dir.is_dir():
            # Clean any temporary Stage 2 mini-reel scratch files while preserving cached proxy_seg_*.mp4 files
            for tmp_reel in proxy_dir.glob("stage2_batch_*.mp4"):
                tmp_reel.unlink(missing_ok=True)
            for tmp_list in proxy_dir.glob("stage2_batch_*.concat.txt"):
                tmp_list.unlink(missing_ok=True)

    return db.get_analysis_job(job_id)  # type: ignore[return-value]


def _run_stage2_analysis_entries(
    *,
    db: Database,
    settings: Settings,
    game_id: int,
    job_id: int,
    sliced_entries: list[tuple[dict[str, Any], Path]],
    ana_model: str,
    ana_thinking: str,
    rpm_delay_sec: float,
    stage2_batch_size: int,
    proxy_dir: Path,
    team_profile: dict[str, Any],
    roster: list[dict[str, Any]],
    playbook_files: list[dict[str, Any]],
    playbook_items: list[dict[str, Any]],
    game_context: dict[str, Any],
    stage2_prompt: str,
    use_single_clip_override: bool,
    active_stage2_clip_fn: Callable[..., dict[str, Any]],
    active_stage2_batch_fn: Callable[..., tuple[dict[int, dict[str, Any]], list[int]]],
    s2_accepts_prompt: bool,
    s2_accepts_playbook: bool,
    s2_accepts_thinking: bool,
    s2_accepts_on_retry: bool,
    s2_accepts_sleep: bool,
    tracker: Any = None,
    manage_tracker_lifecycle: bool = True,
    sleep_fn: Callable[[float], None] = time.sleep,
    batch_timeout_sec: float | None = None,
    batch_max_retries: int = STAGE2_BATCH_MAX_RETRIES,
    video_processing_mode: str = DEFAULT_VIDEO_PROCESSING_MODE,
    staged_tag_mode: str | None = None,
    tokens_summary_out: dict[str, Any] | None = None,
) -> list[int]:
    """Run Stage 2 analysis across sliced play clips with hard timeouts, retry/backoff, dead-ball & error flagging."""
    import inspect

    if (
        bool(resolve_two_stage_gemini_config(settings).get("staged_review", True))
        and not use_single_clip_override
        and active_stage2_batch_fn is analyze_clip_batch_with_gemini
    ):
        from backend import staged_review as _sr

        failed_ids = _sr.run_staged_review(
            db=db,
            settings=settings,
            game_id=game_id,
            job_id=job_id,
            entries=sliced_entries,
            stages=_sr.parse_stages(settings.staged_auto_stages),
            model_name=ana_model,
            rpm_delay_sec=rpm_delay_sec,
            team_profile=team_profile,
            game_context=game_context,
            playbook_items=playbook_items,
            roster=roster,
            tracker=tracker,
            manage_tracker_lifecycle=manage_tracker_lifecycle,
            sleep_fn=sleep_fn,
            staged_tag_mode=staged_tag_mode,
            tokens_summary_out=tokens_summary_out,
        )
        return failed_ids

    mode = normalize_video_processing_mode(video_processing_mode)
    effective_batch_timeout_sec = (
        float(batch_timeout_sec)
        if batch_timeout_sec is not None
        else float(
            STAGE2_AGENTIC_BATCH_TIMEOUT_SEC
            if mode in ("agentic", "auto")
            else STAGE2_BATCH_TIMEOUT_SEC
        )
    )
    stage2_tokens_total = 0
    stage2_tokens_seen = False
    total_clips = len(sliced_entries)
    last_call_mono: float | None = None
    flagged_missing_play_ids: list[int] = []

    def _refresh_tightened_clip(play_row: dict[str, Any], new_start: float, new_end: float) -> str:
        """Unlink stale clip inside settings.clips_dir and re-slice if raw video exists; else return ''."""
        clips_root = Path(settings.clips_dir).resolve()
        old_raw = str(play_row.get("clip_path") or "").strip()
        cand_paths = [clips_root / f"game_{game_id}" / f"play_{play_row['id']}.mp4"]
        if old_raw:
            cand_paths.append(Path(old_raw))
        for cp in cand_paths:
            try:
                resolved = cp.resolve()
                resolved.relative_to(clips_root)
                resolved.unlink(missing_ok=True)
            except (ValueError, OSError):
                pass
        game_row = db.get_game(game_id) or {}
        raw_v = Path(str(game_row.get("video_path") or ""))
        if raw_v.is_file():
            out_clip = clips_root / f"game_{game_id}" / f"play_{play_row['id']}.mp4"
            out_clip.parent.mkdir(parents=True, exist_ok=True)
            try:
                slice_play_clip(raw_v, new_start, new_end, out_clip, accurate=False)
                return str(out_clip)
            except Exception as slice_exc:
                logger.warning(
                    "Failed re-slicing tightened clip for play_id=%s: %s",
                    play_row["id"],
                    slice_exc,
                )
        return ""

    def _wait_for_rpm_slot(label: str, completed_clips_so_far: int) -> None:
        nonlocal last_call_mono
        if tracker and hasattr(tracker, "is_cancelled") and tracker.is_cancelled():
            raise _JobCancelledError("Job cancelled by user before Stage 2 batch.")
        if last_call_mono is not None and rpm_delay_sec > 0:
            elapsed_since_last = time.monotonic() - last_call_mono
            remaining_wait = rpm_delay_sec - elapsed_since_last
            if remaining_wait > 0.05:
                pace_msg = (
                    f"Stage 2: Rate-limit pacing ({remaining_wait:.1f}s for <=5 RPM) "
                    f"before {label}..."
                )
                logger.info(pace_msg)
                db.update_analysis_job(job_id, status="analyzing", message=pace_msg)
                if tracker:
                    tracker.update(
                        stage="analyzing",
                        clips=(completed_clips_so_far, total_clips),
                        message=pace_msg,
                    )
                _sleep_with_cancel(remaining_wait, sleep_fn, tracker=tracker)

    if use_single_clip_override:
        c_params = inspect.signature(active_stage2_clip_fn).parameters
        c_has_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in c_params.values())
        c_accepts_vproc = "video_processing_mode" in c_params or c_has_kw
        c_accepts_usage = "usage_out" in c_params or c_has_kw
        for c_idx, (play, clip_out) in enumerate(sliced_entries, start=1):
            _wait_for_rpm_slot(f"clip {c_idx} of {total_clips}", c_idx - 1)
            a_pct = 60 + int(((c_idx - 1) / max(1, total_clips)) * 33)
            a_msg = (
                f"Stage 2: Analysing play clip {c_idx} of {total_clips} "
                f"via {ana_model} (processing={mode}, thinking={ana_thinking})..."
            )
            db.update_analysis_job(job_id, status="analyzing", progress_pct=a_pct, message=a_msg)
            if tracker:
                t_pct = a_pct if manage_tracker_lifecycle else (78 + int(((c_idx - 1) / max(1, total_clips)) * 15))
                tracker.update(
                    stage="analyzing",
                    clips=(c_idx, total_clips),
                    plays_detected=total_clips,
                    progress_pct=t_pct,
                    message=a_msg,
                )

            def _on_s2_clip_retry(attempt: int, max_attempts: int, wait_sec: float, _exc: Exception) -> None:
                retry_msg = (
                    f"Stage 2 rate-limited (429) on clip {c_idx}/{total_clips} — "
                    f"retrying in {wait_sec:.0f}s (attempt {attempt + 1}/{max_attempts})..."
                )
                db.update_analysis_job(job_id, status="analyzing", message=retry_msg)
                if tracker:
                    tracker.update(stage="analyzing", clips=(c_idx, total_clips), message=retry_msg)

            s2_kwargs: dict[str, Any] = {}
            if s2_accepts_prompt:
                s2_kwargs["prompt"] = stage2_prompt
            if s2_accepts_playbook:
                s2_kwargs["playbook_files"] = playbook_files
            if s2_accepts_thinking:
                s2_kwargs["thinking_level"] = ana_thinking
            if c_accepts_vproc:
                s2_kwargs["video_processing_mode"] = mode
            clip_usage: dict[str, Any] = {}
            if c_accepts_usage:
                s2_kwargs["usage_out"] = clip_usage
            if s2_accepts_on_retry:
                s2_kwargs["on_retry"] = _on_s2_clip_retry
            if s2_accepts_sleep:
                s2_kwargs["sleep_fn"] = sleep_fn

            last_call_mono = time.monotonic()
            tagged = active_stage2_clip_fn(
                clip_out,
                play["start_sec"],
                play["end_sec"],
                settings.gemini_api_key,
                ana_model,
                **s2_kwargs,
            )
            if clip_usage.get("total_tokens") is not None:
                stage2_tokens_total += int(clip_usage["total_tokens"])
                stage2_tokens_seen = True
            if isinstance(tagged, dict):
                update_fields = {
                    k: v
                    for k, v in tagged.items()
                    if k not in ("start_sec", "end_sec", "clip_path", "play_number")
                }
                _mark_dead_ball_if_detected(update_fields, raw_item=tagged)
                if update_fields:
                    existing_row = db.get_play(play["id"])
                    if existing_row and existing_row.get("dd_locked"):
                        update_fields.pop("down", None)
                        update_fields.pop("distance", None)
                    else:
                        if update_fields.get("down") is None and existing_row and existing_row.get("down") is not None:
                            update_fields.pop("down", None)
                        if update_fields.get("distance") is None and existing_row and existing_row.get("distance") is not None:
                            update_fields.pop("distance", None)
                    db.update_play(play["id"], update_fields)
                    logger.info(
                        "Stage 2 SQLite saved play_id=%d (stage2_status=%s, phase=%s, play_type=%s, down=%s, distance=%s)",
                        play["id"],
                        update_fields.get("stage2_status"),
                        update_fields.get("phase"),
                        update_fields.get("play_type"),
                        update_fields.get("down"),
                        update_fields.get("distance"),
                    )
        return flagged_missing_play_ids

    # Default Stage 2 Multi-Part Batched Analysis (batches of STAGE2_BATCH_SIZE, default 3)
    batches = [
        sliced_entries[i : i + stage2_batch_size]
        for i in range(0, len(sliced_entries), stage2_batch_size)
    ]
    total_batches = len(batches)
    clips_done = 0
    b_params = inspect.signature(active_stage2_batch_fn).parameters
    b_has_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in b_params.values())

    for b_idx, batch in enumerate(batches, start=1):
        if tracker and hasattr(tracker, "is_cancelled") and tracker.is_cancelled():
            raise _JobCancelledError("Job cancelled by user before Stage 2 batch.")
        batch_ids = [int(p["id"]) for p, _ in batch]
        batch_label = f"batch {b_idx} of {total_batches} ({len(batch)} clip(s): play_id {batch_ids})"
        accumulated: dict[int, dict[str, Any]] = {}
        missing_ids: list[int] = list(batch_ids)
        last_batch_err = ""
        had_exception = False
        skip_rpm_wait_next = False

        def _run_batch_attempt(
            attempt_num: int,
            max_attempts_label: int,
            entries_to_run: list[tuple[dict[str, Any], Path]],
        ) -> tuple[dict[int, dict[str, Any]], list[int]]:
            nonlocal last_call_mono, skip_rpm_wait_next
            if skip_rpm_wait_next:
                skip_rpm_wait_next = False
            else:
                _wait_for_rpm_slot(
                    f"{batch_label}" + (" (retry)" if attempt_num > 1 else ""),
                    clips_done,
                )
            a_pct = 60 + int(((b_idx - 1) / max(1, total_batches)) * 33)
            a_msg = (
                f"Stage 2: Analysing {batch_label} via {ana_model} (thinking={ana_thinking})"
                + (f" [retry {attempt_num - 1}/{max_attempts_label - 1}]..." if attempt_num > 1 else "...")
            )
            logger.info(a_msg)
            db.update_analysis_job(job_id, status="analyzing", progress_pct=a_pct, message=a_msg)
            if tracker:
                t_pct = a_pct if manage_tracker_lifecycle else (78 + int(((b_idx - 1) / max(1, total_batches)) * 15))
                tracker.update(
                    stage="analyzing",
                    clips=(clips_done, total_clips),
                    plays_detected=total_clips,
                    progress_pct=t_pct,
                    message=a_msg,
                )

            def _on_s2_batch_429(attempt: int, max_attempts: int, wait_sec: float, _exc: Exception) -> None:
                retry_msg = (
                    f"Stage 2 rate-limited (429) on batch {b_idx}/{total_batches} — "
                    f"retrying in {wait_sec:.0f}s (attempt {attempt + 1}/{max_attempts})..."
                )
                logger.warning(retry_msg)
                db.update_analysis_job(job_id, status="analyzing", message=retry_msg)
                if tracker:
                    tracker.update(stage="analyzing", clips=(clips_done, total_clips), message=retry_msg)

            extra_b: dict[str, Any] = {}
            if "playbook_items" in b_params or b_has_kw:
                extra_b["playbook_items"] = playbook_items
            if "game_context" in b_params or b_has_kw:
                extra_b["game_context"] = game_context
            if "video_processing_mode" in b_params or b_has_kw:
                extra_b["video_processing_mode"] = mode

            batch_usage: dict[str, Any] = {}
            if "usage_out" in b_params or b_has_kw:
                extra_b["usage_out"] = batch_usage

            tracked_remotes: list[str] = []
            tracked_reels: list[Path] = []
            if "uploaded_remotes_out" in b_params or b_has_kw:
                extra_b["uploaded_remotes_out"] = tracked_remotes
            if "reel_path_out" in b_params or b_has_kw:
                extra_b["reel_path_out"] = tracked_reels

            last_call_mono = time.monotonic()
            try:
                with _HeartbeatLogger(
                    f"Stage 2 {ana_model} ({mode})",
                    stage="analyzing",
                    item_label=f"batch {b_idx}/{total_batches} play_id={batch_ids}",
                ):
                    res_tuple = _run_with_hard_timeout(
                        lambda: active_stage2_batch_fn(
                            entries_to_run,
                            api_key=settings.gemini_api_key,
                            model_name=ana_model,
                            temp_dir=proxy_dir,
                            batch_index=b_idx,
                            team_profile=team_profile,
                            roster=roster,
                            playbook_files=playbook_files,
                            thinking_level=ana_thinking,
                            on_retry=_on_s2_batch_429,
                            sleep_fn=sleep_fn,
                            **extra_b,
                        ),
                        timeout_sec=effective_batch_timeout_sec,
                        label=f"Stage 2 {batch_label}",
                    )
                if batch_usage.get("total_tokens") is not None:
                    nonlocal stage2_tokens_total, stage2_tokens_seen
                    stage2_tokens_total += int(batch_usage["total_tokens"])
                    stage2_tokens_seen = True
                logger.info(
                    "Stage 2 %s attempt %d token usage (processing=%s): %s",
                    batch_label,
                    attempt_num,
                    mode,
                    format_token_usage_log(batch_usage),
                )
                return res_tuple
            finally:
                # Guarantee cleanup even if the batch worker thread exceeded the hard timeout
                for rp in tracked_reels:
                    rp.unlink(missing_ok=True)
                for r_name in list(tracked_remotes):
                    try:
                        delete_gemini_file(r_name, api_key=settings.gemini_api_key)
                        logger.info("Stage 2 batch #%d (finally): deleted remote file %s", b_idx, r_name)
                    except Exception:
                        pass

        # Attempt 1 + up to 2 retries on timeout/429/503/JSON errors; 1 retry on valid-but-incomplete play_ids
        max_error_attempts = 1 + max(0, int(batch_max_retries))
        attempt_num = 0
        while attempt_num < max_error_attempts:
            attempt_num += 1
            try:
                mapped, _missing = _run_batch_attempt(attempt_num, max_error_attempts, batch)
                accumulated.update(mapped)
                missing_ids = [pid for pid in batch_ids if pid not in accumulated]
                if not missing_ids:
                    break
                last_batch_err = f"Missing play_id(s) {missing_ids} in batch {b_idx} response"
                # Valid JSON with missing play_ids retries once (max 2 total attempts)
                if attempt_num >= 2:
                    break
                warn_msg = (
                    f"Stage 2 batch {b_idx}/{total_batches} incomplete ({last_batch_err}) — "
                    "retrying batch once..."
                )
                logger.warning(warn_msg)
                db.update_analysis_job(job_id, status="analyzing", message=warn_msg)
                if tracker:
                    tracker.update(stage="analyzing", clips=(clips_done, total_clips), message=warn_msg)
            except _JobCancelledError:
                raise
            except Exception as batch_exc:
                had_exception = True
                last_batch_err = str(batch_exc)
                missing_ids = [pid for pid in batch_ids if pid not in accumulated]
                logger.error(
                    "Stage 2 batch %d/%d error (attempt %d/%d): %s\n%s",
                    b_idx,
                    total_batches,
                    attempt_num,
                    max_error_attempts,
                    last_batch_err,
                    traceback.format_exc(),
                )
                if attempt_num >= max_error_attempts or not is_retryable_stage2_error(batch_exc):
                    break
                retry_hint = extract_retry_after_sec(batch_exc)
                backoff_sec = (
                    max(rpm_delay_sec, retry_hint)
                    if retry_hint is not None
                    else min(60.0, max(rpm_delay_sec, 4.0 * (2 ** (attempt_num - 1))))
                )
                warn_msg = (
                    f"Stage 2 batch {b_idx}/{total_batches} transient error ({last_batch_err[:100]}) — "
                    f"backing off {backoff_sec:.0f}s before retry {attempt_num}/{batch_max_retries}..."
                )
                logger.warning(warn_msg)
                db.update_analysis_job(job_id, status="analyzing", message=warn_msg)
                if tracker:
                    tracker.update(stage="analyzing", clips=(clips_done, total_clips), message=warn_msg)
                _sleep_with_cancel(backoff_sec, sleep_fn, tracker=tracker)
                skip_rpm_wait_next = True

        # Persist all mapped play_ids back to SQLite
        for pid, tagged in accumulated.items():
            tightened_flag = bool(tagged.get("_tightened_bounds"))
            update_fields = {
                k: v
                for k, v in tagged.items()
                if k not in ("play_id", "start_sec", "end_sec", "clip_path", "play_number", "_tightened_bounds")
            }
            if update_fields.get("stage2_status") not in ("dead_ball", "done"):
                _mark_dead_ball_if_detected(update_fields, raw_item=tagged)
            if update_fields:
                existing_row = db.get_play(pid)
                if tightened_flag and existing_row:
                    old_s = float(existing_row["start_sec"])
                    old_e = float(existing_row["end_sec"])
                    t_s = float(tagged.get("start_sec", old_s))
                    t_e = float(tagged.get("end_sec", old_e))
                    if (
                        t_s >= old_s
                        and t_e <= old_e
                        and (t_e - t_s) >= 2.0
                        and (abs(t_s - old_s) > 0.05 or abs(t_e - old_e) > 0.05)
                    ):
                        update_fields["start_sec"] = round(t_s, 2)
                        update_fields["end_sec"] = round(t_e, 2)
                        update_fields["clip_path"] = _refresh_tightened_clip(
                            existing_row, update_fields["start_sec"], update_fields["end_sec"]
                        )
                if existing_row and existing_row.get("dd_locked"):
                    update_fields.pop("down", None)
                    update_fields.pop("distance", None)
                else:
                    if update_fields.get("down") is None and existing_row and existing_row.get("down") is not None:
                        update_fields.pop("down", None)
                    if update_fields.get("distance") is None and existing_row and existing_row.get("distance") is not None:
                        update_fields.pop("distance", None)
                existing_notes = str((existing_row or {}).get("notes") or "")
                if "long clip (>22s)" in existing_notes.lower():
                    update_fields["needs_review"] = 1
                    cur_notes = str(update_fields.get("notes") or "").strip()
                    if "long clip (>22s)" not in cur_notes.lower():
                        update_fields["notes"] = f"{LONG_CLIP_NOTE} | {cur_notes}".strip(" |") if cur_notes else LONG_CLIP_NOTE
                db.update_play(pid, update_fields)
                logger.info(
                    "Stage 2 SQLite saved play_id=%d (stage2_status=%s, needs_review=%s, phase=%s, play_type=%s, down=%s, distance=%s)",
                    pid,
                    update_fields.get("stage2_status"),
                    update_fields.get("needs_review"),
                    update_fields.get("phase"),
                    update_fields.get("play_type"),
                    update_fields.get("down"),
                    update_fields.get("distance"),
                )

        # Flag any play_ids still missing/failed as stage2_error (visible in Needs Review) and CONTINUE!
        for missing_pid in missing_ids:
            flagged_missing_play_ids.append(missing_pid)
            existing_p = db.get_play(missing_pid)
            if had_exception:
                flag_note = f"[stage2_error: {last_batch_err[:120]}]"
            else:
                flag_note = (
                    f"[Stage 2 AI incomplete: {last_batch_err[:120]}]"
                    if last_batch_err
                    else "[Stage 2 AI analysis incomplete — manual review needed]"
                )
            prev_notes = (existing_p.get("notes") or "").strip() if existing_p else ""
            new_notes = f"{prev_notes} {flag_note}".strip() if prev_notes else flag_note
            db.update_play(
                missing_pid,
                {
                    "notes": new_notes,
                    "ai_confidence": 0.0,
                    "needs_review": 1,
                    "stage2_status": "stage2_error",
                },
            )
            logger.warning("Stage 2 SQLite flagged play_id=%d as stage2_error (needs_review=1)", missing_pid)

        clips_done += len(batch)
        if tracker and hasattr(tracker, "is_cancelled") and tracker.is_cancelled():
            raise _JobCancelledError(f"Job cancelled by user after Stage 2 batch {b_idx}/{total_batches}.")
        done_a_pct = 60 + int((b_idx / max(1, total_batches)) * 33)
        done_a_msg = (
            f"Stage 2: Completed batch {b_idx} of {total_batches} "
            f"({clips_done}/{total_clips} clips) via {ana_model}."
        )
        logger.info(done_a_msg)
        db.update_analysis_job(job_id, status="analyzing", progress_pct=done_a_pct, message=done_a_msg)
        if tracker:
            t_pct = done_a_pct if manage_tracker_lifecycle else (78 + int((b_idx / max(1, total_batches)) * 15))
            tracker.update(
                stage="analyzing",
                clips=(clips_done, total_clips),
                plays_detected=total_clips,
                progress_pct=t_pct,
                message=done_a_msg,
            )

    if tokens_summary_out is not None:
        tokens_summary_out["total_tokens"] = stage2_tokens_total
        tokens_summary_out["seen"] = stage2_tokens_seen
    return flagged_missing_play_ids


def run_resume_stage2_job(
    db: Database,
    settings: Settings,
    game_id: int,
    job_id: int,
    *,
    batch_analyzer: Callable[..., tuple[dict[int, dict[str, Any]], list[int]]] | None = None,
    tracker: Any = None,
    manage_tracker_lifecycle: bool = True,
    sleep_fn: Callable[[float], None] = time.sleep,
    video_processing_mode: str | None = None,
    staged_tag_mode: str | None = None,
) -> dict[str, Any]:
    """Resume Stage 2 analysis ONLY on unanalyzed / stage2_error clips without re-running Stage 1."""
    game = db.get_game(game_id)
    if not game:
        msg = "Game not found."
        db.update_analysis_job(job_id, status="failed", error=msg, message=msg)
        if tracker and manage_tracker_lifecycle:
            tracker.fail(msg)
        return db.get_analysis_job(job_id)  # type: ignore[return-value]

    if not settings.gemini_api_key:
        msg = "GEMINI_API_KEY is not configured in .env."
        db.update_analysis_job(job_id, status="failed", error=msg, message=msg)
        if tracker and manage_tracker_lifecycle:
            tracker.fail(msg)
        return db.get_analysis_job(job_id)  # type: ignore[return-value]

    target_plays = db.list_unanalyzed_stage2_plays(game_id)
    if not target_plays:
        msg = "All clips are already analysed by Stage 2 — nothing to resume."
        db.update_analysis_job(job_id, status="completed", progress_pct=100, message=msg)
        if tracker and manage_tracker_lifecycle:
            tracker.complete(message=msg, plays_detected=len(db.list_plays(game_id)))
        return db.get_analysis_job(job_id)  # type: ignore[return-value]

    try:
        gcfg = resolve_two_stage_gemini_config(settings)
        ana_model: str = gcfg["analysis_model"]
        ana_thinking: str = gcfg["analysis_thinking_level"]
        rpm_delay_sec: float = gcfg["analysis_rpm_delay_sec"]
        effective_vproc_mode: str = normalize_video_processing_mode(
            video_processing_mode if (video_processing_mode is not None and str(video_processing_mode).strip()) else gcfg["video_processing_mode"]
        )
        effective_staged_tag_mode: str = normalize_staged_tag_mode(
            staged_tag_mode if (staged_tag_mode is not None and str(staged_tag_mode).strip()) else gcfg["staged_tag_mode"]
        )
        stage2_batch_size: int = max(
            1,
            int(gcfg["agentic_stage2_batch_size"])
            if effective_vproc_mode in ("agentic", "auto")
            else int(gcfg["stage2_batch_size"]),
        )
        stage2_tokens_summary: dict[str, Any] = {"total_tokens": 0, "seen": False}

        team_profile = db.get_team_profile()
        roster = db.list_roster()
        playbook_items = db.list_playbook_items()
        playbook_files = [
            pf for pf in db.list_playbook_files() if pf.get("stored_path") and Path(pf["stored_path"]).is_file()
        ]
        game_context = {
            "home_away": game.get("home_away") or "Home",
            "opponent_jersey_color": game.get("opponent_jersey_color") or "",
            "opponent": game.get("opponent") or "",
        }
        stage2_prompt = build_clip_analysis_prompt(team_profile, roster, playbook_files, playbook_items, game_context)
        video_path = Path(game["video_path"]) if game.get("video_path") else None
        temp_dir = settings.proxies_dir / f"resume_stage2_game_{game_id}"
        temp_dir.mkdir(parents=True, exist_ok=True)
        active_stage2_batch_fn = batch_analyzer or analyze_clip_batch_with_gemini
    except Exception as setup_exc:
        err_str = str(setup_exc)
        logger.error("Resume Stage 2 job #%d setup failed:\n%s", job_id, traceback.format_exc())
        db.update_analysis_job(job_id, status="failed", error=err_str, message=f"Resume Stage 2 setup failed: {err_str}")
        if tracker and manage_tracker_lifecycle:
            tracker.fail(err_str, message=f"Resume Stage 2 setup failed: {err_str}")
        return db.get_analysis_job(job_id)  # type: ignore[return-value]

    try:
        sliced_entries: list[tuple[dict[str, Any], Path]] = []
        total_clips = len(target_plays)
        for idx, play in enumerate(target_plays, start=1):
            if tracker and hasattr(tracker, "is_cancelled") and tracker.is_cancelled():
                raise _JobCancelledError("Resume Stage 2 cancelled by user.")
            clip_out = (
                Path(play["clip_path"])
                if play.get("clip_path")
                else settings.clips_dir / f"game_{game_id}" / f"play_{play['id']}.mp4"
            )
            if not clip_out.is_file():
                if not video_path or not video_path.is_file():
                    logger.warning("Resume Stage 2: clip missing & raw MP4 absent for play_id=%d; flagging", play["id"])
                    db.update_play(
                        play["id"],
                        {
                            "needs_review": 1,
                            "stage2_status": "stage2_error",
                            "notes": ((play.get("notes") or "") + " [stage2_error: clip file missing]").strip(),
                        },
                    )
                    continue
                clip_out = settings.clips_dir / f"game_{game_id}" / f"play_{play['id']}.mp4"
                slice_play_clip(video_path, play["start_sec"], play["end_sec"], clip_out, accurate=False)
                db.update_play(play["id"], {"clip_path": str(clip_out)})
            sliced_entries.append((play, clip_out))

        db.update_analysis_job(
            job_id,
            status="analyzing",
            progress_pct=55,
            plays_detected=len(sliced_entries),
            message=(
                f"Resuming Stage 2 on {len(sliced_entries)} unanalyzed clip(s) "
                f"via {ana_model} (processing={effective_vproc_mode})..."
            ),
        )
        if tracker:
            tracker.update(
                stage="analyzing",
                mark_pill_done="proxy_clip",
                clips=(0, len(sliced_entries)),
                plays_detected=len(sliced_entries),
                progress_pct=55,
                message=(
                    f"Resuming Stage 2 on {len(sliced_entries)} unanalyzed clip(s) "
                    f"via {ana_model} (processing={effective_vproc_mode})..."
                ),
            )

        flagged = _run_stage2_analysis_entries(
            db=db,
            settings=settings,
            game_id=game_id,
            job_id=job_id,
            sliced_entries=sliced_entries,
            ana_model=ana_model,
            ana_thinking=ana_thinking,
            rpm_delay_sec=rpm_delay_sec,
            stage2_batch_size=stage2_batch_size,
            proxy_dir=temp_dir,
            team_profile=team_profile,
            roster=roster,
            playbook_files=playbook_files,
            playbook_items=playbook_items,
            game_context=game_context,
            stage2_prompt=stage2_prompt,
            use_single_clip_override=False,
            active_stage2_clip_fn=analyze_clip_with_gemini,
            active_stage2_batch_fn=active_stage2_batch_fn,
            s2_accepts_prompt=True,
            s2_accepts_playbook=True,
            s2_accepts_thinking=True,
            s2_accepts_on_retry=True,
            s2_accepts_sleep=True,
            tracker=tracker,
            manage_tracker_lifecycle=manage_tracker_lifecycle,
            sleep_fn=sleep_fn,
            video_processing_mode=effective_vproc_mode,
            staged_tag_mode=effective_staged_tag_mode,
            tokens_summary_out=stage2_tokens_summary,
        )

        from backend.down_distance import recompute_all_calculated_dd

        recompute_all_calculated_dd(db, game_id, update_unlocked_active=True)

        tok_note = (
            f", total_tokens={stage2_tokens_summary['total_tokens']}"
            if stage2_tokens_summary.get("seen")
            else ""
        )
        flagged_note = f" ({len(flagged)} clip(s) flagged for review: {flagged})" if flagged else ""
        final_msg = (
            f"Resumed Stage 2 on {len(sliced_entries)} clip(s) via {ana_model} "
            f"(processing={effective_vproc_mode}{tok_note}){flagged_note}."
        )
        logger.info("Resume Stage 2 job #%d complete: %s", job_id, final_msg)
        db.update_analysis_job(
            job_id,
            status="completed",
            progress_pct=100,
            plays_detected=len(sliced_entries),
            proxies_cleaned=1,
            message=final_msg,
        )
        if tracker and manage_tracker_lifecycle:
            tracker.complete(message=final_msg, plays_detected=len(sliced_entries))
    except _JobCancelledError as cancel_exc:
        cancel_msg = f"{cancel_exc} (Completed Stage 2 clips saved in SQLite.)"
        db.update_analysis_job(job_id, status="cancelled", error="", message=cancel_msg)
        if tracker and manage_tracker_lifecycle:
            tracker.cancel(message=cancel_msg)
    except Exception as exc:
        err_str = str(exc)
        logger.error("Resume Stage 2 job #%d failed:\n%s", job_id, traceback.format_exc())
        db.update_analysis_job(job_id, status="failed", error=err_str, message=f"Resume Stage 2 failed: {err_str}")
        if tracker and manage_tracker_lifecycle:
            tracker.fail(err_str, message=f"Resume Stage 2 failed: {err_str}")
    finally:
        cleanup_proxy_dir(temp_dir)

    return db.get_analysis_job(job_id)  # type: ignore[return-value]

