"""Redundant Down & Distance tracking + Sequence-Based Score & 2-Pt Conversion detection."""

from __future__ import annotations

import re
from typing import Any

from backend.database import Database

DRIVE_ENDING_RESULTS = {"TD", "INT", "Fumble"}
SPECIAL_PLAY_TYPES = {"Kick", "Punt", "Kickoff", "PAT"}
VALID_DD_CONFIDENCE = {"high", "medium", "low", "none"}
VALID_PENALTY_EFFECTS = {"", "repeat_down", "auto_first", "loss_of_down"}

SCORE_FLAG_LABELS: dict[str, str] = {
    "likely_td": "Likely TD",
    "pat": "PAT",
    "likely_2pt": "Likely 2-Pt Conversion",
    "possible_score": "Possible Score (TD / FG / Safety)",
}

_KICKOFF_RE = re.compile(r"\b(kick[\s-]?off|ko|touchback|onside)\b", re.IGNORECASE)
_PAT_RE = re.compile(r"\b(pat|extra\s+point|xp|point\s+after|conversion\s+kick)\b", re.IGNORECASE)
_FG_RE = re.compile(r"\b(field\s+goal|fg)\b", re.IGNORECASE)
_GOAL_LINE_RE = re.compile(
    r"\b(goal[\s-]?line|2[\s-]?pt|two[\s-]?point|2[\s-]?point|conversion|pylon|end[\s-]?zone|"
    r"from\s+the\s+[1-5]\b|[1-5][\s-]?(yd|yard)|try\b)\b",
    re.IGNORECASE,
)


def _play_text(play: dict[str, Any]) -> str:
    return f"{play.get('formation') or ''} {play.get('notes') or ''}".strip()


def is_kickoff_play(play: dict[str, Any]) -> bool:
    """Return True if this play is a Kickoff."""
    pt = str(play.get("play_type") or "").strip().lower()
    if pt == "kickoff":
        return True
    if pt == "kick" and _KICKOFF_RE.search(_play_text(play)):
        return True
    return False


def is_pat_kick(play: dict[str, Any]) -> bool:
    """Return True if this play is explicitly a PAT / extra-point kick."""
    pt = str(play.get("play_type") or "").strip().lower()
    if pt == "pat":
        return True
    if pt == "kick" and not is_kickoff_play(play) and _PAT_RE.search(_play_text(play)):
        return True
    return False


def _is_explicit_fg(play: dict[str, Any]) -> bool:
    return bool(_FG_RE.search(_play_text(play)))


def is_scrimmage_play(play: dict[str, Any]) -> bool:
    """Return True if this play is a scrimmage play (Run or Pass)."""
    return str(play.get("play_type") or "").strip() in ("Run", "Pass")


def is_near_goal_line_for_2pt(play: dict[str, Any], prev_play: dict[str, Any] | None = None) -> bool:
    """Heuristically identify a single scrimmage play near the goal line before a Kickoff as a 2-pt try."""
    if not is_scrimmage_play(play):
        return False
    if play.get("two_pt_result") == "not_2pt":
        return False
    if play.get("is_two_pt") or play.get("two_pt_result") in ("Good", "No Good"):
        return True
    if _GOAL_LINE_RE.search(_play_text(play)):
        return True
    dist = play.get("distance")
    if dist is not None:
        try:
            if int(dist) <= 5:
                return True
        except (TypeError, ValueError):
            pass
    if prev_play is not None and str(prev_play.get("result") or "") == "TD":
        return True
    # No down marker visible & short goal-line yardage immediately before kickoff
    if play.get("down") is None and abs(int(play.get("yards_gained") or 0)) <= 5:
        return True
    return False


def detect_score_sequences(db: Database, game_id: int) -> list[dict[str, Any]]:
    """Inspect play sequences before every Kickoff to flag Likely TD, PAT, Likely 2-Pt, or Possible Score."""
    plays = db.list_plays(game_id)
    flags: dict[int, str] = {}
    auto_two_pt_ids: set[int] = set()

    for k, p in enumerate(plays):
        if not is_kickoff_play(p):
            continue
        if k < 1:
            continue

        p1 = plays[k - 1]
        p0 = plays[k - 2] if k >= 2 else None

        # Pattern 1: Scrimmage Play -> PAT Kick -> Kickoff
        p1_is_pat_candidate = is_pat_kick(p1) or (
            str(p1.get("play_type") or "") == "Kick"
            and not is_kickoff_play(p1)
            and not _is_explicit_fg(p1)
        )
        if p1_is_pat_candidate:
            flags[p1["id"]] = "pat"
            if p0 is not None and is_scrimmage_play(p0):
                flags[p0["id"]] = "likely_td"
            continue

        # Pattern 2 & 3: Scrimmage Play(s) -> Kickoff
        if is_scrimmage_play(p1):
            if p0 is not None and is_scrimmage_play(p0) and is_near_goal_line_for_2pt(p1, p0):
                flags[p0["id"]] = "likely_td"
                flags[p1["id"]] = "likely_2pt"
                auto_two_pt_ids.add(p1["id"])
            else:
                flags[p1["id"]] = "possible_score"

    # Persist detected flags cleanly
    for p in plays:
        pid = p["id"]
        new_flag = flags.get(pid, "")
        patch: dict[str, Any] = {}

        if pid in auto_two_pt_ids:
            if p.get("two_pt_result") == "not_2pt":
                if p.get("score_flag") != "":
                    patch["score_flag"] = ""
                if p.get("is_two_pt"):
                    patch["is_two_pt"] = 0
            else:
                if p.get("score_flag") != "likely_2pt":
                    patch["score_flag"] = "likely_2pt"
                if not p.get("is_two_pt"):
                    patch["is_two_pt"] = 1
                # Keep 2-pt tries out of normal Down & Distance
                if not p.get("dd_locked"):
                    if p.get("down") is not None:
                        patch["down"] = None
                    if p.get("distance") is not None:
                        patch["distance"] = None
        else:
            if p.get("score_flag", "") != new_flag:
                patch["score_flag"] = new_flag
            # If play was previously auto-marked 2-pt only via sequence (not confirmed Good/No Good) and sequence vanished, keep manual 2-pt if confirmed
            if p.get("score_flag") == "likely_2pt" and new_flag != "likely_2pt":
                if p.get("two_pt_result") not in ("Good", "No Good") and p.get("is_two_pt"):
                    patch["is_two_pt"] = 0

        if patch:
            db.update_play(pid, patch)

    return db.list_plays(game_id)


def compute_next_down_distance(prev_play: dict[str, Any]) -> tuple[int | None, int | None]:
    """Compute the expected (down, distance) of the next play in the same phase from prev_play."""
    if prev_play.get("is_two_pt") or prev_play.get("score_flag") in ("likely_2pt", "pat"):
        return 1, 10

    phase = str(prev_play.get("phase") or "Offense")
    play_type = str(prev_play.get("play_type") or "")
    result = str(prev_play.get("result") or "")
    yards = int(prev_play.get("yards_gained") or 0)

    # Kickoff, Punt, PAT, TD, or Turnover always resets the next drive to 1st & 10
    if is_kickoff_play(prev_play) or is_pat_kick(prev_play) or play_type in SPECIAL_PLAY_TYPES or result in DRIVE_ENDING_RESULTS:
        return 1, 10

    if phase == "Special Teams":
        return 1, 10

    prev_down = prev_play.get("down")
    prev_dist = prev_play.get("distance")
    if prev_down is None or prev_dist is None:
        return None, None

    prev_down = int(prev_down)
    prev_dist = int(prev_dist)

    # Penalty handling: Repeat Down / Auto 1st / Loss of Down
    if result == "Penalty":
        effect = str(prev_play.get("penalty_effect") or "repeat_down").strip().lower()
        if effect == "auto_first":
            return 1, 10
        new_dist = prev_dist - yards
        if new_dist <= 0:
            return 1, 10
        if effect == "loss_of_down":
            if prev_down >= 4:
                return 1, 10
            return prev_down + 1, new_dist
        # Default: repeat_down
        return prev_down, new_dist

    # Incomplete pass: increments down, same distance
    if result == "Incomplete":
        if prev_down >= 4:
            return 1, 10
        return prev_down + 1, prev_dist

    # Gain / Complete / Loss / Sack
    if result not in ("Loss", "Sack") and yards >= prev_dist:
        return 1, 10

    if prev_down >= 4:
        return 1, 10

    next_dist = max(1, prev_dist - yards)
    return prev_down + 1, next_dist


def is_drive_boundary_play(play: dict[str, Any]) -> bool:
    """Return True if this play ends the current drive (score, turnover, kick/punt/kickoff, PAT, or 2-pt try)."""
    result = str(play.get("result") or "")
    play_type = str(play.get("play_type") or "")
    if result in DRIVE_ENDING_RESULTS or play_type in SPECIAL_PLAY_TYPES:
        return True
    if is_kickoff_play(play) or is_pat_kick(play):
        return True
    if play.get("is_two_pt") or play.get("score_flag") in ("likely_2pt", "pat"):
        return True
    if str(play.get("phase") or "") == "Special Teams":
        return True
    return False


def resolve_active_dd(
    calculated_down: int | None,
    calculated_distance: int | None,
    ai_down: int | None,
    ai_distance: int | None,
    ai_dd_confidence: str = "none",
    fallback_down: int | None = None,
    fallback_distance: int | None = None,
) -> tuple[int | None, int | None]:
    """Choose active (down, distance) when a play is not manually locked.

    - Uses AI value when confidence is high and no calculated math exists (or when both match).
    - Uses calculated value when markers aren't visible (AI missing / confidence none).
    - Keeps consistent drive value when both exist and disagree so the conflict badge highlights it.
    """
    has_calc = calculated_down is not None and calculated_distance is not None
    has_ai = ai_down is not None and ai_distance is not None
    conf = str(ai_dd_confidence or "none").lower()

    if has_ai and not has_calc and conf in ("high", "medium"):
        return ai_down, ai_distance
    if has_calc and (not has_ai or conf == "none"):
        return calculated_down, calculated_distance
    if has_calc and has_ai:
        if ai_down == calculated_down and ai_distance == calculated_distance:
            return ai_down, ai_distance
        if fallback_down is not None and fallback_distance is not None:
            return fallback_down, fallback_distance
        return (ai_down, ai_distance) if conf == "high" else (calculated_down, calculated_distance)
    if has_ai:
        return ai_down, ai_distance
    return fallback_down, fallback_distance


def evaluate_dd_status(play: dict[str, Any]) -> str:
    """Return redundancy status: 'verified', 'conflict', 'ai_only', 'calc_only', 'two_pt', or 'none'."""
    if play.get("is_two_pt") or play.get("score_flag") == "likely_2pt":
        return "two_pt"
    if play.get("score_flag") == "pat" or is_pat_kick(play) or is_kickoff_play(play):
        return "none"

    calc_d = play.get("calculated_down")
    calc_y = play.get("calculated_distance")
    ai_d = play.get("ai_down")
    ai_y = play.get("ai_distance")
    conf = str(play.get("ai_dd_confidence") or "none").lower()

    has_calc = calc_d is not None and calc_y is not None
    has_ai = ai_d is not None and ai_y is not None and conf != "none"

    if has_calc and has_ai:
        if int(calc_d) == int(ai_d) and int(calc_y) == int(ai_y):
            return "verified"
        return "conflict"
    if has_ai:
        return "ai_only"
    if has_calc:
        return "calc_only"
    return "none"


def enrich_play_dd(play: dict[str, Any]) -> dict[str, Any]:
    """Attach computed dd_status and score_flag_label fields to a play dict for API responses."""
    sf = str(play.get("score_flag") or "").strip().lower()
    return {
        **play,
        "dd_status": evaluate_dd_status(play),
        "score_flag_label": SCORE_FLAG_LABELS.get(sf, ""),
    }


def recompute_all_calculated_dd(
    db: Database,
    game_id: int,
    update_unlocked_active: bool = False,
) -> list[dict[str, Any]]:
    """Run sequence-based score/2-pt detection and compute calculated D&D across all plays of a game."""
    plays = detect_score_sequences(db, game_id)
    prev_by_phase: dict[str, dict[str, Any]] = {}
    pending_fresh_drive = False

    for p in plays:
        phase = str(p.get("phase") or "Offense")
        play_type = str(p.get("play_type") or "")

        # Keep 2-pt tries, PATs, Kickoffs, and Special Teams out of normal Down & Distance
        if (
            p.get("is_two_pt")
            or p.get("score_flag") in ("likely_2pt", "pat")
            or is_kickoff_play(p)
            or is_pat_kick(p)
            or phase == "Special Teams"
            or play_type in SPECIAL_PLAY_TYPES
        ):
            patch: dict[str, Any] = {"calculated_down": None, "calculated_distance": None}
            if (p.get("is_two_pt") or p.get("score_flag") == "likely_2pt") and not p.get("dd_locked"):
                patch["down"] = None
                patch["distance"] = None
            db.update_play(p["id"], patch)
            prev_by_phase.clear()
            pending_fresh_drive = True
            continue

        prev = prev_by_phase.get(phase)
        if prev is not None:
            calc_d, calc_y = compute_next_down_distance(prev)
        elif pending_fresh_drive:
            # Always reset the drive after a Kickoff / Punt / TD / Turnover / 2-Pt to 1st & 10
            calc_d, calc_y = 1, 10
            pending_fresh_drive = False
        else:
            calc_d, calc_y = None, None

        patch = {
            "calculated_down": calc_d,
            "calculated_distance": calc_y,
        }
        if update_unlocked_active and not p.get("dd_locked"):
            act_d, act_y = resolve_active_dd(
                calculated_down=calc_d,
                calculated_distance=calc_y,
                ai_down=p.get("ai_down"),
                ai_distance=p.get("ai_distance"),
                ai_dd_confidence=str(p.get("ai_dd_confidence") or "none"),
                fallback_down=p.get("down"),
                fallback_distance=p.get("distance"),
            )
            patch["down"] = act_d
            patch["distance"] = act_y

        updated = db.update_play(p["id"], patch) or p
        if is_drive_boundary_play(updated):
            prev_by_phase.clear()
            pending_fresh_drive = True
        else:
            prev_by_phase = {phase: updated}

    return [enrich_play_dd(p) for p in db.list_plays(game_id)]


def recalculate_drive_from_play(db: Database, game_id: int, start_play_id: int) -> dict[str, Any]:
    """Ripple D&D math forward from start_play_id until the next turnover, score, kickoff, phase change, or locked play."""
    plays = db.list_plays(game_id)
    start_idx = next((i for i, p in enumerate(plays) if p["id"] == start_play_id), None)
    if start_idx is None:
        return {"updated_count": 0, "stopped_reason": "not_found", "plays": [enrich_play_dd(p) for p in plays]}

    anchor = plays[start_idx]
    anchor_phase = str(anchor.get("phase") or "Offense")
    updated_count = 0
    stopped_reason = "end_of_game"

    prev_play = anchor
    for nxt in plays[start_idx + 1 :]:
        if is_drive_boundary_play(prev_play):
            stopped_reason = "drive_ended"
            break
        if nxt.get("is_two_pt") or nxt.get("score_flag") in ("likely_2pt", "pat") or is_kickoff_play(nxt):
            stopped_reason = "drive_ended"
            break
        if str(nxt.get("phase") or "Offense") != anchor_phase:
            stopped_reason = "phase_changed"
            break

        calc_d, calc_y = compute_next_down_distance(prev_play)

        # If the following play is manually locked, refresh its calculated_down/distance for conflict visibility and STOP rippling!
        if nxt.get("dd_locked"):
            db.update_play(nxt["id"], {"calculated_down": calc_d, "calculated_distance": calc_y})
            stopped_reason = "locked_play"
            break

        patch: dict[str, Any] = {
            "calculated_down": calc_d,
            "calculated_distance": calc_y,
            "down": calc_d,
            "distance": calc_y,
        }
        updated_nxt = db.update_play(nxt["id"], patch) or nxt
        updated_count += 1
        prev_play = updated_nxt

    return {
        "updated_count": updated_count,
        "stopped_reason": stopped_reason,
        "plays": [enrich_play_dd(p) for p in db.list_plays(game_id)],
    }
