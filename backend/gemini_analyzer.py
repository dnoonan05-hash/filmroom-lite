"""Gemini Video API play detection & pre-tagging via 15-min 720p/5fps resumable proxy uploads."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import httpx

from backend.config import Settings
from backend.database import Database
from backend.video import ProxySegment, cleanup_proxy_dir, create_proxy_segments

GEMINI_UPLOAD_URL = "https://generativelanguage.googleapis.com/upload/v1beta/files"
GEMINI_FILES_BASE = "https://generativelanguage.googleapis.com/v1beta"
UPLOAD_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB resumable upload chunks

VALID_QUARTERS = {"1", "2", "3", "4", "OT"}
VALID_PHASES = {"Offense", "Defense", "Special Teams"}
VALID_HASHES = {"L", "M", "R"}
VALID_PLAY_TYPES = {"Run", "Pass", "Kick", "Punt", "Kickoff", "PAT"}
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

PLAY_EXTRACTION_PROMPT = """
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
- play_type: "Run", "Pass", "Kick", "Punt", "Kickoff", or "PAT" (use "Kickoff" for kickoffs and "PAT" for extra-point kicks)
- formation: e.g. "Shotgun", "Under Center", "Pistol", "Empty", "I-Form", "Trips", "Bunch", "Goal Line", "Special"
- direction: "Left", "Middle", or "Right"
- result: one of "Gain", "Loss", "Complete", "Incomplete", "TD", "Sack", "INT", "Fumble", "Penalty"
- yards_gained: signed integer estimate of yards gained/lost
- jersey_number: string of ball carrier or primary pass target jersey number if visible ("" if unreadable)
- notes: concise 1-sentence coaching observation (explicitly mention if it is a kickoff, PAT, or goal-line 2-point conversion try)
- confidence: float between 0.0 and 1.0

IMPORTANT ON DOWN & DISTANCE: Always check the sideline down box, chain crew, scoreboard, and referee arm/down signals in every clip. If those cues are obscured, out of frame, or unreadable, DO NOT GUESS — set ai_down: null, ai_distance: null, ai_dd_confidence: "none".

Return ONLY valid JSON matching:
{
  "plays": [
    {
      "start_sec": 12.5,
      "end_sec": 18.2,
      "quarter": "1",
      "phase": "Offense",
      "ai_down": 1,
      "ai_distance": 10,
      "ai_dd_confidence": "high",
      "down": 1,
      "distance": 10,
      "hash": "L",
      "play_type": "Run",
      "formation": "Shotgun",
      "direction": "Right",
      "result": "Gain",
      "yards_gained": 6,
      "jersey_number": "24",
      "notes": "Inside zone bounce right.",
      "confidence": 0.88
    }
  ]
}
If no football plays occur in this segment (e.g. halftime or warmups), return {"plays": []}.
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


def normalize_play_record(raw: dict[str, Any], offset_sec: float = 0.0) -> dict[str, Any] | None:
    """Normalize a single AI-detected play dict and shift timestamps by segment offset."""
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

    return {
        "start_sec": round(start, 2),
        "end_sec": round(end, 2),
        "quarter": _pick_valid(raw.get("quarter"), VALID_QUARTERS, "1"),
        "phase": _pick_valid(raw.get("phase"), VALID_PHASES, "Offense"),
        "down": down,
        "distance": distance,
        "ai_down": ai_down,
        "ai_distance": ai_distance,
        "ai_dd_confidence": ai_dd_confidence,
        "hash": _pick_valid(raw.get("hash"), VALID_HASHES, "M"),
        "play_type": _pick_valid(raw.get("play_type"), VALID_PLAY_TYPES, "Run"),
        "formation": str(raw.get("formation") or "Shotgun").strip()[:40] or "Shotgun",
        "direction": _pick_valid(raw.get("direction"), VALID_DIRECTIONS, "Middle"),
        "result": _pick_valid(raw.get("result"), VALID_RESULTS, "Gain"),
        "yards_gained": yards,
        "jersey_number": str(raw.get("jersey_number") or "").replace("#", "").strip()[:8],
        "notes": str(raw.get("notes") or "").strip()[:500],
        "status": "ai_suggested",
        "ai_confidence": conf,
    }


def parse_gemini_plays_json(text: str, offset_sec: float = 0.0) -> list[dict[str, Any]]:
    """Parse Gemini JSON text (tolerating fenced code blocks) into normalized play dicts."""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    data = json.loads(cleaned)
    raw_plays = data.get("plays", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
    results: list[dict[str, Any]] = []
    for item in raw_plays:
        if isinstance(item, dict):
            norm = normalize_play_record(item, offset_sec=offset_sec)
            if norm:
                results.append(norm)
    return results


def deduplicate_plays(plays: list[dict[str, Any]], tolerance_sec: float = 3.5) -> list[dict[str, Any]]:
    """Deduplicate plays captured twice across 15-minute segment overlap windows."""
    if not plays:
        return []
    ordered = sorted(plays, key=lambda p: (p["start_sec"], -(p.get("ai_confidence") or 0.0)))
    deduped: list[dict[str, Any]] = []
    for play in ordered:
        if deduped and abs(play["start_sec"] - deduped[-1]["start_sec"]) <= tolerance_sec:
            # Keep whichever detection has higher confidence
            if (play.get("ai_confidence") or 0.0) > (deduped[-1].get("ai_confidence") or 0.0):
                deduped[-1] = play
            continue
        deduped.append(play)
    return deduped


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
    http = client or httpx.Client(timeout=httpx.Timeout(180.0, connect=30.0))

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
    timeout_sec: int = 300,
    poll_interval: float = 3.0,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Poll Gemini Files API until the uploaded video reaches ACTIVE state."""
    owns_client = client is None
    http = client or httpx.Client(timeout=30.0)
    deadline = time.monotonic() + timeout_sec
    url = f"{GEMINI_FILES_BASE}/{file_name}"
    try:
        while time.monotonic() < deadline:
            resp = http.get(url, headers={"x-goog-api-key": api_key})
            resp.raise_for_status()
            meta = resp.json()
            state = meta.get("state")
            if state == "ACTIVE":
                return meta
            if state == "FAILED":
                raise RuntimeError(f"Gemini video processing failed for {file_name}: {meta.get('error')}")
            time.sleep(poll_interval)
        raise TimeoutError(f"Timed out waiting for Gemini file {file_name} to become ACTIVE.")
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
) -> str:
    """Build structured Team Profile, Roster & Playbook instructions for Gemini."""
    profile = team_profile or {}
    roster_list = roster or []
    files_list = playbook_files or []

    sections: list[str] = []

    team_name = str(profile.get("team_name") or "").strip()
    home_col = str(profile.get("home_jersey_color") or "").strip()
    away_col = str(profile.get("away_jersey_color") or "").strip()
    helmet_notes = str(profile.get("helmet_pants_notes") or "").strip()

    if any((team_name, home_col, away_col, helmet_notes)):
        lines = ["TEAM IDENTITY & UNIFORM COLORS (use these to identify our Offense vs Defense):"]
        if team_name:
            lines.append(f"- Team Name: {team_name}")
        if home_col:
            lines.append(f"- Home Uniform: {home_col}")
        if away_col:
            lines.append(f"- Away Uniform: {away_col}")
        if helmet_notes:
            lines.append(f"- Helmet / Pants Cues: {helmet_notes}")
        sections.append("\n".join(lines))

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


def build_play_extraction_prompt(
    team_profile: dict[str, Any] | None = None,
    roster: list[dict[str, Any]] | None = None,
    playbook_files: list[dict[str, Any]] | None = None,
) -> str:
    """Return full Gemini play extraction prompt including any configured team/playbook context."""
    ctx = build_team_playbook_context(team_profile, roster, playbook_files)
    return PLAY_EXTRACTION_PROMPT + ctx


def analyze_segment_with_gemini(
    segment: ProxySegment,
    api_key: str,
    model_name: str,
    prompt: str | None = None,
    playbook_files: list[dict[str, Any]] | None = None,
    uploader: Callable[..., dict[str, Any]] = resumable_upload_to_gemini_files,
    waiter: Callable[..., dict[str, Any]] = wait_for_gemini_file_active,
    remote_deleter: Callable[..., None] = delete_gemini_file,
    generator: Callable[..., str] | None = None,
) -> list[dict[str, Any]]:
    """Upload one 15-min proxy segment via resumable API, attach playbook PDFs/images, extract plays, and delete remote files."""
    active_prompt = prompt or PLAY_EXTRACTION_PROMPT
    uploaded = uploader(
        segment.path,
        api_key=api_key,
        display_name=f"filmroom_seg_{segment.index:03d}.mp4",
        mime_type="video/mp4",
    )
    file_name = uploaded["name"]
    file_uri = uploaded.get("uri", "")
    uploaded_playbook_remotes: list[str] = []

    try:
        active_meta = waiter(file_name, api_key=api_key)
        file_uri = active_meta.get("uri") or file_uri

        if generator is not None:
            raw_text = generator(file_uri, model_name, api_key, active_prompt, playbook_files or [])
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
            response = genai_client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            raw_text = response.text or '{"plays": []}'

        return parse_gemini_plays_json(raw_text, offset_sec=segment.start_offset_sec)
    finally:
        remote_deleter(file_name, api_key=api_key)
        for pb_remote in uploaded_playbook_remotes:
            remote_deleter(pb_remote, api_key=api_key)


def run_gemini_analysis_job(
    db: Database,
    settings: Settings,
    game_id: int,
    job_id: int,
    replace_ai: bool = True,
    segment_analyzer: Callable[..., list[dict[str, Any]]] = analyze_segment_with_gemini,
    tracker: Any = None,
    manage_tracker_lifecycle: bool = True,
) -> dict[str, Any]:
    """End-to-end 15-min 720p/5fps proxy creation -> Gemini resumable tagging with playbook context -> proxy deletion."""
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

    # Automatically load Team Profile, Roster & Playbook files for prompt & multimodal context
    team_profile = db.get_team_profile()
    roster = db.list_roster()
    playbook_files = [
        pf for pf in db.list_playbook_files() if pf.get("stored_path") and Path(pf["stored_path"]).is_file()
    ]
    full_prompt = build_play_extraction_prompt(team_profile, roster, playbook_files)

    analyzer_params = inspect.signature(segment_analyzer).parameters
    accepts_context = "prompt" in analyzer_params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in analyzer_params.values()
    )

    proxy_dir = settings.proxies_dir / f"job_{job_id}_game_{game_id}"
    all_detected: list[dict[str, Any]] = []

    try:
        ctx_note = (
            f" + team playbook ({len(roster)} roster, {len(playbook_files)} files)"
            if (roster or playbook_files or team_profile.get("playbook_text"))
            else ""
        )
        start_msg = (
            f"Creating {settings.proxy_height}p/{settings.proxy_fps}fps "
            f"({settings.proxy_video_bitrate}) 15-minute proxy segments{ctx_note}..."
        )
        db.update_analysis_job(job_id, status="chunking", progress_pct=5, message=start_msg)
        if tracker:
            tracker.update(
                stage="proxying",
                game_id=game_id,
                progress_pct=10 if manage_tracker_lifecycle else 40,
                message=start_msg,
            )

        def _on_proxy_progress(seg_num: int, seg_total: int, win_s: float, win_e: float, done: bool) -> None:
            frac = (seg_num if done else (seg_num - 0.5)) / max(1, seg_total)
            job_pct = 5 + int(frac * 25)
            msg = (
                f"Built proxy segment {seg_num} of {seg_total} ({win_s:.0f}s–{win_e:.0f}s)"
                if done
                else f"Building 15-min proxy segment {seg_num} of {seg_total} ({win_s:.0f}s–{win_e:.0f}s)..."
            )
            db.update_analysis_job(
                job_id,
                status="chunking",
                total_segments=seg_total,
                progress_pct=job_pct,
                message=msg,
            )
            if tracker:
                t_pct = job_pct if manage_tracker_lifecycle else (40 + int(frac * 20))
                tracker.update(
                    stage="proxying",
                    progress_pct=t_pct,
                    segments=(seg_num, seg_total),
                    message=msg,
                )

        segments = create_proxy_segments(
            source_video=video_path,
            output_dir=proxy_dir,
            segment_seconds=settings.proxy_segment_seconds,
            overlap_seconds=settings.proxy_overlap_seconds,
            height=settings.proxy_height,
            fps=settings.proxy_fps,
            video_bitrate=settings.proxy_video_bitrate,
            progress_cb=_on_proxy_progress,
        )
        total = max(1, len(segments))
        up_msg = f"Built {len(segments)} proxy segment(s). Uploading & analysing with Gemini..."
        db.update_analysis_job(
            job_id,
            status="uploading",
            total_segments=len(segments),
            completed_segments=0,
            progress_pct=30,
            message=up_msg,
        )
        if tracker:
            tracker.update(
                stage="analyzing",
                mark_pill_done="proxy_clip",
                segments=(0, len(segments)),
                progress_pct=30 if manage_tracker_lifecycle else 60,
                message=up_msg,
            )

        for idx, seg in enumerate(segments, start=1):
            base_pct = 30 + int(((idx - 1) / total) * 60)
            seg_msg = f"Uploading & analysing segment {idx} of {len(segments)} ({seg.start_offset_sec:.0f}s–{seg.end_offset_sec:.0f}s)..."
            db.update_analysis_job(
                job_id,
                status="analyzing",
                progress_pct=base_pct,
                message=seg_msg,
            )
            if tracker:
                t_pct = base_pct if manage_tracker_lifecycle else (60 + int(((idx - 1) / total) * 30))
                tracker.update(
                    stage="analyzing",
                    segments=(idx, len(segments)),
                    plays_detected=len(all_detected),
                    progress_pct=t_pct,
                    message=seg_msg,
                )
            if accepts_context:
                seg_plays = segment_analyzer(
                    seg,
                    settings.gemini_api_key,
                    settings.gemini_model,
                    prompt=full_prompt,
                    playbook_files=playbook_files,
                )
            else:
                seg_plays = segment_analyzer(seg, settings.gemini_api_key, settings.gemini_model)
            all_detected.extend(seg_plays)

            # Immediately remove this temporary proxy segment to keep disk usage low
            seg.path.unlink(missing_ok=True)
            done_pct = 30 + int((idx / total) * 60)
            done_msg = f"Analysed segment {idx} of {len(segments)} ({len(all_detected)} plays detected so far); cleaned temp proxy."
            db.update_analysis_job(
                job_id,
                completed_segments=idx,
                plays_detected=len(all_detected),
                progress_pct=done_pct,
                message=done_msg,
            )
            if tracker:
                t_pct = done_pct if manage_tracker_lifecycle else (60 + int((idx / total) * 30))
                tracker.update(
                    stage="analyzing",
                    segments=(idx, len(segments)),
                    plays_detected=len(all_detected),
                    progress_pct=t_pct,
                    message=done_msg,
                )

        if tracker:
            tracker.update(
                stage="cleanup",
                mark_pill_done="analyze",
                progress_pct=94,
                plays_detected=len(all_detected),
                message="Saving plays to SQLite & cleaning up temporary proxy segments...",
            )

        deduped = deduplicate_plays(all_detected)
        db.bulk_insert_plays(game_id, deduped, replace_ai=replace_ai)
        from backend.down_distance import recompute_all_calculated_dd

        recompute_all_calculated_dd(db, game_id, update_unlocked_active=True)
        final_msg = f"Detected {len(deduped)} plays via {settings.gemini_model}{ctx_note}. Temporary proxy segments cleaned up."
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
    except Exception as exc:
        err_str = str(exc)
        db.update_analysis_job(
            job_id,
            status="failed",
            error=err_str,
            message=f"Analysis failed: {err_str}",
        )
        if tracker:
            if manage_tracker_lifecycle:
                tracker.fail(err_str, message=f"Analysis failed: {err_str}")
            else:
                tracker.update(add_error=err_str)
    finally:
        cleanup_proxy_dir(proxy_dir)
        db.update_analysis_job(job_id, proxies_cleaned=1)

    return db.get_analysis_job(job_id)  # type: ignore[return-value]

