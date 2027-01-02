"""FastAPI application for FilmRoom Lite."""

from __future__ import annotations

import json
import logging
import re
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.config import Settings, get_settings, read_dotenv_pair, update_dotenv_values
from backend.cookies import delete_cookies_file, get_cookies_status, save_cookies_file
from backend.database import Database
from backend.down_distance import (
    enrich_play_dd,
    recalculate_drive_from_play,
    recompute_all_calculated_dd,
)
from backend.exporter import export_plays_csv, export_plays_json, export_stats_csv, export_stats_json
from backend.gemini_analyzer import (
    build_team_playbook_context,
    resolve_active_gemini_config,
    run_gemini_analysis_job,
    run_resume_stage2_job,
)
from backend.pipeline_status import PipelineTracker
from backend.playbook_extractor import (
    GENERIC_CONCEPTS,
    GENERIC_FORMATIONS,
    GENERIC_FRONTS,
    VALID_FIELD_ZONES,
    extract_and_persist_playbook_items,
    resolve_playbook_match,
)
from backend.seed import ensure_demo_seed
from backend.stats import compute_coaching_stats
from backend.video import (
    build_range_response,
    delete_raw_video_file,
    is_managed_video,
    probe_video,
    slice_play_clip,
)

ALLOWED_PLAYBOOK_MIME: dict[str, str] = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".txt": "text/plain",
}

logger = logging.getLogger(__name__)
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    )
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)


class LocalGameImport(BaseModel):
    title: str = Field(..., min_length=1, max_length=160)
    opponent: str = Field(default="", max_length=120)
    game_date: str = Field(default="", max_length=40)
    video_path: str = Field(..., min_length=1)
    home_away: str = Field(default="Home", max_length=10)
    opponent_jersey_color: str = Field(default="", max_length=120)


class GameUpdatePayload(BaseModel):
    title: str | None = None
    opponent: str | None = None
    game_date: str | None = None
    home_away: str | None = None
    opponent_jersey_color: str | None = None


class PlayCreate(BaseModel):
    play_number: int | None = None
    start_sec: float = 0.0
    end_sec: float = 5.0
    quarter: str = "1"
    phase: str = "Offense"
    down: int | None = 1
    distance: int | None = 10
    hash: str = "M"
    field_zone: str = ""
    play_type: str = "Run"
    formation: str = "Shotgun"
    formation_source: str | None = None
    concept: str = ""
    concept_source: str | None = None
    direction: str = "Middle"
    result: str = "Gain"
    yards_gained: int = 0
    jersey_number: str = ""
    notes: str = ""
    status: str = "manual"
    ai_down: int | None = None
    ai_distance: int | None = None
    ai_dd_confidence: str = "none"
    dd_locked: int = 0
    penalty_effect: str = ""
    is_two_pt: int = 0
    two_pt_result: str = ""
    score_flag: str = ""
    ai_confidence: float | None = None


class PlayUpdate(BaseModel):
    play_number: int | None = None
    start_sec: float | None = None
    end_sec: float | None = None
    quarter: str | None = None
    phase: str | None = None
    down: int | None = None
    distance: int | None = None
    hash: str | None = None
    field_zone: str | None = None
    play_type: str | None = None
    formation: str | None = None
    formation_source: str | None = None
    concept: str | None = None
    concept_source: str | None = None
    direction: str | None = None
    result: str | None = None
    yards_gained: int | None = None
    jersey_number: str | None = None
    notes: str | None = None
    status: str | None = None
    ai_down: int | None = None
    ai_distance: int | None = None
    ai_dd_confidence: str | None = None
    dd_locked: int | None = None
    penalty_effect: str | None = None
    is_two_pt: int | None = None
    two_pt_result: str | None = None
    score_flag: str | None = None
    ai_confidence: float | None = None


class PlayRestorePayload(BaseModel):
    restore_play: dict[str, Any]
    revert_play_id: int | None = None
    revert_fields: dict[str, Any] | None = None


class PlaybookItemPayload(BaseModel):
    category: str = Field(default="formation", max_length=20)
    name: str = Field(..., min_length=1, max_length=60)
    phase: str = Field(default="Offense", max_length=20)
    aliases: str = Field(default="", max_length=200)
    alignment_description: str = Field(default="", max_length=300)
    personnel: str = Field(default="", max_length=24)
    play_family: str = Field(default="", max_length=24)


class PlaybookItemMergePayload(BaseModel):
    source_id: int
    target_id: int


class PlaylistCreatePayload(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    game_id: int | None = None
    filters: dict[str, Any] = Field(default_factory=dict)


class CookiesPastePayload(BaseModel):
    cookies_json: str = Field(..., min_length=2)


class VeoCredentialsPayload(BaseModel):
    email: str = Field(..., min_length=3, max_length=200)
    password: str = Field(..., min_length=1, max_length=200)


class VeoLoginPayload(BaseModel):
    email: str | None = None
    password: str | None = None
    save_to_env: bool = True


class AppSettingsPayload(BaseModel):
    veo_club_url: str | None = None
    auto_delete_raw_after_slice: bool | None = None
    video_processing_mode: str | None = None
    staged_tag_mode: str | None = None
    max_trial_seconds: int | None = None


class VeoSyncTrigger(BaseModel):
    club_url: str | None = None
    dry_run: bool = False
    limit: int = 3
    skip_analyze: bool = False
    delete_raw_after_slice: bool | None = None


class VeoListRequest(BaseModel):
    club_url: str | None = None


class VeoSelectedMatch(BaseModel):
    external_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    match_url: str = Field(..., min_length=1)
    game_date: str = ""
    duration: str = ""


class VeoImportSelectedRequest(BaseModel):
    matches: list[VeoSelectedMatch] = Field(..., min_length=1)
    run_analysis: bool = True
    delete_raw_after_slice: bool | None = None


class TeamProfileUpdate(BaseModel):
    team_name: str = ""
    home_jersey_color: str = ""
    away_jersey_color: str = ""
    helmet_pants_notes: str = ""
    custom_formations: str = ""
    playbook_text: str = ""


class RosterPlayerPayload(BaseModel):
    jersey_number: str = Field(..., min_length=1, max_length=8)
    player_name: str = Field(default="", max_length=100)
    position: str = Field(default="", max_length=20)
    notes: str = Field(default="", max_length=200)


class RosterBulkPayload(BaseModel):
    lines: str = Field(..., min_length=1)


def _safe_slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", text).strip("_")[:60] or "game"


def _dir_size_bytes(directory: Path) -> int:
    if not directory.exists():
        return 0
    total = 0
    for f in directory.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total


def create_app(settings: Settings | None = None, seed_demo: bool = True) -> FastAPI:
    cfg = settings or get_settings()
    db = Database(cfg.db_path)

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        stale_count = db.cancel_stale_active_jobs(
            "Job interrupted by server restart and marked cancelled."
        )
        if stale_count:
            import logging

            logging.getLogger(__name__).warning(
                "Startup: marked %d leftover active/queued analysis job(s) as cancelled (no auto-resume).",
                stale_count,
            )
        if seed_demo:
            ensure_demo_seed(db, cfg)
        yield

    app = FastAPI(title="FilmRoom Lite", version="1.0.0", lifespan=lifespan)
    app.state.settings = cfg
    app.state.db = db
    tracker = PipelineTracker()
    app.state.pipeline = tracker
    app.state.veo_sync_state = {
        "running": False,
        "mode": "",
        "message": "",
        "last_run_at": None,
        "last_result": None,
        "last_error": "",
        "errors": [],
    }
    app.state.veo_recordings_cache = []
    veo_sync_lock = threading.Lock()

    static_dir = cfg.project_root / "static"
    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    def enrich_game(game: dict[str, Any]) -> dict[str, Any]:
        vp = Path(game["video_path"]) if game.get("video_path") else None
        exists = bool(vp and vp.is_file())
        size_bytes = vp.stat().st_size if exists and vp else 0
        managed = bool(vp and is_managed_video(vp, cfg.videos_dir))
        game_clips_dir = cfg.clips_dir / f"game_{game['id']}"
        sliced_count = len(list(game_clips_dir.glob("play_*.mp4"))) if game_clips_dir.is_dir() else 0
        latest_job = db.get_latest_analysis_job(game["id"])
        unanalyzed_stage2_count = len(db.list_unanalyzed_stage2_plays(game["id"]))
        return {
            **game,
            "raw_video_exists": exists,
            "raw_video_size_bytes": size_bytes,
            "raw_video_managed": managed,
            "sliced_clip_count": sliced_count,
            "unanalyzed_stage2_count": unanalyzed_stage2_count,
            "latest_job": latest_job,
        }

    def _resolve_env_file() -> Path:
        # Isolate .env to data_dir.parent when running in a test tmp_path outside project_root
        try:
            cfg.data_dir.resolve().relative_to(cfg.project_root.resolve())
            return cfg.project_root / ".env"
        except ValueError:
            return cfg.data_dir.parent / ".env"

    env_file_path = _resolve_env_file()

    def get_veo_credentials_raw() -> tuple[str, str]:
        email = read_dotenv_pair(env_file_path, "VEO_EMAIL", cfg.veo_email)
        password = read_dotenv_pair(env_file_path, "VEO_PASSWORD", cfg.veo_password)
        return email, password

    def get_veo_credentials_status() -> dict[str, Any]:
        email, password = get_veo_credentials_raw()
        return {
            "configured": bool(email and password),
            "email": email,
            "has_password": bool(password),
            "env_file": str(env_file_path),
        }

    # ---------- Root & Health ----------

    @app.get("/")
    def serve_index() -> FileResponse:
        index_path = static_dir / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Frontend static/index.html not found.")
        return FileResponse(
            str(index_path),
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        stored = db.get_all_settings()
        from backend.gemini_analyzer import resolve_two_stage_gemini_config

        gcfg = resolve_two_stage_gemini_config(cfg)
        return {
            "status": "ok",
            "gemini_configured": bool(cfg.gemini_api_key),
            "gemini_model": gcfg["analysis_model"],
            "gemini_thinking_level": gcfg["analysis_thinking_level"],
            "gemini_segmentation_model": gcfg["segmentation_model"],
            "gemini_segmentation_thinking_level": gcfg["segmentation_thinking_level"],
            "gemini_analysis_model": gcfg["analysis_model"],
            "gemini_analysis_thinking_level": gcfg["analysis_thinking_level"],
            "gemini_analysis_rpm_delay_sec": gcfg["analysis_rpm_delay_sec"],
            "gemini_stage2_batch_size": gcfg["stage2_batch_size"],
            "gemini_agentic_stage2_batch_size": gcfg["agentic_stage2_batch_size"],
            "stage1_detector": gcfg["stage1_detector"],
            "local_stage1_workers": gcfg["local_stage1_workers"],
            "local_stage1_hwaccel": gcfg["local_stage1_hwaccel"],
            "video_processing_mode": gcfg["video_processing_mode"],
            "staged_tag_mode": gcfg["staged_tag_mode"],
            "staged_model_s3_escalate": gcfg["staged_model_s3_escalate"],
            "max_trial_seconds": gcfg["max_trial_seconds"],
            "proxy_spec": {
                "height": cfg.proxy_height,
                "fps": cfg.proxy_fps,
                "video_bitrate": cfg.proxy_video_bitrate,
                "segment_seconds": gcfg["proxy_segment_seconds"],
                "overlap_seconds": cfg.proxy_overlap_seconds,
            },
            "veo_cookies": get_cookies_status(cfg.veo_cookies_path),
            "veo_credentials": get_veo_credentials_status(),
            "veo_club_url": stored.get("veo_club_url", cfg.veo_club_url),
            "auto_delete_raw_after_slice": stored.get("auto_delete_raw_after_slice", "false") == "true",
            "storage": {
                "videos_bytes": _dir_size_bytes(cfg.videos_dir),
                "clips_bytes": _dir_size_bytes(cfg.clips_dir),
                "proxies_bytes": _dir_size_bytes(cfg.proxies_dir),
            },
        }

    @app.post("/api/settings")
    def update_app_settings(payload: AppSettingsPayload) -> dict[str, Any]:
        if payload.veo_club_url is not None:
            db.set_setting("veo_club_url", payload.veo_club_url.strip())
        if payload.auto_delete_raw_after_slice is not None:
            db.set_setting(
                "auto_delete_raw_after_slice",
                "true" if payload.auto_delete_raw_after_slice else "false",
            )
        env_updates: dict[str, str] = {}
        if payload.video_processing_mode is not None:
            mode = payload.video_processing_mode.strip().lower()
            if mode not in ("static", "agentic", "auto"):
                raise HTTPException(
                    status_code=400,
                    detail="video_processing_mode must be one of: static, agentic, auto",
                )
            env_updates["VIDEO_PROCESSING_MODE"] = mode
        if payload.staged_tag_mode is not None:
            from backend.config import VALID_STAGED_TAG_MODES

            tmode = payload.staged_tag_mode.strip().lower()
            if tmode not in VALID_STAGED_TAG_MODES:
                raise HTTPException(
                    status_code=400,
                    detail="staged_tag_mode must be one of: baseline, hybrid, hybrid_pro, hybrid_pro_batch",
                )
            env_updates["STAGED_TAG_MODE"] = tmode
        if payload.max_trial_seconds is not None:
            if payload.max_trial_seconds < 0 or payload.max_trial_seconds > 18000:
                raise HTTPException(
                    status_code=400,
                    detail="max_trial_seconds must be between 0 and 18000",
                )
            env_updates["MAX_TRIAL_SECONDS"] = str(int(payload.max_trial_seconds))
        if env_updates:
            try:
                cfg.data_dir.resolve().relative_to(cfg.project_root.resolve())
                env_path = cfg.project_root / ".env"
            except ValueError:
                env_path = cfg.data_dir.parent / ".env"
            update_dotenv_values(env_path, env_updates)
        return health()

    # ---------- Live Pipeline Status ----------

    @app.get("/api/pipeline/status")
    def get_pipeline_status(response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        return tracker.snapshot()

    @app.post("/api/pipeline/dismiss")
    def dismiss_pipeline_status() -> dict[str, Any]:
        return tracker.dismiss()

    @app.post("/api/pipeline/cancel")
    def cancel_pipeline_job() -> dict[str, Any]:
        snap = tracker.request_cancel()
        cancelled_db_count = db.cancel_stale_active_jobs("Job cancelled by user.")
        if not snap.get("active"):
            snap = tracker.cancel("Job cancelled by user.")
        return {**snap, "cancelled_db_jobs": cancelled_db_count}

    # ---------- Games ----------

    @app.get("/api/games")
    def list_games() -> list[dict[str, Any]]:
        return [enrich_game(g) for g in db.list_games()]

    @app.get("/api/games/{game_id}")
    def get_game(game_id: int) -> dict[str, Any]:
        game = db.get_game(game_id)
        if not game:
            raise HTTPException(status_code=404, detail="Game not found")
        return enrich_game(game)

    @app.patch("/api/games/{game_id}")
    def patch_game(game_id: int, payload: GameUpdatePayload) -> dict[str, Any]:
        if not db.get_game(game_id):
            raise HTTPException(status_code=404, detail="Game not found")
        updated = db.update_game(game_id, **payload.model_dump(exclude_unset=True))
        return enrich_game(updated)  # type: ignore[arg-type]

    @app.get("/api/games/{game_id}/preflight")
    def get_game_preflight(game_id: int) -> dict[str, Any]:
        """Pre-flight check summary before running Gemini analysis."""
        game = db.get_game(game_id)
        if not game:
            raise HTTPException(status_code=404, detail="Game not found")
        profile = db.get_team_profile()
        items = db.list_playbook_items()
        files = [f for f in db.list_playbook_files() if f.get("stored_path") and Path(f["stored_path"]).is_file()]

        home_away = "Away" if str(game.get("home_away") or "Home").strip().lower() == "away" else "Home"
        our_color = (
            str(profile.get("away_jersey_color") or "").strip()
            if home_away == "Away"
            else str(profile.get("home_jersey_color") or "").strip()
        )
        opp_color = str(game.get("opponent_jersey_color") or "").strip()

        f_cnt = sum(1 for it in items if it.get("category") == "formation")
        c_cnt = sum(1 for it in items if it.get("category") == "concept")
        d_cnt = sum(1 for it in items if it.get("category") == "front")
        custom_cnt = len(
            [x.strip() for x in str(profile.get("custom_formations") or "").replace("\n", ",").split(",") if x.strip()]
        )
        total_formations = max(f_cnt, custom_cnt)
        has_playbook_text = bool(str(profile.get("playbook_text") or "").strip())

        warnings: list[str] = []
        if not our_color:
            warnings.append(f"Our {home_away} jersey colour is blank (set it in Team & Playbook so Gemini distinguishes Offense vs Defense).")
        if not opp_color:
            warnings.append("Opponent jersey colour is blank (fill it in below for cleaner Offense/Defense splits).")
        if total_formations == 0 and c_cnt == 0 and d_cnt == 0 and not files and not has_playbook_text:
            warnings.append("No playbook formations/concepts loaded yet (Gemini will fall back to generic football terms).")

        return {
            "game_id": game_id,
            "game_title": game.get("title", ""),
            "opponent": game.get("opponent", ""),
            "home_away": home_away,
            "our_jersey_color": our_color,
            "opponent_jersey_color": opp_color,
            "playbook_formations_count": f_cnt,
            "playbook_concepts_count": c_cnt,
            "playbook_fronts_count": d_cnt,
            "playbook_files_count": len(files),
            "playbook_loaded": bool(f_cnt or c_cnt or d_cnt or files or has_playbook_text),
            "warnings": warnings,
            "ready": len(warnings) == 0,
        }

    @app.get("/api/backup/db")
    def download_sqlite_backup() -> Response:
        """Create a safe online SQLite snapshot of filmroom.db and stream it as a timestamped download."""
        import sqlite3
        import tempfile
        from datetime import datetime, timezone

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        filename = f"filmroom_backup_{ts}.db"
        tmp_fd, tmp_path_str = tempfile.mkstemp(prefix="filmroom_backup_", suffix=".db")
        tmp_path = Path(tmp_path_str)
        try:
            import os

            os.close(tmp_fd)
            src_conn = sqlite3.connect(str(cfg.db_path), timeout=30.0)
            dst_conn = sqlite3.connect(str(tmp_path))
            try:
                src_conn.backup(dst_conn)
            finally:
                dst_conn.close()
                src_conn.close()
            raw_bytes = tmp_path.read_bytes()
        finally:
            tmp_path.unlink(missing_ok=True)

        return Response(
            content=raw_bytes,
            media_type="application/x-sqlite3",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Cache-Control": "no-store",
            },
        )

    @app.post("/api/games/upload")
    async def upload_game(
        file: UploadFile = File(...),
        title: str = Form(...),
        opponent: str = Form(""),
        game_date: str = Form(""),
        home_away: str = Form("Home"),
        opponent_jersey_color: str = Form(""),
    ) -> dict[str, Any]:
        orig_name = file.filename or "game.mp4"
        ext = Path(orig_name).suffix.lower() or ".mp4"
        if ext not in (".mp4", ".mov", ".m4v", ".mkv"):
            raise HTTPException(status_code=400, detail="Unsupported video format. Please upload an MP4/MOV file.")

        ts = int(time.time())
        target = cfg.videos_dir / f"{ts}_{_safe_slug(title)}{ext}"
        try:
            with target.open("wb") as out:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
        finally:
            await file.close()

        try:
            meta = probe_video(target)
        except Exception as exc:
            target.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"Invalid video file: {exc}") from exc

        game = db.create_game(
            title=title.strip(),
            opponent=opponent.strip(),
            game_date=game_date.strip(),
            video_path=str(target),
            video_source="upload",
            duration_sec=meta.duration_sec,
            width=meta.width,
            height=meta.height,
            home_away=home_away,
            opponent_jersey_color=opponent_jersey_color,
        )
        return enrich_game(game)

    @app.post("/api/games/local")
    def import_local_game(payload: LocalGameImport) -> dict[str, Any]:
        vp = Path(payload.video_path).expanduser()
        if not vp.is_file():
            raise HTTPException(status_code=400, detail=f"Local video file not found: {vp}")
        try:
            meta = probe_video(vp)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not read video metadata with ffprobe: {exc}") from exc

        game = db.create_game(
            title=payload.title.strip(),
            opponent=payload.opponent.strip(),
            game_date=payload.game_date.strip(),
            video_path=str(vp.resolve()),
            video_source="local_path",
            duration_sec=meta.duration_sec,
            width=meta.width,
            height=meta.height,
            home_away=payload.home_away,
            opponent_jersey_color=payload.opponent_jersey_color,
        )
        return enrich_game(game)

    @app.delete("/api/games/{game_id}")
    def delete_game(game_id: int, delete_files: bool = Query(default=True)) -> dict[str, Any]:
        game = db.get_game(game_id)
        if not game:
            raise HTTPException(status_code=404, detail="Game not found")
        bytes_freed = 0
        raw_deleted = False
        clips_removed = False
        proxies_removed = 0

        if delete_files:
            if game.get("video_path"):
                vp = Path(game["video_path"])
                other_refs = [
                    g for g in db.list_games()
                    if g["id"] != game_id and g.get("video_path") and Path(g["video_path"]).resolve() == vp.resolve()
                ]
                if not other_refs and vp.is_file() and is_managed_video(vp, cfg.videos_dir):
                    raw_deleted, freed = delete_raw_video_file(vp, cfg.videos_dir)
                    bytes_freed += freed

            clips_dir = cfg.clips_dir / f"game_{game_id}"
            if clips_dir.is_dir():
                bytes_freed += _dir_size_bytes(clips_dir)
                shutil.rmtree(clips_dir, ignore_errors=True)
                clips_removed = True

            # Clean up any temporary proxy folders left for this game
            if cfg.proxies_dir.is_dir():
                for proxy_subdir in list(cfg.proxies_dir.glob(f"*_game_{game_id}")):
                    if proxy_subdir.is_dir():
                        bytes_freed += _dir_size_bytes(proxy_subdir)
                        shutil.rmtree(proxy_subdir, ignore_errors=True)
                        proxies_removed += 1

        if game.get("video_source") == "demo" or game.get("external_id") == "demo-westlake-vs-oakridge-2026":
            db.set_setting("demo_seeded", "1")
        # Foreign keys (ON DELETE CASCADE) automatically delete associated plays and analysis_jobs
        db.delete_game(game_id)
        return {
            "deleted": True,
            "game_id": game_id,
            "bytes_freed": bytes_freed,
            "raw_deleted": raw_deleted,
            "clips_removed": clips_removed,
            "proxies_removed": proxies_removed,
        }

    @app.get("/api/games/{game_id}/video")
    def stream_game_video(game_id: int, request: Request) -> Response:
        game = db.get_game(game_id)
        if not game:
            raise HTTPException(status_code=404, detail="Game not found")
        if game.get("raw_video_deleted") or not game.get("video_path"):
            raise HTTPException(
                status_code=404,
                detail="Raw full-game MP4 has been deleted to save disk space. Play individual sliced clips instead.",
            )
        return build_range_response(Path(game["video_path"]), request.headers.get("range"))

    @app.post("/api/games/{game_id}/slice-all")
    def slice_all_clips(game_id: int) -> dict[str, Any]:
        game = db.get_game(game_id)
        if not game:
            raise HTTPException(status_code=404, detail="Game not found")
        vp = Path(game["video_path"])
        if not vp.is_file():
            raise HTTPException(status_code=400, detail="Raw full-game video file not available on disk.")

        plays = db.list_plays(game_id)
        total_clips = len(plays)
        tracker.start(
            job_type="slice_clips",
            title=game["title"],
            game_id=game_id,
            stage="slicing",
            message=f"Slicing {total_clips} play clip(s) via ffmpeg...",
            enabled_pills=["proxy_clip", "cleanup"],
            retry_payload={"action": "slice_clips", "game_id": game_id},
        )
        sliced = 0
        try:
            for idx, p in enumerate(plays, start=1):
                tracker.update(
                    stage="slicing",
                    clips=(idx, total_clips),
                    progress_pct=5 + int((idx / max(1, total_clips)) * 85),
                    message=f"Slicing play clip {idx} of {total_clips} ({p['start_sec']:.1f}s–{p['end_sec']:.1f}s)...",
                )
                out_path = cfg.clips_dir / f"game_{game_id}" / f"play_{p['id']}.mp4"
                slice_play_clip(vp, p["start_sec"], p["end_sec"], out_path, accurate=False)
                db.update_play(p["id"], {"clip_path": str(out_path)})
                sliced += 1

            auto_del = db.get_setting("auto_delete_raw_after_slice", "false") == "true"
            raw_deleted = False
            bytes_freed = 0
            tracker.update(
                stage="cleanup",
                mark_pill_done="proxy_clip",
                progress_pct=95,
                message="Finalizing sliced play clips...",
            )
            if auto_del and is_managed_video(vp, cfg.videos_dir):
                raw_deleted, bytes_freed = delete_raw_video_file(vp, cfg.videos_dir)
                if raw_deleted:
                    db.update_game(game_id, raw_video_deleted=1)

            done_msg = f"Sliced {sliced} play clip(s)" + (" & deleted raw MP4." if raw_deleted else ".")
            tracker.complete(message=done_msg, plays_detected=sliced)
        except Exception as exc:
            tracker.fail(str(exc), message=f"Clip slicing failed: {exc}")
            raise HTTPException(status_code=500, detail=f"Clip slicing failed: {exc}") from exc

        return {
            "sliced_count": sliced,
            "raw_deleted": raw_deleted,
            "bytes_freed": bytes_freed,
            "game": enrich_game(db.get_game(game_id)),  # type: ignore[arg-type]
        }

    @app.delete("/api/games/{game_id}/raw-video")
    def delete_game_raw_video(
        game_id: int,
        slice_clips_first: bool = Query(default=False),
    ) -> dict[str, Any]:
        """Delete raw full-game MP4 from data/videos/ (optionally slicing all play clips first)."""
        game = db.get_game(game_id)
        if not game:
            raise HTTPException(status_code=404, detail="Game not found")
        vp = Path(game["video_path"]) if game.get("video_path") else None
        if not vp or not vp.is_file():
            db.update_game(game_id, raw_video_deleted=1)
            return {
                "deleted": False,
                "bytes_freed": 0,
                "sliced_count": 0,
                "message": "Raw video file was already removed.",
                "game": enrich_game(db.get_game(game_id)),  # type: ignore[arg-type]
            }

        if not is_managed_video(vp, cfg.videos_dir):
            raise HTTPException(
                status_code=400,
                detail="This game links an external local path outside data/videos/. Remove it manually on disk if desired.",
            )

        sliced_count = 0
        if slice_clips_first:
            plays = db.list_plays(game_id)
            total_clips = len(plays)
            tracker.start(
                job_type="slice_clips",
                title=game["title"],
                game_id=game_id,
                stage="slicing",
                message=f"Slicing {total_clips} play clip(s) before deleting raw MP4...",
                enabled_pills=["proxy_clip", "cleanup"],
                retry_payload={"action": "slice_clips", "game_id": game_id},
            )
            try:
                for idx, p in enumerate(plays, start=1):
                    tracker.update(
                        stage="slicing",
                        clips=(idx, total_clips),
                        progress_pct=5 + int((idx / max(1, total_clips)) * 85),
                        message=f"Slicing play clip {idx} of {total_clips}...",
                    )
                    out_path = cfg.clips_dir / f"game_{game_id}" / f"play_{p['id']}.mp4"
                    slice_play_clip(vp, p["start_sec"], p["end_sec"], out_path, accurate=False)
                    db.update_play(p["id"], {"clip_path": str(out_path)})
                    sliced_count += 1
                tracker.update(
                    stage="cleanup",
                    mark_pill_done="proxy_clip",
                    progress_pct=95,
                    message="Removing raw full-game MP4 to reclaim disk space...",
                )
            except Exception as exc:
                tracker.fail(str(exc), message=f"Clip slicing failed: {exc}")
                raise HTTPException(status_code=500, detail=f"Clip slicing failed: {exc}") from exc

        deleted, bytes_freed = delete_raw_video_file(vp, cfg.videos_dir)
        db.update_game(game_id, raw_video_deleted=1)
        if slice_clips_first:
            tracker.complete(
                message=f"Sliced {sliced_count} clip(s) and removed raw MP4.",
                plays_detected=sliced_count,
            )
        return {
            "deleted": deleted,
            "bytes_freed": bytes_freed,
            "sliced_count": sliced_count,
            "game": enrich_game(db.get_game(game_id)),  # type: ignore[arg-type]
        }

    # ---------- Plays ----------

    def _compute_needs_review(play: dict[str, Any]) -> tuple[bool, list[str]]:
        reasons: list[str] = []
        s2_status = str(play.get("stage2_status") or "").strip().lower()
        notes = str(play.get("notes") or "")
        if s2_status == "dead_ball" or "DEAD BALL" in notes.upper():
            reasons.append("DEAD BALL (no live snap)")
        if s2_status == "stage2_error" or "[stage2_error" in notes.lower():
            reasons.append("stage2_error")
        if "[Stage 2 AI incomplete" in notes:
            reasons.append("Stage 2 AI incomplete")
        if "[Check Off/Def:" in notes and play.get("status") != "confirmed":
            m_od = re.search(r"\[Check Off/Def:([^\]]+)\]", notes)
            reasons.append(f"Check Off/Def:{m_od.group(1)}" if m_od else "Check Off/Def flip")
        play_dur: float | None = None
        if play.get("start_sec") is not None and play.get("end_sec") is not None:
            try:
                play_dur = float(play["end_sec"]) - float(play["start_sec"])
            except (TypeError, ValueError):
                play_dur = None
        if "long clip (>22s)" in notes.lower() and (play_dur is None or play_dur > 22.0):
            reasons.append("Long clip (>22s) - possible merged plays")
        if (
            play.get("status") != "confirmed"
            and str(play.get("play_type") or "").strip().lower() == "unknown"
        ):
            reasons.append("Unknown play_type (verify OL/QB)")
        phase_str = str(play.get("phase") or "").strip()
        if play.get("status") != "confirmed" and phase_str.lower() == "unknown":
            reasons.append("Unknown unit / phase (verify jersey colors)")
        if play.get("status") != "confirmed" and play.get("needs_review") and not reasons:
            reasons.append("Flagged for review")
        conf = play.get("ai_confidence")
        if play.get("status") != "confirmed" and conf is not None and float(conf) < 0.7:
            reasons.append(f"Low AI confidence ({int(round(float(conf) * 100))}%)")
        if play.get("dd_status") == "conflict":
            reasons.append("D&D conflict (Film vs Calc)")
        sf = str(play.get("score_flag") or "").strip().lower()
        if sf in ("likely_td", "likely_2pt", "possible_score"):
            labels = {
                "likely_td": "Likely TD flag",
                "likely_2pt": "Likely 2-Pt Try",
                "possible_score": "Possible Score flag",
            }
            reasons.append(labels[sf])
        if not str(play.get("phase") or "").strip():
            reasons.append("Missing phase")
        return bool(reasons), reasons

    def _enrich_play_response(play: dict[str, Any]) -> dict[str, Any]:
        clip_file = (
            Path(play["clip_path"])
            if play.get("clip_path")
            else (cfg.clips_dir / f"game_{play['game_id']}" / f"play_{play['id']}.mp4")
        )
        enriched = enrich_play_dd(play)
        enriched["has_clip"] = clip_file.is_file()
        enriched.setdefault("formation_source", "generic")
        enriched.setdefault("concept", "")
        enriched.setdefault("concept_source", "generic")
        enriched.setdefault("field_zone", "")
        needs_rev, rev_reasons = _compute_needs_review(enriched)
        enriched["needs_review"] = needs_rev
        enriched["needs_review_reasons"] = rev_reasons
        return enriched

    @app.get("/api/games/{game_id}/plays")
    def list_plays(
        game_id: int,
        needs_review: bool = Query(default=False),
    ) -> list[dict[str, Any]]:
        if not db.get_game(game_id):
            raise HTTPException(status_code=404, detail="Game not found")
        plays = [_enrich_play_response(p) for p in db.list_plays(game_id)]
        if needs_review:
            plays = [p for p in plays if p.get("needs_review")]
        return plays

    @app.post("/api/games/{game_id}/plays")
    def create_play(game_id: int, payload: PlayCreate) -> dict[str, Any]:
        if not db.get_game(game_id):
            raise HTTPException(status_code=404, detail="Game not found")
        data = payload.model_dump()
        pb_items = db.list_playbook_items()
        if data.get("formation_source") is None:
            canon_f, f_src = resolve_playbook_match(
                data.get("formation"),
                "formation",
                pb_items,
                default_value="Shotgun",
                phase=data.get("phase"),
            )
            data["formation"] = canon_f
            data["formation_source"] = f_src
        if data.get("concept_source") is None:
            canon_c, c_src = resolve_playbook_match(
                data.get("concept"),
                "concept",
                pb_items,
                default_value="",
                phase=data.get("phase"),
            )
            data["concept"] = canon_c
            data["concept_source"] = c_src
        created = db.create_play(game_id, data)
        db.renumber_plays(game_id)
        recompute_all_calculated_dd(db, game_id, update_unlocked_active=False)
        return _enrich_play_response(db.get_play(created["id"]))  # type: ignore[arg-type]

    @app.patch("/api/plays/{play_id}")
    def update_play(play_id: int, payload: PlayUpdate) -> dict[str, Any]:
        existing = db.get_play(play_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Play not found")
        data = payload.model_dump(exclude_unset=True)
        # Invalidate cached sliced clip if start/end changed, and clear stale Long-clip note if trimmed <= 22s
        if "start_sec" in data or "end_sec" in data:
            clip_path = cfg.clips_dir / f"game_{existing['game_id']}" / f"play_{play_id}.mp4"
            clip_path.unlink(missing_ok=True)
            data["clip_path"] = ""
            eff_start = float(data["start_sec"]) if "start_sec" in data and data["start_sec"] is not None else float(existing["start_sec"])
            eff_end = float(data["end_sec"]) if "end_sec" in data and data["end_sec"] is not None else float(existing["end_sec"])
            if (eff_end - eff_start) <= 22.0 and "notes" not in data and "long clip (>22s)" in str(existing.get("notes") or "").lower():
                from backend.staged_review import strip_long_clip_note

                data["notes"] = strip_long_clip_note(str(existing.get("notes") or ""))

        # Auto-resolve formation_source / concept_source against Team Playbook when edited without explicit source
        if ("formation" in data and "formation_source" not in data) or ("concept" in data and "concept_source" not in data):
            pb_items = db.list_playbook_items()
            eff_phase = data.get("phase") or existing.get("phase")
            if "formation" in data and "formation_source" not in data:
                canon_f, f_src = resolve_playbook_match(
                    data.get("formation"),
                    "formation",
                    pb_items,
                    default_value="Shotgun",
                    phase=eff_phase,
                )
                data["formation"] = canon_f
                data["formation_source"] = f_src
            if "concept" in data and "concept_source" not in data:
                canon_c, c_src = resolve_playbook_match(
                    data.get("concept"),
                    "concept",
                    pb_items,
                    default_value="",
                    phase=eff_phase,
                )
                data["concept"] = canon_c
                data["concept_source"] = c_src

        # Manual D&D edits lock the play's D&D unless caller explicitly set dd_locked
        if ("down" in data or "distance" in data) and "dd_locked" not in data:
            if not data.get("is_two_pt"):
                data["dd_locked"] = 1

        # Marking a play as a 2-pt conversion try keeps it out of normal Down & Distance
        if data.get("two_pt_result") in ("Good", "No Good"):
            data.setdefault("is_two_pt", 1)
        if data.get("is_two_pt") == 1:
            data["down"] = None
            data["distance"] = None
            data["calculated_down"] = None
            data["calculated_distance"] = None
        elif data.get("is_two_pt") == 0 and data.get("two_pt_result") is None:
            if existing.get("score_flag") == "likely_2pt":
                data["two_pt_result"] = "not_2pt"
                data["score_flag"] = ""

        db.update_play(play_id, data)
        if "start_sec" in data or "play_number" in data:
            db.renumber_plays(existing["game_id"])

        dd_affecting = {
            "start_sec",
            "play_number",
            "phase",
            "down",
            "distance",
            "yards_gained",
            "result",
            "play_type",
            "formation",
            "notes",
            "penalty_effect",
            "dd_locked",
            "is_two_pt",
            "two_pt_result",
            "score_flag",
            "ai_down",
            "ai_distance",
            "ai_dd_confidence",
        }
        if any(k in data for k in dd_affecting):
            recompute_all_calculated_dd(db, existing["game_id"], update_unlocked_active=False)

        updated = db.get_play(play_id)
        return _enrich_play_response(updated)  # type: ignore[arg-type]

    @app.delete("/api/games/{game_id}/plays")
    def clear_all_game_plays_route(game_id: int) -> dict[str, Any]:
        """Delete all plays (including confirmed), sliced clips, and Stage 1 proxy/cache dirs for a game.

        Preserves the game record and raw full-game MP4 video in data/videos/.
        """
        if not db.get_game(game_id):
            raise HTTPException(status_code=404, detail="Game not found")
        deleted_rows = db.delete_all_plays(game_id)
        bytes_freed = 0
        clips_removed = False
        proxies_removed = 0

        clips_dir = cfg.clips_dir / f"game_{game_id}"
        if clips_dir.is_dir():
            bytes_freed += _dir_size_bytes(clips_dir)
            shutil.rmtree(clips_dir, ignore_errors=True)
            clips_removed = True

        for row in deleted_rows:
            if row.get("clip_path"):
                cp = Path(row["clip_path"])
                if cp.is_file():
                    try:
                        bytes_freed += cp.stat().st_size
                    except OSError:
                        pass
                    cp.unlink(missing_ok=True)
                    clips_removed = True

        if cfg.proxies_dir.is_dir():
            for proxy_subdir in list(cfg.proxies_dir.glob(f"*_game_{game_id}")):
                if proxy_subdir.is_dir():
                    bytes_freed += _dir_size_bytes(proxy_subdir)
                    shutil.rmtree(proxy_subdir, ignore_errors=True)
                    proxies_removed += 1

        logger.info(
            "DELETE /api/games/%s/plays cleared %d play(s), clips_removed=%s, proxies_removed=%d, bytes_freed=%d",
            game_id,
            len(deleted_rows),
            clips_removed,
            proxies_removed,
            bytes_freed,
        )
        return {
            "deleted_count": len(deleted_rows),
            "deleted_ids": [int(r["id"]) for r in deleted_rows],
            "clips_removed": clips_removed,
            "proxies_removed": proxies_removed,
            "bytes_freed": bytes_freed,
            "plays": [],
        }

    @app.delete("/api/games/{game_id}/plays/dead-ball")
    def delete_dead_ball_plays_route(game_id: int) -> dict[str, Any]:
        """Bulk-delete all non-confirmed plays tagged DEAD BALL and remove their sliced clip files."""
        if not db.get_game(game_id):
            raise HTTPException(status_code=404, detail="Game not found")
        deleted_rows = db.delete_dead_ball_plays(game_id)
        for row in deleted_rows:
            clip_path = cfg.clips_dir / f"game_{game_id}" / f"play_{row['id']}.mp4"
            clip_path.unlink(missing_ok=True)
            if row.get("clip_path"):
                Path(row["clip_path"]).unlink(missing_ok=True)
        if deleted_rows:
            recompute_all_calculated_dd(db, game_id, update_unlocked_active=False)
        plays_out = [_enrich_play_response(p) for p in db.list_plays(game_id)]
        return {
            "deleted_count": len(deleted_rows),
            "deleted_ids": [int(r["id"]) for r in deleted_rows],
            "plays": plays_out,
        }

    @app.delete("/api/plays/{play_id}")
    def delete_play(play_id: int) -> dict[str, Any]:
        existing = db.get_play(play_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Play not found")
        game_id = existing["game_id"]
        clip_path = cfg.clips_dir / f"game_{game_id}" / f"play_{play_id}.mp4"
        clip_path.unlink(missing_ok=True)
        db.delete_play(play_id)
        recompute_all_calculated_dd(db, game_id, update_unlocked_active=False)
        return {"deleted": True, "deleted_play": existing}

    @app.post("/api/plays/{play_id}/merge-next")
    def merge_play_with_next(play_id: int) -> dict[str, Any]:
        """Merge a split play clip with the next chronological play in the same game, returning an Undo payload."""
        existing = db.get_play(play_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Play not found")
        game_id = existing["game_id"]
        ordered = db.list_plays(game_id)
        idx = next((i for i, p in enumerate(ordered) if p["id"] == play_id), -1)
        if idx < 0 or idx >= len(ordered) - 1:
            raise HTTPException(status_code=400, detail="No following play available to merge with.")

        nxt = ordered[idx + 1]
        prev_end = existing["end_sec"]
        prev_notes = existing.get("notes") or ""
        next_notes = (nxt.get("notes") or "").strip()
        merged_notes = prev_notes.strip()
        if next_notes and next_notes.lower() not in merged_notes.lower():
            merged_notes = f"{merged_notes} | {next_notes}".strip(" |")

        new_end = max(float(existing["end_sec"]), float(nxt["end_sec"]))
        # Invalidate cached sliced clips for both plays
        (cfg.clips_dir / f"game_{game_id}" / f"play_{play_id}.mp4").unlink(missing_ok=True)
        (cfg.clips_dir / f"game_{game_id}" / f"play_{nxt['id']}.mp4").unlink(missing_ok=True)

        db.update_play(play_id, {"end_sec": new_end, "notes": merged_notes, "clip_path": ""})
        db.delete_play(nxt["id"])
        db.renumber_plays(game_id)
        recompute_all_calculated_dd(db, game_id, update_unlocked_active=False)

        merged_play = _enrich_play_response(db.get_play(play_id))  # type: ignore[arg-type]
        all_plays = [_enrich_play_response(p) for p in db.list_plays(game_id)]
        return {
            "merged_play": merged_play,
            "removed_play_id": nxt["id"],
            "undo": {
                "restore_play": nxt,
                "revert_play_id": play_id,
                "revert_fields": {"end_sec": prev_end, "notes": prev_notes},
            },
            "plays": all_plays,
        }

    @app.post("/api/games/{game_id}/plays/restore")
    def restore_play_route(game_id: int, payload: PlayRestorePayload) -> dict[str, Any]:
        """Undo a Delete / Mark False Clip or Merge with Next Clip action cleanly."""
        if not db.get_game(game_id):
            raise HTTPException(status_code=404, detail="Game not found")
        if payload.revert_play_id and payload.revert_fields:
            if db.get_play(payload.revert_play_id):
                revert_data = dict(payload.revert_fields)
                revert_data["clip_path"] = ""
                db.update_play(payload.revert_play_id, revert_data)

        snap = dict(payload.restore_play or {})
        snap.pop("id", None)
        snap.pop("game_id", None)
        snap.pop("created_at", None)
        snap.pop("updated_at", None)
        snap["clip_path"] = ""
        restored = db.create_play(game_id, snap)
        db.renumber_plays(game_id)
        recompute_all_calculated_dd(db, game_id, update_unlocked_active=False)
        all_plays = [_enrich_play_response(p) for p in db.list_plays(game_id)]
        restored_enriched = next((p for p in all_plays if p["id"] == restored["id"]), _enrich_play_response(restored))
        return {"restored_play": restored_enriched, "plays": all_plays}

    @app.post("/api/plays/{play_id}/recalculate-drive")
    def recalculate_drive_route(play_id: int) -> dict[str, Any]:
        existing = db.get_play(play_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Play not found")
        res = recalculate_drive_from_play(db, existing["game_id"], play_id)
        res["plays"] = [_enrich_play_response(p) for p in db.list_plays(existing["game_id"])]
        return res

    @app.post("/api/games/{game_id}/recalculate-dd")
    def recalculate_game_dd_route(
        game_id: int,
        update_active: bool = Query(default=True),
    ) -> dict[str, Any]:
        """Retroactively run D&D chaining and sequence-based TD/2-Pt detection on an already-analysed game."""
        if not db.get_game(game_id):
            raise HTTPException(status_code=404, detail="Game not found")
        db.renumber_plays(game_id)
        enriched_list = recompute_all_calculated_dd(db, game_id, update_unlocked_active=update_active)
        plays_out = [_enrich_play_response(p) for p in enriched_list]
        return {
            "game_id": game_id,
            "play_count": len(plays_out),
            "verified_count": sum(1 for p in plays_out if p.get("dd_status") == "verified"),
            "conflict_count": sum(1 for p in plays_out if p.get("dd_status") == "conflict"),
            "score_flags_count": sum(1 for p in plays_out if p.get("score_flag")),
            "two_pt_count": sum(1 for p in plays_out if p.get("is_two_pt")),
            "plays": plays_out,
        }

    @app.get("/api/plays/{play_id}/clip")
    def get_play_clip(
        play_id: int,
        request: Request,
        download: bool = Query(default=False),
        refresh: bool = Query(default=False),
    ) -> Response:
        play = db.get_play(play_id)
        if not play:
            raise HTTPException(status_code=404, detail="Play not found")
        game = db.get_game(play["game_id"])
        if not game:
            raise HTTPException(status_code=404, detail="Game not found")

        clip_out = cfg.clips_dir / f"game_{game['id']}" / f"play_{play_id}.mp4"
        if refresh or not clip_out.is_file():
            vp = Path(game["video_path"]) if game.get("video_path") else None
            if not vp or not vp.is_file():
                raise HTTPException(
                    status_code=404,
                    detail="No sliced clip exists and raw full-game video was deleted.",
                )
            slice_play_clip(vp, play["start_sec"], play["end_sec"], clip_out, accurate=False)
            db.update_play(play_id, {"clip_path": str(clip_out)})

        if download:
            fname = f"game{game['id']}_play{play['play_number']:02d}.mp4"
            return FileResponse(str(clip_out), media_type="video/mp4", filename=fname)

        return build_range_response(clip_out, request.headers.get("range"))

    # ---------- Gemini Analysis ----------

    @app.post("/api/games/{game_id}/analyze")
    def start_analysis(
        game_id: int,
        background_tasks: BackgroundTasks,
        replace_ai: bool = Query(default=True),
        segment_seconds: int | None = Query(default=None, ge=60, le=1800),
        video_processing_mode: str | None = Query(default=None),
        staged_tag_mode: str | None = Query(default=None),
        max_trial_seconds: int | None = Query(default=None, ge=0, le=18000),
    ) -> dict[str, Any]:
        game = db.get_game(game_id)
        if not game:
            raise HTTPException(status_code=404, detail="Game not found")
        if not cfg.gemini_api_key:
            raise HTTPException(
                status_code=400,
                detail="GEMINI_API_KEY is not set in .env. Add your Gemini API key to .env and restart the server.",
            )
        if not game.get("video_path") or not Path(game["video_path"]).is_file():
            raise HTTPException(status_code=400, detail="Raw full-game video file is missing on disk.")

        mode_override: str | None = None
        if video_processing_mode is not None and video_processing_mode.strip():
            cand = video_processing_mode.strip().lower()
            if cand not in ("static", "agentic", "auto"):
                raise HTTPException(
                    status_code=400,
                    detail="video_processing_mode must be one of: static, agentic, auto",
                )
            mode_override = cand

        tag_mode_override: str | None = None
        if staged_tag_mode is not None and staged_tag_mode.strip():
            from backend.config import VALID_STAGED_TAG_MODES

            tcand = staged_tag_mode.strip().lower()
            if tcand not in VALID_STAGED_TAG_MODES:
                raise HTTPException(
                    status_code=400,
                    detail="staged_tag_mode must be one of: baseline, hybrid, hybrid_pro, hybrid_pro_batch",
                )
            tag_mode_override = tcand

        seg_label = (
            f"{segment_seconds // 60}-min"
            if segment_seconds and segment_seconds % 60 == 0
            else f"{cfg.proxy_segment_seconds // 60}-min"
        )
        mode_note = f", tag_mode={tag_mode_override}" if tag_mode_override else (f", processing={mode_override}" if mode_override else "")
        trial_note = f", trial={max_trial_seconds}s" if (max_trial_seconds and max_trial_seconds > 0) else ""
        det_note = f", stage1={cfg.stage1_detector}"
        queue_msg = f"Queued for 720p/5fps {seg_label} proxy analysis{det_note}{mode_note}{trial_note}..."
        job = db.create_analysis_job(game_id, message=queue_msg)
        import logging

        logging.getLogger(__name__).info(
            "Starting analysis job #%d for game_id=%d (stage1=%s, processing=%s, tag_mode=%s, seg=%s, trial=%ss)",
            job["id"],
            game_id,
            cfg.stage1_detector,
            mode_override or cfg.video_processing_mode,
            tag_mode_override or cfg.staged_tag_mode,
            segment_seconds or cfg.proxy_segment_seconds,
            max_trial_seconds if max_trial_seconds is not None else cfg.max_trial_seconds,
        )
        tracker.start(
            job_type="gemini_analysis",
            title=game["title"],
            game_id=game_id,
            stage="proxying",
            message=queue_msg,
            enabled_pills=["proxy_clip", "analyze", "cleanup"],
            retry_payload={
                "action": "gemini_analysis",
                "game_id": game_id,
                "replace_ai": replace_ai,
                "segment_seconds": segment_seconds,
                "video_processing_mode": mode_override,
                "staged_tag_mode": tag_mode_override,
                "max_trial_seconds": max_trial_seconds,
            },
        )
        background_tasks.add_task(
            run_gemini_analysis_job,
            db,
            cfg,
            game_id,
            job["id"],
            replace_ai,
            tracker=tracker,
            manage_tracker_lifecycle=True,
            segment_seconds=segment_seconds,
            video_processing_mode=mode_override,
            staged_tag_mode=tag_mode_override,
            max_trial_seconds=max_trial_seconds,
        )
        return {**job, "pipeline": tracker.snapshot()}

    @app.get("/api/games/{game_id}/analysis-job")
    def get_latest_job(game_id: int, response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        job = db.get_latest_analysis_job(game_id)
        base = job or {"status": "idle", "progress_pct": 0, "message": "No AI analysis run yet.", "error": ""}
        return {**base, "pipeline": tracker.snapshot()}

    @app.post("/api/games/{game_id}/resume-stage2")
    def resume_stage2_analysis(
        game_id: int,
        background_tasks: BackgroundTasks,
        video_processing_mode: str | None = Query(default=None),
        staged_tag_mode: str | None = Query(default=None),
    ) -> dict[str, Any]:
        game = db.get_game(game_id)
        if not game:
            raise HTTPException(status_code=404, detail="Game not found")
        if not cfg.gemini_api_key:
            raise HTTPException(
                status_code=400,
                detail="GEMINI_API_KEY is not set in .env.",
            )
        mode_override: str | None = None
        if video_processing_mode is not None and video_processing_mode.strip():
            cand = video_processing_mode.strip().lower()
            if cand not in ("static", "agentic", "auto"):
                raise HTTPException(
                    status_code=400,
                    detail="video_processing_mode must be one of: static, agentic, auto",
                )
            mode_override = cand
        tag_mode_override: str | None = None
        if staged_tag_mode is not None and staged_tag_mode.strip():
            from backend.config import VALID_STAGED_TAG_MODES

            tcand = staged_tag_mode.strip().lower()
            if tcand not in VALID_STAGED_TAG_MODES:
                raise HTTPException(
                    status_code=400,
                    detail="staged_tag_mode must be one of: baseline, hybrid, hybrid_pro, hybrid_pro_batch",
                )
            tag_mode_override = tcand
        unanalyzed = db.list_unanalyzed_stage2_plays(game_id)
        if not unanalyzed:
            raise HTTPException(
                status_code=400,
                detail="No unanalyzed or failed Stage 2 clips found for this game.",
            )
        mode_note = f" (tag_mode={tag_mode_override})" if tag_mode_override else (f" (processing={mode_override})" if mode_override else "")
        queue_msg = f"Queued Resume Stage 2 for {len(unanalyzed)} unanalyzed clip(s){mode_note}..."
        job = db.create_analysis_job(game_id, message=queue_msg)
        tracker.start(
            job_type="resume_stage2",
            title=f"{game['title']} (Resume Stage 2)",
            game_id=game_id,
            stage="analyzing",
            message=queue_msg,
            enabled_pills=["analyze", "cleanup"],
            retry_payload={
                "action": "resume_stage2",
                "game_id": game_id,
                "video_processing_mode": mode_override,
                "staged_tag_mode": tag_mode_override,
            },
        )
        background_tasks.add_task(
            run_resume_stage2_job,
            db,
            cfg,
            game_id,
            job["id"],
            tracker=tracker,
            manage_tracker_lifecycle=True,
            video_processing_mode=mode_override,
            staged_tag_mode=tag_mode_override,
        )
        return {**job, "unanalyzed_count": len(unanalyzed), "pipeline": tracker.snapshot()}

    # ---------- Stats (Single Game / All Season / By Opponent) & Exports ----------

    @app.post("/api/games/{game_id}/review-stage/{stage}")
    def run_review_stage(
        game_id: int,
        stage: int,
        background_tasks: BackgroundTasks,
        force: bool = Query(default=False),
        escalate_only: bool = Query(default=False),
        staged_tag_mode: str | None = Query(default=None),
    ) -> dict[str, Any]:
        """Run ONE staged AI pass: 2=verify (real play + offense/defense), 3=run/pass + result, 4=down & distance.

        Pass `stage=3&escalate_only=true` to run only Pass 3.5 (Second Look) deep re-checks on existing Stage 3 plays.
        """
        from backend.config import VALID_STAGED_TAG_MODES
        from backend.staged_review import (
            STAGE_LABELS,
            _load_active_batch_state,
            count_stage35_candidates,
            eligible_for_stage,
            explain_stage_ineligibility,
            run_staged_review_job,
        )

        if stage not in STAGE_LABELS:
            detail = f"Invalid stage {stage}: stage must be 2, 3, or 4."
            logger.warning("POST /api/games/%s/review-stage/%s rejected (400): %s", game_id, stage, detail)
            raise HTTPException(status_code=400, detail=detail)
        if escalate_only and stage != 3:
            detail = "escalate_only=true is only supported for stage 3 (Pass 3.5: Second Look)."
            logger.warning("POST /api/games/%s/review-stage/%s rejected (400): %s", game_id, stage, detail)
            raise HTTPException(status_code=400, detail=detail)
        tag_mode_override: str | None = None
        if staged_tag_mode is not None and staged_tag_mode.strip():
            tcand = staged_tag_mode.strip().lower()
            if tcand not in VALID_STAGED_TAG_MODES:
                raise HTTPException(
                    status_code=400,
                    detail="staged_tag_mode must be one of: baseline, hybrid, hybrid_pro, hybrid_pro_batch",
                )
            tag_mode_override = tcand
        game = db.get_game(game_id)
        if not game:
            raise HTTPException(status_code=404, detail="Game not found")
        if not cfg.gemini_api_key:
            detail = "GEMINI_API_KEY is not set in .env."
            logger.warning("POST /api/games/%s/review-stage/%s rejected (400): %s", game_id, stage, detail)
            raise HTTPException(status_code=400, detail=detail)
        plays = db.list_plays(game_id)
        if stage == 3 and escalate_only:
            counts = count_stage35_candidates(plays)
            if counts["s3_live"] == 0:
                detail = "No Stage 3 live plays found for Pass 3.5 (Second Look). Run Pass 3 first."
                logger.warning("POST /api/games/%s/review-stage/3?escalate_only=true rejected (400): %s", game_id, detail)
                raise HTTPException(status_code=400, detail=detail)
            if counts["total"] == 0:
                detail = (
                    f"No Pass 3.5 (Second Look) candidates found across {counts['s3_live']} live play(s) "
                    "(0 possession flips, 0 unverified TDs/INTs, 0 flagged/low-confidence plays)."
                )
                logger.warning("POST /api/games/%s/review-stage/3?escalate_only=true rejected (400): %s", game_id, detail)
                raise HTTPException(status_code=400, detail=detail)
            queue_msg = (
                f"Queued Pass 3.5 (Second Look) for {counts['total']} candidate play(s) "
                f"({counts['flips']} flip, {counts['tds']} TD, {counts['ints']} INT, {counts['hard']} flagged)..."
            )
            logger.info("POST /api/games/%s/review-stage/3?escalate_only=true %s", game_id, queue_msg)
            job = db.create_analysis_job(game_id, message=queue_msg)
            tracker.start(
                job_type="resume_stage2",
                title=f"{game['title']} (Pass 3.5: Second Look)",
                game_id=game_id,
                stage="analyzing",
                message=queue_msg,
                enabled_pills=["analyze", "cleanup"],
                retry_payload={
                    "action": "review_stage",
                    "game_id": game_id,
                    "stage": 3,
                    "force": False,
                    "escalate_only": True,
                    "staged_tag_mode": "hybrid_pro",
                },
            )
            background_tasks.add_task(
                run_staged_review_job,
                db,
                cfg,
                game_id,
                job["id"],
                [3],
                force=False,
                escalate_only=True,
                staged_tag_mode="hybrid_pro",
                tracker=tracker,
                manage_tracker_lifecycle=True,
            )
            return {
                **job,
                "eligible_count": counts["total"],
                "candidates": counts,
                "escalate_only": True,
                "pipeline": tracker.snapshot(),
            }
        eligible = [p for p in plays if eligible_for_stage(p, stage, force)]
        active_batch = _load_active_batch_state(db, game_id) if stage == 3 else None
        if not eligible and not active_batch:
            detail, _ = explain_stage_ineligibility(plays, stage, force=force)
            logger.warning(
                "POST /api/games/%s/review-stage/%s?force=%s rejected (400): %s",
                game_id,
                stage,
                str(force).lower(),
                detail,
            )
            raise HTTPException(status_code=400, detail=detail)
        mode_note = f" [{tag_mode_override}]" if tag_mode_override else ""
        logger.info(
            "POST /api/games/%s/review-stage/%s?force=%s%s queued %d/%d eligible clip(s)%s",
            game_id,
            stage,
            str(force).lower(),
            f"&staged_tag_mode={tag_mode_override}" if tag_mode_override else "",
            len(eligible),
            len(plays),
            " (resuming active batch)" if (not eligible and active_batch) else "",
        )
        queue_msg = (
            f"Resuming overnight Pass 3 batch ({active_batch['batch_name']})..."
            if (not eligible and active_batch)
            else f"Queued Pass {stage} ({STAGE_LABELS[stage]}){mode_note} for {len(eligible)} clip(s)..."
        )
        job = db.create_analysis_job(game_id, message=queue_msg)
        tracker.start(
            job_type="resume_stage2",
            title=f"{game['title']} (Pass {stage}: {STAGE_LABELS[stage]})",
            game_id=game_id,
            stage="analyzing",
            message=queue_msg,
            enabled_pills=["analyze", "cleanup"],
            retry_payload={
                "action": "review_stage",
                "game_id": game_id,
                "stage": stage,
                "force": force,
                "staged_tag_mode": tag_mode_override,
            },
        )
        background_tasks.add_task(
            run_staged_review_job, db, cfg, game_id, job["id"], [stage],
            force=force, staged_tag_mode=tag_mode_override,
            tracker=tracker, manage_tracker_lifecycle=True,
        )
        return {**job, "eligible_count": len(eligible), "resuming_batch": bool(not eligible and active_batch), "pipeline": tracker.snapshot()}

    @app.get("/api/games/{game_id}/stats")
    def get_game_stats(
        game_id: int,
        phase: str = Query(default="All"),
        confirmed_only: bool = Query(default=False),
        confirmed_players_only: bool = Query(default=True),
        jersey: str = Query(default=""),
        formation_source: str = Query(default="All"),
        field_zone: str = Query(default="All"),
    ) -> dict[str, Any]:
        if not db.get_game(game_id):
            raise HTTPException(status_code=404, detail="Game not found")
        plays = db.list_plays(game_id)
        roster_map = {r["jersey_number"]: r for r in db.list_roster()}
        return compute_coaching_stats(
            plays,
            phase=phase,
            confirmed_only=confirmed_only,
            confirmed_players_only=confirmed_players_only,
            jersey_filter=jersey,
            roster_map=roster_map,
            formation_source=formation_source,
            field_zone=field_zone,
        )

    def _resolve_scoped_plays(
        scope: str,
        game_id: int | None,
        opponent: str,
    ) -> tuple[str, int | None, str, int, list[str], dict[str, Any], list[dict[str, Any]]]:
        """Resolve scope ('game'|'season'|'opponent') into game meta and play list."""
        all_games = db.list_games()
        available_opponents = sorted(
            {str(g.get("opponent") or "").strip() for g in all_games if str(g.get("opponent") or "").strip()}
        )
        scope_clean = str(scope or "game").strip().lower()
        if scope_clean == "season":
            plays = db.list_all_plays()
            games_included = len(all_games)
            meta_game: dict[str, Any] = {
                "id": None,
                "title": "Season All Games",
                "opponent": "",
                "game_date": "",
                "home_away": "All",
                "opponent_jersey_color": "",
                "duration_sec": 0.0,
            }
            return scope_clean, None, "", games_included, available_opponents, meta_game, plays
        if scope_clean == "opponent":
            opp = opponent.strip() or (available_opponents[0] if available_opponents else "")
            plays = db.list_all_plays(opponent=opp) if opp else []
            games_included = (
                sum(1 for g in all_games if str(g.get("opponent") or "").strip().lower() == opp.lower())
                if opp
                else 0
            )
            meta_game = {
                "id": None,
                "title": f"vs {opp}" if opp else "Opponent Summary",
                "opponent": opp,
                "game_date": "",
                "home_away": "All",
                "opponent_jersey_color": "",
                "duration_sec": 0.0,
            }
            return scope_clean, None, opp, games_included, available_opponents, meta_game, plays

        scope_clean = "game"
        resolved_game_id = game_id
        if resolved_game_id is None and all_games:
            resolved_game_id = int(all_games[0]["id"])
        game_row = db.get_game(resolved_game_id) if resolved_game_id is not None else None
        plays = db.list_plays(resolved_game_id) if game_row else []
        games_included = 1 if game_row else 0
        meta_game = game_row or {
            "id": resolved_game_id,
            "title": "Game Summary",
            "opponent": "",
            "game_date": "",
            "home_away": "Home",
            "opponent_jersey_color": "",
            "duration_sec": 0.0,
        }
        return scope_clean, resolved_game_id, str(meta_game.get("opponent") or ""), games_included, available_opponents, meta_game, plays

    def _filter_plays_for_export(
        plays: list[dict[str, Any]],
        *,
        phase: str = "All",
        confirmed_only: bool = False,
        formation_source: str = "All",
        field_zone: str = "All",
    ) -> list[dict[str, Any]]:
        out = plays
        if confirmed_only:
            out = [p for p in out if str(p.get("status") or "") == "confirmed"]
        if phase and phase != "All":
            out = [p for p in out if str(p.get("phase") or "") == phase]
        if formation_source and formation_source != "All":
            fs_low = formation_source.strip().lower()
            out = [p for p in out if str(p.get("formation_source") or "generic").strip().lower() == fs_low]
        if field_zone and field_zone != "All":
            fz_low = field_zone.strip().lower()
            out = [p for p in out if str(p.get("field_zone") or "").strip().lower() == fz_low]
        return out

    @app.get("/api/stats")
    def get_scoped_stats(
        scope: str = Query(default="game"),
        game_id: int | None = Query(default=None),
        opponent: str = Query(default=""),
        phase: str = Query(default="All"),
        confirmed_only: bool = Query(default=False),
        confirmed_players_only: bool = Query(default=True),
        jersey: str = Query(default=""),
        formation_source: str = Query(default="All"),
        field_zone: str = Query(default="All"),
    ) -> dict[str, Any]:
        """Compute coaching tendencies for a single game, full season, or specific opponent."""
        scope_clean, resolved_gid, resolved_opp, games_included, available_opponents, _meta, plays = (
            _resolve_scoped_plays(scope, game_id, opponent)
        )
        roster_map = {r["jersey_number"]: r for r in db.list_roster()}
        stats = compute_coaching_stats(
            plays,
            phase=phase,
            confirmed_only=confirmed_only,
            confirmed_players_only=confirmed_players_only,
            jersey_filter=jersey,
            roster_map=roster_map,
            formation_source=formation_source,
            field_zone=field_zone,
        )
        stats["scope"] = scope_clean
        stats["game_id"] = resolved_gid
        stats["opponent"] = resolved_opp
        stats["games_included"] = games_included
        stats["available_opponents"] = available_opponents
        return stats

    @app.get("/api/stats/export.csv")
    def download_scoped_stats_csv(
        scope: str = Query(default="game"),
        game_id: int | None = Query(default=None),
        opponent: str = Query(default=""),
        phase: str = Query(default="All"),
        confirmed_only: bool = Query(default=False),
        confirmed_players_only: bool = Query(default=True),
        jersey: str = Query(default=""),
        formation_source: str = Query(default="All"),
        field_zone: str = Query(default="All"),
    ) -> PlainTextResponse:
        scope_clean, _gid, resolved_opp, games_included, _opps, meta_game, plays = _resolve_scoped_plays(
            scope, game_id, opponent
        )
        roster_map = {r["jersey_number"]: r for r in db.list_roster()}
        csv_text = export_stats_csv(
            meta_game,
            plays,
            phase=phase,
            confirmed_only=confirmed_only,
            roster_map=roster_map,
            scope=scope_clean,
            opponent=resolved_opp,
            games_included=games_included,
            formation_source=formation_source,
            field_zone=field_zone,
            jersey_filter=jersey,
            confirmed_players_only=confirmed_players_only,
        )
        slug = (
            "season"
            if scope_clean == "season"
            else f"vs_{_safe_slug(resolved_opp or 'opponent')}"
            if scope_clean == "opponent"
            else _safe_slug(meta_game.get("title") or "game")
        )
        filename = f"{slug}_summary_stats.csv"
        return PlainTextResponse(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/stats/export.json")
    def download_scoped_stats_json(
        scope: str = Query(default="game"),
        game_id: int | None = Query(default=None),
        opponent: str = Query(default=""),
        phase: str = Query(default="All"),
        confirmed_only: bool = Query(default=False),
        confirmed_players_only: bool = Query(default=True),
        jersey: str = Query(default=""),
        formation_source: str = Query(default="All"),
        field_zone: str = Query(default="All"),
    ) -> PlainTextResponse:
        scope_clean, _gid, resolved_opp, games_included, _opps, meta_game, plays = _resolve_scoped_plays(
            scope, game_id, opponent
        )
        roster_map = {r["jersey_number"]: r for r in db.list_roster()}
        json_text = export_stats_json(
            meta_game,
            plays,
            scope=scope_clean,
            opponent=resolved_opp,
            games_included=games_included,
            phase=phase,
            confirmed_only=confirmed_only,
            confirmed_players_only=confirmed_players_only,
            jersey_filter=jersey,
            formation_source=formation_source,
            field_zone=field_zone,
            roster_map=roster_map,
        )
        slug = (
            "season"
            if scope_clean == "season"
            else f"vs_{_safe_slug(resolved_opp or 'opponent')}"
            if scope_clean == "opponent"
            else _safe_slug(meta_game.get("title") or "game")
        )
        filename = f"{slug}_summary_stats.json"
        return PlainTextResponse(
            content=json_text,
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/export/plays.csv")
    def download_scoped_plays_csv(
        scope: str = Query(default="game"),
        game_id: int | None = Query(default=None),
        opponent: str = Query(default=""),
        phase: str = Query(default="All"),
        confirmed_only: bool = Query(default=False),
        formation_source: str = Query(default="All"),
        field_zone: str = Query(default="All"),
    ) -> PlainTextResponse:
        scope_clean, _gid, resolved_opp, _games_included, _opps, meta_game, plays = _resolve_scoped_plays(
            scope, game_id, opponent
        )
        filtered = _filter_plays_for_export(
            plays,
            phase=phase,
            confirmed_only=confirmed_only,
            formation_source=formation_source,
            field_zone=field_zone,
        )
        csv_text = export_plays_csv(meta_game, filtered, include_game_col=(scope_clean != "game"))
        slug = (
            "season"
            if scope_clean == "season"
            else f"vs_{_safe_slug(resolved_opp or 'opponent')}"
            if scope_clean == "opponent"
            else _safe_slug(meta_game.get("title") or "game")
        )
        filename = f"{slug}_play_sheet.csv"
        return PlainTextResponse(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/export/plays.json")
    def download_scoped_plays_json(
        scope: str = Query(default="game"),
        game_id: int | None = Query(default=None),
        opponent: str = Query(default=""),
        phase: str = Query(default="All"),
        confirmed_only: bool = Query(default=False),
        formation_source: str = Query(default="All"),
        field_zone: str = Query(default="All"),
    ) -> PlainTextResponse:
        scope_clean, _gid, resolved_opp, games_included, _opps, meta_game, plays = _resolve_scoped_plays(
            scope, game_id, opponent
        )
        filtered = [
            _enrich_play_response(p)
            for p in _filter_plays_for_export(
                plays,
                phase=phase,
                confirmed_only=confirmed_only,
                formation_source=formation_source,
                field_zone=field_zone,
            )
        ]
        json_text = export_plays_json(
            meta_game,
            filtered,
            scope=scope_clean,
            opponent=resolved_opp,
            games_included=games_included,
        )
        slug = (
            "season"
            if scope_clean == "season"
            else f"vs_{_safe_slug(resolved_opp or 'opponent')}"
            if scope_clean == "opponent"
            else _safe_slug(meta_game.get("title") or "game")
        )
        filename = f"{slug}_plays.json"
        return PlainTextResponse(
            content=json_text,
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/games/{game_id}/export/plays.csv")
    def download_plays_csv(game_id: int) -> PlainTextResponse:
        game = db.get_game(game_id)
        if not game:
            raise HTTPException(status_code=404, detail="Game not found")
        csv_text = export_plays_csv(game, db.list_plays(game_id))
        filename = f"{_safe_slug(game['title'])}_play_sheet.csv"
        return PlainTextResponse(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/games/{game_id}/export/plays.json")
    def download_plays_json(game_id: int) -> PlainTextResponse:
        game = db.get_game(game_id)
        if not game:
            raise HTTPException(status_code=404, detail="Game not found")
        plays = [_enrich_play_response(p) for p in db.list_plays(game_id)]
        json_text = export_plays_json(game, plays)
        filename = f"{_safe_slug(game['title'])}_plays.json"
        return PlainTextResponse(
            content=json_text,
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/games/{game_id}/export/stats.csv")
    def download_stats_csv(
        game_id: int,
        phase: str = Query(default="All"),
        confirmed_only: bool = Query(default=False),
    ) -> PlainTextResponse:
        game = db.get_game(game_id)
        if not game:
            raise HTTPException(status_code=404, detail="Game not found")
        roster_map = {r["jersey_number"]: r for r in db.list_roster()}
        csv_text = export_stats_csv(
            game,
            db.list_plays(game_id),
            phase=phase,
            confirmed_only=confirmed_only,
            roster_map=roster_map,
        )
        filename = f"{_safe_slug(game['title'])}_summary_stats.csv"
        return PlainTextResponse(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    # ---------- Cut-Up Playlists ----------

    def _matches_playlist_filters(play: dict[str, Any], flt: dict[str, Any]) -> bool:
        if not flt:
            return True
        if flt.get("phase") and flt["phase"] != "All" and play.get("phase") != flt["phase"]:
            return False
        if flt.get("play_type") and flt["play_type"] != "All" and play.get("play_type") != flt["play_type"]:
            return False
        if flt.get("down") not in (None, "", "All"):
            try:
                if play.get("down") != int(flt["down"]):
                    return False
            except (TypeError, ValueError):
                pass
        if flt.get("field_zone") and flt["field_zone"] != "All":
            if str(play.get("field_zone") or "").lower() != str(flt["field_zone"]).lower():
                return False
        if flt.get("formation") and flt["formation"] != "All":
            if str(play.get("formation") or "").lower() != str(flt["formation"]).lower():
                return False
        if flt.get("formation_source") and flt["formation_source"] != "All":
            if str(play.get("formation_source") or "generic").lower() != str(flt["formation_source"]).lower():
                return False
        if flt.get("concept") and flt["concept"] != "All":
            if str(play.get("concept") or "").lower() != str(flt["concept"]).lower():
                return False
        if flt.get("result") and flt["result"] != "All":
            if str(play.get("result") or "").lower() != str(flt["result"]).lower():
                return False
        if flt.get("min_yards") not in (None, ""):
            try:
                if int(play.get("yards_gained") or 0) < int(flt["min_yards"]):
                    return False
            except (TypeError, ValueError):
                pass
        if flt.get("jersey"):
            j_want = str(flt["jersey"]).replace("#", "").strip().lower()
            j_have = str(play.get("jersey_number") or "").replace("#", "").strip().lower()
            if j_want and j_have != j_want:
                return False
        if flt.get("confirmed_only") and play.get("status") != "confirmed":
            return False
        if flt.get("needs_review") and not play.get("needs_review"):
            return False
        return True

    @app.get("/api/playlists")
    def list_playlists_route(game_id: int | None = Query(default=None)) -> list[dict[str, Any]]:
        return db.list_playlists(game_id=game_id)

    @app.post("/api/playlists")
    def create_playlist_route(payload: PlaylistCreatePayload) -> dict[str, Any]:
        try:
            pl = db.create_playlist(
                name=payload.name,
                game_id=payload.game_id,
                filters=payload.filters,
            )
            return pl
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/playlists/{playlist_id}")
    def delete_playlist_route(playlist_id: int) -> dict[str, Any]:
        if not db.delete_playlist(playlist_id):
            raise HTTPException(status_code=404, detail="Playlist not found")
        return {"deleted": True, "playlist_id": playlist_id}

    @app.get("/api/playlists/{playlist_id}/plays")
    def get_playlist_plays_route(playlist_id: int) -> dict[str, Any]:
        pl = db.get_playlist(playlist_id)
        if not pl:
            raise HTTPException(status_code=404, detail="Playlist not found")
        flt = pl.get("filters") or {}
        raw_plays = db.list_all_plays(
            game_id=pl.get("game_id"),
            opponent=str(flt.get("opponent") or "").strip() or None,
        )
        matched: list[dict[str, Any]] = []
        for p in raw_plays:
            ep = _enrich_play_response(p)
            if _matches_playlist_filters(ep, flt):
                ep["video_url"] = f"/api/games/{ep['game_id']}/video"
                ep["clip_url"] = f"/api/plays/{ep['id']}/clip"
                matched.append(ep)
        return {"playlist": pl, "play_count": len(matched), "plays": matched}

    # ---------- Veo Cookies & Headless Sync ----------

    @app.get("/api/veo/cookies/status")
    def veo_cookies_status() -> dict[str, Any]:
        return get_cookies_status(cfg.veo_cookies_path)

    @app.post("/api/veo/cookies")
    def save_veo_cookies_paste(payload: CookiesPastePayload) -> dict[str, Any]:
        try:
            raw = json.loads(payload.cookies_json)
            return save_cookies_file(cfg.veo_cookies_path, raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid veo_cookies.json: {exc}") from exc

    @app.post("/api/veo/cookies/upload")
    async def upload_veo_cookies_file(file: UploadFile = File(...)) -> dict[str, Any]:
        try:
            content = (await file.read()).decode("utf-8")
            raw = json.loads(content)
            return save_cookies_file(cfg.veo_cookies_path, raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid cookies JSON file: {exc}") from exc
        finally:
            await file.close()

    @app.delete("/api/veo/cookies")
    def remove_veo_cookies() -> dict[str, Any]:
        removed = delete_cookies_file(cfg.veo_cookies_path)
        return {"deleted": removed, "status": get_cookies_status(cfg.veo_cookies_path)}

    @app.get("/api/veo/credentials/status")
    def veo_credentials_status() -> dict[str, Any]:
        return get_veo_credentials_status()

    @app.post("/api/veo/credentials")
    def save_veo_credentials(payload: VeoCredentialsPayload) -> dict[str, Any]:
        update_dotenv_values(
            env_file_path,
            {"VEO_EMAIL": payload.email.strip(), "VEO_PASSWORD": payload.password},
        )
        return get_veo_credentials_status()

    @app.delete("/api/veo/credentials")
    def clear_veo_credentials() -> dict[str, Any]:
        update_dotenv_values(env_file_path, {"VEO_EMAIL": "", "VEO_PASSWORD": ""})
        return get_veo_credentials_status()

    @app.post("/api/veo/login")
    def veo_playwright_login(payload: VeoLoginPayload) -> dict[str, Any]:
        """Run Playwright sign-in to app.veo.co and save veo_cookies.json for future runs."""
        saved_email, saved_password = get_veo_credentials_raw()
        email = (payload.email or saved_email).strip()
        password = payload.password if payload.password else saved_password

        if not email or not password:
            raise HTTPException(
                status_code=400,
                detail="Enter your Veo email and password (or save them to .env) first.",
            )

        if payload.save_to_env and (payload.email or payload.password):
            update_dotenv_values(env_file_path, {"VEO_EMAIL": email, "VEO_PASSWORD": password})

        from scripts.veo_sync import (
            VeoAuthError,
            VeoChallengeRequiredError,
            login_with_credentials_and_save_cookies,
        )

        try:
            cookies_status = login_with_credentials_and_save_cookies(
                cookies_path=cfg.veo_cookies_path,
                email=email,
                password=password,
                headless=True,
            )
            return {
                "ok": True,
                "cookies": cookies_status,
                "credentials": get_veo_credentials_status(),
            }
        except VeoChallengeRequiredError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except VeoAuthError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Automated Veo login failed: {exc}. Use the veo_cookies.json upload/paste fallback.",
            ) from exc

    def _reannotate_cached_recordings() -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in app.state.veo_recordings_cache:
            existing = db.get_game_by_external_id(r["external_id"])
            out.append(
                {
                    **r,
                    "already_imported": existing is not None,
                    "imported_game_id": existing["id"] if existing else None,
                }
            )
        return out

    @app.get("/api/veo/recordings")
    def get_cached_veo_recordings() -> dict[str, Any]:
        recs = _reannotate_cached_recordings()
        return {
            "recordings": recs,
            "count": len(recs),
            "already_imported_count": sum(1 for r in recs if r["already_imported"]),
        }

    @app.post("/api/veo/recordings")
    def fetch_veo_recordings(payload: VeoListRequest) -> dict[str, Any]:
        """Use Playwright to list available Veo recordings without downloading any video."""
        cookies_info = get_cookies_status(cfg.veo_cookies_path)
        creds_email, creds_password = get_veo_credentials_raw()
        if not cookies_info.get("configured") and not (creds_email and creds_password):
            raise HTTPException(
                status_code=400,
                detail=(
                    "Neither Veo login cookies nor .env credentials are configured. "
                    "Sign in with your Veo credentials or upload/paste veo_cookies.json first."
                ),
            )
        club_url = (payload.club_url or db.get_setting("veo_club_url", cfg.veo_club_url)).strip()
        if not club_url:
            raise HTTPException(status_code=400, detail="Set your Veo Club Recordings URL before listing recordings.")

        from scripts.veo_sync import (
            VeoAuthError,
            VeoChallengeRequiredError,
            list_veo_recordings,
        )

        try:
            recs = list_veo_recordings(
                db=db,
                settings=cfg,
                club_url=club_url,
                cookies_path=cfg.veo_cookies_path,
                email=creds_email,
                password=creds_password,
            )
        except VeoChallengeRequiredError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except VeoAuthError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to list Veo recordings: {exc}",
            ) from exc

        app.state.veo_recordings_cache = recs
        return {
            "recordings": recs,
            "count": len(recs),
            "already_imported_count": sum(1 for r in recs if r["already_imported"]),
        }

    @app.post("/api/veo/import-selected")
    def trigger_veo_selective_import(
        payload: VeoImportSelectedRequest,
        background_tasks: BackgroundTasks,
    ) -> dict[str, Any]:
        """Download and import only user-selected Veo recordings, optionally running Gemini analysis."""
        cookies_info = get_cookies_status(cfg.veo_cookies_path)
        creds_email, creds_password = get_veo_credentials_raw()
        if not cookies_info.get("configured") and not (creds_email and creds_password):
            raise HTTPException(
                status_code=400,
                detail="Configure Veo cookies or .env credentials before importing recordings.",
            )

        with veo_sync_lock:
            if app.state.veo_sync_state["running"]:
                raise HTTPException(status_code=409, detail="A Veo import/sync job is already running.")
            app.state.veo_sync_state["running"] = True
            app.state.veo_sync_state["mode"] = "selective"
            start_msg = (
                f"Downloading {len(payload.matches)} selected recording(s)"
                + (" + Gemini AI analysis..." if payload.run_analysis else " (video only)...")
            )
            app.state.veo_sync_state["message"] = start_msg
            app.state.veo_sync_state["last_error"] = ""
            app.state.veo_sync_state["errors"] = []

        delete_raw = (
            payload.delete_raw_after_slice
            if payload.delete_raw_after_slice is not None
            else (db.get_setting("auto_delete_raw_after_slice", "false") == "true")
        )
        job_title = (
            payload.matches[0].title
            if len(payload.matches) == 1
            else f"{len(payload.matches)} Veo recordings"
        )
        enabled_pills = (
            ["download", "proxy_clip", "analyze", "cleanup"]
            if payload.run_analysis
            else ["download", "cleanup"]
        )
        tracker.start(
            job_type="veo_selective",
            title=job_title,
            stage="downloading",
            message=start_msg,
            enabled_pills=enabled_pills,
            retry_payload={
                "action": "veo_selective",
                "matches": [m.model_dump() for m in payload.matches],
                "run_analysis": payload.run_analysis,
                "delete_raw_after_slice": delete_raw,
            },
        )

        def _collect_result_errors(result: dict[str, Any], items_key: str) -> list[str]:
            errs: list[str] = [str(e).strip() for e in (result.get("errors") or []) if str(e).strip()]
            for item in result.get(items_key) or []:
                job = item.get("job") if isinstance(item, dict) else None
                if isinstance(job, dict) and job.get("status") == "failed" and job.get("error"):
                    j_err = str(job["error"]).strip()
                    if j_err and j_err not in errs:
                        errs.append(j_err)
            return errs

        def _run_selective() -> None:
            try:
                from scripts.veo_sync import VeoMatchInfo, import_selected_veo_recordings

                match_objs = [
                    VeoMatchInfo(
                        external_id=m.external_id,
                        title=m.title,
                        match_url=m.match_url,
                        game_date=m.game_date,
                        duration=m.duration,
                    )
                    for m in payload.matches
                ]
                result = import_selected_veo_recordings(
                    db=db,
                    settings=cfg,
                    selected_matches=match_objs,
                    cookies_path=cfg.veo_cookies_path,
                    run_analysis=payload.run_analysis,
                    delete_raw_after_slice=delete_raw,
                    email=creds_email,
                    password=creds_password,
                    tracker=tracker,
                )
                errs = _collect_result_errors(result, "imported")
                with veo_sync_lock:
                    app.state.veo_sync_state["last_result"] = result
                    app.state.veo_sync_state["errors"] = errs
                    if errs:
                        err_detail = " | ".join(errs)
                        app.state.veo_sync_state["last_error"] = err_detail
                        app.state.veo_sync_state["message"] = (
                            f"Imported {result['imported_count']} recording(s) — Error: {err_detail}"
                        )
                        tracker.complete(
                            message=f"Import failed: {err_detail}",
                            errors=errs,
                        )
                    else:
                        done_msg = (
                            f"Imported {result['imported_count']} recording(s)"
                            + (f", skipped {result['skipped_count']} already imported" if result["skipped_count"] else "")
                            + "."
                        )
                        app.state.veo_sync_state["last_error"] = ""
                        app.state.veo_sync_state["message"] = done_msg
                        tracker.complete(message=done_msg)
            except Exception as exc:
                err_str = str(exc)
                with veo_sync_lock:
                    app.state.veo_sync_state["last_error"] = err_str
                    app.state.veo_sync_state["errors"] = [err_str]
                    app.state.veo_sync_state["message"] = f"Import failed: {err_str}"
                tracker.fail(err_str, message=f"Import failed: {err_str}")
            finally:
                with veo_sync_lock:
                    app.state.veo_sync_state["running"] = False
                    app.state.veo_sync_state["last_run_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        background_tasks.add_task(_run_selective)
        return {
            "started": True,
            "mode": "selective",
            "selected_count": len(payload.matches),
            "run_analysis": payload.run_analysis,
        }

    @app.get("/api/veo/sync/status")
    def veo_sync_status(response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        return {
            **app.state.veo_sync_state,
            "cookies": get_cookies_status(cfg.veo_cookies_path),
            "credentials": get_veo_credentials_status(),
            "club_url": db.get_setting("veo_club_url", cfg.veo_club_url),
            "pipeline": tracker.snapshot(),
        }

    @app.post("/api/veo/sync")
    def trigger_veo_sync(payload: VeoSyncTrigger, background_tasks: BackgroundTasks) -> dict[str, Any]:
        cookies_info = get_cookies_status(cfg.veo_cookies_path)
        creds_email, creds_password = get_veo_credentials_raw()
        if not cookies_info.get("configured") and not (creds_email and creds_password):
            raise HTTPException(
                status_code=400,
                detail=(
                    "Neither Veo login cookies nor .env credentials are configured. "
                    "Sign in with your Veo credentials or upload/paste veo_cookies.json first."
                ),
            )
        club_url = (payload.club_url or db.get_setting("veo_club_url", cfg.veo_club_url)).strip()
        if not club_url:
            raise HTTPException(status_code=400, detail="Set your Veo Club Recordings URL before running sync.")

        with veo_sync_lock:
            if app.state.veo_sync_state["running"]:
                raise HTTPException(status_code=409, detail="A Veo sync job is already running.")
            app.state.veo_sync_state["running"] = True
            app.state.veo_sync_state["mode"] = "auto"
            app.state.veo_sync_state["message"] = "Running automatic Veo sync for all new matches..."
            app.state.veo_sync_state["last_error"] = ""
            app.state.veo_sync_state["errors"] = []

        delete_raw = (
            payload.delete_raw_after_slice
            if payload.delete_raw_after_slice is not None
            else (db.get_setting("auto_delete_raw_after_slice", "false") == "true")
        )
        enabled_pills = (
            ["download", "cleanup"]
            if (payload.dry_run or payload.skip_analyze)
            else ["download", "proxy_clip", "analyze", "cleanup"]
        )
        tracker.start(
            job_type="veo_auto",
            title="Veo Auto-Sync",
            stage="downloading",
            message="Scanning Veo club recordings for new matches...",
            enabled_pills=enabled_pills,
            retry_payload={
                "action": "veo_auto",
                "club_url": club_url,
                "dry_run": payload.dry_run,
                "limit": payload.limit,
                "skip_analyze": payload.skip_analyze,
                "delete_raw_after_slice": delete_raw,
            },
        )

        def _run_sync() -> None:
            try:
                from scripts.veo_sync import sync_veo_matches

                result = sync_veo_matches(
                    db=db,
                    settings=cfg,
                    club_url=club_url,
                    cookies_path=cfg.veo_cookies_path,
                    dry_run=payload.dry_run,
                    limit=payload.limit,
                    skip_analyze=payload.skip_analyze,
                    delete_raw_after_slice=delete_raw,
                    email=creds_email,
                    password=creds_password,
                    tracker=tracker,
                )
                errs: list[str] = [str(e).strip() for e in (result.get("errors") or []) if str(e).strip()]
                for item in result.get("synced") or []:
                    job = item.get("job") if isinstance(item, dict) else None
                    if isinstance(job, dict) and job.get("status") == "failed" and job.get("error"):
                        j_err = str(job["error"]).strip()
                        if j_err and j_err not in errs:
                            errs.append(j_err)
                with veo_sync_lock:
                    app.state.veo_sync_state["last_result"] = result
                    app.state.veo_sync_state["errors"] = errs
                    if errs:
                        err_detail = " | ".join(errs)
                        app.state.veo_sync_state["last_error"] = err_detail
                        app.state.veo_sync_state["message"] = (
                            f"Auto-sync finished ({result.get('synced_count', 0)} synced) — Error: {err_detail}"
                        )
                        tracker.complete(
                            message=f"Auto-sync failed: {err_detail}",
                            errors=errs,
                        )
                    else:
                        done_msg = (
                            f"Auto-sync complete: {result.get('synced_count', 0)} synced of "
                            f"{result.get('discovered_count', 0)} found."
                        )
                        app.state.veo_sync_state["last_error"] = ""
                        app.state.veo_sync_state["message"] = done_msg
                        tracker.complete(message=done_msg)
            except Exception as exc:
                err_str = str(exc)
                with veo_sync_lock:
                    app.state.veo_sync_state["last_error"] = err_str
                    app.state.veo_sync_state["errors"] = [err_str]
                    app.state.veo_sync_state["message"] = f"Sync failed: {err_str}"
                tracker.fail(err_str, message=f"Sync failed: {err_str}")
            finally:
                with veo_sync_lock:
                    app.state.veo_sync_state["running"] = False
                    app.state.veo_sync_state["last_run_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        background_tasks.add_task(_run_sync)
        return {"started": True, "mode": "auto", "club_url": club_url}

    # ---------- Team Profile, Roster & Playbook ----------

    def build_team_bundle() -> dict[str, Any]:
        profile = db.get_team_profile()
        roster = db.list_roster()
        raw_files = db.list_playbook_files()
        playbook_items = db.list_playbook_items()
        files = []
        for f in raw_files:
            exists = bool(f.get("stored_path") and Path(f["stored_path"]).is_file())
            files.append(
                {
                    **f,
                    "exists": exists,
                    "url": f"/api/team-profile/playbook-files/{f['id']}",
                    "is_image": str(f.get("mime_type") or "").startswith("image/"),
                }
            )
        prompt_context = build_team_playbook_context(profile, roster, raw_files, playbook_items)
        return {
            "profile": profile,
            "roster": roster,
            "playbook_files": files,
            "playbook_items": playbook_items,
            "generic_formations": GENERIC_FORMATIONS,
            "generic_concepts": GENERIC_CONCEPTS,
            "generic_fronts": GENERIC_FRONTS,
            "field_zones": VALID_FIELD_ZONES,
            "prompt_context_preview": prompt_context.strip(),
            "active_attachment_count": sum(1 for f in files if f["exists"]),
        }

    @app.get("/api/team-profile")
    def get_team_profile_bundle() -> dict[str, Any]:
        return build_team_bundle()

    @app.put("/api/team-profile")
    def update_team_profile_route(payload: TeamProfileUpdate) -> dict[str, Any]:
        db.save_team_profile(payload.model_dump())
        return build_team_bundle()

    @app.post("/api/team-profile/roster")
    def upsert_roster_route(payload: RosterPlayerPayload) -> dict[str, Any]:
        try:
            db.upsert_roster_player(
                jersey_number=payload.jersey_number,
                player_name=payload.player_name,
                position=payload.position,
                notes=payload.notes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return build_team_bundle()

    @app.post("/api/team-profile/roster/bulk")
    def bulk_roster_route(payload: RosterBulkPayload) -> dict[str, Any]:
        added = 0
        for raw_line in payload.lines.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") and "," not in line and "\t" not in line and " " not in line:
                continue
            # Accept CSV (`24, Marcus Cole, RB`), tab-separated, or space-separated (`24 Marcus Cole RB`)
            if "," in line:
                parts = [p.strip() for p in line.split(",")]
            elif "\t" in line:
                parts = [p.strip() for p in line.split("\t")]
            else:
                tokens = line.split()
                if len(tokens) == 1:
                    parts = [tokens[0], "", ""]
                elif len(tokens) == 2:
                    parts = [tokens[0], tokens[1], ""]
                else:
                    parts = [tokens[0], " ".join(tokens[1:-1]), tokens[-1]]
            jersey = parts[0].lstrip("#").strip()
            if not jersey or jersey.lower() in ("jersey", "number", "no"):
                continue
            name = parts[1] if len(parts) > 1 else ""
            pos = parts[2] if len(parts) > 2 else ""
            note = parts[3] if len(parts) > 3 else ""
            db.upsert_roster_player(jersey, name, pos, note)
            added += 1
        return {"added": added, **build_team_bundle()}

    @app.delete("/api/team-profile/roster/{entry_id}")
    def delete_roster_route(entry_id: int) -> dict[str, Any]:
        if not db.delete_roster_player(entry_id):
            raise HTTPException(status_code=404, detail="Roster entry not found")
        return build_team_bundle()

    @app.post("/api/team-profile/playbook-files")
    async def upload_playbook_file(
        file: UploadFile = File(...),
        label: str = Form(""),
    ) -> dict[str, Any]:
        orig_name = file.filename or "playbook.pdf"
        ext = Path(orig_name).suffix.lower()
        mime = ALLOWED_PLAYBOOK_MIME.get(ext)
        if not mime:
            raise HTTPException(
                status_code=400,
                detail="Unsupported playbook file type. Upload a PDF, TXT, or diagram image (PNG, JPG, WebP).",
            )
        ts = int(time.time() * 1000)
        safe_stem = _safe_slug(Path(orig_name).stem)
        dest = cfg.playbooks_dir / f"{ts}_{safe_stem}{ext}"
        total_bytes = 0
        try:
            with dest.open("wb") as out:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    out.write(chunk)
        finally:
            await file.close()

        if total_bytes == 0:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Uploaded playbook file is empty.")

        created_file = db.create_playbook_file(
            original_name=orig_name,
            stored_path=str(dest),
            mime_type=mime,
            size_bytes=total_bytes,
            label=label.strip() or Path(orig_name).stem,
        )
        ext_res = extract_and_persist_playbook_items(
            db, cfg, source_file_id=created_file["id"], use_gemini=bool(cfg.gemini_api_key)
        )
        return {
            "extracted_count": ext_res["extracted_count"],
            "extraction_method": ext_res["method"],
            **build_team_bundle(),
        }

    @app.get("/api/team-profile/playbook-files/{file_id}")
    def get_playbook_file_route(file_id: int) -> FileResponse:
        pf = db.get_playbook_file(file_id)
        if not pf or not Path(pf["stored_path"]).is_file():
            raise HTTPException(status_code=404, detail="Playbook file not found")
        return FileResponse(str(pf["stored_path"]), media_type=pf["mime_type"], filename=pf["original_name"])

    @app.delete("/api/team-profile/playbook-files/{file_id}")
    def delete_playbook_file_route(file_id: int) -> dict[str, Any]:
        pf = db.get_playbook_file(file_id)
        if not pf:
            raise HTTPException(status_code=404, detail="Playbook file not found")
        Path(pf["stored_path"]).unlink(missing_ok=True)
        db.delete_playbook_file(file_id)
        return build_team_bundle()

    # ---------- Playbook Items (Formations, Concepts & Defensive Fronts) ----------

    @app.get("/api/team-profile/playbook-items")
    def list_playbook_items_route(category: str | None = Query(default=None)) -> list[dict[str, Any]]:
        return db.list_playbook_items(category=category)

    @app.post("/api/team-profile/playbook-items")
    def create_playbook_item_route(payload: PlaybookItemPayload) -> dict[str, Any]:
        try:
            item = db.upsert_playbook_item(
                name=payload.name,
                category=payload.category,
                phase=payload.phase,
                aliases=payload.aliases,
                alignment_description=payload.alignment_description,
                personnel=payload.personnel,
                play_family=payload.play_family,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"item": item, **build_team_bundle()}

    @app.put("/api/team-profile/playbook-items/{item_id}")
    def update_playbook_item_route(item_id: int, payload: PlaybookItemPayload) -> dict[str, Any]:
        updated = db.update_playbook_item(item_id, payload.model_dump())
        if not updated:
            raise HTTPException(status_code=404, detail="Playbook item not found")
        return {"item": updated, **build_team_bundle()}

    @app.delete("/api/team-profile/playbook-items/{item_id}")
    def delete_playbook_item_route(item_id: int) -> dict[str, Any]:
        if not db.delete_playbook_item(item_id):
            raise HTTPException(status_code=404, detail="Playbook item not found")
        return build_team_bundle()

    @app.post("/api/team-profile/playbook-items/merge")
    def merge_playbook_items_route(payload: PlaybookItemMergePayload) -> dict[str, Any]:
        try:
            res = db.merge_playbook_items(payload.source_id, payload.target_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {**res, **build_team_bundle()}

    @app.post("/api/team-profile/playbook-items/extract")
    def extract_playbook_items_route(use_gemini: bool = Query(default=True)) -> dict[str, Any]:
        res = extract_and_persist_playbook_items(db, cfg, use_gemini=use_gemini and bool(cfg.gemini_api_key))
        return {
            "extracted_count": res["extracted_count"],
            "extraction_method": res["method"],
            **build_team_bundle(),
        }

    return app


app = create_app()
