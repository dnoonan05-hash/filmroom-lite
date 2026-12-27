"""FastAPI application for FilmRoom Lite."""

from __future__ import annotations

import json
import re
import shutil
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
from backend.exporter import export_plays_csv, export_stats_csv
from backend.gemini_analyzer import (
    build_team_playbook_context,
    resolve_active_gemini_config,
    run_gemini_analysis_job,
)
from backend.pipeline_status import PipelineTracker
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
}


class LocalGameImport(BaseModel):
    title: str = Field(..., min_length=1, max_length=160)
    opponent: str = Field(default="", max_length=120)
    game_date: str = Field(default="", max_length=40)
    video_path: str = Field(..., min_length=1)


class PlayCreate(BaseModel):
    play_number: int | None = None
    start_sec: float = 0.0
    end_sec: float = 5.0
    quarter: str = "1"
    phase: str = "Offense"
    down: int | None = 1
    distance: int | None = 10
    hash: str = "M"
    play_type: str = "Run"
    formation: str = "Shotgun"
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


class PlayUpdate(BaseModel):
    play_number: int | None = None
    start_sec: float | None = None
    end_sec: float | None = None
    quarter: str | None = None
    phase: str | None = None
    down: int | None = None
    distance: int | None = None
    hash: str | None = None
    play_type: str | None = None
    formation: str | None = None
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
        return {
            **game,
            "raw_video_exists": exists,
            "raw_video_size_bytes": size_bytes,
            "raw_video_managed": managed,
            "sliced_clip_count": sliced_count,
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
        return health()

    # ---------- Live Pipeline Status ----------

    @app.get("/api/pipeline/status")
    def get_pipeline_status(response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        return tracker.snapshot()

    @app.post("/api/pipeline/dismiss")
    def dismiss_pipeline_status() -> dict[str, Any]:
        return tracker.dismiss()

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

    @app.post("/api/games/upload")
    async def upload_game(
        file: UploadFile = File(...),
        title: str = Form(...),
        opponent: str = Form(""),
        game_date: str = Form(""),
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
                slice_play_clip(vp, p["start_sec"], p["end_sec"], out_path, accurate=True)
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
                    slice_play_clip(vp, p["start_sec"], p["end_sec"], out_path, accurate=True)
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

    def _enrich_play_response(play: dict[str, Any]) -> dict[str, Any]:
        clip_file = (
            Path(play["clip_path"])
            if play.get("clip_path")
            else (cfg.clips_dir / f"game_{play['game_id']}" / f"play_{play['id']}.mp4")
        )
        enriched = enrich_play_dd(play)
        enriched["has_clip"] = clip_file.is_file()
        return enriched

    @app.get("/api/games/{game_id}/plays")
    def list_plays(game_id: int) -> list[dict[str, Any]]:
        if not db.get_game(game_id):
            raise HTTPException(status_code=404, detail="Game not found")
        plays = db.list_plays(game_id)
        return [_enrich_play_response(p) for p in plays]

    @app.post("/api/games/{game_id}/plays")
    def create_play(game_id: int, payload: PlayCreate) -> dict[str, Any]:
        if not db.get_game(game_id):
            raise HTTPException(status_code=404, detail="Game not found")
        created = db.create_play(game_id, payload.model_dump())
        db.renumber_plays(game_id)
        recompute_all_calculated_dd(db, game_id, update_unlocked_active=False)
        return _enrich_play_response(db.get_play(created["id"]))  # type: ignore[arg-type]

    @app.patch("/api/plays/{play_id}")
    def update_play(play_id: int, payload: PlayUpdate) -> dict[str, Any]:
        existing = db.get_play(play_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Play not found")
        data = payload.model_dump(exclude_unset=True)
        # Invalidate cached sliced clip if start/end changed
        if "start_sec" in data or "end_sec" in data:
            clip_path = cfg.clips_dir / f"game_{existing['game_id']}" / f"play_{play_id}.mp4"
            clip_path.unlink(missing_ok=True)
            data["clip_path"] = ""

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
        return {"deleted": True}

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
            slice_play_clip(vp, play["start_sec"], play["end_sec"], clip_out, accurate=True)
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
        segment_seconds: int | None = Query(default=None, ge=180, le=1800),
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

        seg_label = (
            f"{segment_seconds // 60}-min"
            if segment_seconds and segment_seconds % 60 == 0
            else f"{cfg.proxy_segment_seconds // 60}-min"
        )
        queue_msg = f"Queued for 720p/5fps {seg_label} proxy Gemini analysis..."
        job = db.create_analysis_job(game_id, message=queue_msg)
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
        )
        return {**job, "pipeline": tracker.snapshot()}

    @app.get("/api/games/{game_id}/analysis-job")
    def get_latest_job(game_id: int, response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        job = db.get_latest_analysis_job(game_id)
        base = job or {"status": "idle", "progress_pct": 0, "message": "No AI analysis run yet.", "error": ""}
        return {**base, "pipeline": tracker.snapshot()}

    # ---------- Stats & CSV Exports ----------

    @app.get("/api/games/{game_id}/stats")
    def get_game_stats(
        game_id: int,
        phase: str = Query(default="All"),
        confirmed_only: bool = Query(default=False),
        confirmed_players_only: bool = Query(default=True),
        jersey: str = Query(default=""),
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
        prompt_context = build_team_playbook_context(profile, roster, raw_files)
        return {
            "profile": profile,
            "roster": roster,
            "playbook_files": files,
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
                detail="Unsupported playbook file type. Upload a PDF or diagram image (PNG, JPG, WebP).",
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

        db.create_playbook_file(
            original_name=orig_name,
            stored_path=str(dest),
            mime_type=mime,
            size_bytes=total_bytes,
            label=label.strip() or Path(orig_name).stem,
        )
        return build_team_bundle()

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

    return app


app = create_app()
