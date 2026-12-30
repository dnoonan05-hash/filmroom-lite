"""Configuration loader backed by .env and environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_GEMINI_SEGMENTATION_MODEL = "models/gemini-3.8-flash"
DEFAULT_GEMINI_SEGMENTATION_THINKING_LEVEL = "medium"
DEFAULT_GEMINI_ANALYSIS_MODEL = "models/gemini-3.8-flash"
DEFAULT_GEMINI_ANALYSIS_THINKING_LEVEL = "high"
DEFAULT_GEMINI_ANALYSIS_RPM_DELAY_SEC = 13.0
DEFAULT_STAGE2_BATCH_SIZE = 3
DEFAULT_AGENTIC_STAGE2_BATCH_SIZE = 1
DEFAULT_VIDEO_PROCESSING_MODE = "static"
VALID_VIDEO_PROCESSING_MODES = {"static", "agentic", "auto"}
DEFAULT_MAX_TRIAL_SECONDS = 0
DEFAULT_STAGED_REVIEW = True
DEFAULT_STAGED_AUTO_STAGES = "2,3"
DEFAULT_STAGED_FPS_S2 = 2
DEFAULT_STAGED_FPS_S3 = 5
DEFAULT_STAGED_FPS_S4 = 4
DEFAULT_STAGED_THINKING_S2 = "low"
DEFAULT_STAGED_THINKING_S3 = "medium"
DEFAULT_STAGED_THINKING_S4 = "medium"
DEFAULT_STAGED_MODEL_S2 = "models/gemini-3.5-flash-lite"
DEFAULT_STAGED_MODEL_S3 = "models/gemini-3.8-flash,models/gemini-3.6-flash,models/gemini-3.5-flash-lite"
DEFAULT_STAGED_MODEL_S3_ESCALATE = (
    "models/gemini-3.8-pro,models/gemini-3.6-pro,"
    "models/gemini-3.8-flash,models/gemini-3.6-flash,models/gemini-3.5-flash-lite"
)
DEFAULT_STAGED_MODEL_S4 = "models/gemini-3.5-flash-lite"
DEFAULT_STAGED_TAG_MODE = "baseline"
VALID_STAGED_TAG_MODES = {"baseline", "hybrid", "hybrid_pro", "hybrid_pro_batch"}
DEFAULT_STAGED_MAX_JOB_COST_USD = 4.0
DEFAULT_STAGE1_DETECTOR = "gemini"
VALID_STAGE1_DETECTORS = {"gemini", "local"}
DEFAULT_LOCAL_STAGE1_WORKERS = 4
DEFAULT_LOCAL_STAGE1_HWACCEL = "none"
VALID_LOCAL_STAGE1_HWACCELS = {"none", "vaapi", "qsv", "auto"}

# Backwards-compatible aliases pointing to Stage 2 analysis model defaults
DEFAULT_GEMINI_MODEL = DEFAULT_GEMINI_ANALYSIS_MODEL
DEFAULT_GEMINI_THINKING_LEVEL = DEFAULT_GEMINI_ANALYSIS_THINKING_LEVEL


@dataclass(frozen=True)
class Settings:
    project_root: Path
    data_dir: Path
    videos_dir: Path
    clips_dir: Path
    proxies_dir: Path
    playbooks_dir: Path
    db_path: Path
    veo_cookies_path: Path
    veo_club_url: str
    veo_email: str
    veo_password: str
    gemini_api_key: str
    gemini_model: str
    proxy_segment_seconds: int
    proxy_overlap_seconds: int
    proxy_height: int
    proxy_fps: int
    proxy_video_bitrate: str
    host: str
    port: int
    gemini_thinking_level: str = DEFAULT_GEMINI_ANALYSIS_THINKING_LEVEL
    gemini_segmentation_model: str = DEFAULT_GEMINI_SEGMENTATION_MODEL
    gemini_segmentation_thinking_level: str = DEFAULT_GEMINI_SEGMENTATION_THINKING_LEVEL
    gemini_analysis_model: str = DEFAULT_GEMINI_ANALYSIS_MODEL
    gemini_analysis_thinking_level: str = DEFAULT_GEMINI_ANALYSIS_THINKING_LEVEL
    gemini_analysis_rpm_delay_sec: float = DEFAULT_GEMINI_ANALYSIS_RPM_DELAY_SEC
    stage2_batch_size: int = DEFAULT_STAGE2_BATCH_SIZE
    agentic_stage2_batch_size: int = DEFAULT_AGENTIC_STAGE2_BATCH_SIZE
    video_processing_mode: str = DEFAULT_VIDEO_PROCESSING_MODE
    max_trial_seconds: int = DEFAULT_MAX_TRIAL_SECONDS
    stage1_detector: str = DEFAULT_STAGE1_DETECTOR
    local_stage1_workers: int = DEFAULT_LOCAL_STAGE1_WORKERS
    local_stage1_hwaccel: str = DEFAULT_LOCAL_STAGE1_HWACCEL
    staged_review: bool = DEFAULT_STAGED_REVIEW
    staged_auto_stages: str = DEFAULT_STAGED_AUTO_STAGES
    staged_fps_s2: int = DEFAULT_STAGED_FPS_S2
    staged_fps_s3: int = DEFAULT_STAGED_FPS_S3
    staged_fps_s4: int = DEFAULT_STAGED_FPS_S4
    staged_thinking_s2: str = DEFAULT_STAGED_THINKING_S2
    staged_thinking_s3: str = DEFAULT_STAGED_THINKING_S3
    staged_thinking_s4: str = DEFAULT_STAGED_THINKING_S4
    staged_model_s2: str = DEFAULT_STAGED_MODEL_S2
    staged_model_s3: str = DEFAULT_STAGED_MODEL_S3
    staged_model_s3_escalate: str = DEFAULT_STAGED_MODEL_S3_ESCALATE
    staged_model_s4: str = DEFAULT_STAGED_MODEL_S4
    staged_tag_mode: str = DEFAULT_STAGED_TAG_MODE
    staged_max_job_cost_usd: float = DEFAULT_STAGED_MAX_JOB_COST_USD

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.videos_dir, self.clips_dir, self.proxies_dir, self.playbooks_dir):
            d.mkdir(parents=True, exist_ok=True)


def _resolve_path(raw: str, root: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (root / p)


def _format_env_value(val: str) -> str:
    """Safely quote a .env value if it contains spaces, #, or quotes."""
    if not val:
        return ""
    needs_quotes = any(ch in val for ch in (" ", "\t", "#", '"', "'", "\n"))
    if not needs_quotes:
        return val
    escaped = val.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def update_dotenv_values(env_path: Path, updates: dict[str, str]) -> None:
    """Update or insert specific KEY=VALUE pairs in a local .env file with 0600 permissions."""
    path = Path(env_path)
    existing_lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    remaining = dict(updates)
    out_lines: list[str] = []

    for line in existing_lines:
        stripped = line.strip()
        replaced = False
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.split("=", 1)[0].strip()
            if key in remaining:
                out_lines.append(f"{key}={_format_env_value(remaining.pop(key))}")
                replaced = True
        if not replaced:
            out_lines.append(line)

    for key, val in remaining.items():
        out_lines.append(f"{key}={_format_env_value(val)}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out_lines).rstrip() + "\n", encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass

    # Sync process environment so subsequent reads see updated values immediately
    for key, val in updates.items():
        if val:
            os.environ[key] = val
        else:
            os.environ.pop(key, None)


def read_dotenv_pair(env_path: Path, key: str, fallback: str = "") -> str:
    """Read a key from .env (falling back to os.environ) without leaking anything."""
    from dotenv import dotenv_values

    if Path(env_path).is_file():
        vals = dotenv_values(str(env_path))
        if key in vals and vals[key] is not None:
            return str(vals[key]).strip()
    return os.getenv(key, fallback).strip()


def get_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    data_dir = _resolve_path(os.getenv("DATA_DIR", "data"), PROJECT_ROOT)
    cookies_raw = os.getenv("VEO_COOKIES_PATH", str(data_dir / "veo_cookies.json"))
    cookies_path = _resolve_path(cookies_raw, PROJECT_ROOT)

    seg_model = (
        os.getenv("GEMINI_SEGMENTATION_MODEL", DEFAULT_GEMINI_SEGMENTATION_MODEL).strip()
        or DEFAULT_GEMINI_SEGMENTATION_MODEL
    )
    seg_thinking = (
        os.getenv("GEMINI_SEGMENTATION_THINKING_LEVEL", DEFAULT_GEMINI_SEGMENTATION_THINKING_LEVEL).strip().lower()
        or DEFAULT_GEMINI_SEGMENTATION_THINKING_LEVEL
    )
    ana_model = (
        os.getenv("GEMINI_ANALYSIS_MODEL", "").strip()
        or os.getenv("GEMINI_MODEL", "").strip()
        or DEFAULT_GEMINI_ANALYSIS_MODEL
    )
    ana_thinking = (
        os.getenv("GEMINI_ANALYSIS_THINKING_LEVEL", "").strip().lower()
        or os.getenv("GEMINI_THINKING_LEVEL", "").strip().lower()
        or DEFAULT_GEMINI_ANALYSIS_THINKING_LEVEL
    )
    try:
        rpm_delay = max(0.0, float(os.getenv("GEMINI_ANALYSIS_RPM_DELAY_SEC", str(DEFAULT_GEMINI_ANALYSIS_RPM_DELAY_SEC))))
    except ValueError:
        rpm_delay = DEFAULT_GEMINI_ANALYSIS_RPM_DELAY_SEC
    try:
        batch_size = max(1, int(os.getenv("STAGE2_BATCH_SIZE", str(DEFAULT_STAGE2_BATCH_SIZE))))
    except ValueError:
        batch_size = DEFAULT_STAGE2_BATCH_SIZE
    try:
        agentic_batch_size = max(
            1, int(os.getenv("AGENTIC_STAGE2_BATCH_SIZE", str(DEFAULT_AGENTIC_STAGE2_BATCH_SIZE)))
        )
    except ValueError:
        agentic_batch_size = DEFAULT_AGENTIC_STAGE2_BATCH_SIZE
    vproc_mode = os.getenv("VIDEO_PROCESSING_MODE", DEFAULT_VIDEO_PROCESSING_MODE).strip().lower()
    if vproc_mode not in VALID_VIDEO_PROCESSING_MODES:
        vproc_mode = DEFAULT_VIDEO_PROCESSING_MODE
    try:
        max_trial_sec = max(0, int(os.getenv("MAX_TRIAL_SECONDS", str(DEFAULT_MAX_TRIAL_SECONDS))))
    except ValueError:
        max_trial_sec = DEFAULT_MAX_TRIAL_SECONDS
    stage1_det = os.getenv("STAGE1_DETECTOR", DEFAULT_STAGE1_DETECTOR).strip().lower()
    if stage1_det not in VALID_STAGE1_DETECTORS:
        stage1_det = DEFAULT_STAGE1_DETECTOR
    cpu_cap = max(1, os.cpu_count() or 1)
    try:
        local_workers = max(1, min(cpu_cap, int(os.getenv("LOCAL_STAGE1_WORKERS", str(DEFAULT_LOCAL_STAGE1_WORKERS)))))
    except ValueError:
        local_workers = max(1, min(cpu_cap, DEFAULT_LOCAL_STAGE1_WORKERS))
    local_hw = os.getenv("LOCAL_STAGE1_HWACCEL", DEFAULT_LOCAL_STAGE1_HWACCEL).strip().lower()
    if local_hw not in VALID_LOCAL_STAGE1_HWACCELS:
        local_hw = DEFAULT_LOCAL_STAGE1_HWACCEL

    def _env_int(name: str, default: int, lo: int = 1, hi: int = 24) -> int:
        try:
            return max(lo, min(hi, int(os.getenv(name, str(default)))))
        except ValueError:
            return default

    def _env_think(name: str, default: str) -> str:
        v = os.getenv(name, default).strip().lower()
        return v if v in {"minimal", "low", "medium", "high"} else default

    staged_on = os.getenv("STAGED_REVIEW", "true").strip().lower() not in {"0", "false", "no", "off"}
    staged_tag_mode = os.getenv("STAGED_TAG_MODE", DEFAULT_STAGED_TAG_MODE).strip().lower()
    if staged_tag_mode not in VALID_STAGED_TAG_MODES:
        staged_tag_mode = DEFAULT_STAGED_TAG_MODE
    auto_raw = os.getenv("STAGED_AUTO_STAGES", DEFAULT_STAGED_AUTO_STAGES)
    auto_stages = ",".join(
        sorted({t.strip() for t in auto_raw.split(",") if t.strip() in {"2", "3", "4"}})
    ) or DEFAULT_STAGED_AUTO_STAGES

    s = Settings(
        project_root=PROJECT_ROOT,
        data_dir=data_dir,
        videos_dir=data_dir / "videos",
        clips_dir=data_dir / "clips",
        proxies_dir=data_dir / "proxies",
        playbooks_dir=data_dir / "playbooks",
        db_path=data_dir / "filmroom.db",
        veo_cookies_path=cookies_path,
        veo_club_url=os.getenv("VEO_CLUB_URL", ""),
        veo_email=os.getenv("VEO_EMAIL", "").strip(),
        veo_password=os.getenv("VEO_PASSWORD", "").strip(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=ana_model,
        gemini_thinking_level=ana_thinking,
        gemini_segmentation_model=seg_model,
        gemini_segmentation_thinking_level=seg_thinking,
        gemini_analysis_model=ana_model,
        gemini_analysis_thinking_level=ana_thinking,
        gemini_analysis_rpm_delay_sec=rpm_delay,
        stage2_batch_size=batch_size,
        agentic_stage2_batch_size=agentic_batch_size,
        video_processing_mode=vproc_mode,
        max_trial_seconds=max_trial_sec,
        stage1_detector=stage1_det,
        local_stage1_workers=local_workers,
        local_stage1_hwaccel=local_hw,
        staged_review=staged_on,
        staged_auto_stages=auto_stages,
        staged_fps_s2=_env_int("STAGED_FPS_S2", DEFAULT_STAGED_FPS_S2),
        staged_fps_s3=_env_int("STAGED_FPS_S3", DEFAULT_STAGED_FPS_S3),
        staged_fps_s4=_env_int("STAGED_FPS_S4", DEFAULT_STAGED_FPS_S4),
        staged_thinking_s2=_env_think("STAGED_THINKING_S2", DEFAULT_STAGED_THINKING_S2),
        staged_thinking_s3=_env_think("STAGED_THINKING_S3", DEFAULT_STAGED_THINKING_S3),
        staged_thinking_s4=_env_think("STAGED_THINKING_S4", DEFAULT_STAGED_THINKING_S4),
        staged_model_s2=os.getenv("STAGED_MODEL_S2", "").strip() or DEFAULT_STAGED_MODEL_S2,
        staged_model_s3=os.getenv("STAGED_MODEL_S3", "").strip() or DEFAULT_STAGED_MODEL_S3,
        staged_model_s3_escalate=os.getenv("STAGED_MODEL_S3_ESCALATE", "").strip() or DEFAULT_STAGED_MODEL_S3_ESCALATE,
        staged_model_s4=os.getenv("STAGED_MODEL_S4", "").strip() or DEFAULT_STAGED_MODEL_S4,
        staged_tag_mode=staged_tag_mode,
        staged_max_job_cost_usd=max(
            0.0,
            float(os.getenv("STAGED_MAX_JOB_COST_USD", str(DEFAULT_STAGED_MAX_JOB_COST_USD)) or DEFAULT_STAGED_MAX_JOB_COST_USD),
        ),
        proxy_segment_seconds=int(os.getenv("PROXY_SEGMENT_SECONDS", "120")),
        proxy_overlap_seconds=int(os.getenv("PROXY_OVERLAP_SECONDS", "15")),
        proxy_height=int(os.getenv("PROXY_HEIGHT", "720")),
        proxy_fps=int(os.getenv("PROXY_FPS", "5")),
        proxy_video_bitrate=os.getenv("PROXY_VIDEO_BITRATE", "900k").strip() or "900k",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
    )
    s.ensure_dirs()
    return s
