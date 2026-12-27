"""Configuration loader backed by .env and environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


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
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
        proxy_segment_seconds=int(os.getenv("PROXY_SEGMENT_SECONDS", "900")),
        proxy_overlap_seconds=int(os.getenv("PROXY_OVERLAP_SECONDS", "15")),
        proxy_height=int(os.getenv("PROXY_HEIGHT", "720")),
        proxy_fps=int(os.getenv("PROXY_FPS", "5")),
        proxy_video_bitrate=os.getenv("PROXY_VIDEO_BITRATE", "900k").strip() or "900k",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
    )
    s.ensure_dirs()
    return s
