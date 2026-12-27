"""Veo login cookie storage, validation, and normalization for headless Playwright sync."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VALID_SAME_SITE = {"Strict", "Lax", "None"}


def _normalize_same_site(val: Any) -> str:
    if not val:
        return "Lax"
    s = str(val).strip().lower()
    if s in ("none", "no_restriction"):
        return "None"
    if s == "strict":
        return "Strict"
    return "Lax"


def normalize_storage_state(raw_payload: Any) -> dict[str, Any]:
    """Normalize either a Playwright storage_state dict or a browser-extension cookies array."""
    if isinstance(raw_payload, str):
        raw_payload = json.loads(raw_payload)

    if isinstance(raw_payload, dict) and "cookies" in raw_payload:
        raw_cookies = raw_payload.get("cookies")
        origins = raw_payload.get("origins", [])
    elif isinstance(raw_payload, list):
        raw_cookies = raw_payload
        origins = []
    else:
        raise ValueError(
            "Invalid cookies JSON. Expected either a Playwright storage_state object "
            "({'cookies': [...]}) or an array of cookie objects ([{'name': ..., 'value': ..., 'domain': ...}])."
        )

    if not isinstance(raw_cookies, list) or len(raw_cookies) == 0:
        raise ValueError("Cookies JSON must contain at least one cookie entry.")

    normalized_cookies: list[dict[str, Any]] = []
    for idx, c in enumerate(raw_cookies):
        if not isinstance(c, dict):
            raise ValueError(f"Cookie entry #{idx + 1} is not an object.")
        name = str(c.get("name") or "").strip()
        value = c.get("value")
        domain = str(c.get("domain") or "").strip()
        if not name or value is None or not domain:
            raise ValueError(
                f"Cookie entry #{idx + 1} must include 'name', 'value', and 'domain'."
            )
        expires = c.get("expires", c.get("expirationDate", -1))
        try:
            expires_num = float(expires) if expires is not None else -1
        except (TypeError, ValueError):
            expires_num = -1

        entry: dict[str, Any] = {
            "name": name,
            "value": str(value),
            "domain": domain,
            "path": str(c.get("path") or "/"),
            "expires": expires_num,
            "httpOnly": bool(c.get("httpOnly", False)),
            "secure": bool(c.get("secure", True)),
            "sameSite": _normalize_same_site(c.get("sameSite")),
        }
        if entry["sameSite"] not in VALID_SAME_SITE:
            entry["sameSite"] = "Lax"
        normalized_cookies.append(entry)

    return {
        "cookies": normalized_cookies,
        "origins": origins if isinstance(origins, list) else [],
    }


def save_cookies_file(cookies_path: Path, raw_payload: Any) -> dict[str, Any]:
    """Validate, normalize, and securely save Veo cookies with 0600 permissions."""
    state = normalize_storage_state(raw_payload)
    path = Path(cookies_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return get_cookies_status(path)


def load_playwright_storage_state(cookies_path: Path) -> dict[str, Any]:
    """Load and normalize a saved Veo cookies JSON file for Playwright."""
    path = Path(cookies_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Veo cookies file not found at {path}. Upload/paste veo_cookies.json in the web UI "
            "or run: python scripts/veo_sync.py --save-cookies"
        )
    raw = json.loads(path.read_text(encoding="utf-8"))
    return normalize_storage_state(raw)


def get_cookies_status(cookies_path: Path) -> dict[str, Any]:
    """Return safe metadata about stored Veo cookies without exposing any cookie secrets."""
    path = Path(cookies_path)
    if not path.is_file():
        return {
            "configured": False,
            "path": str(path),
            "cookie_count": 0,
            "domains": [],
            "updated_at": None,
        }
    try:
        state = load_playwright_storage_state(path)
        cookies = state.get("cookies", [])
        domains = sorted({c.get("domain", "") for c in cookies if c.get("domain")})
        mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).replace(microsecond=0).isoformat()
        return {
            "configured": len(cookies) > 0,
            "path": str(path),
            "cookie_count": len(cookies),
            "domains": domains[:10],
            "updated_at": mtime,
        }
    except Exception as exc:
        return {
            "configured": False,
            "path": str(path),
            "cookie_count": 0,
            "domains": [],
            "updated_at": None,
            "error": str(exc),
        }


def delete_cookies_file(cookies_path: Path) -> bool:
    path = Path(cookies_path)
    if path.is_file():
        path.unlink()
        return True
    return False
