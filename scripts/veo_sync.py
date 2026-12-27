#!/usr/bin/env python3
"""Playwright automation script to check for and download new Veo match MP4s.

Workflow:
1. Authenticates to app.veo.co using saved Playwright cookies (from --save-cookies or
   uploaded/pasted in the FilmRoom Lite web UI -> data/veo_cookies.json).
2. Discovers new Veo recordings not yet tracked in SQLite (by external_id).
3. Downloads each new match MP4 into data/videos/ and registers the game in SQLite.
4. Runs ffmpeg to create 720p/5fps (~900kbps) 15-minute proxy segments, performs resumable
   upload to the Gemini Files API for play detection & pre-tagging, and deletes all
   temporary proxy segments as soon as tagging completes.

Usage:
  # Save cookies interactively on a machine with a display:
  python scripts/veo_sync.py --save-cookies

  # Headless sync (ideal for cron / mini PC / VM after uploading veo_cookies.json):
  python scripts/veo_sync.py --club-url "https://app.veo.co/clubs/YOUR_CLUB/recordings/"

  # Continuous polling every 30 minutes:
  python scripts/veo_sync.py --watch-interval 30
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Allow running directly via `python scripts/veo_sync.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import Settings, get_settings
from backend.cookies import load_playwright_storage_state, save_cookies_file
from backend.database import Database
from backend.gemini_analyzer import run_gemini_analysis_job
from backend.video import delete_raw_video_file, probe_video, slice_play_clip


@dataclass
class VeoMatchInfo:
    external_id: str
    title: str
    match_url: str
    game_date: str = ""
    duration: str = ""
    download_url: str = ""


def sanitize_filename(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_")
    return (slug or "veo_match")[:80]


def extract_veo_matches_from_links(items: list[dict[str, Any]]) -> list[VeoMatchInfo]:
    """Parse scraped Veo recording anchor/card metadata into deduplicated VeoMatchInfo records."""
    matches: list[VeoMatchInfo] = []
    seen: set[str] = set()
    for item in items:
        href = str(item.get("href") or "").strip()
        if not href:
            continue
        m = re.search(r"/matches/([A-Za-z0-9_-]+)", href)
        if not m:
            continue
        match_id = f"veo:{m.group(1)}"
        if match_id in seen:
            continue
        seen.add(match_id)
        title = str(item.get("title") or "").strip() or f"Veo Match {m.group(1)}"
        game_date = str(item.get("date") or "").strip()
        duration = str(item.get("duration") or "").strip()
        full_url = href if href.startswith("http") else f"https://app.veo.co{href}"
        matches.append(
            VeoMatchInfo(
                external_id=match_id,
                title=title,
                match_url=full_url,
                game_date=game_date,
                duration=duration,
            )
        )
    return matches


def filter_new_matches(db: Database, discovered: list[VeoMatchInfo]) -> list[VeoMatchInfo]:
    """Filter out Veo matches that are already stored in SQLite."""
    return [m for m in discovered if db.get_game_by_external_id(m.external_id) is None]


def annotate_recordings_with_db(db: Database, discovered: list[VeoMatchInfo]) -> list[dict[str, Any]]:
    """Return UI-ready recording dicts annotated with already_imported status from SQLite."""
    out: list[dict[str, Any]] = []
    for m in discovered:
        existing = db.get_game_by_external_id(m.external_id)
        out.append(
            {
                "external_id": m.external_id,
                "title": m.title,
                "match_url": m.match_url,
                "game_date": m.game_date,
                "duration": m.duration,
                "already_imported": existing is not None,
                "imported_game_id": existing["id"] if existing else None,
            }
        )
    return out


class VeoAuthError(RuntimeError):
    """Raised when Veo session cookies are missing, expired, or credentials are invalid."""


class VeoChallengeRequiredError(VeoAuthError):
    """Raised when Veo triggers 2FA/MFA or CAPTCHA and requires manual cookie upload fallback."""


def detect_login_challenge(page: Any) -> str | None:
    """Detect CAPTCHA / anti-bot gates or 2FA / MFA prompts without ever trying to bypass them."""
    try:
        info = page.evaluate(
            """() => {
                const body = (document.body?.innerText || '').toLowerCase();
                const iframes = Array.from(document.querySelectorAll('iframe')).map(f => (f.src || '').toLowerCase());
                const hasCaptchaIframe = iframes.some(s =>
                    s.includes('recaptcha') || s.includes('hcaptcha') || s.includes('challenges.cloudflare.com') || s.includes('turnstile')
                );
                const hasCaptchaText = /verify you are human|i'm not a robot|captcha|security check/i.test(body);
                const hasOtpInput = Boolean(
                    document.querySelector('input[autocomplete="one-time-code"], input[name*="otp" i], input[name*="code" i], input[name*="mfa" i]')
                );
                const hasMfaText = /two-factor|2fa|verification code|authenticator app|enter the code sent/i.test(body);
                return { hasCaptchaIframe, hasCaptchaText, hasOtpInput, hasMfaText };
            }"""
        )
    except Exception:
        return None

    if info.get("hasCaptchaIframe") or info.get("hasCaptchaText"):
        return (
            "Veo triggered a CAPTCHA / human verification challenge. Automated login stopped — "
            "please log in via your browser and upload or paste veo_cookies.json in the Import & Sync tab."
        )
    if info.get("hasOtpInput") or info.get("hasMfaText"):
        return (
            "Veo requested a 2FA / verification code. Automated login stopped — "
            "please log in via your browser and upload or paste veo_cookies.json in the Import & Sync tab."
        )
    return None


def save_veo_cookies_interactive(cookies_path: Path, login_url: str = "https://app.veo.co/") -> None:
    """Open a headed Playwright Chromium window so the coach can log in and save cookies."""
    from playwright.sync_api import sync_playwright

    print(f"[veo_sync] Launching Chromium for Veo login -> {login_url}")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        context = browser.new_context()
        page = context.new_page()
        page.goto(login_url, wait_until="domcontentloaded")
        print("[veo_sync] Sign into your Veo account in the browser window.")
        input("[veo_sync] Once your recordings dashboard is visible, press ENTER here to save cookies...")
        state = context.storage_state()
        status = save_cookies_file(cookies_path, state)
        browser.close()
    print(f"[veo_sync] Saved {status['cookie_count']} cookies to {cookies_path}")


def login_with_credentials_and_save_cookies(
    cookies_path: Path,
    email: str,
    password: str,
    login_url: str = "https://app.veo.co/",
    headless: bool = True,
) -> dict[str, Any]:
    """Sign into app.veo.co with email/password via Playwright and save veo_cookies.json.

    If Veo triggers 2FA or CAPTCHA, stops immediately without attempting to bypass and raises
    VeoChallengeRequiredError so the coach can fall back to uploading/pasting veo_cookies.json.
    """
    if not email or not password:
        raise VeoAuthError("VEO_EMAIL and VEO_PASSWORD must both be configured in .env.")

    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        context = browser.new_context()
        page = context.new_page()
        try:
            page.goto(login_url, wait_until="domcontentloaded", timeout=60000)
            page.wait_for_timeout(1500)

            challenge = detect_login_challenge(page)
            if challenge:
                raise VeoChallengeRequiredError(challenge)

            # Locate email/username input (supports standard login & Auth0 pages)
            email_loc = page.locator(
                'input[type="email"], input[name="email"], input[name="username"], input[autocomplete="username"]'
            ).first
            email_loc.wait_for(state="visible", timeout=20000)
            email_loc.fill(email)

            # Check whether password field is already visible or requires a two-step Next/Continue click
            pw_loc = page.locator('input[type="password"], input[name="password"]').first
            if pw_loc.count() == 0 or not pw_loc.is_visible():
                next_btn = page.locator(
                    'button[type="submit"], button:has-text("Continue"), button:has-text("Next")'
                ).first
                next_btn.click()
                page.wait_for_timeout(1200)
                challenge = detect_login_challenge(page)
                if challenge:
                    raise VeoChallengeRequiredError(challenge)
                pw_loc.wait_for(state="visible", timeout=15000)

            pw_loc.fill(password)

            submit_btn = page.locator(
                'button[type="submit"], button:has-text("Log in"), button:has-text("Sign in"), button:has-text("Continue")'
            ).first
            submit_btn.click()

            # Wait briefly for redirect or challenge screen without relying on networkidle
            page.wait_for_timeout(3500)
            try:
                page.wait_for_load_state("domcontentloaded", timeout=15000)
            except Exception:
                pass
            page.wait_for_timeout(1500)

            challenge = detect_login_challenge(page)
            if challenge:
                raise VeoChallengeRequiredError(challenge)

            current_url = page.url.lower()
            if "/login" in current_url or "auth." in current_url or "/u/login" in current_url:
                raise VeoAuthError(
                    "Veo login did not redirect to the dashboard. Check VEO_EMAIL / VEO_PASSWORD in .env, "
                    "or upload veo_cookies.json manually as a fallback."
                )

            state = context.storage_state()
            return save_cookies_file(cookies_path, state)
        finally:
            browser.close()


def discover_veo_matches(page: Any, club_url: str) -> list[VeoMatchInfo]:
    """Navigate to Veo recordings dashboard and extract match cards/links."""
    page.goto(club_url, wait_until="domcontentloaded", timeout=60000)
    try:
        page.locator('a[href*="/matches/"]').first.wait_for(state="visible", timeout=15000)
    except Exception:
        page.wait_for_timeout(3000)

    if "/login" in page.url.lower() or "auth." in page.url.lower():
        raise VeoAuthError(
            "Veo session expired or cookies invalid (redirected to login). "
            "Upload fresh veo_cookies.json in the web UI or sign in with .env credentials."
        )

    # Scroll once to trigger lazy-loaded cards
    page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
    page.wait_for_timeout(1500)

    raw_items = page.evaluate(
        """() => {
            const links = Array.from(document.querySelectorAll('a[href*="/matches/"]'));
            return links.map(a => {
                const text = (a.innerText || a.getAttribute('aria-label') || '').trim();
                const lines = text.split(/\\n+/).map(s => s.trim()).filter(Boolean);
                const dateLine = lines.find(l => /\\d{4}-\\d{2}-\\d{2}|\\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\\b/i.test(l)) || '';
                const durationLine = lines.find(l => /^\\d{1,2}:\\d{2}(:\\d{2})?$|\\b\\d+\\s*(min|mins|h\\s*\\d+m)\\b/i.test(l)) || '';
                const titleLine = lines.find(l => l !== dateLine && l !== durationLine) || lines[0] || '';
                return {
                    href: a.getAttribute('href') || '',
                    title: titleLine,
                    date: dateLine,
                    duration: durationLine,
                };
            });
        }"""
    )
    return extract_veo_matches_from_links(raw_items or [])


_IGNORED_ASSET_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".gif",
    ".svg",
    ".vtt",
    ".srt",
    ".css",
    ".js",
    ".woff",
    ".woff2",
    ".ico",
)
_URL_RE = re.compile(r"https?://[^\s\"'<>\\]+", re.IGNORECASE)


def _is_candidate_mp4_url(url: str, field_key: str = "") -> bool:
    """Return True if a URL looks like a downloadable MP4 or Veo video download link."""
    if not url or not url.startswith(("http://", "https://")):
        return False
    low = url.lower()
    path_only = low.split("?", 1)[0]
    if path_only.endswith(_IGNORED_ASSET_EXTENSIONS):
        return False
    if any(bad in path_only for bad in ("/thumbnail", "/poster", "/avatar", "/sprite", ".m3u8", ".mpd")):
        return False
    if ".mp4" in low:
        return True
    key_low = (field_key or "").lower()
    if any(k in key_low for k in ("download", "mp4", "video_url", "videourl", "media_url")):
        if any(host in low for host in ("veo.co", "veocdn", "cloudfront.net", "amazonaws.com", "storage.googleapis.com")):
            return True
    return False


def score_veo_video_url(url: str, field_key: str = "") -> int:
    """Rank candidate Veo MP4/download URLs so full-match downloads beat previews/clips."""
    low = url.lower()
    key_low = (field_key or "").lower()
    score = 0
    if ".mp4" in low:
        score += 50
    if "download" in key_low or "download" in low:
        score += 40
    if any(k in key_low or k in low for k in ("panoramic", "follow_cam", "follow-cam", "full", "standard", "1080", "720")):
        score += 20
    if any(k in key_low or k in low for k in ("highlight", "clip", "preview", "teaser", "thumb")):
        score -= 35
    if any(host in low for host in ("veocdn", "cloudfront.net", "amazonaws.com", "storage.googleapis.com", "veo.co")):
        score += 10
    return score


def extract_mp4_urls_from_payload(payload: Any, parent_key: str = "") -> list[tuple[str, str]]:
    """Recursively extract (url, field_key) pairs for candidate MP4/download URLs from JSON/text."""
    found: list[tuple[str, str]] = []

    def _walk(obj: Any, key: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                _walk(v, str(k))
        elif isinstance(obj, list):
            for item in obj:
                _walk(item, key)
        elif isinstance(obj, str):
            s = obj.strip()
            if s.startswith(("http://", "https://")):
                if _is_candidate_mp4_url(s, key):
                    found.append((s, key))
            elif "http" in s and (".mp4" in s.lower() or "download" in key.lower()):
                for m in _URL_RE.findall(s):
                    if _is_candidate_mp4_url(m, key):
                        found.append((m, key))

    _walk(payload, parent_key)
    return found


def pick_best_mp4_url(candidates: list[tuple[str, str]]) -> str:
    """Deduplicate and pick the highest-ranked downloadable MP4 URL."""
    best_by_url: dict[str, int] = {}
    for url, key in candidates:
        sc = score_veo_video_url(url, key)
        if url not in best_by_url or sc > best_by_url[url]:
            best_by_url[url] = sc
    if not best_by_url:
        return ""
    return max(best_by_url.items(), key=lambda kv: kv[1])[0]


def _redact_url_for_debug(url: str) -> str:
    """Strip query parameters from URLs before logging in debug dumps so signed tokens never leak."""
    return url.split("?", 1)[0]


def collect_page_debug_summary(
    page: Any,
    intercepted_api_urls: list[str] | None = None,
    candidate_urls: list[tuple[str, str]] | None = None,
) -> str:
    """Collect URL, page title, and visible button/menu/link labels for troubleshooting Veo DOM changes."""
    current_url = ""
    title = ""
    labels: list[str] = []
    try:
        current_url = str(page.url or "")
    except Exception:
        pass
    try:
        title = str(page.title() or "")
    except Exception:
        pass
    try:
        labels = page.evaluate(
            """() => {
                const els = Array.from(document.querySelectorAll(
                    'button, a, [role="button"], [role="menuitem"], [data-testid]'
                ));
                const seen = new Set();
                const out = [];
                for (const el of els) {
                    const rect = el.getBoundingClientRect();
                    if (rect.width === 0 && rect.height === 0) continue;
                    const txt = (el.innerText || '').replace(/\\s+/g, ' ').trim();
                    const aria = (el.getAttribute('aria-label') || '').trim();
                    const testid = (el.getAttribute('data-testid') || '').trim();
                    const label = [txt, aria && aria !== txt ? `aria=${aria}` : '', testid ? `testid=${testid}` : '']
                        .filter(Boolean)
                        .join(' | ');
                    if (!label || seen.has(label)) continue;
                    seen.add(label);
                    out.push(label.slice(0, 80));
                    if (out.length >= 25) break;
                }
                return out;
            }"""
        ) or []
    except Exception:
        labels = []

    api_sample = [_redact_url_for_debug(u) for u in (intercepted_api_urls or [])[:8]]
    cand_sample = [_redact_url_for_debug(u) for u, _ in (candidate_urls or [])[:5]]
    parts = [
        f"url={current_url}",
        f"title={title!r}",
        f"buttons_and_menus={labels}",
        f"intercepted_api_count={len(intercepted_api_urls or [])}",
    ]
    if api_sample:
        parts.append(f"api_sample={api_sample}")
    if cand_sample:
        parts.append(f"mp4_candidates={cand_sample}")
    return "; ".join(parts)


def _fmt_bytes_short(b: int) -> str:
    if b < 1024 * 1024:
        return f"{b / 1024:.0f} KB"
    if b < 1024 * 1024 * 1024:
        return f"{b / (1024 * 1024):.1f} MB"
    return f"{b / (1024 * 1024 * 1024):.2f} GB"


def _stream_download_url(
    page: Any,
    video_url: str,
    tmp_path: Path,
    target_path: Path,
    progress_cb: Any = None,
) -> Path:
    """Stream a large Veo MP4 directly to disk with low memory usage and live progress callbacks."""
    import httpx

    cookies_dict: dict[str, str] = {}
    try:
        for c in page.context.cookies([video_url]):
            cookies_dict[c["name"]] = c["value"]
    except Exception:
        pass

    headers = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Referer": "https://app.veo.co/",
    }
    try:
        with httpx.stream(
            "GET",
            video_url,
            cookies=cookies_dict or None,
            headers=headers,
            follow_redirects=True,
            timeout=httpx.Timeout(300.0, connect=30.0),
        ) as resp:
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code}")
            total_bytes = int(resp.headers.get("content-length") or 0)
            downloaded = 0
            start_t = time.monotonic()
            last_emit = 0.0
            if progress_cb:
                progress_cb(
                    filename=target_path.name,
                    bytes_downloaded=0,
                    total_bytes=total_bytes,
                    speed_bps=0.0,
                )
            with tmp_path.open("wb") as out:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    if chunk:
                        out.write(chunk)
                        downloaded += len(chunk)
                        now = time.monotonic()
                        if progress_cb and (now - last_emit >= 0.25 or (total_bytes and downloaded >= total_bytes)):
                            elapsed = max(0.05, now - start_t)
                            progress_cb(
                                filename=target_path.name,
                                bytes_downloaded=downloaded,
                                total_bytes=total_bytes,
                                speed_bps=downloaded / elapsed,
                            )
                            last_emit = now
        final_size = tmp_path.stat().st_size
        if final_size == 0:
            raise RuntimeError("Downloaded empty file")
        if progress_cb:
            elapsed = max(0.05, time.monotonic() - start_t)
            progress_cb(
                filename=target_path.name,
                bytes_downloaded=final_size,
                total_bytes=max(total_bytes, final_size),
                speed_bps=final_size / elapsed,
            )
        tmp_path.replace(target_path)
        return target_path
    except Exception:
        tmp_path.unlink(missing_ok=True)

    # Fallback via Playwright context request API
    resp = page.context.request.get(video_url, timeout=300000)
    if not resp.ok:
        raise RuntimeError(f"Failed downloading Veo MP4 ({resp.status}): {_redact_url_for_debug(video_url)}")
    data = resp.body()
    tmp_path.write_bytes(data)
    if progress_cb:
        progress_cb(
            filename=target_path.name,
            bytes_downloaded=len(data),
            total_bytes=len(data),
            speed_bps=0.0,
        )
    tmp_path.replace(target_path)
    return target_path


def _try_click_download_trigger(
    page: Any,
    selectors: list[str],
    tmp_path: Path,
    target_path: Path,
    progress_cb: Any = None,
) -> Path | None:
    """Try clicking visible download buttons/menu items and capture a Playwright download event."""
    for sel in selectors:
        try:
            loc = page.locator(sel)
            count = min(loc.count(), 3)
            for idx in range(count):
                item = loc.nth(idx)
                if not item.is_visible():
                    continue
                try:
                    with page.expect_download(timeout=20000) as dl_info:
                        item.click(timeout=5000)
                    dl = dl_info.value
                    if progress_cb:
                        progress_cb(
                            filename=target_path.name,
                            bytes_downloaded=0,
                            total_bytes=0,
                            speed_bps=0.0,
                        )
                    dl.save_as(str(tmp_path))
                    size = tmp_path.stat().st_size if tmp_path.is_file() else 0
                    if progress_cb:
                        progress_cb(
                            filename=target_path.name,
                            bytes_downloaded=size,
                            total_bytes=size,
                            speed_bps=0.0,
                        )
                    tmp_path.replace(target_path)
                    return target_path
                except Exception:
                    tmp_path.unlink(missing_ok=True)
                    # Clicking may have opened a download modal/sub-menu or fired a JSON download API call
                    page.wait_for_timeout(1000)
        except Exception:
            continue
    return None


def download_veo_match_mp4(
    page: Any,
    match: VeoMatchInfo,
    videos_dir: Path,
    progress_cb: Any = None,
) -> Path:
    """Open a Veo match page, intercept background video/API URLs or click Download menu, and save MP4."""
    videos_dir.mkdir(parents=True, exist_ok=True)
    target_path = videos_dir / f"{sanitize_filename(match.external_id.replace('veo:', ''))}_{sanitize_filename(match.title)}.mp4"
    tmp_path = target_path.with_suffix(".mp4.part")

    mp4_candidates: list[tuple[str, str]] = []
    intercepted_api_urls: list[str] = []

    def _on_response(response: Any) -> None:
        try:
            url = str(response.url or "")
            status = int(response.status or 0)
            if status < 200 or status >= 400:
                return
            ct = str(response.headers.get("content-type", "") or "").lower()

            if "video/mp4" in ct or ("octet-stream" in ct and ".mp4" in url.lower()):
                mp4_candidates.append((url, "network_video_mp4"))
                return

            if _is_candidate_mp4_url(url, "network_url"):
                mp4_candidates.append((url, "network_url"))

            if "json" in ct or ("veo.co" in url.lower() and "/api/" in url.lower()):
                intercepted_api_urls.append(url)
                if "json" in ct:
                    try:
                        data = response.json()
                        mp4_candidates.extend(extract_mp4_urls_from_payload(data))
                    except Exception:
                        pass
        except Exception:
            pass

    page.on("response", _on_response)
    try:
        # Use domcontentloaded because Veo continuously streams video/analytics and times out on networkidle
        page.goto(match.match_url, wait_until="domcontentloaded", timeout=60000)
        try:
            page.locator('video, button, [role="button"], a[download]').first.wait_for(
                state="visible", timeout=15000
            )
        except Exception:
            pass
        # Allow background match/video JSON requests to settle
        page.wait_for_timeout(3500)

        if "/login" in page.url.lower() or "auth." in page.url.lower():
            raise VeoAuthError(
                "Veo session expired while opening match page (redirected to login). "
                "Refresh veo_cookies.json or configure VEO_EMAIL / VEO_PASSWORD in .env."
            )

        # 1. Try direct visible Download buttons / links first
        direct_download_selectors = [
            'a[download][href*=".mp4"]',
            'a[download]',
            '[data-testid*="download" i]',
            'button[aria-label*="download" i]',
            'a[aria-label*="download" i]',
            'button:has-text("Download")',
            'a:has-text("Download")',
            '[role="menuitem"]:has-text("Download")',
        ]
        downloaded = _try_click_download_trigger(
            page, direct_download_selectors, tmp_path, target_path, progress_cb=progress_cb
        )
        if downloaded is not None:
            return downloaded

        # 2. Try expanding Download / Share / "..." overflow menu buttons to reveal Download item
        menu_selectors = [
            'button[aria-label*="more" i]',
            'button[aria-label*="menu" i]',
            'button[aria-label*="options" i]',
            'button[aria-label*="share" i]',
            '[data-testid*="more" i]',
            '[data-testid*="menu" i]',
            '[data-testid*="share" i]',
            'button:has-text("Share")',
            'button:has-text("...")',
            'button:has-text("⋯")',
            'button:has-text("⋮")',
        ]
        for msel in menu_selectors:
            try:
                loc = page.locator(msel)
                if loc.count() == 0:
                    continue
                btn = loc.first
                if not btn.is_visible():
                    continue
                btn.click(timeout=5000)
                page.wait_for_timeout(900)
                downloaded = _try_click_download_trigger(
                    page, direct_download_selectors, tmp_path, target_path, progress_cb=progress_cb
                )
                if downloaded is not None:
                    return downloaded
            except Exception:
                continue

        # 3. Also check DOM <video src> / <source src> (ignoring blob: URLs)
        try:
            dom_urls = page.evaluate(
                """() => {
                    const out = [];
                    document.querySelectorAll('video').forEach(v => {
                        if (v.src && v.src.startsWith('http')) out.push(v.src);
                        if (v.currentSrc && v.currentSrc.startsWith('http')) out.push(v.currentSrc);
                    });
                    document.querySelectorAll('video source[src], a[href*=".mp4"]').forEach(el => {
                        const u = el.getAttribute('src') || el.getAttribute('href') || '';
                        if (u.startsWith('http')) out.push(u);
                    });
                    return out;
                }"""
            ) or []
            for u in dom_urls:
                if _is_candidate_mp4_url(u, "dom_video"):
                    mp4_candidates.append((u, "dom_video"))
        except Exception:
            pass

        # 4. Pick best intercepted API/CDN signed MP4 URL and stream-download it
        best_url = pick_best_mp4_url(mp4_candidates)
        if best_url:
            return _stream_download_url(page, best_url, tmp_path, target_path, progress_cb=progress_cb)

        # 5. Fallback debug dump so exact Veo UI labels & intercepted endpoints are visible
        debug_info = collect_page_debug_summary(
            page,
            intercepted_api_urls=intercepted_api_urls,
            candidate_urls=mp4_candidates,
        )
        print(f"[veo_sync] Download debug dump: {debug_info}", file=sys.stderr)
        raise RuntimeError(
            f"Could not locate a downloadable MP4 link on Veo page {match.match_url}. "
            f"Debug dump: {debug_info}"
        )
    finally:
        try:
            page.remove_listener("response", _on_response)
        except Exception:
            pass


def _make_download_tracker_cb(tracker: Any, match_title: str) -> Any:
    if tracker is None:
        return None

    def _cb(filename: str, bytes_downloaded: int, total_bytes: int, speed_bps: float) -> None:
        dl_pct = int((bytes_downloaded / total_bytes) * 100) if total_bytes > 0 else 0
        overall_pct = 5 + int((dl_pct / 100.0) * 30) if total_bytes > 0 else 15
        speed_txt = f" · {_fmt_bytes_short(int(speed_bps))}/s" if speed_bps > 0 else ""
        if total_bytes > 0:
            msg = f"Downloading {filename} — {_fmt_bytes_short(bytes_downloaded)} / {_fmt_bytes_short(total_bytes)} ({dl_pct}%){speed_txt}"
        elif bytes_downloaded > 0:
            msg = f"Downloading {filename} — {_fmt_bytes_short(bytes_downloaded)}{speed_txt}"
        else:
            msg = f"Downloading {filename} ({match_title})..."
        tracker.update(
            stage="downloading",
            progress_pct=overall_pct,
            message=msg,
            download={
                "filename": filename,
                "bytes_downloaded": bytes_downloaded,
                "total_bytes": total_bytes,
                "speed_bps": round(speed_bps, 1),
                "pct": dl_pct,
            },
        )

    return _cb


def process_downloaded_game(
    db: Database,
    settings: Settings,
    match: VeoMatchInfo,
    video_path: Path,
    skip_analyze: bool = False,
    delete_raw_after_slice: bool = False,
    tracker: Any = None,
) -> dict[str, Any]:
    """Register a downloaded Veo MP4 in SQLite, run 15-min Gemini proxy tagging, and clean up."""
    if tracker:
        tracker.update(
            stage="importing",
            progress_pct=36,
            message=f"Probing {video_path.name} with ffprobe & registering game...",
        )
    meta = probe_video(video_path)
    game = db.create_game(
        title=match.title,
        opponent="",
        game_date=match.game_date,
        video_path=str(video_path),
        video_source="veo_sync",
        external_id=match.external_id,
        duration_sec=meta.duration_sec,
        width=meta.width,
        height=meta.height,
    )
    if tracker:
        tracker.update(
            game_id=game["id"],
            mark_pill_done="download",
            progress_pct=38,
            message=f"Imported \"{match.title}\" ({meta.width}x{meta.height}, {meta.duration_sec:.0f}s).",
        )

    job_result = None
    if not skip_analyze:
        job = db.create_analysis_job(game["id"], message="Triggered by Veo sync automation")
        job_result = run_gemini_analysis_job(
            db,
            settings,
            game["id"],
            job["id"],
            tracker=tracker,
            manage_tracker_lifecycle=False,
        )

        if delete_raw_after_slice and job_result.get("status") == "completed":
            plays = db.list_plays(game["id"])
            total_clips = len(plays)
            for idx, p in enumerate(plays, start=1):
                clip_out = settings.clips_dir / f"game_{game['id']}" / f"play_{p['id']}.mp4"
                if clip_out.is_file():
                    continue
                if tracker:
                    tracker.update(
                        stage="slicing",
                        clips=(idx, total_clips),
                        progress_pct=90 + int((idx / max(1, total_clips)) * 6),
                        message=f"Slicing play clip {idx} of {total_clips} via ffmpeg...",
                    )
                slice_play_clip(video_path, p["start_sec"], p["end_sec"], clip_out, accurate=True)
                db.update_play(p["id"], {"clip_path": str(clip_out)})
            if tracker:
                tracker.update(stage="cleanup", progress_pct=97, message="Deleting raw full-game MP4 to reclaim disk space...")
            deleted, _ = delete_raw_video_file(video_path, settings.videos_dir)
            if deleted:
                db.update_game(game["id"], raw_video_deleted=1)

    return {"game": db.get_game(game["id"]), "job": job_result}


def _ensure_storage_state(
    cookies_path: Path,
    email: str,
    password: str,
) -> dict[str, Any]:
    if not cookies_path.is_file():
        if email and password:
            login_with_credentials_and_save_cookies(cookies_path, email, password, headless=True)
        else:
            raise FileNotFoundError(
                f"Veo cookies file not found at {cookies_path} and VEO_EMAIL/VEO_PASSWORD are not set in .env."
            )
    return load_playwright_storage_state(cookies_path)


def list_veo_recordings(
    db: Database,
    settings: Settings,
    club_url: str | None = None,
    cookies_path: Path | None = None,
    email: str | None = None,
    password: str | None = None,
) -> list[dict[str, Any]]:
    """Use Playwright to fetch available Veo recordings and annotate already-imported ones."""
    from playwright.sync_api import sync_playwright

    target_url = (club_url or db.get_setting("veo_club_url") or settings.veo_club_url).strip()
    if not target_url:
        raise ValueError(
            "VEO_CLUB_URL is not configured. Set VEO_CLUB_URL in .env or save it in the Import & Sync tab."
        )

    c_path = Path(cookies_path or settings.veo_cookies_path)
    veo_email = (email if email is not None else settings.veo_email).strip()
    veo_password = (password if password is not None else settings.veo_password).strip()

    def _fetch(state_obj: dict[str, Any]) -> list[VeoMatchInfo]:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(storage_state=state_obj)
            page = context.new_page()
            try:
                return discover_veo_matches(page, target_url)
            finally:
                browser.close()

    storage_state = _ensure_storage_state(c_path, veo_email, veo_password)
    try:
        discovered = _fetch(storage_state)
    except VeoAuthError:
        if veo_email and veo_password:
            login_with_credentials_and_save_cookies(c_path, veo_email, veo_password, headless=True)
            storage_state = load_playwright_storage_state(c_path)
            discovered = _fetch(storage_state)
        else:
            raise

    return annotate_recordings_with_db(db, discovered)


def import_selected_veo_recordings(
    db: Database,
    settings: Settings,
    selected_matches: list[VeoMatchInfo],
    cookies_path: Path | None = None,
    run_analysis: bool = True,
    delete_raw_after_slice: bool = False,
    email: str | None = None,
    password: str | None = None,
    tracker: Any = None,
) -> dict[str, Any]:
    """Download and import only the user-selected Veo recordings."""
    from playwright.sync_api import sync_playwright

    c_path = Path(cookies_path or settings.veo_cookies_path)
    veo_email = (email if email is not None else settings.veo_email).strip()
    veo_password = (password if password is not None else settings.veo_password).strip()

    to_import: list[VeoMatchInfo] = []
    skipped = 0
    for m in selected_matches:
        if db.get_game_by_external_id(m.external_id) is not None:
            skipped += 1
        else:
            to_import.append(m)

    if not to_import:
        return {
            "imported_count": 0,
            "skipped_count": skipped,
            "imported": [],
            "errors": [],
        }

    imported: list[dict[str, Any]] = []
    errors: list[str] = []

    def _download_all(state_obj: dict[str, Any]) -> None:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(storage_state=state_obj, accept_downloads=True)
            page = context.new_page()
            try:
                for idx, match in enumerate(to_import, start=1):
                    try:
                        if tracker:
                            tracker.update(
                                stage="downloading",
                                title=match.title,
                                progress_pct=5,
                                message=f"[{idx}/{len(to_import)}] Opening Veo match page for \"{match.title}\"...",
                            )
                        mp4_path = download_veo_match_mp4(
                            page,
                            match,
                            settings.videos_dir,
                            progress_cb=_make_download_tracker_cb(tracker, match.title),
                        )
                        res = process_downloaded_game(
                            db=db,
                            settings=settings,
                            match=match,
                            video_path=mp4_path,
                            skip_analyze=not run_analysis,
                            delete_raw_after_slice=delete_raw_after_slice,
                            tracker=tracker,
                        )
                        imported.append(res)
                    except VeoAuthError:
                        raise
                    except Exception as exc:
                        err_msg = f"{match.title} ({match.external_id}): {exc}"
                        errors.append(err_msg)
                        if tracker:
                            tracker.update(add_error=err_msg)
            finally:
                browser.close()

    storage_state = _ensure_storage_state(c_path, veo_email, veo_password)
    try:
        _download_all(storage_state)
    except VeoAuthError:
        if veo_email and veo_password:
            if tracker:
                tracker.update(stage="downloading", message="Session expired; refreshing Veo login from .env...")
            login_with_credentials_and_save_cookies(c_path, veo_email, veo_password, headless=True)
            storage_state = load_playwright_storage_state(c_path)
            _download_all(storage_state)
        else:
            raise

    return {
        "imported_count": len(imported),
        "skipped_count": skipped,
        "imported": imported,
        "errors": errors,
    }


def sync_veo_matches(
    db: Database,
    settings: Settings,
    club_url: str | None = None,
    cookies_path: Path | None = None,
    dry_run: bool = False,
    limit: int = 5,
    skip_analyze: bool = False,
    delete_raw_after_slice: bool = False,
    email: str | None = None,
    password: str | None = None,
    tracker: Any = None,
) -> dict[str, Any]:
    """Run one Veo sync cycle using saved Playwright login cookies (auto-signing in from .env if needed)."""
    from playwright.sync_api import sync_playwright

    target_url = (club_url or db.get_setting("veo_club_url") or settings.veo_club_url).strip()
    if not target_url:
        raise ValueError(
            "VEO_CLUB_URL is not configured. Set VEO_CLUB_URL in .env, pass --club-url, "
            "or save it in the Web UI Veo Sync panel."
        )

    c_path = Path(cookies_path or settings.veo_cookies_path)
    veo_email = (email if email is not None else settings.veo_email).strip()
    veo_password = (password if password is not None else settings.veo_password).strip()

    if not c_path.is_file():
        if veo_email and veo_password:
            login_with_credentials_and_save_cookies(c_path, veo_email, veo_password, headless=True)
        else:
            raise FileNotFoundError(
                f"Veo cookies file not found at {c_path} and VEO_EMAIL/VEO_PASSWORD are not set in .env."
            )

    storage_state = load_playwright_storage_state(c_path)

    synced: list[dict[str, Any]] = []
    errors: list[str] = []

    def _run_with_state(state_obj: dict[str, Any]) -> list[VeoMatchInfo]:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(storage_state=state_obj, accept_downloads=True)
            page = context.new_page()
            try:
                if tracker:
                    tracker.update(stage="downloading", progress_pct=3, message="Scanning Veo club page for new recordings...")
                discovered_list = discover_veo_matches(page, target_url)
                new_list = filter_new_matches(db, discovered_list)[: max(1, limit)]
                if dry_run:
                    return discovered_list

                for idx, match in enumerate(new_list, start=1):
                    try:
                        if tracker:
                            tracker.update(
                                stage="downloading",
                                title=match.title,
                                progress_pct=5,
                                message=f"[{idx}/{len(new_list)}] Opening Veo match page for \"{match.title}\"...",
                            )
                        mp4_path = download_veo_match_mp4(
                            page,
                            match,
                            settings.videos_dir,
                            progress_cb=_make_download_tracker_cb(tracker, match.title),
                        )
                        res = process_downloaded_game(
                            db=db,
                            settings=settings,
                            match=match,
                            video_path=mp4_path,
                            skip_analyze=skip_analyze,
                            delete_raw_after_slice=delete_raw_after_slice,
                            tracker=tracker,
                        )
                        synced.append(res)
                    except VeoAuthError:
                        raise
                    except Exception as exc:
                        err_msg = f"{match.title} ({match.external_id}): {exc}"
                        errors.append(err_msg)
                        if tracker:
                            tracker.update(add_error=err_msg)
                return discovered_list
            finally:
                browser.close()

    try:
        discovered = _run_with_state(storage_state)
    except VeoAuthError:
        # Cookies expired — automatically refresh once via .env credentials if configured
        if veo_email and veo_password:
            login_with_credentials_and_save_cookies(c_path, veo_email, veo_password, headless=True)
            storage_state = load_playwright_storage_state(c_path)
            discovered = _run_with_state(storage_state)
        else:
            raise

    new_matches = filter_new_matches(db, discovered)[: max(1, limit)]
    if dry_run:
        return {
            "discovered_count": len(discovered),
            "new_matches": [m.__dict__ for m in new_matches],
            "synced": [],
            "errors": [],
        }

    return {
        "discovered_count": len(discovered),
        "new_count": len(synced) + len(errors),
        "synced_count": len(synced),
        "synced": synced,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync new Veo football matches & auto-tag with Gemini.")
    parser.add_argument("--save-cookies", action="store_true", help="Open browser to log in manually and save Veo cookies.")
    parser.add_argument(
        "--login-from-env",
        action="store_true",
        help="Automatically sign into app.veo.co using VEO_EMAIL & VEO_PASSWORD from .env and save veo_cookies.json.",
    )
    parser.add_argument("--club-url", default="", help="Veo club/team recordings URL (overrides VEO_CLUB_URL).")
    parser.add_argument("--cookies", default="", help="Path to veo_cookies.json (overrides VEO_COOKIES_PATH).")
    parser.add_argument("--dry-run", action="store_true", help="List new matches without downloading.")
    parser.add_argument("--limit", type=int, default=3, help="Max new matches to process per run.")
    parser.add_argument("--skip-analyze", action="store_true", help="Download only; skip Gemini proxy tagging.")
    parser.add_argument(
        "--delete-raw-after-slice",
        action="store_true",
        help="Slice individual play clips via ffmpeg and delete the raw full-game MP4 to save disk space.",
    )
    parser.add_argument(
        "--watch-interval",
        type=int,
        default=0,
        help="Poll continuously every N minutes (0 = single run).",
    )
    args = parser.parse_args()

    settings = get_settings()
    cookies_path = Path(args.cookies) if args.cookies else settings.veo_cookies_path

    if args.save_cookies:
        save_veo_cookies_interactive(cookies_path)
        return 0

    if args.login_from_env:
        status = login_with_credentials_and_save_cookies(
            cookies_path=cookies_path,
            email=settings.veo_email,
            password=settings.veo_password,
            headless=True,
        )
        print(f"[veo_sync] Logged in via .env credentials and saved {status['cookie_count']} cookies to {cookies_path}")
        return 0

    db = Database(settings.db_path)

    while True:
        print(f"[veo_sync] Starting sync check (cookies={cookies_path})...")
        try:
            result = sync_veo_matches(
                db=db,
                settings=settings,
                club_url=args.club_url or None,
                cookies_path=cookies_path,
                dry_run=args.dry_run,
                limit=args.limit,
                skip_analyze=args.skip_analyze,
                delete_raw_after_slice=args.delete_raw_after_slice,
            )
            print(f"[veo_sync] Result: {result}")
        except Exception as exc:
            print(f"[veo_sync] ERROR: {exc}", file=sys.stderr)
            if args.watch_interval <= 0:
                return 1

        if args.watch_interval <= 0:
            break
        print(f"[veo_sync] Sleeping {args.watch_interval} minute(s)...")
        time.sleep(args.watch_interval * 60)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
