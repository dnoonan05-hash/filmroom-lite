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
            page.goto(login_url, wait_until="networkidle", timeout=60000)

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

            # Wait briefly for redirect or challenge screen
            page.wait_for_timeout(3500)
            try:
                page.wait_for_load_state("networkidle", timeout=15000)
            except Exception:
                pass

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
    page.goto(club_url, wait_until="networkidle", timeout=60000)
    if "/login" in page.url.lower() or "auth" in page.url.lower():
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


def download_veo_match_mp4(page: Any, match: VeoMatchInfo, videos_dir: Path) -> Path:
    """Open a Veo match page and download its MP4 video via Playwright."""
    videos_dir.mkdir(parents=True, exist_ok=True)
    target_path = videos_dir / f"{sanitize_filename(match.external_id.replace('veo:', ''))}_{sanitize_filename(match.title)}.mp4"
    tmp_path = target_path.with_suffix(".mp4.part")

    page.goto(match.match_url, wait_until="networkidle", timeout=60000)

    # Try locating a direct Download button / menu item on Veo match page
    download_selectors = [
        'a[download][href*=".mp4"]',
        'button:has-text("Download")',
        'a:has-text("Download")',
        '[data-testid*="download" i]',
    ]
    trigger = None
    for sel in download_selectors:
        loc = page.locator(sel).first
        if loc.count() > 0:
            trigger = loc
            break

    if trigger is not None:
        try:
            with page.expect_download(timeout=180000) as dl_info:
                trigger.click()
            dl = dl_info.value
            dl.save_as(str(tmp_path))
            tmp_path.replace(target_path)
            return target_path
        except Exception:
            tmp_path.unlink(missing_ok=True)

    # Fallback: check for a direct <video src> or <source src> MP4 URL and download via browser cookies
    video_url = page.evaluate(
        """() => {
            const v = document.querySelector('video');
            if (v && v.src && v.src.startsWith('http')) return v.src;
            const s = document.querySelector('video source[src]');
            return s ? s.src : '';
        }"""
    )
    if not video_url:
        raise RuntimeError(
            f"Could not locate a downloadable MP4 link on Veo page {match.match_url}. "
            "Veo UI selectors may require opening the match download menu."
        )

    resp = page.context.request.get(video_url, timeout=300000)
    if not resp.ok:
        raise RuntimeError(f"Failed downloading Veo MP4 ({resp.status}): {video_url}")
    tmp_path.write_bytes(resp.body())
    tmp_path.replace(target_path)
    return target_path


def process_downloaded_game(
    db: Database,
    settings: Settings,
    match: VeoMatchInfo,
    video_path: Path,
    skip_analyze: bool = False,
    delete_raw_after_slice: bool = False,
) -> dict[str, Any]:
    """Register a downloaded Veo MP4 in SQLite, run 15-min Gemini proxy tagging, and clean up."""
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

    job_result = None
    if not skip_analyze:
        job = db.create_analysis_job(game["id"], message="Triggered by Veo sync automation")
        job_result = run_gemini_analysis_job(db, settings, game["id"], job["id"])

        if delete_raw_after_slice and job_result.get("status") == "completed":
            plays = db.list_plays(game["id"])
            for p in plays:
                clip_out = settings.clips_dir / f"game_{game['id']}" / f"play_{p['id']}.mp4"
                slice_play_clip(video_path, p["start_sec"], p["end_sec"], clip_out, accurate=True)
                db.update_play(p["id"], {"clip_path": str(clip_out)})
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
                for match in to_import:
                    try:
                        mp4_path = download_veo_match_mp4(page, match, settings.videos_dir)
                        res = process_downloaded_game(
                            db=db,
                            settings=settings,
                            match=match,
                            video_path=mp4_path,
                            skip_analyze=not run_analysis,
                            delete_raw_after_slice=delete_raw_after_slice,
                        )
                        imported.append(res)
                    except VeoAuthError:
                        raise
                    except Exception as exc:
                        errors.append(f"{match.title} ({match.external_id}): {exc}")
            finally:
                browser.close()

    storage_state = _ensure_storage_state(c_path, veo_email, veo_password)
    try:
        _download_all(storage_state)
    except VeoAuthError:
        if veo_email and veo_password:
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
                discovered_list = discover_veo_matches(page, target_url)
                new_list = filter_new_matches(db, discovered_list)[: max(1, limit)]
                if dry_run:
                    return discovered_list

                for match in new_list:
                    try:
                        mp4_path = download_veo_match_mp4(page, match, settings.videos_dir)
                        res = process_downloaded_game(
                            db=db,
                            settings=settings,
                            match=match,
                            video_path=mp4_path,
                            skip_analyze=skip_analyze,
                            delete_raw_after_slice=delete_raw_after_slice,
                        )
                        synced.append(res)
                    except Exception as exc:
                        errors.append(f"{match.title} ({match.external_id}): {exc}")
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
