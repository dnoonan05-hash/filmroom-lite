"""Lightweight Playwright E2E smoke test: zero console errors, mobile layout, and live pipeline UI."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _launch_chromium(playwright):
    """Launch Playwright Chromium, falling back to system Chrome / preinstalled ms-playwright binary."""
    try:
        return playwright.chromium.launch(headless=True)
    except Exception:
        candidates = [
            "/opt/ms-playwright/chromium-1255/chrome-linux64/chrome",
            "/opt/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-linux64/chrome-headless-shell",
            "/usr/bin/google-chrome",
            "/usr/bin/google-chrome-stable",
            "/usr/bin/chromium",
            "/usr/bin/chromium-browser",
        ]
        for path in candidates:
            if os.path.isfile(path):
                return playwright.chromium.launch(headless=True, executable_path=path)
        raise


def _wait_for_server(port: int, timeout_sec: float = 20.0) -> None:
    import httpx

    deadline = time.monotonic() + timeout_sec
    url = f"http://127.0.0.1:{port}/api/health"
    while time.monotonic() < deadline:
        try:
            r = httpx.get(url, timeout=1.5)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.25)
    raise TimeoutError(f"FilmRoom Lite test server did not start on port {port} within {timeout_sec}s")


@pytest.fixture()
def live_server_url(tmp_path: Path):
    """Start an isolated FilmRoom Lite uvicorn server on a random free port."""
    port = _find_free_port()
    env = os.environ.copy()
    env["DATA_DIR"] = str(tmp_path / "data")
    env["GEMINI_API_KEY"] = ""
    env["VEO_COOKIES_PATH"] = str(tmp_path / "data" / "veo_cookies.json")

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        _wait_for_server(port)
        yield f"http://127.0.0.1:{port}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_e2e_smoke_zero_console_errors_mobile_layout_and_live_pipeline(live_server_url: str):
    playwright_sync = pytest.importorskip("playwright.sync_api")

    console_errors: list[str] = []
    page_errors: list[str] = []
    http_errors: list[str] = []
    static_assets: list[str] = []

    with playwright_sync.sync_playwright() as p:
        browser = _launch_chromium(p)
        try:
            context = browser.new_context(viewport={"width": 1280, "height": 800})
            page = context.new_page()

            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: page_errors.append(str(e)))

            def _on_response(resp):
                if "/static/" in resp.url:
                    static_assets.append(resp.url)
                if resp.status >= 400:
                    http_errors.append(f"{resp.status} {resp.request.method} {resp.url}")

            page.on("response", _on_response)

            # 1. Load + reload with cache-busted static links and no-store HTML
            root_resp = page.goto(live_server_url, wait_until="networkidle")
            assert root_resp is not None and root_resp.status == 200
            assert "no-store" in (root_resp.headers.get("cache-control") or "").lower()
            page.reload(wait_until="networkidle")
            assert any("app.js?v=" in u for u in static_assets)
            assert any("styles.css?v=" in u for u in static_assets)
            assert any("charts.js?v=" in u for u in static_assets)

            # 2. Core UI check: Stats exact jersey filter (#4 returns only #4, not #24)
            page.click("#tabStats")
            page.wait_for_selector("#viewStats.active")
            page.click('#jerseyFilterChips .jersey-chip[data-filter-jersey="4"]')
            page.wait_for_function(
                "() => document.querySelectorAll('#playerTableWrap tbody tr').length === 1",
                timeout=4000,
            )

            # 3. Mobile viewport (390x844): zero horizontal overflow & all 4 nav tabs fit without clipping
            page.set_viewport_size({"width": 390, "height": 844})
            mobile_check = page.evaluate("""() => {
                const vw = window.innerWidth;
                const sw = document.documentElement.scrollWidth;
                const tabs = Array.from(document.querySelectorAll('.nav-tabs .nav-tab')).map(t => {
                    const r = t.getBoundingClientRect();
                    return { id: t.id, left: r.left, right: r.right, height: r.height };
                });
                return { vw, sw, tabs };
            }""")
            assert mobile_check["sw"] <= mobile_check["vw"]
            assert len(mobile_check["tabs"]) == 4
            for t in mobile_check["tabs"]:
                assert t["left"] >= 0 and t["right"] <= mobile_check["vw"] + 1, f"Tab clipped on mobile: {t}"
                assert t["height"] >= 32, f"Tab tap target too short: {t}"

            # 4. Live Pipeline UI progression across proxying -> uploading -> analyzing -> slicing -> failed
            sim_stages = [
                ("proxying", "chunking", 7, "Building 15-min Proxies", True, "running", ""),
                ("uploading", "uploading", 22, "Uploading to Gemini", True, "running", ""),
                ("analyzing", "analyzing", 54, "Analysing with Gemini", True, "running", ""),
                ("slicing", "slicing", 80, "Slicing Clips", True, "running", ""),
                ("failed", "failed", 80, "Failed", False, "failed", "Segment 8/11 failed: JSON truncated"),
            ]
            stage_idx = {"i": 0}

            def _make_pipe():
                stage, _, pct, _, active, st, err = sim_stages[stage_idx["i"]]
                return {
                    "active": active,
                    "state": st,
                    "job_type": "gemini_analysis",
                    "title": "Warriors Game",
                    "stage": stage,
                    "progress_pct": pct,
                    "message": f"Live stage: {stage} ({pct}%)",
                    "segments": {"current": 2, "total": 11},
                    "clips": {"current": 14 if stage in ("slicing", "failed") else 0, "total": 18 if stage in ("slicing", "failed") else 0},
                    "plays_detected": 18 if stage in ("analyzing", "slicing", "failed") else 0,
                    "elapsed_sec": 192.5,
                    "error": err,
                    "errors": [err] if err else [],
                    "dismissed": False,
                    "retry_payload": {"action": "gemini_analysis", "game_id": 1, "replace_ai": True},
                    "steps": [
                        {"id": "proxy_clip", "label": "Proxy / Clip", "status": "active" if stage == "proxying" else "done"},
                        {"id": "analyze", "label": "AI Analyse", "status": "failed" if stage == "failed" else ("active" if stage in ("uploading", "analyzing") else ("done" if stage == "slicing" else "pending"))},
                        {"id": "cleanup", "label": "Cleanup", "status": "pending"},
                    ],
                }

            # Even if /api/pipeline/status returns idle, /api/games/*/analysis-job keeps the UI live!
            page.route(
                "**/api/pipeline/status",
                lambda r: r.fulfill(
                    status=200,
                    content_type="application/json",
                    headers={"Cache-Control": "no-store"},
                    body=json.dumps({"active": False, "state": "idle", "stage": "idle", "progress_pct": 0, "elapsed_sec": 0, "steps": []}),
                ),
            )
            page.route(
                "**/api/games/*/analysis-job",
                lambda r: r.fulfill(
                    status=200,
                    content_type="application/json",
                    headers={"Cache-Control": "no-store"},
                    body=json.dumps(
                        {
                            "status": sim_stages[stage_idx["i"]][1],
                            "progress_pct": sim_stages[stage_idx["i"]][2],
                            "message": f"Live stage: {sim_stages[stage_idx['i']][0]} ({sim_stages[stage_idx['i']][2]}%)",
                            "error": sim_stages[stage_idx["i"]][6],
                            "total_segments": 11,
                            "completed_segments": 2,
                            "plays_detected": 18 if sim_stages[stage_idx["i"]][0] in ("analyzing", "slicing", "failed") else 0,
                            "pipeline": _make_pipe(),
                        }
                    ),
                ),
            )

            page.set_viewport_size({"width": 1280, "height": 800})
            page.reload(wait_until="networkidle")
            page.click("#tabImport")
            page.wait_for_selector("#viewImport.active")

            for idx, (stage_name, _, pct, expected_label, _, _, expected_err) in enumerate(sim_stages):
                stage_idx["i"] = idx
                page.wait_for_function(
                    "(lbl) => (document.getElementById('cardPipelineStateBadge')?.textContent || '').trim().toLowerCase() === lbl.toLowerCase()",
                    arg=expected_label,
                    timeout=5000,
                )
                assert page.locator("#globalPipelineBar").is_visible()
                assert page.locator("#cardPipelinePct").inner_text().strip() == f"{pct}%"
                assert page.locator("#cardPipelineStateBadge").inner_text().strip().lower() != "idle"
                if stage_name == "failed":
                    assert expected_err in page.locator("#cardPipelineError").inner_text()
                    assert page.locator("#btnCardPipelineRetry").is_visible()
                    assert page.locator("#btnCardPipelineDismiss").is_visible()

            assert console_errors == [], f"Console errors: {console_errors}"
            assert page_errors == [], f"Page errors: {page_errors}"
            assert http_errors == [], f"HTTP 4xx/5xx responses: {http_errors}"
        finally:
            browser.close()
