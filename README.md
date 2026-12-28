# FilmRoom Lite

A lightweight, mobile-friendly, self-hostable American football film breakdown and coaching tendencies web app (Hudl-lite).

## Features

- **Video Import & Instant Seeking**: Import raw Veo MP4s via browser upload or local path on disk. Serves full-game MP4s over HTTP `206 Partial Content` for instant snap-to-whistle seeking, plus `ffmpeg` clip slicing.
- **Gemini Video API Pre-Tagging (No Heavy Local CV)**: Builds lightweight **720p @ 5fps (~900kbps) 2-minute (120s) proxy segments** via `ffmpeg`, uploads via the Gemini Files API resumable protocol, pre-tags all 14 coaching fields, and automatically deletes temporary proxy segments after tagging completes.
- **Fast Review Screen (Mobile + Desktop)**: Auto-loop or auto-advance clips, one-tap editable tag buttons, numeric steppers, manual add/trim/delete plays, and desktop keyboard shortcuts (`?` for cheat sheet).
- **Coaching Stats & Tendencies**: Run/Pass % overall, by down, and by distance; Run direction tendencies by hash (`L`/`M`/`R`); Formation frequency & success rate; Explosive play rate; Turnovers & Penalties; Per-player summary filtered by confirmed jersey `#`.
- **Disk Space Controls**: Slice individual play clips and delete raw full-game MP4s from `data/videos/` directly in the UI (or enable auto-delete after slicing).
- **Headless Veo Automation (`scripts/veo_sync.py`)**: Playwright script using saved login cookies (`veo_cookies.json` — uploadable or pasteable directly in the Web UI, or captured with `--save-cookies`) to detect and download new Veo matches, proxy-tag via Gemini, and clean up temporary proxies.
- **SQLite Storage + One-Click CSV Exports + Demo Film**: Ships with a seeded 10-play demo game and playable 60s field video out of the box.

## Quick Start

```bash
# 1. Ensure ffmpeg is installed
ffmpeg -version

# 2. Create virtualenv and install dependencies
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt

# (Optional) Install Playwright Chromium if using scripts/veo_sync.py
playwright install chromium

# 3. Configure environment
cp .env.example .env
# Edit .env to add GEMINI_API_KEY and VEO_CLUB_URL

# 4. Run the server
python app.py
```

Open `http://localhost:8000` (or `http://<your-lan-ip>:8000` from your phone on the same Wi-Fi).

## Headless Veo Sync Automation

1. Either upload/paste `veo_cookies.json` in the **Import & Sync** tab of the web UI, or capture cookies on a desktop with:
   ```bash
   python scripts/veo_sync.py --save-cookies
   ```
2. Run a one-off or continuous sync:
   ```bash
   python scripts/veo_sync.py --club-url "https://app.veo.co/clubs/YOUR_CLUB/recordings/"
   python scripts/veo_sync.py --watch-interval 30 --delete-raw-after-slice
   ```

## Running Tests

```bash
.venv/bin/pytest -v
```
