"""Comprehensive backend test suite for FilmRoom Lite."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.database import Database
from backend.gemini_analyzer import (
    deduplicate_plays,
    parse_gemini_plays_json,
    run_gemini_analysis_job,
)
from backend.main import create_app
from backend.video import compute_segment_windows, create_proxy_segments, probe_video
from scripts.veo_sync import extract_veo_matches_from_links, filter_new_matches


def make_test_settings(tmp_path: Path, gemini_key: str = "") -> Settings:
    data_dir = tmp_path / "data"
    s = Settings(
        project_root=Path(__file__).resolve().parent.parent,
        data_dir=data_dir,
        videos_dir=data_dir / "videos",
        clips_dir=data_dir / "clips",
        proxies_dir=data_dir / "proxies",
        playbooks_dir=data_dir / "playbooks",
        db_path=data_dir / "filmroom.db",
        veo_cookies_path=data_dir / "veo_cookies.json",
        veo_club_url="https://app.veo.co/clubs/test-club/recordings/",
        veo_email="",
        veo_password="",
        gemini_api_key=gemini_key,
        gemini_model="models/gemini-3.8-flash",
        proxy_segment_seconds=900,
        proxy_overlap_seconds=15,
        proxy_height=720,
        proxy_fps=5,
        proxy_video_bitrate="900k",
        host="127.0.0.1",
        port=8000,
    )
    s.ensure_dirs()
    return s


import shutil
from backend.seed import ensure_demo_seed
from backend.video import generate_demo_video


@pytest.fixture(scope="session")
def cached_demo_mp4(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("demo_cache") / "demo_westlake_oakridge.mp4"
    generate_demo_video(p, duration_sec=60)
    return p


@pytest.fixture()
def client(tmp_path: Path, cached_demo_mp4: Path):
    settings = make_test_settings(tmp_path)
    shutil.copy2(cached_demo_mp4, settings.videos_dir / "demo_westlake_oakridge.mp4")
    app = create_app(settings=settings, seed_demo=True)
    with TestClient(app) as c:
        yield c, app, settings


def test_seeded_demo_game_and_range_streaming(client):
    c, _, _ = client
    games = c.get("/api/games").json()
    assert len(games) == 1
    g = games[0]
    assert g["play_count"] == 10
    assert g["confirmed_count"] == 6
    assert g["raw_video_exists"] is True
    assert g["duration_sec"] >= 59.0

    # Verify HTTP 206 Partial Content range request works for instant video seeking
    r = c.get(f"/api/games/{g['id']}/video", headers={"Range": "bytes=0-1023"})
    assert r.status_code == 206
    assert r.headers["content-range"].startswith("bytes 0-1023/")
    assert len(r.content) == 1024


def test_play_crud_and_trim(client):
    c, _, _ = client
    game_id = c.get("/api/games").json()[0]["id"]
    plays = c.get(f"/api/games/{game_id}/plays").json()
    assert len(plays) == 10

    # Confirm an AI-suggested play and change tags
    ai_play = next(p for p in plays if p["status"] == "ai_suggested")
    upd = c.patch(
        f"/api/plays/{ai_play['id']}",
        json={"status": "confirmed", "yards_gained": 8, "result": "Gain", "start_sec": 24.5},
    )
    assert upd.status_code == 200
    assert upd.json()["status"] == "confirmed"
    assert upd.json()["yards_gained"] == 8

    # Manually add a missed play
    created = c.post(
        f"/api/games/{game_id}/plays",
        json={
            "start_sec": 0.2,
            "end_sec": 0.9,
            "quarter": "1",
            "phase": "Offense",
            "down": 1,
            "distance": 10,
            "hash": "L",
            "play_type": "Pass",
            "formation": "Shotgun",
            "direction": "Right",
            "result": "Complete",
            "yards_gained": 18,
            "jersey_number": "7",
            "status": "confirmed",
        },
    )
    assert created.status_code == 200
    assert created.json()["play_number"] == 1  # Renumbered to earliest timestamp

    # Delete added play
    d = c.delete(f"/api/plays/{created.json()['id']}")
    assert d.status_code == 200
    assert len(c.get(f"/api/games/{game_id}/plays").json()) == 10


def test_coaching_stats_and_csv_exports(client):
    c, _, _ = client
    game_id = c.get("/api/games").json()[0]["id"]

    stats = c.get(f"/api/games/{game_id}/stats?phase=Offense").json()
    assert stats["summary"]["total_plays"] == 8
    assert stats["run_pass_overall"]["run_count"] == 4
    assert stats["run_pass_overall"]["pass_count"] == 4
    assert stats["run_pass_overall"]["run_pct"] == 50.0
    assert stats["explosive"]["run_explosives"] == 1  # +12 yd run
    assert stats["explosive"]["pass_explosives"] == 2  # +16 yd & +24 yd TD
    assert stats["discipline"]["interceptions"] == 1
    assert stats["discipline"]["sacks"] == 1
    assert stats["discipline"]["penalties"] == 1

    # Per-player filtered by confirmed jersey #24
    p_stats = c.get(f"/api/games/{game_id}/stats?phase=Offense&confirmed_players_only=true&jersey=24").json()
    assert len(p_stats["players"]) == 1
    assert p_stats["players"][0]["jersey_number"] == "24"
    assert p_stats["players"][0]["plays"] == 2  # Only the 2 confirmed plays for #24
    assert p_stats["players"][0]["total_yards"] == 18

    # CSV exports
    plays_csv = c.get(f"/api/games/{game_id}/export/plays.csv")
    assert plays_csv.status_code == 200
    assert "Play #,Start Time,End Time" in plays_csv.text
    assert "Inside zone cutback" in plays_csv.text

    stats_csv = c.get(f"/api/games/{game_id}/export/stats.csv?phase=Offense")
    assert stats_csv.status_code == 200
    assert "RUN / PASS BY DOWN" in stats_csv.text
    assert "RUN DIRECTION BY HASH" in stats_csv.text
    assert "PER-PLAYER SUMMARY" in stats_csv.text


def test_slice_clips_and_delete_raw_video(client):
    c, _, settings = client
    game_id = c.get("/api/games").json()[0]["id"]
    plays = c.get(f"/api/games/{game_id}/plays").json()

    # Slice a single play clip via ffmpeg
    clip_resp = c.get(f"/api/plays/{plays[0]['id']}/clip")
    assert clip_resp.status_code == 200
    assert len(clip_resp.content) > 1000

    # Slice all clips and delete the raw full-game MP4 to reclaim disk space
    del_resp = c.delete(f"/api/games/{game_id}/raw-video?slice_clips_first=true")
    assert del_resp.status_code == 200
    body = del_resp.json()
    assert body["deleted"] is True
    assert body["bytes_freed"] > 0
    assert body["sliced_count"] == 10
    assert body["game"]["raw_video_exists"] is False
    assert body["game"]["raw_video_deleted"] == 1

    # Individual sliced clips still stream after raw MP4 deletion!
    clip_after = c.get(f"/api/plays/{plays[2]['id']}/clip", headers={"Range": "bytes=0-511"})
    assert clip_after.status_code == 206


def test_proxy_720p_5fps_segmentation_and_auto_cleanup(tmp_path: Path, cached_demo_mp4: Path):
    # Verify 15-min window calculation for a 40-minute game
    windows = compute_segment_windows(2400.0, segment_seconds=900, overlap_seconds=15)
    assert windows == [(0.0, 915.0), (900.0, 1815.0), (1800.0, 2400.0)]

    # End-to-end job test with real ffmpeg proxy creation & mocked Gemini segment analyzer
    settings = make_test_settings(tmp_path, gemini_key="fake-test-key")
    shutil.copy2(cached_demo_mp4, settings.videos_dir / "demo_westlake_oakridge.mp4")
    app = create_app(settings=settings, seed_demo=True)
    db: Database = app.state.db
    ensure_demo_seed(db, settings)
    game = db.list_games()[0]

    # Force 30s segments on the 60s demo video so we exercise multi-segment overlap + dedup
    settings_multi = Settings(**{**settings.__dict__, "proxy_segment_seconds": 30, "proxy_overlap_seconds": 5})

    observed_segments = []

    def fake_analyzer(seg, api_key, model_name):
        meta = probe_video(seg.path)
        assert meta.height <= 720
        assert meta.fps <= 5.5
        observed_segments.append(seg.path)
        # Return an overlapping play near the 30s boundary to test deduplication
        if seg.index == 0:
            return parse_gemini_plays_json(
                json.dumps(
                    {
                        "plays": [
                            {"start_sec": 5.0, "end_sec": 10.0, "play_type": "Run", "yards_gained": 7, "confidence": 0.9},
                            {"start_sec": 31.0, "end_sec": 35.0, "play_type": "Pass", "yards_gained": 14, "confidence": 0.7},
                        ]
                    }
                ),
                offset_sec=seg.start_offset_sec,
            )
        return parse_gemini_plays_json(
            json.dumps(
                {
                    "plays": [
                        # Same play near 31.5s relative to game (1.5s into seg 1) with higher confidence
                        {"start_sec": 1.5, "end_sec": 5.5, "play_type": "Pass", "yards_gained": 15, "confidence": 0.95},
                    ]
                }
            ),
            offset_sec=seg.start_offset_sec,
        )

    job = db.create_analysis_job(game["id"])
    result = run_gemini_analysis_job(
        db, settings_multi, game["id"], job["id"], replace_ai=True, segment_analyzer=fake_analyzer
    )
    assert result["status"] == "completed"
    assert result["total_segments"] == 2
    assert result["completed_segments"] == 2
    assert result["plays_detected"] == 2  # Deduplicated across boundary
    assert result["proxies_cleaned"] == 1

    # Confirm every temporary proxy segment and job proxy dir was deleted
    for p in observed_segments:
        assert not p.exists()
    assert list(settings_multi.proxies_dir.rglob("*.mp4")) == []


def test_veo_cookies_paste_upload_and_sync_filters(client, tmp_path: Path):
    c, app, _ = client

    # Initially not configured
    st0 = c.get("/api/veo/cookies/status").json()
    assert st0["configured"] is False

    # Paste raw browser-extension cookie array
    raw_cookies = [
        {"name": "sessionid", "value": "secret-token-xyz", "domain": ".veo.co", "path": "/", "sameSite": "lax"}
    ]
    r_paste = c.post("/api/veo/cookies", json={"cookies_json": json.dumps(raw_cookies)})
    assert r_paste.status_code == 200
    assert r_paste.json()["configured"] is True
    assert r_paste.json()["cookie_count"] == 1
    assert ".veo.co" in r_paste.json()["domains"]
    # Secret must never be echoed in status API
    assert "secret-token-xyz" not in r_paste.text

    # Upload Playwright storage_state JSON file
    state_payload = json.dumps(
        {
            "cookies": [
                {"name": "csrftoken", "value": "abc", "domain": "app.veo.co", "path": "/"},
                {"name": "sessionid", "value": "def", "domain": ".veo.co", "path": "/"},
            ],
            "origins": [],
        }
    )
    r_up = c.post(
        "/api/veo/cookies/upload",
        files={"file": ("veo_cookies.json", state_payload.encode("utf-8"), "application/json")},
    )
    assert r_up.status_code == 200
    assert r_up.json()["cookie_count"] == 2

    # Veo match discovery parsing & duplicate filtering
    discovered = extract_veo_matches_from_links(
        [
            {"href": "/matches/abc123-westlake/", "title": "Westlake vs Central", "date": "2026-10-23"},
            {"href": "/matches/abc123-westlake/highlights", "title": "Duplicate", "date": ""},
            {"href": "/clubs/my-club/settings", "title": "Not a match", "date": ""},
        ]
    )
    assert len(discovered) == 1
    assert discovered[0].external_id == "veo:abc123-westlake"
    new_matches = filter_new_matches(app.state.db, discovered)
    assert len(new_matches) == 1

    # Remove cookies
    r_del = c.delete("/api/veo/cookies")
    assert r_del.status_code == 200
    assert r_del.json()["status"]["configured"] is False


def test_team_profile_roster_playbook_and_gemini_context_injection(tmp_path: Path, cached_demo_mp4: Path):
    settings = make_test_settings(tmp_path, gemini_key="fake-test-key")
    shutil.copy2(cached_demo_mp4, settings.videos_dir / "demo_westlake_oakridge.mp4")
    app = create_app(settings=settings, seed_demo=True)

    with TestClient(app) as c:
        # Demo team profile & roster should be seeded
        bundle = c.get("/api/team-profile").json()
        assert bundle["profile"]["team_name"] == "Westlake Varsity"
        assert len(bundle["roster"]) == 6

        # Update jersey colours, custom formations, and pasted playbook text
        upd = c.put(
            "/api/team-profile",
            json={
                "team_name": "Westlake Wolves",
                "home_jersey_color": "Navy Blue jerseys / Gold numbers",
                "away_jersey_color": "White jerseys / Navy numbers",
                "helmet_pants_notes": "Gold helmets with navy stripe",
                "custom_formations": "Deuce Stack, Trips Wing, Rhino Heavy",
                "playbook_text": "Rhino Power: pulling backside guard through C-gap with FB lead.",
            },
        )
        assert upd.status_code == 200
        preview = upd.json()["prompt_context_preview"]
        assert "Navy Blue jerseys / Gold numbers" in preview
        assert "Deuce Stack, Trips Wing, Rhino Heavy" in preview
        assert "Rhino Power" in preview

        # Add single roster player + bulk paste import
        r_single = c.post(
            "/api/team-profile/roster",
            json={"jersey_number": "15", "player_name": "Sam Taylor", "position": "WR"},
        )
        assert r_single.status_code == 200
        assert any(r["jersey_number"] == "15" and r["player_name"] == "Sam Taylor" for r in r_single.json()["roster"])

        r_bulk = c.post(
            "/api/team-profile/roster/bulk",
            json={"lines": "33, Ethan Moore, RB\n99, Noah Grant, DT"},
        )
        assert r_bulk.status_code == 200
        assert r_bulk.json()["added"] == 2
        assert any(r["jersey_number"] == "99" for r in r_bulk.json()["roster"])

        # Upload a playbook PDF and a PNG formation diagram
        fake_pdf = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n"
        r_pdf = c.post(
            "/api/team-profile/playbook-files",
            files={"file": ("westlake_offense.pdf", fake_pdf, "application/pdf")},
            data={"label": "2026 Offensive Playbook"},
        )
        assert r_pdf.status_code == 200
        assert r_pdf.json()["active_attachment_count"] == 1
        pdf_id = r_pdf.json()["playbook_files"][0]["id"]

        # Serve uploaded PDF
        r_get_pdf = c.get(f"/api/team-profile/playbook-files/{pdf_id}")
        assert r_get_pdf.status_code == 200
        assert r_get_pdf.content.startswith(b"%PDF-1.4")

        # Stats & CSV export should enrich jersey #24 with roster player name & position
        game_id = c.get("/api/games").json()[0]["id"]
        stats = c.get(f"/api/games/{game_id}/stats?phase=Offense&jersey=24").json()
        assert stats["players"][0]["player_name"] == "Marcus Cole"
        assert stats["players"][0]["position"] == "RB"

        csv_stats = c.get(f"/api/games/{game_id}/export/stats.csv?phase=Offense")
        assert "Marcus Cole" in csv_stats.text

        # Verify Gemini analysis automatically injects jersey colours, roster, playbook text & PDF attachment!
        captured = {}

        def context_capturing_analyzer(seg, api_key, model_name, prompt=None, playbook_files=None):
            captured["prompt"] = prompt or ""
            captured["playbook_files"] = playbook_files or []
            return parse_gemini_plays_json(
                json.dumps(
                    {
                        "plays": [
                            {
                                "start_sec": 3.0,
                                "end_sec": 8.0,
                                "play_type": "Run",
                                "formation": "Rhino Heavy",
                                "yards_gained": 9,
                                "jersey_number": "24",
                                "notes": "Rhino Power through C-gap.",
                            }
                        ]
                    }
                ),
                offset_sec=seg.start_offset_sec,
            )

        db: Database = app.state.db
        job = db.create_analysis_job(game_id)
        res = run_gemini_analysis_job(
            db, settings, game_id, job["id"], replace_ai=True, segment_analyzer=context_capturing_analyzer
        )
        assert res["status"] == "completed"
        assert "Navy Blue jerseys / Gold numbers" in captured["prompt"]
        assert "#24 Marcus Cole (RB)" in captured["prompt"]
        assert "Deuce Stack, Trips Wing, Rhino Heavy" in captured["prompt"]
        assert "Rhino Power" in captured["prompt"]
        assert len(captured["playbook_files"]) == 1
        assert captured["playbook_files"][0]["original_name"] == "westlake_offense.pdf"

        # Delete playbook file cleanly
        r_del_pdf = c.delete(f"/api/team-profile/playbook-files/{pdf_id}")
        assert r_del_pdf.status_code == 200
        assert r_del_pdf.json()["active_attachment_count"] == 0


def test_veo_env_credentials_and_auto_login_with_challenge_fallback(client, monkeypatch, tmp_path: Path):
    c, _, settings = client
    from backend.config import read_dotenv_pair
    from backend.cookies import save_cookies_file
    import scripts.veo_sync as veo_sync_mod

    # 1. Save credentials with '#' in password -> verify proper .env quoting & zero password leak
    r_save = c.post(
        "/api/veo/credentials",
        json={"email": "coach@example.org", "password": "Playbook#26!"},
    )
    assert r_save.status_code == 200
    body = r_save.json()
    assert body["configured"] is True
    assert body["email"] == "coach@example.org"
    assert body["has_password"] is True
    assert "Playbook#26!" not in r_save.text

    # Confirm dotenv reads back full password including '#'
    env_file = Path(body["env_file"])
    assert read_dotenv_pair(env_file, "VEO_PASSWORD") == "Playbook#26!"

    # 2. Mock successful Playwright login saving veo_cookies.json
    def fake_login_ok(cookies_path, email, password, **kwargs):
        assert email == "coach@example.org"
        assert password == "Playbook#26!"
        return save_cookies_file(
            cookies_path,
            [{"name": "veo_session", "value": "tok123", "domain": ".veo.co", "path": "/"}],
        )

    monkeypatch.setattr(veo_sync_mod, "login_with_credentials_and_save_cookies", fake_login_ok)
    r_login = c.post("/api/veo/login", json={})
    assert r_login.status_code == 200
    assert r_login.json()["ok"] is True
    assert r_login.json()["cookies"]["configured"] is True
    assert r_login.json()["cookies"]["cookie_count"] == 1

    # 3. Mock 2FA / CAPTCHA trigger -> returns HTTP 409 instructing cookie upload fallback
    def fake_login_captcha(cookies_path, email, password, **kwargs):
        raise veo_sync_mod.VeoChallengeRequiredError(
            "Veo triggered a CAPTCHA. Please upload veo_cookies.json in Import & Sync."
        )

    monkeypatch.setattr(veo_sync_mod, "login_with_credentials_and_save_cookies", fake_login_captcha)
    r_chal = c.post("/api/veo/login", json={})
    assert r_chal.status_code == 409
    assert "veo_cookies.json" in r_chal.json()["detail"]

    # 4. Clear credentials cleanly
    r_clr = c.delete("/api/veo/credentials")
    assert r_clr.status_code == 200
    assert r_clr.json()["configured"] is False


def test_delete_game_removes_sql_and_all_associated_files(client):
    c, app, settings = client
    db: Database = app.state.db
    game = c.get("/api/games").json()[0]
    game_id = game["id"]
    raw_video = Path(game["video_path"])
    assert raw_video.is_file()

    # Create a sliced clip, an analysis job row, and a leftover temp proxy folder for this game
    play_id = c.get(f"/api/games/{game_id}/plays").json()[0]["id"]
    assert c.get(f"/api/plays/{play_id}/clip").status_code == 200
    clips_dir = settings.clips_dir / f"game_{game_id}"
    assert clips_dir.is_dir()

    job = db.create_analysis_job(game_id, message="Pending job")
    proxy_dir = settings.proxies_dir / f"job_{job['id']}_game_{game_id}"
    proxy_dir.mkdir(parents=True, exist_ok=True)
    (proxy_dir / "proxy_seg_000.mp4").write_bytes(b"fake-proxy-bytes")

    # Delete the game (default delete_files=True)
    res = c.delete(f"/api/games/{game_id}")
    assert res.status_code == 200
    body = res.json()
    assert body["deleted"] is True
    assert body["raw_deleted"] is True
    assert body["clips_removed"] is True
    assert body["proxies_removed"] == 1
    assert body["bytes_freed"] > 0

    # Verify SQLite cascade deletion (game, plays, analysis_jobs) & disk cleanup
    assert c.get("/api/games").json() == []
    assert db.list_plays(game_id) == []
    assert db.get_analysis_job(job["id"]) is None
    assert not raw_video.exists()
    assert not clips_dir.exists()
    assert not proxy_dir.exists()


def test_selective_veo_list_and_import_selected(client, monkeypatch):
    c, app, settings = client
    db: Database = app.state.db
    import scripts.veo_sync as veo_sync_mod

    # Seed one Veo game already in SQLite so we can verify "Already Imported" badge
    existing = db.create_game(
        title="Westlake vs. Bayside",
        opponent="Bayside",
        game_date="2026-10-09",
        video_path="",
        video_source="veo_sync",
        external_id="veo:match-001",
    )

    # Save valid cookies so endpoints allow listing & importing
    c.post(
        "/api/veo/cookies",
        json={"cookies_json": json.dumps([{"name": "sid", "value": "x", "domain": ".veo.co", "path": "/"}])},
    )

    # Mock Playwright discovery returning 1 already-imported and 1 new match (with duration)
    def fake_list_recordings(db, settings, club_url=None, **kwargs):
        discovered = veo_sync_mod.extract_veo_matches_from_links(
            [
                {
                    "href": "/matches/match-001/",
                    "title": "Westlake vs. Bayside",
                    "date": "2026-10-09",
                    "duration": "1:35:10",
                },
                {
                    "href": "/matches/match-002/",
                    "title": "Westlake vs. Geelong",
                    "date": "2026-10-18",
                    "duration": "1:42:05",
                },
            ]
        )
        return veo_sync_mod.annotate_recordings_with_db(db, discovered)

    monkeypatch.setattr(veo_sync_mod, "list_veo_recordings", fake_list_recordings)

    r_list = c.post("/api/veo/recordings", json={})
    assert r_list.status_code == 200
    data = r_list.json()
    assert data["count"] == 2
    assert data["already_imported_count"] == 1
    by_id = {r["external_id"]: r for r in data["recordings"]}
    assert by_id["veo:match-001"]["already_imported"] is True
    assert by_id["veo:match-001"]["imported_game_id"] == existing["id"]
    assert by_id["veo:match-002"]["already_imported"] is False
    assert by_id["veo:match-002"]["duration"] == "1:42:05"

    # Mock selective download/import for ONLY match-002 with run_analysis=False (video only)
    captured = {}

    def fake_import_selected(db, settings, selected_matches, run_analysis=True, **kwargs):
        captured["ids"] = [m.external_id for m in selected_matches]
        captured["run_analysis"] = run_analysis
        for m in selected_matches:
            db.create_game(
                title=m.title,
                game_date=m.game_date,
                video_path="",
                video_source="veo_sync",
                external_id=m.external_id,
            )
        return {"imported_count": len(selected_matches), "skipped_count": 0, "imported": [], "errors": []}

    monkeypatch.setattr(veo_sync_mod, "import_selected_veo_recordings", fake_import_selected)

    r_imp = c.post(
        "/api/veo/import-selected",
        json={
            "matches": [
                {
                    "external_id": "veo:match-002",
                    "title": "Westlake vs. Geelong",
                    "match_url": "https://app.veo.co/matches/match-002/",
                    "game_date": "2026-10-18",
                    "duration": "1:42:05",
                }
            ],
            "run_analysis": False,
        },
    )
    assert r_imp.status_code == 200
    assert r_imp.json()["started"] is True
    assert r_imp.json()["run_analysis"] is False
    assert captured["ids"] == ["veo:match-002"]
    assert captured["run_analysis"] is False

    # Cached recordings GET endpoint re-annotates live SQLite state -> match-002 is now Already Imported
    r_cached = c.get("/api/veo/recordings").json()
    assert r_cached["already_imported_count"] == 2


def test_veo_download_interception_ranking_and_debug_dump(tmp_path: Path, monkeypatch):
    import scripts.veo_sync as veo_sync_mod

    # 1. Verify payload MP4 extraction & ranking (prefers full download MP4 over highlights/thumbnails/m3u8)
    sample_api_payload = {
        "match": {
            "thumbnail": "https://cdn.veo.co/thumbs/match1.jpg",
            "stream_hls": "https://cdn.veo.co/hls/match1/master.m3u8",
            "highlights": [
                {"clip_url": "https://d123.cloudfront.net/clips/highlight_01.mp4?Signature=abc"}
            ],
            "videos": [
                {
                    "kind": "panoramic",
                    "download_url": "https://d123.cloudfront.net/matches/full_panoramic.mp4?Signature=secret123",
                }
            ],
        }
    }
    candidates = veo_sync_mod.extract_mp4_urls_from_payload(sample_api_payload)
    assert len(candidates) == 2
    best = veo_sync_mod.pick_best_mp4_url(candidates)
    assert "full_panoramic.mp4" in best

    # 2. End-to-end mocked Page test: confirms wait_until="domcontentloaded" and background JSON interception
    class FakeLocator:
        def __init__(self):
            self.first = self

        def count(self):
            return 0

        def nth(self, idx):
            return self

        def is_visible(self):
            return False

        def wait_for(self, **kwargs):
            return None

    class FakeResponse:
        def __init__(self, url: str, status: int, headers: dict, body: dict):
            self.url = url
            self.status = status
            self.headers = headers
            self._body = body

        def json(self):
            return self._body

    class FakePage:
        def __init__(self, emit_video_json: bool = True):
            self.url = "https://app.veo.co/matches/test-slug/"
            self._handlers = {}
            self.goto_calls = []
            self.emit_video_json = emit_video_json

        def on(self, event, fn):
            self._handlers[event] = fn

        def remove_listener(self, event, fn):
            self._handlers.pop(event, None)

        def goto(self, url, wait_until=None, timeout=None):
            self.goto_calls.append((url, wait_until, timeout))
            handler = self._handlers.get("response")
            if handler:
                body = sample_api_payload if self.emit_video_json else {"match": {"status": "ready"}}
                handler(
                    FakeResponse(
                        "https://app.veo.co/api/app/matches/test-slug/videos/?token=supersecret",
                        200,
                        {"content-type": "application/json"},
                        body,
                    )
                )

        def locator(self, sel):
            return FakeLocator()

        def wait_for_timeout(self, ms):
            return None

        def title(self):
            return "Westlake vs Oakridge | Veo"

        def evaluate(self, script):
            if "getBoundingClientRect" in script:
                return ["Share | testid=share-btn", "More options | aria=More options"]
            return []

    match = veo_sync_mod.VeoMatchInfo(
        external_id="veo:test-slug",
        title="Westlake vs Oakridge",
        match_url="https://app.veo.co/matches/test-slug/",
    )

    streamed = {}

    def fake_stream(page, video_url, tmp_p, target_p, progress_cb=None):
        streamed["url"] = video_url
        target_p.write_bytes(b"fake-mp4-data")
        return target_p

    monkeypatch.setattr(veo_sync_mod, "_stream_download_url", fake_stream)

    page_ok = FakePage(emit_video_json=True)
    out = veo_sync_mod.download_veo_match_mp4(page_ok, match, tmp_path / "videos")
    assert out.is_file()
    assert page_ok.goto_calls[0][1] == "domcontentloaded"
    assert "full_panoramic.mp4" in streamed["url"]

    # 3. Fallback debug dump when no download button or MP4 URL is found (redacts query tokens!)
    page_missing = FakePage(emit_video_json=False)
    with pytest.raises(RuntimeError) as exc_info:
        veo_sync_mod.download_veo_match_mp4(page_missing, match, tmp_path / "videos")
    err_msg = str(exc_info.value)
    assert "Debug dump:" in err_msg
    assert "https://app.veo.co/matches/test-slug/" in err_msg
    assert "Share | testid=share-btn" in err_msg
    assert "More options | aria=More options" in err_msg
    assert "supersecret" not in err_msg


def test_pipeline_tracker_stages_exact_errors_and_dismiss(client, monkeypatch):
    import scripts.veo_sync as veo_sync_mod
    from backend.pipeline_status import PipelineTracker

    c, app, settings = client
    game_id = c.get("/api/games").json()[0]["id"]

    # 1. Unit check PipelineTracker lifecycle across all stages + dismiss
    pt = PipelineTracker()
    assert pt.snapshot()["state"] == "idle"
    pt.start("veo_selective", "Round 4 vs Sharks", stage="downloading", enabled_pills=["download", "proxy_clip", "analyze", "cleanup"])
    pt.update(
        stage="downloading",
        progress_pct=20,
        download={"filename": "round4.mp4", "bytes_downloaded": 5_000_000, "total_bytes": 10_000_000, "speed_bps": 2_500_000, "pct": 50},
    )
    snap = pt.snapshot()
    assert snap["active"] is True
    assert snap["download"]["filename"] == "round4.mp4"
    assert snap["download"]["pct"] == 50
    assert snap["steps"][0]["status"] == "active"

    pt.update(stage="proxying", segments=(1, 3), progress_pct=45)
    assert pt.snapshot()["steps"][0]["status"] == "done"
    assert pt.snapshot()["steps"][1]["status"] == "active"
    assert pt.snapshot()["segments"] == {"current": 1, "total": 3}

    pt.update(stage="analyzing", segments=(2, 3), plays_detected=14, progress_pct=75)
    assert pt.snapshot()["plays_detected"] == 14
    pt.complete(message="Done", plays_detected=22)
    done_snap = pt.snapshot()
    assert done_snap["state"] == "completed"
    assert done_snap["progress_pct"] == 100
    assert all(s["status"] == "done" for s in done_snap["steps"])
    assert pt.dismiss()["dismissed"] is True

    # 2. Live clip slicing updates /api/pipeline/status & /api/games/{id}/analysis-job
    s_res = c.post(f"/api/games/{game_id}/slice-all")
    assert s_res.status_code == 200
    p_stat = c.get("/api/pipeline/status").json()
    assert p_stat["state"] == "completed"
    assert p_stat["clips"]["total"] == 10
    assert p_stat["clips"]["current"] == 10
    job_stat = c.get(f"/api/games/{game_id}/analysis-job").json()
    assert "pipeline" in job_stat
    assert job_stat["pipeline"]["state"] == "completed"

    # Dismiss endpoint marks completed status dismissed
    d_stat = c.post("/api/pipeline/dismiss").json()
    assert d_stat["dismissed"] is True

    # 3. Exact error string surfaced (never hidden behind silent "1 error(s)") in /api/veo/sync/status & /api/pipeline/status
    settings.veo_cookies_path.write_text(json.dumps({"cookies": [{"name": "sid", "value": "x", "domain": ".veo.co", "path": "/"}]}))
    exact_err = "Could not locate a downloadable MP4 link on Veo page https://app.veo.co/matches/m1/ (HTTP 403)"

    def fake_import_selected(**kwargs):
        tr = kwargs.get("tracker")
        if tr:
            tr.update(stage="downloading", add_error=exact_err)
        return {"imported_count": 0, "skipped_count": 0, "imported": [], "errors": [exact_err]}

    monkeypatch.setattr(veo_sync_mod, "import_selected_veo_recordings", fake_import_selected)

    resp = c.post(
        "/api/veo/import-selected",
        json={
            "matches": [{"external_id": "veo:m1", "title": "Round 4", "match_url": "https://app.veo.co/matches/m1/"}],
            "run_analysis": True,
        },
    )
    assert resp.status_code == 200
    v_stat = c.get("/api/veo/sync/status").json()
    assert exact_err in v_stat["last_error"]
    assert exact_err in v_stat["errors"]
    assert "1 error(s)" not in v_stat["message"]
    assert v_stat["pipeline"]["state"] == "failed"
    assert exact_err in v_stat["pipeline"]["error"]
    assert v_stat["pipeline"]["retry_payload"]["action"] == "veo_selective"


def test_redundant_dd_math_conflicts_penalties_and_recalculate_drive(client):
    from backend.down_distance import compute_next_down_distance
    from backend.gemini_analyzer import PLAY_EXTRACTION_PROMPT, normalize_play_record

    # 1. Verify Gemini prompt checks markers/chains/scoreboard/ref signals without guessing when obscured
    low_prompt = PLAY_EXTRACTION_PROMPT.lower()
    assert "down markers" in low_prompt or "down box" in low_prompt
    assert "chains" in low_prompt
    assert "scoreboard" in low_prompt
    assert "referee" in low_prompt
    assert "do not guess" in low_prompt or "never guess" in low_prompt

    # Normalizer keeps ai_down/ai_distance null when ai_dd_confidence == "none"
    obscured = normalize_play_record(
        {"start_sec": 1, "end_sec": 6, "ai_down": 3, "ai_distance": 5, "ai_dd_confidence": "none"}
    )
    assert obscured is not None
    assert obscured["ai_down"] is None
    assert obscured["ai_distance"] is None
    assert obscured["ai_dd_confidence"] == "none"

    # 2. Pure sequential math checks
    assert compute_next_down_distance({"phase": "Offense", "down": 1, "distance": 10, "result": "Gain", "yards_gained": 12}) == (1, 10)
    assert compute_next_down_distance({"phase": "Offense", "down": 1, "distance": 10, "result": "Gain", "yards_gained": 4}) == (2, 6)
    assert compute_next_down_distance({"phase": "Offense", "down": 2, "distance": 6, "result": "Sack", "yards_gained": -7}) == (3, 13)
    assert compute_next_down_distance({"phase": "Offense", "down": 2, "distance": 6, "result": "Incomplete", "yards_gained": 0}) == (3, 6)
    assert compute_next_down_distance({"phase": "Offense", "down": 3, "distance": 4, "result": "TD", "yards_gained": 18}) == (1, 10)
    assert compute_next_down_distance({"phase": "Offense", "down": 2, "distance": 8, "result": "Penalty", "yards_gained": -5, "penalty_effect": "repeat_down"}) == (2, 13)
    assert compute_next_down_distance({"phase": "Offense", "down": 3, "distance": 12, "result": "Penalty", "yards_gained": 5, "penalty_effect": "auto_first"}) == (1, 10)
    assert compute_next_down_distance({"phase": "Offense", "down": 2, "distance": 10, "result": "Penalty", "yards_gained": -5, "penalty_effect": "loss_of_down"}) == (3, 15)

    # 3. API integration: verified vs conflict, manual lock, and ripple recalculation stopping at locked/turnover plays
    c, _, settings = client
    g_res = c.post(
        "/api/games/local",
        json={"title": "D&D Drive Test", "video_path": str(settings.videos_dir / "demo_westlake_oakridge.mp4")},
    )
    gid = g_res.json()["id"]

    # Play 1: 1st & 10 Gain +4 -> next calc should be 2nd & 6
    p1 = c.post(f"/api/games/{gid}/plays", json={"start_sec": 1, "end_sec": 5, "phase": "Offense", "down": 1, "distance": 10, "ai_down": 1, "ai_distance": 10, "ai_dd_confidence": "high", "result": "Gain", "yards_gained": 4}).json()
    # Play 2: Film says 2nd & 6 -> Verified (Film + Calc)
    p2 = c.post(f"/api/games/{gid}/plays", json={"start_sec": 6, "end_sec": 10, "phase": "Offense", "down": 2, "distance": 6, "ai_down": 2, "ai_distance": 6, "ai_dd_confidence": "high", "result": "Incomplete", "yards_gained": 0}).json()
    # Play 3: Calc is 3rd & 6, Film says 2nd & 6 -> Conflict!
    p3 = c.post(f"/api/games/{gid}/plays", json={"start_sec": 11, "end_sec": 15, "phase": "Offense", "down": 2, "distance": 6, "ai_down": 2, "ai_distance": 6, "ai_dd_confidence": "medium", "result": "Gain", "yards_gained": 2}).json()
    # Play 4: Manually locked play (should stop drive recalculation!)
    p4 = c.post(f"/api/games/{gid}/plays", json={"start_sec": 16, "end_sec": 20, "phase": "Offense", "down": 4, "distance": 4, "dd_locked": 1, "result": "Gain", "yards_gained": 5}).json()
    # Play 5: After locked play (should NOT be touched by recalculating from Play 1!)
    p5 = c.post(f"/api/games/{gid}/plays", json={"start_sec": 21, "end_sec": 25, "phase": "Offense", "down": 1, "distance": 10, "result": "Gain", "yards_gained": 3}).json()

    plays = c.get(f"/api/games/{gid}/plays").json()
    by_id = {p["id"]: p for p in plays}
    assert by_id[p2["id"]]["dd_status"] == "verified"
    assert by_id[p3["id"]]["dd_status"] == "conflict"
    assert by_id[p3["id"]]["calculated_down"] == 3 and by_id[p3["id"]]["calculated_distance"] == 6

    # Manual edit to Play 1 D&D auto-locks Play 1
    upd_p1 = c.patch(f"/api/plays/{p1['id']}", json={"down": 2, "distance": 8, "yards_gained": 3}).json()
    assert upd_p1["dd_locked"] == 1

    # Recalculate following drive plays ripples through p2 and p3, stops at locked p4!
    recalc = c.post(f"/api/plays/{p1['id']}/recalculate-drive").json()
    assert recalc["updated_count"] == 2
    assert recalc["stopped_reason"] == "locked_play"
    after = {p["id"]: p for p in recalc["plays"]}
    assert after[p2["id"]]["down"] == 3 and after[p2["id"]]["distance"] == 5
    assert after[p3["id"]]["down"] == 4 and after[p3["id"]]["distance"] == 5
    # Locked Play 4 keeps its active 4 & 4 untouched while updating calculated_down for conflict visibility
    assert after[p4["id"]]["down"] == 4 and after[p4["id"]]["distance"] == 4
    assert after[p5["id"]]["down"] == 1 and after[p5["id"]]["distance"] == 10


def test_sequence_based_score_and_two_pt_detection_and_stats_separation(client):
    c, _, settings = client
    gid = c.post(
        "/api/games/local",
        json={"title": "2-Pt & Score Sequences", "video_path": str(settings.videos_dir / "demo_westlake_oakridge.mp4")},
    ).json()["id"]

    # Sequence 1: Scrimmage Play -> PAT Kick -> Kickoff -> Next Drive Play (resets to 1st & 10)
    s1_td = c.post(f"/api/games/{gid}/plays", json={"start_sec": 1, "end_sec": 5, "phase": "Offense", "down": 2, "distance": 5, "play_type": "Pass", "result": "Complete", "yards_gained": 18, "status": "confirmed"}).json()
    s1_pat = c.post(f"/api/games/{gid}/plays", json={"start_sec": 6, "end_sec": 9, "phase": "Special Teams", "down": None, "distance": None, "play_type": "Kick", "formation": "Special", "notes": "Extra point kick", "result": "Gain", "yards_gained": 0}).json()
    c.post(f"/api/games/{gid}/plays", json={"start_sec": 10, "end_sec": 14, "phase": "Special Teams", "down": None, "distance": None, "play_type": "Kickoff", "formation": "Special", "notes": "Kickoff to the 20"}).json()
    after_ko1 = c.post(f"/api/games/{gid}/plays", json={"start_sec": 15, "end_sec": 19, "phase": "Defense", "down": 1, "distance": 10, "play_type": "Run", "result": "Gain", "yards_gained": 3, "status": "confirmed"}).json()

    # Sequence 2: Scrimmage Play -> Single Scrimmage Play near goal line -> Kickoff -> Next Drive Play (resets to 1st & 10)
    s2_td = c.post(f"/api/games/{gid}/plays", json={"start_sec": 20, "end_sec": 24, "phase": "Offense", "down": 1, "distance": 10, "play_type": "Run", "result": "Gain", "yards_gained": 25, "status": "confirmed"}).json()
    s2_two_pt = c.post(f"/api/games/{gid}/plays", json={"start_sec": 25, "end_sec": 29, "phase": "Offense", "down": 1, "distance": 2, "play_type": "Pass", "formation": "Goal Line", "notes": "Quick fade near goal line from the 2", "result": "Complete", "yards_gained": 2, "status": "confirmed"}).json()
    c.post(f"/api/games/{gid}/plays", json={"start_sec": 30, "end_sec": 34, "phase": "Special Teams", "down": None, "distance": None, "play_type": "Kickoff", "formation": "Special"}).json()
    after_ko2 = c.post(f"/api/games/{gid}/plays", json={"start_sec": 35, "end_sec": 39, "phase": "Offense", "down": 2, "distance": 7, "play_type": "Run", "result": "Gain", "yards_gained": 4, "status": "confirmed"}).json()

    # Sequence 3: Scrimmage Play -> Kickoff directly -> Next Drive Play
    s3_score = c.post(f"/api/games/{gid}/plays", json={"start_sec": 40, "end_sec": 44, "phase": "Offense", "down": 3, "distance": 8, "play_type": "Pass", "result": "Complete", "yards_gained": 22, "status": "confirmed"}).json()
    c.post(f"/api/games/{gid}/plays", json={"start_sec": 45, "end_sec": 49, "phase": "Special Teams", "down": None, "distance": None, "play_type": "Kickoff", "formation": "Special"}).json()
    after_ko3 = c.post(f"/api/games/{gid}/plays", json={"start_sec": 50, "end_sec": 54, "phase": "Offense", "down": None, "distance": None, "play_type": "Run", "result": "Gain", "yards_gained": 5, "status": "confirmed"}).json()

    plays = {p["id"]: p for p in c.get(f"/api/games/{gid}/plays").json()}

    # Verify Pattern 1
    assert plays[s1_td["id"]]["score_flag"] == "likely_td"
    assert plays[s1_pat["id"]]["score_flag"] == "pat"
    assert plays[after_ko1["id"]]["calculated_down"] == 1 and plays[after_ko1["id"]]["calculated_distance"] == 10

    # Verify Pattern 2 (Likely TD + Likely 2-Pt kept out of normal D&D)
    assert plays[s2_td["id"]]["score_flag"] == "likely_td"
    assert plays[s2_two_pt["id"]]["score_flag"] == "likely_2pt"
    assert plays[s2_two_pt["id"]]["is_two_pt"] == 1
    assert plays[s2_two_pt["id"]]["down"] is None and plays[s2_two_pt["id"]]["distance"] is None
    assert plays[s2_two_pt["id"]]["calculated_down"] is None
    assert plays[s2_two_pt["id"]]["dd_status"] == "two_pt"
    assert plays[after_ko2["id"]]["calculated_down"] == 1 and plays[after_ko2["id"]]["calculated_distance"] == 10

    # Verify Pattern 3 (Scrimmage -> Kickoff directly)
    assert plays[s3_score["id"]]["score_flag"] == "possible_score"
    assert plays[after_ko3["id"]]["calculated_down"] == 1 and plays[after_ko3["id"]]["calculated_distance"] == 10

    # One-tap mark 2-pt conversion "Good" and verify it stays separate from regular Offense drive stats
    upd_2pt = c.patch(f"/api/plays/{s2_two_pt['id']}", json={"two_pt_result": "Good", "is_two_pt": 1}).json()
    assert upd_2pt["two_pt_result"] == "Good"
    assert upd_2pt["down"] is None

    off_stats = c.get(f"/api/games/{gid}/stats?phase=Offense").json()
    # 5 regular Offense plays (s1_td, s2_td, after_ko2, s3_score, after_ko3) — s2_two_pt MUST be excluded!
    assert off_stats["summary"]["total_plays"] == 5
    assert off_stats["run_pass_overall"]["total"] == 5
    assert off_stats["two_point_conversions"]["attempts"] == 1
    assert off_stats["two_point_conversions"]["good"] == 1
    assert off_stats["two_point_conversions"]["conversion_pct"] == 100.0


def test_legacy_sqlite_migration_and_retroactive_recalculate_dd(tmp_path: Path):
    import sqlite3

    settings = make_test_settings(tmp_path)

    # Create a legacy SQLite DB missing all new D&D / 2-pt / score_flag columns, with an existing game & plays
    conn = sqlite3.connect(str(settings.db_path))
    conn.executescript(
        """
        CREATE TABLE games (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            opponent TEXT DEFAULT '',
            game_date TEXT DEFAULT '',
            video_path TEXT DEFAULT '',
            video_source TEXT NOT NULL DEFAULT 'upload',
            external_id TEXT UNIQUE,
            duration_sec REAL DEFAULT 0.0,
            width INTEGER DEFAULT 0,
            height INTEGER DEFAULT 0,
            raw_video_deleted INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        CREATE TABLE plays (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id INTEGER NOT NULL REFERENCES games(id) ON DELETE CASCADE,
            play_number INTEGER NOT NULL,
            start_sec REAL NOT NULL,
            end_sec REAL NOT NULL,
            quarter TEXT DEFAULT '1',
            phase TEXT DEFAULT 'Offense',
            down INTEGER,
            distance INTEGER,
            hash TEXT DEFAULT 'M',
            play_type TEXT DEFAULT 'Run',
            formation TEXT DEFAULT 'Shotgun',
            direction TEXT DEFAULT 'Middle',
            result TEXT DEFAULT 'Gain',
            yards_gained INTEGER DEFAULT 0,
            jersey_number TEXT DEFAULT '',
            notes TEXT DEFAULT '',
            status TEXT NOT NULL DEFAULT 'ai_suggested',
            ai_confidence REAL,
            clip_path TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        INSERT INTO games (id, title, opponent, game_date, video_path, created_at)
        VALUES (1, 'Existing Legacy Game', 'Sharks', '2026-08-01', '', '2026-08-01T00:00:00Z');
        INSERT INTO plays (game_id, play_number, start_sec, end_sec, quarter, phase, down, distance, play_type, formation, result, yards_gained, notes, created_at, updated_at)
        VALUES
          (1, 1, 10, 15, '1', 'Offense', 1, 10, 'Run', 'Shotgun', 'Gain', 6, 'Inside zone', '2026-08-01T00:00:00Z', '2026-08-01T00:00:00Z'),
          (1, 2, 20, 25, '1', 'Offense', NULL, NULL, 'Pass', 'Shotgun', 'Complete', 14, 'Slant for score', '2026-08-01T00:00:00Z', '2026-08-01T00:00:00Z'),
          (1, 3, 30, 35, '1', 'Offense', NULL, NULL, 'Run', 'Goal Line', 'Gain', 2, '2-pt conversion from the 2', '2026-08-01T00:00:00Z', '2026-08-01T00:00:00Z'),
          (1, 4, 40, 45, '1', 'Special Teams', NULL, NULL, 'Kickoff', 'Special', 'Gain', 55, 'Kickoff', '2026-08-01T00:00:00Z', '2026-08-01T00:00:00Z'),
          (1, 5, 50, 55, '1', 'Defense', NULL, NULL, 'Run', 'I-Form', 'Gain', 3, 'First play after kickoff', '2026-08-01T00:00:00Z', '2026-08-01T00:00:00Z');
        """
    )
    conn.commit()
    conn.close()

    # Boot app against legacy DB (must migrate non-destructively without wiping existing game or plays!)
    app = create_app(settings=settings, seed_demo=False)
    with TestClient(app) as c:
        games = c.get("/api/games").json()
        assert len(games) == 1
        assert games[0]["title"] == "Existing Legacy Game"
        assert games[0]["play_count"] == 5

        # Retroactively run Recalculate D&D & Score Flags without re-running Gemini or downloading film
        rec = c.post("/api/games/1/recalculate-dd").json()
        assert rec["play_count"] == 5
        assert rec["score_flags_count"] == 2  # Likely TD + Likely 2-Pt Conversion
        assert rec["two_pt_count"] == 1

        plays = rec["plays"]
        # Play 2 chained from Play 1 (1st & 10 +6 -> 2nd & 4) AND flagged Likely TD
        assert plays[1]["calculated_down"] == 2 and plays[1]["calculated_distance"] == 4
        assert plays[1]["down"] == 2 and plays[1]["distance"] == 4
        assert plays[1]["score_flag"] == "likely_td"

        # Play 3 flagged Likely 2-Pt Conversion and kept out of normal D&D
        assert plays[2]["score_flag"] == "likely_2pt"
        assert plays[2]["is_two_pt"] == 1
        assert plays[2]["down"] is None and plays[2]["distance"] is None

        # Play 5 after Kickoff automatically reset to 1st & 10
        assert plays[4]["calculated_down"] == 1 and plays[4]["calculated_distance"] == 10
        assert plays[4]["down"] == 1 and plays[4]["distance"] == 10


def test_gemini_38_config_thinking_level_429_backoff_and_env_override(client, monkeypatch):
    from backend.config import (
        DEFAULT_GEMINI_ANALYSIS_MODEL,
        DEFAULT_GEMINI_SEGMENTATION_MODEL,
    )
    from backend.gemini_analyzer import (
        build_gemini_generation_config,
        call_with_rate_limit_backoff,
        resolve_two_stage_gemini_config,
    )

    c, _, settings = client

    # 1. Default Stage 1 & Stage 2 models, thinking levels, and <= 5 RPM pacing
    for env_key in (
        "GEMINI_MODEL",
        "GEMINI_THINKING_LEVEL",
        "GEMINI_SEGMENTATION_MODEL",
        "GEMINI_SEGMENTATION_THINKING_LEVEL",
        "GEMINI_ANALYSIS_MODEL",
        "GEMINI_ANALYSIS_THINKING_LEVEL",
        "GEMINI_ANALYSIS_RPM_DELAY_SEC",
    ):
        monkeypatch.delenv(env_key, raising=False)
    assert DEFAULT_GEMINI_SEGMENTATION_MODEL == "models/gemini-3.8-flash"
    assert DEFAULT_GEMINI_ANALYSIS_MODEL == "models/gemini-3.8-flash"
    h0 = c.get("/api/health").json()
    assert h0["gemini_segmentation_model"] == "models/gemini-3.8-flash"
    assert h0["gemini_segmentation_thinking_level"] == "medium"
    assert h0["gemini_analysis_model"] == "models/gemini-3.8-flash"
    assert h0["gemini_analysis_thinking_level"] == "high"
    assert h0["gemini_analysis_rpm_delay_sec"] == 13.0
    assert h0["gemini_stage2_batch_size"] == 3

    # 2. Gemini 3.x GenerateContentConfig removes ALL deprecated sampling params & uses thinking_level only
    for lvl in ("minimal", "low", "medium"):
        cfg = build_gemini_generation_config(lvl)
        assert cfg.response_mime_type == "application/json"
        assert cfg.temperature is None
        assert cfg.top_p is None
        assert cfg.top_k is None
        assert cfg.frequency_penalty is None
        assert cfg.presence_penalty is None
        assert cfg.candidate_count is None
        assert cfg.thinking_config is not None
        assert cfg.thinking_config.thinking_budget is None
        assert str(cfg.thinking_config.thinking_level).lower().endswith(lvl)

    # 3. 429 rate-limit backoff retries transiently and recovers cleanly
    sleeps: list[float] = []
    retry_events: list[tuple[int, float]] = []
    attempts = {"n": 0}

    def flaky_call():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")
        return "ok-plays"

    result = call_with_rate_limit_backoff(
        flaky_call,
        max_attempts=4,
        base_delay_sec=4.0,
        sleep_fn=sleeps.append,
        on_retry=lambda att, _mx, w, _e: retry_events.append((att, w)),
    )
    assert result == "ok-plays"
    assert sleeps == [4.0, 8.0]
    assert retry_events == [(1, 4.0), (2, 8.0)]

    # 4. Exhausted 429 error clearly suggests fallback to models/gemini-3.5-flash-lite
    def always_429():
        raise RuntimeError("429 RESOURCE_EXHAUSTED: rate limit reached")

    with pytest.raises(RuntimeError) as exc_info:
        call_with_rate_limit_backoff(always_429, max_attempts=2, base_delay_sec=2.0, sleep_fn=lambda _: None)
    assert "429" in str(exc_info.value)
    assert "models/gemini-3.5-flash-lite" in str(exc_info.value)

    # 5. Live .env model, batch size, and pacing swap takes effect immediately
    env_file = settings.data_dir.parent / ".env"
    env_file.write_text(
        "GEMINI_SEGMENTATION_MODEL=models/gemini-3.5-flash-lite\n"
        "GEMINI_SEGMENTATION_THINKING_LEVEL=minimal\n"
        "GEMINI_ANALYSIS_MODEL=models/gemini-3.5-flash-lite\n"
        "GEMINI_ANALYSIS_THINKING_LEVEL=low\n"
        "STAGE2_BATCH_SIZE=4\n"
        "GEMINI_ANALYSIS_RPM_DELAY_SEC=14\n",
        encoding="utf-8",
    )
    gcfg = resolve_two_stage_gemini_config(settings)
    assert gcfg["segmentation_model"] == "models/gemini-3.5-flash-lite"
    assert gcfg["segmentation_thinking_level"] == "minimal"
    assert gcfg["analysis_model"] == "models/gemini-3.5-flash-lite"
    assert gcfg["analysis_thinking_level"] == "low"
    assert gcfg["stage2_batch_size"] == 4
    assert gcfg["analysis_rpm_delay_sec"] == 14.0
    h = c.get("/api/health").json()
    assert h["gemini_analysis_model"] == "models/gemini-3.5-flash-lite"
    assert h["gemini_analysis_thinking_level"] == "low"
    assert h["gemini_stage2_batch_size"] == 4
    assert h["gemini_analysis_rpm_delay_sec"] == 14.0


def test_two_stage_batched_mini_reel_validation_retry_and_cleanup(tmp_path: Path, cached_demo_mp4: Path):
    from backend.gemini_analyzer import PLAY_SEGMENTATION_PROMPT, analyze_clip_batch_with_gemini
    from backend.pipeline_status import PipelineTracker

    settings = make_test_settings(tmp_path, gemini_key="fake-test-key")
    shutil.copy2(cached_demo_mp4, settings.videos_dir / "demo_westlake_oakridge.mp4")
    app = create_app(settings=settings, seed_demo=True)

    with TestClient(app):
        db: Database = app.state.db
        game_id = db.list_games()[0]["id"]

        stage1_calls: list[dict] = []
        batch_gen_calls: list[dict] = []
        observed_clip_batches: list[list[Path]] = []
        pacing_sleeps: list[float] = []

        def fake_stage1(seg, api_key, model_name, prompt=None, thinking_level=None, **_kw):
            stage1_calls.append(
                {
                    "segment_path": seg.path,
                    "model": model_name,
                    "thinking_level": thinking_level,
                    "prompt": prompt,
                }
            )
            # 4 plays -> with STAGE2_BATCH_SIZE=3, produces Batch 1 (3 clips) + Batch 2 (1 clip)
            return parse_gemini_plays_json(
                json.dumps(
                    {
                        "plays": [
                            {"start_sec": 2.0, "end_sec": 6.0, "confidence": 0.93},
                            {"start_sec": 10.0, "end_sec": 14.0, "confidence": 0.91},
                            {"start_sec": 18.0, "end_sec": 22.0, "confidence": 0.90},
                            {"start_sec": 26.0, "end_sec": 30.0, "confidence": 0.89},
                        ]
                    }
                ),
                offset_sec=seg.start_offset_sec,
            )

        batch1_attempts = {"n": 0}
        batch2_attempts = {"n": 0}

        def fake_batch_generator(clip_paths, manifest, model_name, api_key, prompt, playbook_files, thinking_level):
            assert isinstance(clip_paths, list) and len(clip_paths) == len(manifest)
            for cp in clip_paths:
                assert cp.is_file() and cp.stat().st_size > 0
            assert playbook_files == []
            observed_clip_batches.append(clip_paths)
            batch_gen_calls.append(
                {
                    "model": model_name,
                    "thinking_level": thinking_level,
                    "manifest": manifest,
                    "prompt": prompt,
                }
            )
            pids = [item["play_id"] for item in manifest]
            # Verify prompt explicitly lists every play_id and its CLIP N header + team context
            assert "Westlake Varsity" in prompt
            for item in manifest:
                assert f"=== CLIP {item['clip_index']} (play_id={item['play_id']}" in prompt

            if len(pids) == 3:
                batch1_attempts["n"] += 1
                # Attempt 1 omits the 3rd play_id -> triggers automatic 1x batch retry!
                if batch1_attempts["n"] == 1:
                    return json.dumps(
                        [
                            {
                                "play_id": pids[0],
                                "quarter": "1",
                                "phase": "Offense",
                                "ai_down": 1,
                                "ai_distance": 10,
                                "ai_dd_confidence": "high",
                                "play_type": "Run",
                                "formation": "Shotgun",
                                "direction": "Right",
                                "result": "Gain",
                                "yards_gained": 6,
                                "jersey_number": "24",
                                "notes": "Batch 1 Play A inside zone.",
                                "confidence": 0.95,
                            },
                            {
                                "play_id": pids[1],
                                "quarter": "1",
                                "phase": "Offense",
                                "ai_down": 2,
                                "ai_distance": 4,
                                "ai_dd_confidence": "high",
                                "play_type": "Pass",
                                "formation": "Trips",
                                "direction": "Left",
                                "result": "Complete",
                                "yards_gained": 14,
                                "jersey_number": "11",
                                "notes": "Batch 1 Play B quick slant.",
                                "confidence": 0.94,
                            },
                        ]
                    )
                # Retry returns the missing 3rd play_id cleanly!
                return json.dumps(
                    [
                        {
                            "play_id": pids[2],
                            "quarter": "1",
                            "phase": "Offense",
                            "ai_down": 1,
                            "ai_distance": 10,
                            "ai_dd_confidence": "high",
                            "play_type": "Run",
                            "formation": "Pistol",
                            "direction": "Middle",
                            "result": "Gain",
                            "yards_gained": 5,
                            "jersey_number": "24",
                            "notes": "Batch 1 Play C recovered on retry.",
                            "confidence": 0.92,
                        }
                    ]
                )

            # Batch 2 (1 play): returns empty array twice -> should retry once and then flag the play!
            batch2_attempts["n"] += 1
            return "[]"

        def real_concat_batch_analyzer(batch_entries, **kwargs):
            return analyze_clip_batch_with_gemini(
                batch_entries,
                generator=fake_batch_generator,
                **kwargs,
            )

        tracker = PipelineTracker()
        tracker.start("gemini_analysis", "Two-Stage Batched Test", game_id=game_id, stage="proxying")
        job = db.create_analysis_job(game_id)

        res = run_gemini_analysis_job(
            db,
            settings,
            game_id,
            job["id"],
            replace_ai=True,
            segment_analyzer=fake_stage1,
            batch_analyzer=real_concat_batch_analyzer,
            tracker=tracker,
            sleep_fn=pacing_sleeps.append,
        )

        assert res["status"] == "completed"
        assert res["plays_detected"] == 4
        assert res["proxies_cleaned"] == 1
        assert "models/gemini-3.8-flash" in res["message"]
        assert "batch=3" in res["message"]
        assert "1 play(s) flagged" in res["message"]

        # Stage 1 checks
        assert len(stage1_calls) == 1
        assert stage1_calls[0]["model"] == "models/gemini-3.8-flash"
        assert stage1_calls[0]["thinking_level"] == "medium"
        assert stage1_calls[0]["prompt"] == PLAY_SEGMENTATION_PROMPT
        assert not stage1_calls[0]["segment_path"].exists()

        # Stage 2 batching + retry checks: Batch 1 called twice (initial + 1 retry), Batch 2 called twice (initial + 1 retry)
        assert batch1_attempts["n"] == 2
        assert batch2_attempts["n"] == 2
        assert len(batch_gen_calls) == 4
        assert all(c["model"] == "models/gemini-3.8-flash" for c in batch_gen_calls)
        assert all(c["thinking_level"] == "high" for c in batch_gen_calls)

        # Multi-part batching sent individual play clips directly with zero temp mini-reel files
        assert len(observed_clip_batches) == 4
        assert list(settings.proxies_dir.rglob("stage2_batch_*.mp4")) == []
        assert list(settings.proxies_dir.rglob("*.mp4")) == []

        # ~13s RPM pacing applied between each of the 4 Stage 2 calls (3 waits total)
        assert len(pacing_sleeps) == 3
        assert all(10.0 <= w <= 13.0 for w in pacing_sleeps)

        # Verify all 3 Batch 1 plays mapped cleanly by play_id, and Batch 2 play was flagged!
        ai_plays = [p for p in db.list_plays(game_id) if p["status"] == "ai_suggested"]
        assert len(ai_plays) == 4
        assert ai_plays[0]["notes"] == "Batch 1 Play A inside zone."
        assert ai_plays[1]["notes"] == "Batch 1 Play B quick slant."
        assert ai_plays[2]["notes"] == "Batch 1 Play C recovered on retry."
        assert "Stage 2 AI incomplete" in ai_plays[3]["notes"]
        assert ai_plays[3]["ai_confidence"] == 0.0
        assert all(p["clip_path"] and Path(p["clip_path"]).is_file() for p in ai_plays)


def test_pipeline_cache_busting_headers_and_stage_transitions(tmp_path: Path, monkeypatch):
    from dataclasses import replace
    import re
    import backend.main as main_mod
    from backend.pipeline_status import PipelineTracker

    settings = replace(make_test_settings(tmp_path), gemini_api_key="test-key")
    app = create_app(settings=settings, seed_demo=True)

    # Prevent real Gemini calls during POST /analyze background task
    started_calls = []

    def fake_bg_analysis(*args, **kwargs):
        started_calls.append((args, kwargs))

    monkeypatch.setattr(main_mod, "run_gemini_analysis_job", fake_bg_analysis)

    with TestClient(app) as c:
        # 1. Root index.html has no-cache/no-store headers and ?v= cache-busting static links
        idx = c.get("/")
        assert idx.status_code == 200
        cc_root = idx.headers.get("cache-control", "").lower()
        assert "no-cache" in cc_root and "no-store" in cc_root
        assert re.search(r'/static/styles\.css\?v=[^"\']+', idx.text)
        assert re.search(r'/static/charts\.js\?v=[^"\']+', idx.text)
        assert re.search(r'/static/app\.js\?v=[^"\']+', idx.text)

        game_id = c.get("/api/games").json()[0]["id"]

        # 2. Live status endpoints disable browser/proxy caching
        for url in (
            "/api/pipeline/status",
            f"/api/games/{game_id}/analysis-job",
            "/api/veo/sync/status",
        ):
            r = c.get(url)
            assert r.status_code == 200
            assert "no-store" in r.headers.get("cache-control", "").lower()

        # 3. POST /api/games/{id}/analyze returns active pipeline snapshot immediately
        start_res = c.post(f"/api/games/{game_id}/analyze")
        assert start_res.status_code == 200
        body = start_res.json()
        assert body["status"] == "queued"
        assert "pipeline" in body
        assert body["pipeline"]["active"] is True
        assert body["pipeline"]["state"] == "running"
        assert body["pipeline"]["stage"] == "proxying"
        assert len(started_calls) == 1

        # GET /api/games/{id}/analysis-job and /api/pipeline/status both surface active=True
        job_body = c.get(f"/api/games/{game_id}/analysis-job").json()
        assert job_body["pipeline"]["active"] is True
        assert job_body["pipeline"]["state"] == "running"
        pipe_body = c.get("/api/pipeline/status").json()
        assert pipe_body["active"] is True
        assert pipe_body["state"] == "running"

    # 4. PipelineTracker smooth stage transitions: proxying -> uploading -> analyzing -> slicing -> cleanup -> completed
    pt = PipelineTracker()
    pt.start(
        "gemini_analysis",
        "Stage Transition Game",
        game_id=1,
        stage="proxying",
        enabled_pills=["proxy_clip", "analyze", "cleanup"],
    )
    s1 = pt.snapshot()
    assert s1["active"] is True and s1["stage"] == "proxying"
    assert {st["id"]: st["status"] for st in s1["steps"]}["proxy_clip"] == "active"

    pt.update(stage="uploading", progress_pct=20, segments=(2, 11))
    s2 = pt.snapshot()
    steps2 = {st["id"]: st["status"] for st in s2["steps"]}
    assert s2["active"] is True and s2["stage"] == "uploading"
    assert steps2["proxy_clip"] == "done"
    assert steps2["analyze"] == "active"

    pt.update(stage="analyzing", progress_pct=55, segments=(6, 11), plays_detected=18)
    s3 = pt.snapshot()
    steps3 = {st["id"]: st["status"] for st in s3["steps"]}
    assert s3["active"] is True and s3["stage"] == "analyzing"
    assert steps3["analyze"] == "active"
    assert s3["plays_detected"] == 18

    pt.update(stage="slicing", progress_pct=78, clips=(12, 18))
    s4 = pt.snapshot()
    assert s4["active"] is True and s4["stage"] == "slicing"
    assert s4["clips"] == {"current": 12, "total": 18}

    pt.update(stage="cleanup", progress_pct=96)
    s5 = pt.snapshot()
    steps5 = {st["id"]: st["status"] for st in s5["steps"]}
    assert s5["active"] is True and s5["stage"] == "cleanup"
    assert steps5["cleanup"] == "active"

    pt.complete(message="All done", plays_detected=18)
    s6 = pt.snapshot()
    assert s6["active"] is False and s6["state"] == "completed" and s6["progress_pct"] == 100


def test_gemini_truncated_malformed_json_recovery_and_schema_config():
    from backend.gemini_analyzer import (
        BatchClipPlaySchema,
        CLIP_ANALYSIS_PROMPT,
        PLAY_EXTRACTION_PROMPT,
        PLAY_SEGMENTATION_PROMPT,
        PlayExtractionResponseSchema,
        SegmentationResponseSchema,
        build_gemini_generation_config,
        parse_batch_clip_analysis_json,
        parse_gemini_plays_json,
    )

    # 1. Strict response_schema + safe max_output_tokens + zero deprecated sampling params
    cfg_seg = build_gemini_generation_config(
        thinking_level="minimal",
        response_schema=SegmentationResponseSchema,
    )
    assert cfg_seg.response_mime_type == "application/json"
    assert cfg_seg.response_schema is SegmentationResponseSchema
    assert cfg_seg.max_output_tokens == 4096
    assert cfg_seg.temperature is None
    assert cfg_seg.top_p is None
    assert cfg_seg.top_k is None

    cfg_batch = build_gemini_generation_config(
        thinking_level="medium",
        response_schema=list[BatchClipPlaySchema],
    )
    assert cfg_batch.response_schema == list[BatchClipPlaySchema]
    assert cfg_batch.max_output_tokens == 4096

    cfg_full = build_gemini_generation_config(
        thinking_level="medium",
        response_schema=PlayExtractionResponseSchema,
    )
    assert cfg_full.response_schema is PlayExtractionResponseSchema

    # Prompts enforce compact JSON & ultra-short notes
    for p_txt in (PLAY_SEGMENTATION_PROMPT, CLIP_ANALYSIS_PROMPT, PLAY_EXTRACTION_PROMPT):
        low = p_txt.lower()
        assert "compact" in low
        assert "max 10 words" in low

    # 2. Markdown fences (even without closing fence) + unescaped newline + trailing comma
    fenced_malformed = (
        "```json\n"
        '{"plays": [\n'
        '  {"start_sec": 10.0, "end_sec": 15.5, "play_type": "Run", "notes": "Inside zone\nbounce right", "confidence": 0.9,},\n'
        '  {"start_sec": 30.0, "end_sec": 36.0, "play_type": "Pass", "notes": "Quick slant", "confidence": 0.85,},\n'
        "]}\n"
    )
    repaired_plays = parse_gemini_plays_json(fenced_malformed, offset_sec=900.0)
    assert len(repaired_plays) == 2
    assert repaired_plays[0]["start_sec"] == 910.0
    assert repaired_plays[1]["start_sec"] == 930.0

    # 3. Truncated trailing array mid-object (simulating real 135KB Warriors game truncation!)
    truncated_tail = (
        "```json\n"
        '{"plays": ['
        '{"start_sec": 12.0, "end_sec": 18.0, "play_type": "Run", "yards_gained": 5, "confidence": 0.91},'
        '{"start_sec": 45.5, "end_sec": 52.0, "play_type": "Pass", "yards_gained": 14, "confidence": 0.88},'
        '{"start_sec": 78.0, "end_sec": 83.0, "play_type": "Run", "notes": "Cut off mid-stream without closing quote or brace'
    )
    salvaged = parse_gemini_plays_json(truncated_tail, offset_sec=1800.0)
    assert len(salvaged) == 2
    assert salvaged[0]["start_sec"] == 1812.0
    assert salvaged[1]["start_sec"] == 1845.5

    # 4. Truncated Stage 2 batch array salvages completed play_ids and reports only the truncated tail as missing
    batch_plays = {
        101: {"id": 101, "start_sec": 10.0, "end_sec": 15.0},
        102: {"id": 102, "start_sec": 20.0, "end_sec": 25.0},
        103: {"id": 103, "start_sec": 30.0, "end_sec": 35.0},
    }
    truncated_batch = (
        '[{"play_id":101,"quarter":"1","phase":"Offense","play_type":"Run","yards_gained":4,"notes":"Power right","confidence":0.9},'
        '{"play_id":102,"quarter":"1","phase":"Offense","play_type":"Pass","yards_gained":11,"notes":"Out route","confidence":0.87},'
        '{"play_id":103,"quarter":"1","phase":"Offense","notes":"truncated mid-obj'
    )
    mapped, missing = parse_batch_clip_analysis_json(truncated_batch, batch_plays)
    assert sorted(mapped.keys()) == [101, 102]
    assert missing == [103]

    # 5. Completely unparseable response with zero recoverable objects still raises JSONDecodeError
    with pytest.raises(json.JSONDecodeError):
        parse_gemini_plays_json("not json at all {{{ broken", offset_sec=0.0)


def test_per_segment_retry_sqlite_checkpointing_and_proxy_cache_reuse(tmp_path: Path, cached_demo_mp4: Path, monkeypatch):
    from dataclasses import replace
    import subprocess
    import backend.video as video_mod
    from backend.database import Database
    from backend.gemini_analyzer import parse_gemini_plays_json, run_gemini_analysis_job

    settings = replace(
        make_test_settings(tmp_path, gemini_key="fake-key"),
        proxy_segment_seconds=30,  # 2 segments for 60s demo video
        proxy_overlap_seconds=5,
    )
    settings.ensure_dirs()
    video_dst = settings.videos_dir / "warriors_test.mp4"
    shutil.copy2(cached_demo_mp4, video_dst)

    db = Database(settings.db_path)
    game = db.create_game(title="Warriors Dense Game", video_path=str(video_dst), duration_sec=60.0)

    # --- Phase A: Segment 1 fails twice with malformed JSON then succeeds on retry #2; Segment 2 fails permanently ---
    seg_attempts = {0: 0, 1: 0}
    sleeps: list[float] = []

    def flaky_analyzer(seg, api_key, model_name, **kwargs):
        seg_attempts[seg.index] += 1
        if seg.index == 0:
            if seg_attempts[0] < 3:
                # Fails twice, succeeds on 3rd attempt (2nd retry)!
                return parse_gemini_plays_json("{{{ completely broken", offset_sec=seg.start_offset_sec)
            return parse_gemini_plays_json(
                json.dumps(
                    {
                        "plays": [
                            {"start_sec": 4.0, "end_sec": 9.0, "play_type": "Run", "yards_gained": 6, "confidence": 0.9},
                            {"start_sec": 18.0, "end_sec": 23.0, "play_type": "Pass", "yards_gained": 12, "confidence": 0.88},
                        ]
                    }
                ),
                offset_sec=seg.start_offset_sec,
            )
        # Segment 2 fails all 3 attempts
        return parse_gemini_plays_json("<<< broken tail with no objects", offset_sec=seg.start_offset_sec)

    job1 = db.create_analysis_job(game["id"])
    res1 = run_gemini_analysis_job(
        db,
        settings,
        game["id"],
        job1["id"],
        replace_ai=True,
        segment_analyzer=flaky_analyzer,
        sleep_fn=sleeps.append,
    )
    assert res1["status"] == "failed"
    assert seg_attempts[0] == 3  # 1 initial + 2 retries -> succeeded!
    assert seg_attempts[1] == 3  # 1 initial + 2 retries -> failed!
    assert res1["completed_segments"] == 1
    assert res1["proxies_cleaned"] == 0  # Cached proxy segments preserved on disk for fast retry!

    # Segment 1's 2 plays were checkpointed into SQLite immediately and NOT wiped when Segment 2 failed!
    saved_after_fail = db.list_plays(game["id"])
    assert len(saved_after_fail) == 2
    assert [p["start_sec"] for p in saved_after_fail] == [4.0, 18.0]

    # Cached proxy MP4 files still exist on disk
    cached_proxies = sorted(settings.proxies_dir.rglob("proxy_seg_*.mp4"))
    assert len(cached_proxies) == 2

    # --- Phase B: Retry job MUST reuse existing cached proxy MP4s on disk without invoking ffmpeg! ---
    ffmpeg_calls: list[list[str]] = []
    orig_run = subprocess.run

    def spying_run(cmd, *args, **kwargs):
        if isinstance(cmd, list) and cmd and str(cmd[0]) == "ffmpeg":
            ffmpeg_calls.append(cmd)
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(video_mod.subprocess, "run", spying_run)

    def succeeding_analyzer(seg, api_key, model_name, **kwargs):
        return parse_gemini_plays_json(
            json.dumps(
                {
                    "plays": [
                        {"start_sec": 5.0, "end_sec": 10.0, "play_type": "Run", "yards_gained": 7, "confidence": 0.92}
                    ]
                }
            ),
            offset_sec=seg.start_offset_sec,
        )

    job2 = db.create_analysis_job(game["id"])
    res2 = run_gemini_analysis_job(
        db,
        settings,
        game["id"],
        job2["id"],
        replace_ai=True,
        segment_analyzer=succeeding_analyzer,
        sleep_fn=sleeps.append,
    )
    assert res2["status"] == "completed"
    assert res2["plays_detected"] == 2
    assert res2["proxies_cleaned"] == 1
    # Zero ffmpeg proxy re-encode invocations on retry because cached segments were reused!
    assert ffmpeg_calls == []
    # After completion, temporary cached proxy dir is cleaned up cleanly
    assert list(settings.proxies_dir.rglob("proxy_seg_*.mp4")) == []


def test_exact_jersey_filter_does_not_cross_match_substrings(client):
    c, _, _ = client
    game_id = c.get("/api/games").json()[0]["id"]
    # Demo game has both #4 and #24 confirmed; filtering by jersey=4 must ONLY return #4, not #24!
    res = c.get(f"/api/games/{game_id}/stats?phase=All&confirmed_players_only=true&jersey=4").json()
    jerseys = [p["jersey_number"] for p in res["players"]]
    assert jerseys == ["4"]



# ---- Stage 1 padding / overlap / defaults ----
def test_pad_play_window_math_and_clamps():
    from backend.gemini_analyzer import pad_play_window

    plays = [
        {"start_sec": 1.0, "end_sec": 8.0},
        {"start_sec": 30.0, "end_sec": 36.0},
        {"start_sec": 37.0, "end_sec": 99.0},
    ]
    out = pad_play_window(plays, duration_sec=100.0)
    assert out[0]["start_sec"] == 0.0  # clamped at 0
    assert out[0]["end_sec"] == 11.5  # +3.5
    assert out[1]["start_sec"] == 28.0  # -2.0
    assert out[1]["end_sec"] == 37.0  # capped at next play's snap
    assert out[2]["start_sec"] == 37.0  # does not reach back into previous end
    assert out[2]["end_sec"] == 100.0  # clamped to duration
    assert plays[0]["start_sec"] == 1.0  # inputs untouched


def test_stage1_defaults_5min_20s_overlap_low(monkeypatch):
    from backend.config import DEFAULT_GEMINI_SEGMENTATION_THINKING_LEVEL
    from backend.gemini_analyzer import PLAY_SEGMENTATION_PROMPT
    from backend.video import compute_segment_windows

    monkeypatch.delenv("PROXY_SEGMENT_SECONDS", raising=False)
    monkeypatch.delenv("PROXY_OVERLAP_SECONDS", raising=False)
    assert DEFAULT_GEMINI_SEGMENTATION_THINKING_LEVEL == "medium"
    assert "EVERY live snap" in PLAY_SEGMENTATION_PROMPT
    assert "25-45" in PLAY_SEGMENTATION_PROMPT
    # No target play-count quota in prompt; explicitly includes opening kickoff & special teams
    assert "6-15" not in PLAY_SEGMENTATION_PROMPT
    assert "opening kickoff" in PLAY_SEGMENTATION_PROMPT.lower()
    assert "punt" in PLAY_SEGMENTATION_PROMPT.lower()
    assert "field goal" in PLAY_SEGMENTATION_PROMPT.lower()
    assert "pat" in PLAY_SEGMENTATION_PROMPT.lower()
    wins = compute_segment_windows(700, 300, 20)
    assert wins == [(0.0, 320.0), (300.0, 620.0), (600.0, 700.0)]


def test_overlap_dedup_across_segments():
    from backend.gemini_analyzer import deduplicate_plays

    plays = [
        {"start_sec": 305.0, "end_sec": 310.0, "ai_confidence": 0.6},
        {"start_sec": 306.5, "end_sec": 311.0, "ai_confidence": 0.9},
        {"start_sec": 340.0, "end_sec": 345.0, "ai_confidence": 0.8},
    ]
    out = deduplicate_plays(plays)
    assert len(out) == 2 and out[0]["ai_confidence"] == 0.9


# ---- Warriors LXC 101 fixes: stream copy, blank Stage 1 defaults, dead-ball, retry/continue, resume, cancel ----
def test_fast_lossless_slice_uses_stream_copy_and_ss_before_i(tmp_path: Path, monkeypatch):
    import subprocess
    from backend import video

    src = tmp_path / "raw.mp4"
    src.write_bytes(b"fake")
    out = tmp_path / "clip.mp4"
    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        seen_cmds.append(cmd)
        out.write_bytes(b"sliced-bytes")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(video, "ensure_ffmpeg_installed", lambda: None)
    monkeypatch.setattr(subprocess, "run", fake_run)

    video.slice_play_clip(src, 12.5, 20.0, out)
    assert len(seen_cmds) == 1
    cmd = seen_cmds[0]
    assert cmd.index("-ss") < cmd.index("-i")
    assert "-c" in cmd and cmd[cmd.index("-c") + 1] == "copy"
    assert "-avoid_negative_ts" in cmd and cmd[cmd.index("-avoid_negative_ts") + 1] == "make_zero"
    assert "-movflags" in cmd and cmd[cmd.index("-movflags") + 1] == "+faststart"


def test_stage1_blank_defaults_excluded_from_stats(tmp_path: Path):
    from backend.gemini_analyzer import parse_stage1_segmentation_json
    from backend.stats import compute_coaching_stats

    raw = '{"plays":[{"start_sec":10.0,"end_sec":16.0,"confidence":0.9}]}'
    parsed = parse_stage1_segmentation_json(raw, offset_sec=300.0)
    assert len(parsed) == 1
    p = parsed[0]
    assert p["start_sec"] == 310.0
    assert p["play_type"] == ""
    assert p["formation"] == ""
    assert p["hash"] == ""
    assert p["phase"] == ""
    assert p["stage2_status"] == "pending"

    db = Database(tmp_path / "s1.db")
    g = db.create_game(title="Warriors Test", video_path="")
    created = db.create_play(g["id"], p)
    assert created["play_type"] == ""
    assert created["formation"] == ""
    assert created["hash"] == ""
    assert created["stage2_status"] == "pending"

    # Unanalyzed Stage 1 clip must be excluded so stats don't show 100% Run mid-run
    st = compute_coaching_stats([created])
    assert st["summary"]["total_plays"] == 0
    assert st["run_pass_overall"]["run_count"] == 0
    assert st["run_pass_overall"]["pass_count"] == 0


def test_stage2_dead_ball_flag_retry_continue_and_resume(tmp_path: Path, cached_demo_mp4: Path):
    import json as _json
    from backend.gemini_analyzer import (
        parse_batch_clip_analysis_json,
        run_gemini_analysis_job,
        run_resume_stage2_job,
    )
    from backend.pipeline_status import PipelineTracker

    # 1. Dead-ball auto-flagging in parser
    batch_map = {1: {"start_sec": 0.0, "end_sec": 5.0}, 2: {"start_sec": 10.0, "end_sec": 15.0}}
    mapped, missing = parse_batch_clip_analysis_json(
        _json.dumps([
            {"play_id": 1, "quarter": "1", "phase": "Offense", "play_type": "Run", "formation": "Shotgun", "direction": "Left", "result": "Gain", "yards_gained": 0, "notes": "No snap ref moving ball", "confidence": 0.8},
            {"play_id": 2, "quarter": "1", "phase": "Offense", "play_type": "Pass", "formation": "Empty", "direction": "Right", "result": "Complete", "yards_gained": 12, "notes": "Quick out", "confidence": 0.9, "is_dead_ball": False},
        ]),
        batch_map,
    )
    assert not missing
    assert mapped[1]["needs_review"] == 1
    assert mapped[1]["stage2_status"] == "dead_ball"
    assert "DEAD BALL" in mapped[1]["notes"]
    assert mapped[2]["stage2_status"] == "done"

    # 2. Batch 1 fails with transient 503 x3 -> marked stage2_error, continues to Batch 2!
    settings = make_test_settings(tmp_path, gemini_key="fake-key")
    db = Database(settings.db_path)
    g = db.create_game(title="Resume Test", video_path=str(cached_demo_mp4), duration_sec=60.0)
    db.create_play(g["id"], {"start_sec": 2.0, "end_sec": 7.0, "play_type": "", "formation": "", "hash": "", "stage2_status": "pending", "status": "ai_suggested"})
    db.create_play(g["id"], {"start_sec": 12.0, "end_sec": 17.0, "play_type": "", "formation": "", "hash": "", "stage2_status": "pending", "status": "ai_suggested"})
    db.create_play(g["id"], {"start_sec": 22.0, "end_sec": 27.0, "play_type": "", "formation": "", "hash": "", "stage2_status": "pending", "status": "ai_suggested"})
    db.create_play(g["id"], {"start_sec": 32.0, "end_sec": 37.0, "play_type": "", "formation": "", "hash": "", "stage2_status": "pending", "status": "ai_suggested"})

    batch_calls: list[int] = []
    sleeps: list[float] = []

    def flaky_batch_analyzer(entries, batch_index=0, **_kwargs):
        batch_calls.append(batch_index)
        if batch_index == 1:
            raise RuntimeError("503 UNAVAILABLE overloaded")
        out = {}
        for p, _ in entries:
            out[p["id"]] = {
                "play_id": p["id"],
                "play_type": "Pass",
                "formation": "Trips",
                "phase": "Offense",
                "hash": "R",
                "direction": "Right",
                "result": "Complete",
                "yards_gained": 9,
                "notes": "Batch 2 ok",
                "ai_confidence": 0.91,
                "stage2_status": "done",
            }
        return out, []

    tracker = PipelineTracker()
    tracker.start("resume_stage2", "Test", game_id=g["id"], stage="analyzing")
    job1 = db.create_analysis_job(g["id"])
    res1 = run_resume_stage2_job(db, settings, g["id"], job1["id"], batch_analyzer=flaky_batch_analyzer, tracker=tracker, sleep_fn=sleeps.append)
    assert res1["status"] == "completed"
    # Batch 1 tried 3 times (initial + 2 retries), then continued to Batch 2 (1 attempt)!
    assert batch_calls == [1, 1, 1, 2]
    assert len(sleeps) >= 2

    all_after = db.list_plays(g["id"])
    assert all_after[0]["stage2_status"] == "stage2_error"
    assert all_after[0]["needs_review"] == 1
    assert all_after[2]["stage2_status"] == "stage2_error"
    assert all_after[3]["stage2_status"] == "done"
    assert all_after[3]["play_type"] == "Pass"

    # 3. Resume Stage 2 picks up ONLY the 3 stage2_error clips, skipping completed play #4!
    resumed_ids: list[int] = []

    def fix_batch_analyzer(entries, **_kwargs):
        out = {}
        for p, _ in entries:
            resumed_ids.append(p["id"])
            out[p["id"]] = {"play_id": p["id"], "play_type": "Run", "formation": "Pistol", "phase": "Offense", "hash": "L", "direction": "Left", "result": "Gain", "yards_gained": 4, "notes": "Recovered", "ai_confidence": 0.88, "stage2_status": "done"}
        return out, []

    job2 = db.create_analysis_job(g["id"])
    res2 = run_resume_stage2_job(db, settings, g["id"], job2["id"], batch_analyzer=fix_batch_analyzer, tracker=PipelineTracker(), sleep_fn=lambda _: None)
    assert res2["status"] == "completed"
    assert all_after[3]["id"] not in resumed_ids
    assert len(resumed_ids) == 3
    assert db.list_unanalyzed_stage2_plays(g["id"]) == []


def test_cancel_pipeline_endpoint_and_resume_validation(client):
    c, _, _ = client
    r = c.post("/api/pipeline/cancel")
    assert r.status_code == 200
    assert "cancel_requested" in r.json()
    # Demo game plays are all analyzed -> resume-stage2 returns 400 cleanly
    games = c.get("/api/games").json()
    gid = games[0]["id"]
    r2 = c.post(f"/api/games/{gid}/resume-stage2")
    assert r2.status_code == 400


def test_stage1_discards_short_or_inverted_clips_and_sorts_before_numbering(tmp_path: Path, cached_demo_mp4: Path, monkeypatch):
    import json as _json
    from backend.config import DEFAULT_GEMINI_SEGMENTATION_MODEL, get_settings
    from backend.gemini_analyzer import (
        parse_stage1_segmentation_json,
        run_gemini_analysis_job,
    )
    from backend.pipeline_status import PipelineTracker
    from backend.video import compute_segment_windows

    # 1. Defaults: models/gemini-3.8-flash (low), 120s chunks with 15s overlap
    monkeypatch.delenv("GEMINI_SEGMENTATION_MODEL", raising=False)
    monkeypatch.delenv("PROXY_SEGMENT_SECONDS", raising=False)
    monkeypatch.delenv("PROXY_OVERLAP_SECONDS", raising=False)
    assert DEFAULT_GEMINI_SEGMENTATION_MODEL == "models/gemini-3.8-flash"
    assert compute_segment_windows(300) == [(0.0, 135.0), (120.0, 255.0), (240.0, 300.0)]

    # 2. Strict raw duration validation: reject 0.0s, inverted, 1.9s, and missing end_sec
    raw_json = _json.dumps({
        "plays": [
            {"start_sec": 10.0, "end_sec": 10.0, "confidence": 0.9},   # 0.0s -> discard
            {"start_sec": 25.0, "end_sec": 22.0, "confidence": 0.9},   # inverted -> discard
            {"start_sec": 30.0, "end_sec": 31.9, "confidence": 0.9},   # 1.9s < 2.0s -> discard
            {"start_sec": 40.0, "confidence": 0.9},                    # missing end_sec -> discard
            {"start_sec": 50.0, "end_sec": 52.0, "confidence": 0.85},  # exactly 2.0s -> keep
            {"start_sec": 12.0, "end_sec": 20.5, "confidence": 0.95},  # 8.5s -> keep
        ]
    })
    parsed = parse_stage1_segmentation_json(raw_json, offset_sec=120.0)
    assert len(parsed) == 2
    assert [(p["start_sec"], p["end_sec"]) for p in parsed] == [(170.0, 172.0), (132.0, 140.5)]

    # 3. End-to-end Stage 1: out-of-order + short play filtered and sorted strictly by start_sec before numbering/slicing
    settings = make_test_settings(tmp_path, gemini_key="fake-key")
    db = Database(settings.db_path)
    g = db.create_game(title="Order Test", video_path=str(cached_demo_mp4), duration_sec=60.0)

    def out_of_order_stage1(seg, api_key, model_name, **_kwargs):
        return [
            {"start_sec": 42.0, "end_sec": 48.0, "play_type": "", "formation": "", "hash": "", "phase": "", "stage2_status": "pending", "status": "ai_suggested", "ai_confidence": 0.9},
            {"start_sec": 20.0, "end_sec": 20.8, "play_type": "", "formation": "", "hash": "", "phase": "", "stage2_status": "pending", "status": "ai_suggested", "ai_confidence": 0.9},  # <2.0s -> discarded
            {"start_sec": 10.0, "end_sec": 16.0, "play_type": "", "formation": "", "hash": "", "phase": "", "stage2_status": "pending", "status": "ai_suggested", "ai_confidence": 0.9},
        ]

    seen_order: list[int] = []

    def batch_ok(entries, **_kwargs):
        out = {}
        for p, _ in entries:
            seen_order.append(p["play_number"])
            out[p["id"]] = {
                "play_id": p["id"],
                "play_type": "Run",
                "formation": "Shotgun",
                "phase": "Offense",
                "hash": "M",
                "direction": "Middle",
                "result": "Gain",
                "yards_gained": 5,
                "notes": "Clean",
                "ai_confidence": 0.9,
                "stage2_status": "done",
            }
        return out, []

    job = db.create_analysis_job(g["id"])
    res = run_gemini_analysis_job(
        db,
        settings,
        g["id"],
        job["id"],
        replace_ai=True,
        segment_analyzer=out_of_order_stage1,
        batch_analyzer=batch_ok,
        tracker=PipelineTracker(),
        sleep_fn=lambda _: None,
    )
    assert res["status"] == "completed"
    plays = db.list_plays(g["id"])
    assert len(plays) == 2
    assert [p["play_number"] for p in plays] == [1, 2]
    assert plays[0]["start_sec"] < plays[1]["start_sec"]
    assert plays[0]["start_sec"] == 8.0 and plays[0]["end_sec"] == 19.5  # 10-2, 16+3.5
    assert plays[1]["start_sec"] == 40.0 and plays[1]["end_sec"] == 51.5  # 42-2, 48+3.5
    assert seen_order == [1, 2]


def test_startup_cancels_stale_jobs_and_cancel_persists_to_sqlite(tmp_path: Path, cached_demo_mp4: Path):
    from backend.gemini_analyzer import run_gemini_analysis_job
    from backend.pipeline_status import PipelineTracker

    settings = make_test_settings(tmp_path, gemini_key="fake-key")
    db = Database(settings.db_path)
    g = db.create_game(title="Stale Job Test", video_path=str(cached_demo_mp4), duration_sec=60.0)
    stale = db.create_analysis_job(g["id"], message="Running before restart")
    db.update_analysis_job(stale["id"], status="analyzing", progress_pct=42)

    # 1. Restarting app MUST mark leftover active/queued job as cancelled (never auto-resume)
    app = create_app(settings=settings, seed_demo=False)
    with TestClient(app) as c:
        after = c.get(f"/api/games/{g['id']}/analysis-job").json()
        assert after["status"] == "cancelled"
        assert after["pipeline"]["active"] is False

        # 2. POST /api/pipeline/cancel persists cancelled unconditionally even when tracker is idle
        stale2 = db.create_analysis_job(g["id"], message="Orphaned chunking job")
        db.update_analysis_job(stale2["id"], status="chunking", progress_pct=15)
        r = c.post("/api/pipeline/cancel")
        assert r.status_code == 200
        assert r.json()["state"] == "cancelled"
        assert r.json()["cancelled_db_jobs"] == 1
        assert db.get_analysis_job(stale2["id"])["status"] == "cancelled"

    # 3. Stage 1 honors cancel_check mid-run and exits cleanly as cancelled
    tracker = PipelineTracker()
    tracker.start("gemini_analysis", "Cancel Test", game_id=g["id"], stage="proxying")
    job3 = db.create_analysis_job(g["id"])
    seg_calls = 0

    def cancelling_stage1(seg, api_key, model_name, **_kwargs):
        nonlocal seg_calls
        seg_calls += 1
        tracker.request_cancel()
        return [{"start_sec": 5.0, "end_sec": 11.0, "play_type": "", "formation": "", "hash": "", "phase": "", "stage2_status": "pending", "status": "ai_suggested", "ai_confidence": 0.9}]

    res = run_gemini_analysis_job(
        db,
        settings,
        g["id"],
        job3["id"],
        replace_ai=True,
        segment_analyzer=cancelling_stage1,
        batch_analyzer=lambda *a, **k: (_ for _ in ()).throw(AssertionError("Stage 2 must not run after cancel")),
        tracker=tracker,
        sleep_fn=lambda _: None,
    )
    assert seg_calls == 1
    assert res["status"] == "cancelled"
    assert tracker.snapshot()["state"] == "cancelled"


def test_demo_game_does_not_reappear_after_delete_and_restart(tmp_path: Path):
    settings = make_test_settings(tmp_path)

    # First boot on empty DB seeds the demo game once and sets demo_seeded=1
    app1 = create_app(settings=settings, seed_demo=True)
    with TestClient(app1) as c1:
        games = c1.get("/api/games").json()
        assert len(games) == 1
        demo_id = games[0]["id"]
        assert "Demo Film" in games[0]["title"]
        del_r = c1.delete(f"/api/games/{demo_id}")
        assert del_r.status_code == 200
        assert c1.get("/api/games").json() == []

    # Second boot with 0 games left MUST NOT re-seed the demo game
    app2 = create_app(settings=settings, seed_demo=True)
    with TestClient(app2) as c2:
        assert c2.get("/api/games").json() == []

    # Also: existing DB with a real game (no demo_seeded flag yet) MUST NOT seed the demo game
    settings2 = make_test_settings(tmp_path / "existing")
    db2 = Database(settings2.db_path)
    db2.create_game(title="Warriors Varsity", video_path="")
    app3 = create_app(settings=settings2, seed_demo=True)
    with TestClient(app3) as c3:
        games3 = c3.get("/api/games").json()
        assert len(games3) == 1
        assert games3[0]["title"] == "Warriors Varsity"


def test_long_clip_guard_and_bulk_delete_dead_ball(tmp_path: Path, cached_demo_mp4: Path):
    import json as _json
    from backend.gemini_analyzer import (
        LONG_CLIP_NOTE,
        parse_stage1_segmentation_json,
        run_gemini_analysis_job,
    )
    from backend.pipeline_status import PipelineTracker

    # 1. Raw clip > 22s gets flagged needs_review=1 with merged-plays warning; <= 22s does not
    raw = _json.dumps({
        "plays": [
            {"start_sec": 10.0, "end_sec": 32.0, "confidence": 0.9},   # 22.0s exact -> ok
            {"start_sec": 40.0, "end_sec": 91.5, "confidence": 0.85},  # 51.5s > 22s -> flagged
        ]
    })
    parsed = parse_stage1_segmentation_json(raw, offset_sec=0.0)
    assert len(parsed) == 2
    assert parsed[0]["needs_review"] == 0 and parsed[0]["notes"] == ""
    assert parsed[1]["needs_review"] == 1 and parsed[1]["notes"] == LONG_CLIP_NOTE

    # 2. Long-clip flag survives Stage 2 tagging overwrite, and Stage 2 dead-ball tags get bulk-deleted cleanly
    settings = make_test_settings(tmp_path, gemini_key="fake-key")
    db = Database(settings.db_path)
    app = create_app(settings=settings, seed_demo=False)
    g = db.create_game(title="Long & DeadBall Test", video_path=str(cached_demo_mp4), duration_sec=60.0)

    def stage1_mock(seg, api_key, model_name, **_kwargs):
        return [
            {"start_sec": 2.0, "end_sec": 8.0, "play_type": "", "formation": "", "hash": "", "phase": "", "stage2_status": "pending", "status": "ai_suggested", "ai_confidence": 0.9},
            {"start_sec": 10.0, "end_sec": 36.0, "play_type": "", "formation": "", "hash": "", "phase": "", "stage2_status": "pending", "status": "ai_suggested", "ai_confidence": 0.9},  # 26s raw > 22s
            {"start_sec": 40.0, "end_sec": 46.0, "play_type": "", "formation": "", "hash": "", "phase": "", "stage2_status": "pending", "status": "ai_suggested", "ai_confidence": 0.9},
        ]

    def stage2_mock(entries, **_kwargs):
        out = {}
        for p, _ in entries:
            if p["play_number"] == 1:
                out[p["id"]] = {"play_id": p["id"], "play_type": "Run", "formation": "Shotgun", "phase": "Offense", "hash": "L", "direction": "Left", "result": "Gain", "yards_gained": 0, "notes": "DEAD BALL no snap", "ai_confidence": 0.2, "stage2_status": "dead_ball", "needs_review": 1}
            elif p["play_number"] == 2:
                out[p["id"]] = {"play_id": p["id"], "play_type": "Pass", "formation": "Trips", "phase": "Offense", "hash": "M", "direction": "Right", "result": "Complete", "yards_gained": 14, "notes": "Slant completion", "ai_confidence": 0.92, "stage2_status": "done"}
            else:
                out[p["id"]] = {"play_id": p["id"], "play_type": "Run", "formation": "Pistol", "phase": "Offense", "hash": "R", "direction": "Middle", "result": "Gain", "yards_gained": 5, "notes": "Inside zone", "ai_confidence": 0.91, "stage2_status": "done"}
        return out, []

    job = db.create_analysis_job(g["id"])
    res = run_gemini_analysis_job(
        db,
        settings,
        g["id"],
        job["id"],
        replace_ai=True,
        segment_analyzer=stage1_mock,
        batch_analyzer=stage2_mock,
        tracker=PipelineTracker(),
        sleep_fn=lambda _: None,
    )
    assert res["status"] == "completed"

    with TestClient(app) as c:
        plays = c.get(f"/api/games/{g['id']}/plays").json()
        assert len(plays) == 3
        # Play #2 kept its >22s merged-play flag even after Stage 2 wrote "Slant completion"
        assert plays[1]["needs_review"] is True
        assert LONG_CLIP_NOTE in plays[1]["notes"]
        assert any("22s" in r for r in plays[1]["needs_review_reasons"])

        # Add a confirmed play that happens to mention DEAD BALL — bulk delete must keep it!
        c.post(f"/api/games/{g['id']}/plays", json={"start_sec": 50.0, "end_sec": 55.0, "status": "confirmed", "notes": "DEAD BALL confirmed keep"})

        del_res = c.delete(f"/api/games/{g['id']}/plays/dead-ball")
        assert del_res.status_code == 200
        body = del_res.json()
        assert body["deleted_count"] == 1
        assert body["deleted_ids"] == [plays[0]["id"]]
        remaining = body["plays"]
        assert len(remaining) == 3
        assert [p["play_number"] for p in remaining] == [1, 2, 3]
        assert not Path(plays[0]["clip_path"]).exists()


def test_stage2_visual_check_prompt_high_thinking_and_unknown_flag(tmp_path: Path):
    import json as _json
    from backend.config import DEFAULT_GEMINI_ANALYSIS_THINKING_LEVEL
    from backend.gemini_analyzer import (
        CLIP_ANALYSIS_PROMPT,
        SingleClipPlaySchema,
        build_batch_clip_analysis_prompt,
        parse_batch_clip_analysis_json,
    )

    assert DEFAULT_GEMINI_ANALYSIS_THINKING_LEVEL == "high"

    # Schema orders visual_check BEFORE play_type so Gemini records OL/QB proof first
    schema_fields = list(SingleClipPlaySchema.model_fields.keys())
    assert schema_fields.index("visual_check") < schema_fields.index("play_type")

    batch_prompt = build_batch_clip_analysis_prompt(
        [{"play_id": 10, "reel_start_sec": 0.0, "reel_end_sec": 7.0, "duration_sec": 7.0}]
    )
    for p_txt in (CLIP_ANALYSIS_PROMPT, batch_prompt):
        assert "visual_check" in p_txt
        assert "OL first step" in p_txt
        assert "Unknown" in p_txt
        assert "RPO" in p_txt
        assert "Screen" in p_txt
        assert "Special Teams" in p_txt
        assert 'NEVER default to "Run"' in p_txt
        assert "44 Power" in p_txt

    # Parser accepts RPO, Screen, Special Teams, Unknown (never coerces to Run) and flags Unknown for review
    batch_map = {
        1: {"start_sec": 0.0, "end_sec": 6.0},
        2: {"start_sec": 10.0, "end_sec": 16.0},
        3: {"start_sec": 20.0, "end_sec": 26.0},
        4: {"start_sec": 30.0, "end_sec": 36.0},
    }
    raw = _json.dumps([
        {"play_id": 1, "visual_check": "OL pass set QB blurred no view of ball", "play_type": "Unknown", "formation": "Shotgun", "phase": "Offense", "hash": "M", "direction": "Middle", "result": "Gain", "yards_gained": 2, "notes": "Unclear action", "confidence": 0.4},
        {"play_id": 2, "visual_check": "OL pulls QB meshes then throws slant", "play_type": "RPO", "formation": "Shotgun", "phase": "Offense", "hash": "L", "direction": "Right", "result": "Complete", "yards_gained": 7, "notes": "Quick RPO", "confidence": 0.85},
        {"play_id": 3, "visual_check": "RB catches behind LOS OL releases", "play_type": "Screen", "formation": "Shotgun", "phase": "Offense", "hash": "R", "direction": "Left", "result": "Gain", "yards_gained": 9, "notes": "RB screen left", "confidence": 0.88},
        {"play_id": 4, "visual_check": "Kicking formation live kick return", "play_type": "Special Teams", "formation": "Special", "phase": "Special Teams", "hash": "M", "direction": "Middle", "result": "Gain", "yards_gained": 15, "notes": "Live return", "confidence": 0.9},
    ])
    mapped, missing = parse_batch_clip_analysis_json(raw, batch_map)
    assert not missing
    assert mapped[1]["play_type"] == "Unknown"
    assert mapped[1]["needs_review"] == 1
    assert mapped[2]["play_type"] == "RPO"
    assert mapped[3]["play_type"] == "Screen"
    assert mapped[4]["play_type"] == "Special Teams"

    # API _compute_needs_review surfaces Unknown play_type cleanly
    settings = make_test_settings(tmp_path)
    db = Database(settings.db_path)
    app = create_app(settings=settings, seed_demo=False)
    g = db.create_game(title="Unknown Test", video_path="")
    db.create_play(g["id"], {"start_sec": 1.0, "end_sec": 7.0, "play_type": "Unknown", "status": "ai_suggested", "needs_review": 1, "ai_confidence": 0.9})
    with TestClient(app) as c:
        plays = c.get(f"/api/games/{g['id']}/plays?needs_review=true").json()
        assert len(plays) == 1
        assert any("Unknown play_type" in r for r in plays[0]["needs_review_reasons"])


def test_stage2_unit_jersey_colors_and_visual_dd_guardrails(tmp_path: Path, cached_demo_mp4: Path):
    import json as _json
    from backend.config import DEFAULT_GEMINI_ANALYSIS_THINKING_LEVEL
    from backend.gemini_analyzer import (
        CLIP_ANALYSIS_PROMPT,
        SingleClipPlaySchema,
        build_batch_clip_analysis_prompt,
        build_clip_analysis_prompt,
        normalize_play_record,
        parse_batch_clip_analysis_json,
        run_gemini_analysis_job,
    )
    from backend.pipeline_status import PipelineTracker

    assert DEFAULT_GEMINI_ANALYSIS_THINKING_LEVEL == "high"

    # 1. Schema places jersey_check right before phase so Gemini inspects jersey colors first
    schema_fields = list(SingleClipPlaySchema.model_fields.keys())
    assert schema_fields.index("jersey_check") < schema_fields.index("phase")

    # 2. Both single-clip and batch prompts inject active role (Home/Away) team + opponent jersey colors at the top
    team_profile = {
        "team_name": "Warriors",
        "home_jersey_color": "Royal Blue",
        "away_jersey_color": "White",
        "helmet_pants_notes": "Gold helmets",
    }
    away_ctx = {"home_away": "Away", "opponent": "Tigers", "opponent_jersey_color": "Black"}
    home_ctx = {"home_away": "Home", "opponent": "Tigers", "opponent_jersey_color": "Red"}
    manifest = [{"play_id": 10, "reel_start_sec": 0.0, "reel_end_sec": 7.0, "duration_sec": 7.0}]

    away_batch = build_batch_clip_analysis_prompt(manifest, team_profile=team_profile, game_context=away_ctx)
    away_single = build_clip_analysis_prompt(team_profile=team_profile, game_context=away_ctx)
    home_batch = build_batch_clip_analysis_prompt(manifest, team_profile=team_profile, game_context=home_ctx)

    for p_txt in (away_batch, away_single):
        top = p_txt[:1500]
        assert "Warriors jersey color (US): White" in top
        assert "Tigers jersey color (OPPONENT): Black" in top
        assert "Gold helmets" in top
        assert "jersey_check" in p_txt
        assert 'NEVER default to "Offense"' in p_txt
        assert "down box" in p_txt.lower()
        assert "flip-card" in p_txt.lower()
        assert "orange chain sticks" in p_txt.lower()

    assert "Warriors jersey color (US): Royal Blue" in home_batch[:1500]
    assert "Tigers jersey color (OPPONENT): Red" in home_batch[:1500]
    assert "flip-card" in CLIP_ANALYSIS_PROMPT.lower()

    # 3. normalize_play_record accepts phase/side_of_ball/unit, defaults unclear unit to Unknown,
    #    and clears down/distance whenever ai_dd_confidence == "none"
    p_missing = normalize_play_record({"start_sec": 1, "end_sec": 6, "down": 3, "distance": 7, "ai_dd_confidence": "none"})
    assert p_missing is not None
    assert p_missing["phase"] == "Unknown"
    assert p_missing["ai_down"] is None and p_missing["ai_distance"] is None
    assert p_missing["down"] is None and p_missing["distance"] is None

    assert normalize_play_record({"start_sec": 1, "end_sec": 6, "side_of_ball": "Defense"})["phase"] == "Defense"
    assert normalize_play_record({"start_sec": 1, "end_sec": 6, "unit": "Special Teams"})["phase"] == "Special Teams"

    batch_map = {1: {"start_sec": 0, "end_sec": 6}, 2: {"start_sec": 10, "end_sec": 16}}
    raw = _json.dumps([
        {
            "play_id": 1,
            "jersey_check": "Too dark to tell jerseys apart at snap",
            "phase": "Unknown",
            "ai_down": 2,
            "ai_distance": 5,
            "ai_dd_confidence": "none",
            "down": 2,
            "distance": 5,
            "visual_check": "OL fires forward RB dives middle",
            "play_type": "Run",
            "confidence": 0.85,
        },
        {
            "play_id": 2,
            "jersey_check": "Black opponent jerseys lined up with center QB",
            "phase": "Defense",
            "ai_down": 3,
            "ai_distance": 4,
            "ai_dd_confidence": "high",
            "down": 3,
            "distance": 4,
            "visual_check": "OL pass set QB drops and throws slant",
            "play_type": "Pass",
            "result": "Complete",
            "yards_gained": 8,
            "confidence": 0.92,
        },
    ])
    mapped, missing = parse_batch_clip_analysis_json(raw, batch_map)
    assert not missing
    assert mapped[1]["phase"] == "Unknown" and mapped[1]["needs_review"] == 1
    assert mapped[1]["down"] is None and mapped[1]["distance"] is None
    assert mapped[2]["phase"] == "Defense"
    assert mapped[2]["down"] == 3 and mapped[2]["distance"] == 4

    # 4. End-to-end Stage 2 SQLite write persists phase (Defense/Unknown/Offense) and does not wipe dd_locked coach D&D
    settings = make_test_settings(tmp_path, gemini_key="fake-key")
    db = Database(settings.db_path)
    db.save_team_profile(team_profile)
    app = create_app(settings=settings, seed_demo=False)
    g = db.create_game(
        title="Unit & DD Test",
        video_path=str(cached_demo_mp4),
        duration_sec=60.0,
        home_away="Away",
        opponent="Tigers",
        opponent_jersey_color="Black",
    )

    def stage1_mock(seg, api_key, model_name, **_kwargs):
        return [
            {"start_sec": 2.0, "end_sec": 8.0, "play_type": "", "formation": "", "hash": "", "phase": "", "stage2_status": "pending", "status": "ai_suggested", "ai_confidence": 0.9},
            {"start_sec": 12.0, "end_sec": 18.0, "play_type": "", "formation": "", "hash": "", "phase": "", "stage2_status": "pending", "status": "ai_suggested", "ai_confidence": 0.9},
            {"start_sec": 22.0, "end_sec": 28.0, "play_type": "", "formation": "", "hash": "", "phase": "", "stage2_status": "pending", "status": "ai_suggested", "ai_confidence": 0.9},
        ]

    seen_game_ctx: list[dict] = []

    def stage2_mock(entries, **kwargs):
        seen_game_ctx.append(kwargs.get("game_context") or {})
        out = {}
        for p, _ in entries:
            if p["play_number"] == 1:
                # Lock coach D&D right before Stage 2 returns null D&D to verify preservation
                db.update_play(p["id"], {"down": 2, "distance": 7, "dd_locked": 1})
                out[p["id"]] = {
                    "play_id": p["id"], "phase": "Defense", "play_type": "Pass", "formation": "Shotgun",
                    "down": None, "distance": None, "ai_down": None, "ai_distance": None, "ai_dd_confidence": "none",
                    "hash": "L", "direction": "Right", "result": "Complete", "yards_gained": 9,
                    "notes": "Opponent pass completion", "ai_confidence": 0.9, "stage2_status": "done",
                }
            elif p["play_number"] == 2:
                out[p["id"]] = {
                    "play_id": p["id"], "phase": "Unknown", "play_type": "Run", "formation": "Pistol",
                    "down": None, "distance": None, "ai_down": None, "ai_distance": None, "ai_dd_confidence": "none",
                    "hash": "M", "direction": "Middle", "result": "Gain", "yards_gained": 4,
                    "notes": "Jersey colors unclear", "ai_confidence": 0.85,
                }
            else:
                out[p["id"]] = {
                    "play_id": p["id"], "phase": "Offense", "play_type": "Run", "formation": "Shotgun",
                    "down": 3, "distance": 2, "ai_down": 3, "ai_distance": 2, "ai_dd_confidence": "high",
                    "hash": "R", "direction": "Left", "result": "Gain", "yards_gained": 5,
                    "notes": "Clear sideline 3rd down", "ai_confidence": 0.92, "stage2_status": "done",
                }
        return out, []

    job = db.create_analysis_job(g["id"])
    res = run_gemini_analysis_job(
        db,
        settings,
        g["id"],
        job["id"],
        replace_ai=True,
        segment_analyzer=stage1_mock,
        batch_analyzer=stage2_mock,
        tracker=PipelineTracker(),
        sleep_fn=lambda _: None,
    )
    assert res["status"] == "completed"
    assert seen_game_ctx and seen_game_ctx[0]["opponent_jersey_color"] == "Black"

    with TestClient(app) as c:
        all_plays = c.get(f"/api/games/{g['id']}/plays").json()
        assert [p["phase"] for p in all_plays] == ["Defense", "Unknown", "Offense"]
        # Play 1 kept coach-locked D&D (2 & 7) when Stage 2 returned null
        assert all_plays[0]["down"] == 2 and all_plays[0]["distance"] == 7
        assert all_plays[0]["ai_down"] is None and all_plays[0]["ai_dd_confidence"] == "none"
        # Play 2 (Unknown phase) stayed NULL D&D and surfaced in Needs Review
        assert all_plays[1]["down"] is None and all_plays[1]["distance"] is None
        nr = c.get(f"/api/games/{g['id']}/plays?needs_review=true").json()
        assert any(p["id"] == all_plays[1]["id"] and any("Unknown unit" in r for r in p["needs_review_reasons"]) for p in nr)
        # Play 3 persisted legible sideline D&D (3 & 2)
        assert all_plays[2]["down"] == 3 and all_plays[2]["distance"] == 2


def test_agentic_video_processing_toggle_trial_cap_and_token_logging(
    tmp_path: Path, cached_demo_mp4: Path, monkeypatch, caplog
):
    import json as _json
    import logging
    import types as _types
    from backend.config import DEFAULT_MAX_TRIAL_SECONDS, DEFAULT_VIDEO_PROCESSING_MODE
    from backend.gemini_analyzer import (
        SegmentationResponseSchema,
        analyze_clip_batch_with_gemini,
        build_interactions_request_kwargs,
        build_interactions_video_input,
        normalize_video_processing_mode,
        run_gemini_analysis_job,
        segment_video_with_gemini,
    )
    from backend.pipeline_status import PipelineTracker
    from backend.video import ProxySegment, create_proxy_segments, probe_video

    # 1. Defaults & safe normalization
    assert DEFAULT_VIDEO_PROCESSING_MODE == "static"
    assert DEFAULT_MAX_TRIAL_SECONDS == 0
    assert normalize_video_processing_mode(None) == "static"
    assert normalize_video_processing_mode("bogus") == "static"
    assert normalize_video_processing_mode("AGENTIC") == "agentic"
    assert normalize_video_processing_mode("Auto") == "auto"

    # 2. Exact video input shape (no content_layers) & Gemini 3.x request kwargs (no deprecated sampling params)
    v_in = build_interactions_video_input(
        uri="https://generativelanguage.googleapis.com/v1beta/files/abc123",
        mime_type="video/mp4",
        processing_mode="agentic",
    )
    assert v_in == {
        "type": "video",
        "uri": "https://generativelanguage.googleapis.com/v1beta/files/abc123",
        "mime_type": "video/mp4",
        "processing": "agentic",
    }
    assert "content_layers" not in v_in

    req = build_interactions_request_kwargs(
        "models/gemini-3.8-flash",
        [v_in, {"type": "text", "text": "Detect plays"}],
        thinking_level="medium",
        response_schema=SegmentationResponseSchema,
        timeout_sec=90,
    )
    assert req["model"] == "gemini-3.8-flash"
    assert req["generation_config"]["thinking_level"] == "medium"
    assert "thinking_budget" not in req["generation_config"]
    for forbidden in ("temperature", "top_p", "top_k", "frequency_penalty", "presence_penalty", "candidate_count"):
        assert forbidden not in req
        assert forbidden not in req["generation_config"]
    assert req["response_format"]["mime_type"] == "application/json"

    # 3. Route Stage 1 & Stage 2 through client.interactions.create in agentic/auto mode and log total_tokens
    recorded_calls: list[dict] = []
    deleted_remotes: list[str] = []

    class _FakeUsage:
        def __init__(self, total, inp, out, thought):
            self.total_tokens = total
            self.total_input_tokens = inp
            self.total_output_tokens = out
            self.total_thought_tokens = thought

    class _FakeInteraction:
        def __init__(self, text, total_tokens):
            self.output_text = text
            self.usage = _FakeUsage(total_tokens, total_tokens - 50, 40, 10)

    class _FakeInteractionsClient:
        def create(self, **kwargs):
            recorded_calls.append(kwargs)
            if len(recorded_calls) == 1:
                return _FakeInteraction(_json.dumps({"plays": [{"start_sec": 3.0, "end_sec": 9.0, "confidence": 0.9}]}), 4200)
            return _FakeInteraction(
                _json.dumps([{
                    "play_id": 101, "quarter": "1", "jersey_check": "White jerseys on center QB",
                    "phase": "Offense", "ai_down": None, "ai_distance": None, "ai_dd_confidence": "none",
                    "down": None, "distance": None, "hash": "M", "field_zone": "Own Half",
                    "visual_check": "OL pass set QB drops throws slant", "play_type": "Pass",
                    "formation": "Shotgun", "formation_source": "generic", "concept": "", "concept_source": "generic",
                    "direction": "Right", "result": "Complete", "yards_gained": 8, "jersey_number": "12",
                    "notes": "Quick slant completion", "confidence": 0.9, "is_dead_ball": False,
                }]),
                6800,
            )

    class _FakeGenaiClient:
        def __init__(self, api_key, http_options=None):
            self.interactions = _FakeInteractionsClient()
            self.models = None

    import google.genai as _genai
    monkeypatch.setattr(_genai, "Client", _FakeGenaiClient)

    seg = ProxySegment(
        index=0,
        path=cached_demo_mp4,
        start_offset_sec=0.0,
        end_offset_sec=20.0,
        size_bytes=cached_demo_mp4.stat().st_size,
    )
    s1_usage: dict = {}
    with caplog.at_level(logging.INFO, logger="backend.gemini_analyzer"):
        s1_plays = segment_video_with_gemini(
            seg,
            api_key="fake-key",
            model_name="models/gemini-3.8-flash",
            thinking_level="medium",
            video_processing_mode="agentic",
            uploader=lambda p, **kw: {"name": "files/seg0", "uri": "https://files.local/seg0"},
            waiter=lambda n, **kw: {"name": n, "uri": "https://files.local/seg0", "state": "ACTIVE"},
            remote_deleter=lambda n, **kw: deleted_remotes.append(n),
            usage_out=s1_usage,
        )
    assert len(s1_plays) == 1
    assert s1_usage["total_tokens"] == 4200
    assert recorded_calls[0]["input"][0] == {
        "type": "video",
        "uri": "https://files.local/seg0",
        "mime_type": "video/mp4",
        "processing": "agentic",
    }
    assert "content_layers" not in recorded_calls[0]["input"][0]
    assert "files/seg0" in deleted_remotes
    assert "total_tokens=4200" in caplog.text

    s2_usage: dict = {}
    with caplog.at_level(logging.INFO, logger="backend.gemini_analyzer"):
        mapped, missing = analyze_clip_batch_with_gemini(
            [({"id": 101, "start_sec": 1.0, "end_sec": 7.0}, cached_demo_mp4)],
            api_key="fake-key",
            model_name="models/gemini-3.8-flash",
            temp_dir=tmp_path,
            batch_index=1,
            thinking_level="high",
            video_processing_mode="auto",
            uploader=lambda p, **kw: {"name": "files/batch1", "uri": "https://files.local/batch1"},
            waiter=lambda n, **kw: {"name": n, "uri": "https://files.local/batch1", "state": "ACTIVE"},
            remote_deleter=lambda n, **kw: deleted_remotes.append(n),
            usage_out=s2_usage,
        )
    assert not missing and mapped[101]["play_type"] == "Pass"
    assert s2_usage["total_tokens"] == 6800
    vid_idx = next(i for i, x in enumerate(recorded_calls[1]["input"]) if x.get("type") == "video")
    vid_item = recorded_calls[1]["input"][vid_idx]
    assert vid_idx > 0
    assert "=== CLIP 1 (play_id=101" in recorded_calls[1]["input"][vid_idx - 1]["text"]
    assert vid_item["processing"] == "auto"
    assert vid_item["uri"] == "https://files.local/batch1"
    assert "content_layers" not in vid_item
    assert "files/batch1" in deleted_remotes
    assert "total_tokens=6800" in caplog.text

    # 4. MAX_TRIAL_SECONDS caps create_proxy_segments strictly to first N seconds
    full_meta = probe_video(cached_demo_mp4)
    trial_cap = max(5.0, min(10.0, full_meta.duration_sec / 2.0))
    trial_segs = create_proxy_segments(
        source_video=cached_demo_mp4,
        output_dir=tmp_path / "trial_proxies",
        segment_seconds=5,
        overlap_seconds=1,
        height=360,
        fps=2,
        video_bitrate="300k",
        max_duration_sec=trial_cap,
    )
    assert trial_segs
    assert max(s.end_offset_sec for s in trial_segs) <= trial_cap + 0.05

    # 5. End-to-end job aggregates Stage 1 + Stage 2 total_tokens and isolates trial proxy cache dir
    settings = make_test_settings(tmp_path, gemini_key="fake-key")
    db = Database(settings.db_path)
    g = db.create_game(title="AB Trial Game", video_path=str(cached_demo_mp4), duration_sec=full_meta.duration_sec)
    seen_modes: list[str] = []

    def s1_stub(segment, api_key, model_name, video_processing_mode="static", usage_out=None, **_kw):
        seen_modes.append(f"s1:{video_processing_mode}")
        if usage_out is not None:
            usage_out["total_tokens"] = 1500
        return [{"start_sec": 1.0, "end_sec": 6.0, "play_type": "", "formation": "", "hash": "", "phase": "", "stage2_status": "pending", "status": "ai_suggested", "ai_confidence": 0.9}]

    def s2_stub(entries, video_processing_mode="static", usage_out=None, **_kw):
        seen_modes.append(f"s2:{video_processing_mode}")
        if usage_out is not None:
            usage_out["total_tokens"] = 2500
        p, _ = entries[0]
        return ({p["id"]: {"play_id": p["id"], "phase": "Offense", "play_type": "Run", "formation": "Shotgun", "hash": "M", "direction": "Left", "result": "Gain", "yards_gained": 4, "notes": "Inside zone", "ai_confidence": 0.9, "stage2_status": "done"}}, [])

    job = db.create_analysis_job(g["id"])
    res = run_gemini_analysis_job(
        db,
        settings,
        g["id"],
        job["id"],
        segment_seconds=10,
        video_processing_mode="agentic",
        max_trial_seconds=int(trial_cap),
        segment_analyzer=s1_stub,
        batch_analyzer=s2_stub,
        tracker=PipelineTracker(),
        sleep_fn=lambda _: None,
    )
    assert res["status"] == "completed"
    assert "s1:agentic" in seen_modes and "s2:agentic" in seen_modes
    assert "processing=agentic" in res["message"]
    assert "total_tokens=4000" in res["message"]
    assert f"trial={int(trial_cap)}s" in res["message"]

    # 6. API health / settings / analyze endpoint validation and persistence
    app = create_app(settings=settings, seed_demo=False)
    with TestClient(app) as c:
        h = c.get("/api/health").json()
        assert h["video_processing_mode"] == "static"
        assert h["max_trial_seconds"] == 0

        assert c.post("/api/settings", json={"video_processing_mode": "invalid"}).status_code == 400
        saved = c.post("/api/settings", json={"video_processing_mode": "agentic", "max_trial_seconds": 600})
        assert saved.status_code == 200
        assert saved.json()["video_processing_mode"] == "agentic"
        assert saved.json()["max_trial_seconds"] == 600
        assert c.post(f"/api/games/{g['id']}/analyze?video_processing_mode=bad").status_code == 400

        # Reset temp .env value cleanly so subsequent tests see default
        c.post("/api/settings", json={"video_processing_mode": "static", "max_trial_seconds": 0})


def test_local_stage1_config_synthetic_detection_cache_and_e2e(
    tmp_path: Path, cached_demo_mp4: Path, monkeypatch
):
    import json as _json
    import os as _os
    import numpy as np
    from backend.config import (
        DEFAULT_LOCAL_STAGE1_HWACCEL,
        DEFAULT_LOCAL_STAGE1_WORKERS,
        DEFAULT_STAGE1_DETECTOR,
        get_settings,
    )
    from backend.gemini_analyzer import (
        parse_batch_clip_analysis_json,
        resolve_two_stage_gemini_config,
        run_gemini_analysis_job,
    )
    from backend.local_stage1 import (
        AUDIO_WINDOW_SEC,
        CACHE_FILENAME,
        detect_plays_from_curves,
        run_local_stage1_detection,
        stitch_segment_curves,
    )
    from backend.pipeline_status import PipelineTracker
    from backend.video import ProxySegment

    # 1. Config defaults & validation (STAGE1_DETECTOR, LOCAL_STAGE1_WORKERS, LOCAL_STAGE1_HWACCEL)
    assert DEFAULT_STAGE1_DETECTOR == "gemini"
    assert DEFAULT_LOCAL_STAGE1_WORKERS == 4
    assert DEFAULT_LOCAL_STAGE1_HWACCEL == "none"

    monkeypatch.setenv("STAGE1_DETECTOR", "bogus")
    monkeypatch.setenv("LOCAL_STAGE1_WORKERS", "9999")
    monkeypatch.setenv("LOCAL_STAGE1_HWACCEL", "cuda_invalid")
    s_bad = get_settings()
    assert s_bad.stage1_detector == "gemini"
    assert s_bad.local_stage1_workers == max(1, _os.cpu_count() or 1)
    assert s_bad.local_stage1_hwaccel == "none"

    monkeypatch.setenv("STAGE1_DETECTOR", "local")
    monkeypatch.setenv("LOCAL_STAGE1_WORKERS", "2")
    monkeypatch.setenv("LOCAL_STAGE1_HWACCEL", "qsv")
    s_ok = get_settings()
    assert s_ok.stage1_detector == "local"
    assert s_ok.local_stage1_workers == min(2, max(1, _os.cpu_count() or 1))
    assert s_ok.local_stage1_hwaccel == "qsv"

    # Reset env vars before creating test settings
    for k in ("STAGE1_DETECTOR", "LOCAL_STAGE1_WORKERS", "LOCAL_STAGE1_HWACCEL"):
        monkeypatch.delenv(k, raising=False)

    test_settings = make_test_settings(tmp_path, gemini_key="fake-key")
    gcfg = resolve_two_stage_gemini_config(test_settings)
    assert gcfg["stage1_detector"] == "gemini"
    assert gcfg["local_stage1_hwaccel"] == "none"

    # 2. Synthetic stitched timeline matching 1:1 test_local_snaps.py (5fps diffs) & test_local_set_snap.py (1s mean/mean ratios)
    #    - Play A (t=20..28): quiet SET (base=2.0 <= 3.5) -> burst (6.5 >= max(3.8, 2.0*1.45)) + whistle at 28s (>= 2.0)
    #    - Play B (t=118..126): crosses the 120s segment boundary with whistle at 126s
    #    - Huddle false positive (t=150..170): sustained high motion (base=5.0 > 3.5, no preceding quiet SET)
    #    - Play C (t=195..223): long 28s un-whistled play (motion-calm walk with 35s cap, NOT cut at 18s!)
    fps = 5
    total_dur = 260
    full_diffs = np.full(total_dur * fps, 2.0, dtype=np.float32)
    full_ratios = np.full(total_dur, 0.8, dtype=np.float32)

    # Play A: burst 20..27, whistle at 28s
    full_diffs[20 * fps : 28 * fps] = 6.5
    full_ratios[28] = 3.2

    # Play B crossing 120s segment boundary: burst 118..125, whistle at 126s
    full_diffs[118 * fps : 126 * fps] = 6.2
    full_ratios[126] = 2.9

    # Huddle false positive: gradual walk-in (3.6 > 3.5, below 3.8 burst floor!) then milling at 5.0
    full_diffs[146 * fps : 150 * fps] = 3.6
    full_diffs[150 * fps : 170 * fps] = 5.0

    # Play C: long 28s un-whistled play: burst 195..223, calm at 223..230
    full_diffs[195 * fps : 223 * fps] = 5.8
    full_diffs[223 * fps : 230 * fps] = 1.8

    seg0 = ProxySegment(index=0, path=tmp_path / "proxy_seg_000.mp4", start_offset_sec=0.0, end_offset_sec=135.0, size_bytes=1234)
    seg1 = ProxySegment(index=1, path=tmp_path / "proxy_seg_001.mp4", start_offset_sec=120.0, end_offset_sec=260.0, size_bytes=5678)
    seg0.path.write_bytes(b"seg0")
    seg1.path.write_bytes(b"seg1")

    def _m_slice(path: Path, hwaccel: str = "none"):
        if path.name == "proxy_seg_000.mp4":
            return full_diffs[0 : 135 * fps].copy()
        return full_diffs[120 * fps : 260 * fps].copy()

    def _w_slice(path: Path):
        if path.name == "proxy_seg_000.mp4":
            return full_ratios[0:135].copy()
        return full_ratios[120:260].copy()

    extract_calls: list[str] = []

    def _tracked_m(path: Path, hwaccel: str = "none"):
        extract_calls.append(path.name)
        return _m_slice(path, hwaccel=hwaccel)

    cache_dir = tmp_path / "proxy_cache_trial260s"
    progress_events: list[tuple[int, int, str]] = []
    plays, stats = run_local_stage1_detection(
        [seg0, seg1],
        cache_dir=cache_dir,
        workers=2,
        hwaccel="none",
        progress_cb=lambda done_n, total_n, name, _el: progress_events.append((done_n, total_n, name)),
        motion_extractor=_tracked_m,
        whistle_extractor=_w_slice,
    )
    assert stats["cache_hit"] is False
    assert stats["cache_schema_version"] == 2
    assert stats["legacy_quirk_mode"] is False
    assert CACHE_FILENAME == "local_stage1_curves_v2.npz"
    assert (cache_dir / CACHE_FILENAME).is_file()
    assert len(extract_calls) == 2
    assert sorted(done for done, _tot, _nm in progress_events) == [1, 2]
    assert all(tot == 2 for _done, tot, _nm in progress_events)

    # Default mode fixes the 1.25x step-clock drift (step_frames=2 at fps=5 -> step_sec=0.4s)!
    assert len(plays) == 3, f"Expected 3 plays (no huddle FP), got {plays}"
    p_a, p_b, p_c = plays
    # Play A (burst at t=20s, whistle at 28s): start_sec near 18s (NOT 23s!), end_sec == 31.0
    assert p_a["detector"] == "local" and p_a["whistle_detected"] is True
    assert p_a["whistle_sec"] == 28.0
    assert 17.0 <= p_a["start_sec"] <= 19.0
    assert p_a["end_sec"] == 31.0
    # Play B (burst at t=118s across 120s boundary, whistle at 126s): caught cleanly with whistle!
    assert p_b["whistle_detected"] is True
    assert p_b["whistle_sec"] == 126.0
    assert 115.0 <= p_b["start_sec"] <= 117.0
    assert p_b["end_sec"] == 129.0
    # Play C (long 28s un-whistled play 195..223): NOT clipped at 18s and NOT drifted to 241s!
    assert p_c["whistle_detected"] is False
    assert 192.0 <= p_c["start_sec"] <= 194.5
    assert (p_c["end_sec"] - p_c["start_sec"]) >= 28.0
    assert p_c["end_sec"] <= 230.0

    # Explicit legacy_quirk_mode=True still matches test_local_set_snap.detect_set_snap bit-for-bit
    import test_local_set_snap
    expected_legacy = test_local_set_snap.detect_set_snap(full_diffs, full_ratios, fps=fps)
    legacy_plays = detect_plays_from_curves(full_diffs, full_ratios, fps=fps, legacy_quirk_mode=True)
    assert [(p["start_sec"], p["end_sec"], int(p["whistle_sec"]) if p["whistle_sec"] is not None else None) for p in legacy_plays] == [
        (s, e, w) for s, e, w, _b, _c in expected_legacy
    ]

    # Cache hit skips extraction entirely!
    extract_calls.clear()
    plays_cached, stats_cached = run_local_stage1_detection(
        [seg0, seg1],
        cache_dir=cache_dir,
        workers=2,
        hwaccel="none",
        motion_extractor=_tracked_m,
        whistle_extractor=_w_slice,
    )
    assert stats_cached["cache_hit"] is True
    assert extract_calls == []
    assert len(plays_cached) == 3

    # Verify stitch_segment_curves accepts ProxySegment AND dict metadata, and stitch_segment_paths accepts raw tuples/dicts
    from backend.local_stage1 import stitch_segment_paths
    m_st, w_st, dur_st = stitch_segment_curves(
        [(seg0, _m_slice(seg0.path), _w_slice(seg0.path)), (seg1, _m_slice(seg1.path), _w_slice(seg1.path))]
    )
    assert dur_st == 260.0
    assert w_st[126] >= 2.9
    assert len(detect_plays_from_curves(m_st, w_st, dur_st)) == 3

    m_dict, w_dict, dur_dict = stitch_segment_curves(
        [
            ({"start_offset_sec": 0.0, "end_offset_sec": 135.0}, _m_slice(seg0.path), _w_slice(seg0.path)),
            ({"start_offset_sec": 120.0, "duration_sec": 140.0}, _m_slice(seg1.path), _w_slice(seg1.path)),
        ]
    )
    assert dur_dict == 260.0 and w_dict[126] >= 2.9 and np.array_equal(m_st, m_dict)

    m_sp, w_sp, dur_sp = stitch_segment_paths(
        [(seg0.path, 0.0, 135.0), {"path": seg1.path, "start_offset_sec": 120.0, "end_offset_sec": 260.0}],
        motion_extractor=_m_slice,
        whistle_extractor=_w_slice,
    )
    assert dur_sp == 260.0 and w_sp[126] >= 2.9 and np.array_equal(m_st, m_sp)

    # 3. End-to-end Stage 1 local -> Stage 2 Gemini flow (is_real_play=False dead ball + snap_in/whistle_out tightening)
    batch_raw = _json.dumps([
        {
            "play_id": 1,
            "is_real_play": False,
            "is_dead_ball": False,
            "phase": "Unknown",
            "play_type": "Unknown",
            "notes": "Huddle break no snap",
            "confidence": 0.4,
        },
        {
            "play_id": 2,
            "is_real_play": True,
            "snap_in_sec": 2.0,
            "whistle_out_sec": 8.0,
            "phase": "Offense",
            "play_type": "Pass",
            "formation": "Shotgun",
            "result": "Complete",
            "yards_gained": 9,
            "notes": "Out route",
            "confidence": 0.9,
        },
    ])
    parsed_b, missing_b = parse_batch_clip_analysis_json(
        batch_raw,
        {1: {"start_sec": 10.0, "end_sec": 22.0}, 2: {"start_sec": 30.0, "end_sec": 44.0}},
    )
    assert not missing_b
    assert parsed_b[1]["stage2_status"] == "dead_ball" and parsed_b[1]["needs_review"] == 1
    assert parsed_b[2]["start_sec"] == 32.0 and parsed_b[2]["end_sec"] == 38.0
    assert parsed_b[2]["_tightened_bounds"] is True

    db = Database(test_settings.db_path)
    g = db.create_game(title="Local Stage 1 E2E", video_path=str(cached_demo_mp4), duration_sec=60.0)
    seen_local_calls: list[int] = []

    def _local_stub(segments, cache_dir, workers=4, hwaccel="none", cancel_check=None):
        seen_local_calls.append(len(segments))
        return (
            [
                {
                    "start_sec": 2.0, "end_sec": 14.0, "quarter": "1", "phase": "", "hash": "",
                    "play_type": "", "formation": "", "notes": "[LOCAL Stage 1: motion]",
                    "status": "ai_suggested", "stage2_status": "pending", "needs_review": 0,
                    "ai_confidence": 0.62, "whistle_detected": False, "whistle_sec": None, "detector": "local",
                },
                {
                    "start_sec": 20.0, "end_sec": 34.0, "quarter": "1", "phase": "", "hash": "",
                    "play_type": "", "formation": "", "notes": "[LOCAL Stage 1: whistle]",
                    "status": "ai_suggested", "stage2_status": "pending", "needs_review": 0,
                    "ai_confidence": 0.85, "whistle_detected": True, "whistle_sec": 31.0, "detector": "local",
                },
            ],
            {
                "detector": "local", "cache_hit": False, "elapsed_sec": 0.42,
                "candidate_count": 2, "whistle_trimmed_count": 1, "motion_fallback_count": 1,
            },
        )

    def _s2_stub(entries, **_kw):
        out = {}
        for p, _ in entries:
            if p["play_number"] == 1:
                out[p["id"]] = {
                    "play_id": p["id"], "phase": "Unknown", "play_type": "Unknown", "formation": "Shotgun",
                    "hash": "M", "direction": "Middle", "result": "Gain", "yards_gained": 0,
                    "notes": "Huddle break", "is_real_play": False, "ai_confidence": 0.4,
                }
            else:
                out[p["id"]] = {
                    "play_id": p["id"], "start_sec": 22.0, "end_sec": 31.0, "_tightened_bounds": True,
                    "phase": "Offense", "play_type": "Pass", "formation": "Trips",
                    "hash": "L", "direction": "Right", "result": "Complete", "yards_gained": 12,
                    "notes": "Clean curl", "stage2_status": "done", "ai_confidence": 0.92,
                }
        return out, []

    job = db.create_analysis_job(g["id"])
    res = run_gemini_analysis_job(
        db,
        test_settings,
        g["id"],
        job["id"],
        stage1_detector="local",
        local_detector_fn=_local_stub,
        batch_analyzer=_s2_stub,
        tracker=PipelineTracker(),
        sleep_fn=lambda _: None,
    )
    assert res["status"] == "completed"
    assert seen_local_calls
    assert "Stage 1: local" in res["message"]
    assert "whistle=1, motion=1" in res["message"]

    saved_plays = db.list_plays(g["id"])
    assert len(saved_plays) == 2
    # Local Stage 1 was NOT double-padded, play 1 was flagged dead_ball via is_real_play=False,
    # and play 2 was tightened strictly inside [20.0, 34.0] -> [22.0, 31.0]!
    assert saved_plays[0]["stage2_status"] == "dead_ball" and saved_plays[0]["needs_review"] == 1
    assert saved_plays[0]["start_sec"] == 2.0 and saved_plays[0]["end_sec"] == 14.0
    assert saved_plays[1]["stage2_status"] == "done" and saved_plays[1]["phase"] == "Offense"
    assert saved_plays[1]["start_sec"] == 22.0 and saved_plays[1]["end_sec"] == 31.0


def test_agentic_stage2_batch_size_and_timeouts(tmp_path: Path, cached_demo_mp4: Path, monkeypatch):
    import json as _json
    from backend.config import (
        DEFAULT_AGENTIC_STAGE2_BATCH_SIZE,
        DEFAULT_GEMINI_ANALYSIS_THINKING_LEVEL,
        DEFAULT_STAGE2_BATCH_SIZE,
        get_settings,
    )
    from backend.gemini_analyzer import (
        STAGE2_AGENTIC_BATCH_TIMEOUT_SEC,
        STAGE2_AGENTIC_GENERATE_TIMEOUT_SEC,
        STAGE2_BATCH_TIMEOUT_SEC,
        _run_stage2_analysis_entries,
        analyze_clip_batch_with_gemini,
        resolve_two_stage_gemini_config,
        run_gemini_analysis_job,
    )
    from backend.pipeline_status import PipelineTracker
    import backend.gemini_analyzer as ga

    # 1. Defaults preserve thinking_level=high, static batch=3, agentic batch=1, and 240s/300s timeouts
    assert DEFAULT_STAGE2_BATCH_SIZE == 3
    assert DEFAULT_AGENTIC_STAGE2_BATCH_SIZE == 1
    assert DEFAULT_GEMINI_ANALYSIS_THINKING_LEVEL == "high"
    assert STAGE2_AGENTIC_GENERATE_TIMEOUT_SEC == 240
    assert STAGE2_AGENTIC_BATCH_TIMEOUT_SEC == 300
    assert STAGE2_BATCH_TIMEOUT_SEC == 150

    s_def = get_settings()
    assert s_def.stage2_batch_size == 3
    assert s_def.agentic_stage2_batch_size == 1

    monkeypatch.setenv("AGENTIC_STAGE2_BATCH_SIZE", "2")
    assert get_settings().agentic_stage2_batch_size == 2
    monkeypatch.delenv("AGENTIC_STAGE2_BATCH_SIZE", raising=False)

    settings = make_test_settings(tmp_path, gemini_key="fake-key")
    gcfg = resolve_two_stage_gemini_config(settings)
    assert gcfg["stage2_batch_size"] == 3
    assert gcfg["agentic_stage2_batch_size"] == 1
    assert gcfg["analysis_thinking_level"] == "high"

    # 2. interactions.create receives timeout=240.0 and thinking_level='high' in agentic/auto mode
    seen_req: list[dict] = []
    seen_inner_timeouts: list[float] = []
    orig_hard_timeout = ga._run_with_hard_timeout

    def _spy_hard_timeout(fn, timeout_sec, label="operation"):
        seen_inner_timeouts.append(timeout_sec)
        return orig_hard_timeout(fn, timeout_sec=timeout_sec, label=label)

    monkeypatch.setattr(ga, "_run_with_hard_timeout", _spy_hard_timeout)

    class _FakeUsage:
        total_tokens = 1200
        total_input_tokens = 1000
        total_output_tokens = 150
        total_thought_tokens = 50

    class _FakeInteraction:
        usage = _FakeUsage()
        output_text = _json.dumps([{
            "play_id": 501, "quarter": "1", "jersey_check": "White jerseys on center QB",
            "phase": "Offense", "ai_down": None, "ai_distance": None, "ai_dd_confidence": "none",
            "down": None, "distance": None, "hash": "M", "field_zone": "Own Half",
            "visual_check": "OL pass set QB drops throws curl", "play_type": "Pass",
            "formation": "Shotgun", "formation_source": "generic", "concept": "", "concept_source": "generic",
            "direction": "Right", "result": "Complete", "yards_gained": 7, "jersey_number": "10",
            "notes": "Curl gain", "confidence": 0.9, "is_dead_ball": False, "is_real_play": True,
        }])

    class _FakeGenaiClient:
        def __init__(self, api_key, http_options=None):
            class _I:
                def create(self, **kwargs):
                    seen_req.append(kwargs)
                    return _FakeInteraction()
            self.interactions = _I()

    import google.genai as _genai
    monkeypatch.setattr(_genai, "Client", _FakeGenaiClient)

    mapped, missing = analyze_clip_batch_with_gemini(
        [({"id": 501, "start_sec": 1.0, "end_sec": 7.0}, cached_demo_mp4)],
        api_key="fake-key",
        model_name="models/gemini-3.8-flash",
        temp_dir=tmp_path,
        batch_index=1,
        thinking_level="high",
        video_processing_mode="agentic",
        uploader=lambda p, **kw: {"name": "files/b501", "uri": "https://files.local/b501"},
        waiter=lambda n, **kw: {"name": n, "uri": "https://files.local/b501", "state": "ACTIVE"},
        remote_deleter=lambda n, **kw: None,
    )
    assert not missing and mapped[501]["play_type"] == "Pass"
    assert seen_req[0]["timeout"] == 240.0
    assert seen_req[0]["generation_config"]["thinking_level"] == "high"
    assert seen_inner_timeouts == [240]

    # 3. _run_stage2_analysis_entries picks 300s wrapping timeout for agentic/auto and 150s for static
    db = Database(settings.db_path)
    g = db.create_game(title="Batch Size Check", video_path=str(cached_demo_mp4), duration_sec=60.0)
    p1 = db.create_play(g["id"], {"start_sec": 1.0, "end_sec": 6.0, "stage2_status": "pending", "play_type": ""})
    p2 = db.create_play(g["id"], {"start_sec": 10.0, "end_sec": 16.0, "stage2_status": "pending", "play_type": ""})
    p3 = db.create_play(g["id"], {"start_sec": 20.0, "end_sec": 26.0, "stage2_status": "pending", "play_type": ""})
    job = db.create_analysis_job(g["id"])

    def _s2_batch_stub(entries, **_kw):
        return (
            {p["id"]: {"play_id": p["id"], "phase": "Offense", "play_type": "Run", "formation": "Shotgun", "hash": "M", "direction": "Middle", "result": "Gain", "yards_gained": 4, "notes": "ok", "ai_confidence": 0.9, "stage2_status": "done"} for p, _ in entries},
            [],
        )

    seen_inner_timeouts.clear()
    _run_stage2_analysis_entries(
        db=db, settings=settings, game_id=g["id"], job_id=job["id"],
        sliced_entries=[(p1, cached_demo_mp4)], ana_model="models/gemini-3.8-flash", ana_thinking="high",
        rpm_delay_sec=0.0, stage2_batch_size=1, proxy_dir=tmp_path,
        team_profile={}, roster=[], playbook_files=[], playbook_items=[], game_context={}, stage2_prompt="",
        use_single_clip_override=False, active_stage2_clip_fn=lambda *a, **kw: {}, active_stage2_batch_fn=_s2_batch_stub,
        s2_accepts_prompt=True, s2_accepts_playbook=True, s2_accepts_thinking=True, s2_accepts_on_retry=True, s2_accepts_sleep=True,
        sleep_fn=lambda _: None, video_processing_mode="agentic",
    )
    assert seen_inner_timeouts == [300.0]

    seen_inner_timeouts.clear()
    _run_stage2_analysis_entries(
        db=db, settings=settings, game_id=g["id"], job_id=job["id"],
        sliced_entries=[(p1, cached_demo_mp4)], ana_model="models/gemini-3.8-flash", ana_thinking="high",
        rpm_delay_sec=0.0, stage2_batch_size=3, proxy_dir=tmp_path,
        team_profile={}, roster=[], playbook_files=[], playbook_items=[], game_context={}, stage2_prompt="",
        use_single_clip_override=False, active_stage2_clip_fn=lambda *a, **kw: {}, active_stage2_batch_fn=_s2_batch_stub,
        s2_accepts_prompt=True, s2_accepts_playbook=True, s2_accepts_thinking=True, s2_accepts_on_retry=True, s2_accepts_sleep=True,
        sleep_fn=lambda _: None, video_processing_mode="static",
    )
    assert seen_inner_timeouts == [150.0]

    # 4. Full job batches 1 clip per call in agentic mode vs 3 clips per call in static mode
    def _s1_three(seg, api_key, model_name, **_kw):
        return [
            {"start_sec": 2.0, "end_sec": 8.0, "play_type": "", "formation": "", "hash": "", "phase": "", "stage2_status": "pending", "status": "ai_suggested", "ai_confidence": 0.9},
            {"start_sec": 12.0, "end_sec": 18.0, "play_type": "", "formation": "", "hash": "", "phase": "", "stage2_status": "pending", "status": "ai_suggested", "ai_confidence": 0.9},
            {"start_sec": 22.0, "end_sec": 28.0, "play_type": "", "formation": "", "hash": "", "phase": "", "stage2_status": "pending", "status": "ai_suggested", "ai_confidence": 0.9},
        ]

    batch_sizes_agentic: list[int] = []
    batch_sizes_static: list[int] = []

    def _rec_agentic(entries, **kw):
        assert kw.get("thinking_level") == "high"
        batch_sizes_agentic.append(len(entries))
        return _s2_batch_stub(entries)

    def _rec_static(entries, **kw):
        assert kw.get("thinking_level") == "high"
        batch_sizes_static.append(len(entries))
        return _s2_batch_stub(entries)

    res_a = run_gemini_analysis_job(
        db, settings, g["id"], db.create_analysis_job(g["id"])["id"],
        video_processing_mode="agentic", segment_analyzer=_s1_three, batch_analyzer=_rec_agentic,
        tracker=PipelineTracker(), sleep_fn=lambda _: None,
    )
    assert res_a["status"] == "completed"
    assert batch_sizes_agentic == [1, 1, 1]
    assert "batch=1" in res_a["message"]

    res_s = run_gemini_analysis_job(
        db, settings, g["id"], db.create_analysis_job(g["id"])["id"],
        video_processing_mode="static", segment_analyzer=_s1_three, batch_analyzer=_rec_static,
        tracker=PipelineTracker(), sleep_fn=lambda _: None,
    )
    assert res_s["status"] == "completed"
    assert batch_sizes_static == [3]
    assert "batch=3" in res_s["message"]


def test_pipeline_orphaned_job_cleanup_and_stage1_failure_transitions(
    tmp_path: Path, cached_demo_mp4: Path, monkeypatch
):
    from backend.config import (
        DEFAULT_AGENTIC_STAGE2_BATCH_SIZE,
        DEFAULT_GEMINI_ANALYSIS_THINKING_LEVEL,
    )
    from backend.gemini_analyzer import (
        STAGE2_AGENTIC_BATCH_TIMEOUT_SEC,
        STAGE2_AGENTIC_GENERATE_TIMEOUT_SEC,
        _HeartbeatLogger,
        run_gemini_analysis_job,
    )
    from backend.local_stage1 import (
        extract_segment_motion_curve,
        extract_segment_whistle_curve,
        run_local_stage1_detection,
    )
    from backend.pipeline_status import PipelineTracker
    from backend.video import ProxySegment

    # 1. Verify agentic Stage 2 constants remain intact
    assert DEFAULT_AGENTIC_STAGE2_BATCH_SIZE == 1
    assert STAGE2_AGENTIC_GENERATE_TIMEOUT_SEC == 240
    assert STAGE2_AGENTIC_BATCH_TIMEOUT_SEC == 300
    assert DEFAULT_GEMINI_ANALYSIS_THINKING_LEVEL == "high"

    # 2. Startup cleans up ALL orphaned in-flight DB statuses (running, cancelling, cleanup, queued, analyzing)
    settings = make_test_settings(tmp_path, gemini_key="fake-key")
    db = Database(settings.db_path)
    g = db.create_game(title="Orphan Cleanup Test", video_path=str(cached_demo_mp4), duration_sec=60.0)
    stale_ids: list[int] = []
    for st in ("queued", "running", "chunking", "uploading", "analyzing", "slicing", "cancelling", "cleanup"):
        j = db.create_analysis_job(g["id"], message=f"Leftover {st}")
        db.update_analysis_job(j["id"], status=st, progress_pct=15)
        stale_ids.append(j["id"])

    app = create_app(settings=settings, seed_demo=False)
    with TestClient(app) as c:
        pstat = c.get("/api/pipeline/status").json()
        assert pstat["active"] is False
        assert pstat["state"] == "idle"
        for sid in stale_ids:
            row = db.get_analysis_job(sid)
            assert row["status"] == "cancelled", f"Expected cancelled for {sid}, got {row['status']}"
        jstat = c.get(f"/api/games/{g['id']}/analysis-job").json()
        assert jstat["status"] == "cancelled"
        assert jstat["pipeline"]["active"] is False

    # 3. Zero-length / missing segments do not crash or hang extractors or run_local_stage1_detection
    empty_mp4 = tmp_path / "empty.mp4"
    empty_mp4.write_bytes(b"")
    assert len(extract_segment_motion_curve(empty_mp4)) == 0
    assert len(extract_segment_whistle_curve(empty_mp4)) == 0
    empty_seg = ProxySegment(index=0, path=empty_mp4, start_offset_sec=0.0, end_offset_sec=0.0, size_bytes=0)
    cands, st_empty = run_local_stage1_detection([empty_seg], cache_dir=tmp_path / "empty_cache", workers=2)
    assert cands == []
    assert st_empty["candidate_count"] == 0

    # 4. Stage 1 local timeout/exception transitions DB + PipelineTracker to terminal failed (never stuck active=True)
    tracker = PipelineTracker()
    tracker.start("gemini_analysis", g["title"], game_id=g["id"], stage="proxying")
    j_fail = db.create_analysis_job(g["id"], message="Queued")

    def _boom_local(segments, **kwargs):
        if kwargs.get("progress_cb"):
            kwargs["progress_cb"](1, max(1, len(segments)), "proxy_seg_000.mp4", 0.5)
        raise TimeoutError("Local Stage 1 motion extraction timed out after 60s")

    res_fail = run_gemini_analysis_job(
        db,
        settings,
        g["id"],
        j_fail["id"],
        stage1_detector="local",
        local_detector_fn=_boom_local,
        tracker=tracker,
        sleep_fn=lambda _: None,
    )
    assert res_fail["status"] == "failed"
    assert "timed out" in res_fail["error"].lower()
    snap_fail = tracker.snapshot()
    assert snap_fail["active"] is False
    assert snap_fail["state"] == "failed"

    # 5. Setup-phase exception (before proxy creation) ALSO fails DB + PipelineTracker cleanly
    tracker2 = PipelineTracker()
    tracker2.start("gemini_analysis", g["title"], game_id=g["id"], stage="proxying")
    j_setup = db.create_analysis_job(g["id"], message="Queued")
    monkeypatch.setattr(
        "backend.gemini_analyzer.resolve_two_stage_gemini_config",
        lambda _s: (_ for _ in ()).throw(RuntimeError("Bad config boom")),
    )
    res_setup = run_gemini_analysis_job(
        db, settings, g["id"], j_setup["id"], tracker=tracker2, sleep_fn=lambda _: None
    )
    assert res_setup["status"] == "failed"
    assert "Bad config boom" in res_setup["error"]
    assert tracker2.snapshot()["active"] is False
    assert tracker2.snapshot()["state"] == "failed"

    # 6. _HeartbeatLogger ticks cleanly and stops on exit
    ticks: list[float] = []
    with _HeartbeatLogger("test", stage="analyzing", item_label="seg 1/3", interval_sec=0.05, on_tick=ticks.append):
        import time as _t
        _t.sleep(0.16)
    assert len(ticks) >= 1
    count_after_exit = len(ticks)
    import time as _t
    _t.sleep(0.12)
    assert len(ticks) == count_after_exit










