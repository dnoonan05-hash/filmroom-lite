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
        gemini_model="gemini-2.5-flash",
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

    def fake_stream(page, video_url, tmp_p, target_p):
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




