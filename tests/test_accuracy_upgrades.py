"""Focused tests for the 4 data, tagging, boundary, and scoped-export accuracy upgrades."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from backend import config as cfg_mod
from backend import gemini_analyzer as ga
from backend import playbook_extractor as pe
from backend import staged_review as sr
from backend.database import Database
from backend.main import create_app
from tests.test_api import make_test_settings


def test_unified_multipart_stage2_defaults_and_retry_hygiene(tmp_path: Path, monkeypatch):
    # 1. STAGED_REVIEW stays True by default (preserving Pass 2/3/3.5/Batch) while honoring .env STAGED_REVIEW=false
    monkeypatch.delenv("STAGED_REVIEW", raising=False)
    assert cfg_mod.DEFAULT_STAGED_REVIEW is True
    assert cfg_mod.get_settings().staged_review is True

    settings = make_test_settings(tmp_path, gemini_key="fake-key")
    gcfg = ga.resolve_two_stage_gemini_config(settings)
    assert gcfg["staged_review"] is True
    assert gcfg["stage2_batch_size"] == 3

    (tmp_path / ".env").write_text("STAGED_REVIEW=false\n")
    assert ga.resolve_two_stage_gemini_config(settings)["staged_review"] is False
    (tmp_path / ".env").unlink(missing_ok=True)

    # 2. Static analyze_clip_batch_with_gemini sends 3 alternating text+video Parts at fps=4.0,
    #    attaches ZERO raw playbook PDFs, sets max_output_tokens=4096, and creates NO mini-reel.
    clips: list[tuple[dict, Path]] = []
    for idx in range(1, 4):
        cp = tmp_path / f"play_{idx}.mp4"
        cp.write_bytes(f"fake-mp4-{idx}".encode())
        clips.append(({"id": 100 + idx, "start_sec": idx * 10.0, "end_sec": idx * 10.0 + 6.0}, cp))

    pdf_path = tmp_path / "playbook.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 dummy playbook bytes")
    fake_pb_files = [{"stored_path": str(pdf_path), "mime_type": "application/pdf", "original_name": "playbook.pdf"}]

    captured: dict = {}

    class _FakeResp:
        text = json.dumps(
            [
                {
                    "play_id": 100 + i,
                    "quarter": "1",
                    "jersey_check": "Navy jerseys on ball",
                    "phase": "Offense",
                    "ai_down": None,
                    "ai_distance": None,
                    "ai_dd_confidence": "none",
                    "down": None,
                    "distance": None,
                    "hash": "M",
                    "field_zone": "Own Half",
                    "visual_check": "OL pass set QB drops back",
                    "play_type": "Pass",
                    "formation": "Shotgun",
                    "formation_source": "generic",
                    "concept": "",
                    "concept_source": "generic",
                    "direction": "Right",
                    "result": "Complete",
                    "yards_gained": 8,
                    "jersey_number": "12",
                    "notes": "Quick out right",
                    "confidence": 0.9,
                    "is_dead_ball": False,
                    "is_real_play": True,
                }
                for i in range(1, 4)
            ]
        )
        usage_metadata = None

    class _FakeModels:
        def generate_content(self, **kwargs):
            captured.update(kwargs)
            return _FakeResp()

    class _FakeClient:
        def __init__(self, api_key, http_options=None):
            self.models = _FakeModels()

    import google.genai as _genai

    monkeypatch.setattr(_genai, "Client", _FakeClient)

    mapped, missing = ga.analyze_clip_batch_with_gemini(
        clips,
        api_key="fake-key",
        model_name="models/gemini-3.8-flash",
        temp_dir=tmp_path,
        batch_index=1,
        team_profile={"team_name": "Buccaneers", "home_jersey_color": "Navy", "playbook_text": "Z" * 12500},
        playbook_files=fake_pb_files,
        game_context={"home_away": "Home", "opponent": "Eagles", "opponent_jersey_color": "White"},
        thinking_level="high",
        video_processing_mode="static",
    )
    assert not missing and set(mapped.keys()) == {101, 102, 103}
    assert list(tmp_path.glob("stage2_batch_*.mp4")) == []

    contents = captured["contents"]
    # 3 text headers + 3 video Parts + 1 final prompt = 7 items (zero PDF parts!)
    assert len(contents) == 7
    for idx in range(3):
        label = contents[idx * 2]
        vpart = contents[idx * 2 + 1]
        assert isinstance(label, str) and f"=== CLIP {idx + 1} (play_id={101 + idx}," in label
        assert vpart.inline_data is not None and vpart.inline_data.mime_type == "video/mp4"
        assert vpart.video_metadata is not None and vpart.video_metadata.fps == 4.0
    assert "Z" * 500 not in contents[-1]  # raw 12k playbook_text is never dumped into Stage 2

    gen_cfg = captured["config"]
    assert gen_cfg.max_output_tokens == 4096
    assert gen_cfg.temperature is None
    assert gen_cfg.top_p is None
    assert gen_cfg.top_k is None

    # 3. Outer 429 "Retry in 52s" sleeps ONCE for 52.0s (no extra 13s rpm_delay double-sleep)
    db = Database(settings.db_path)
    g = db.create_game(title="Retry Game", video_path="", duration_sec=60.0)
    p1 = db.create_play(g["id"], {"start_sec": 1.0, "end_sec": 7.0, "clip_path": str(clips[0][1])})
    job = db.create_analysis_job(g["id"])
    sleeps: list[float] = []
    calls = {"n": 0}

    def _flaky_batch(entries, **_kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: Retry in 52s")
        return (
            {
                p1["id"]: {
                    "play_id": p1["id"],
                    "phase": "Offense",
                    "play_type": "Pass",
                    "formation": "Shotgun",
                    "formation_source": "generic",
                    "concept": "",
                    "concept_source": "generic",
                    "direction": "Middle",
                    "result": "Complete",
                    "yards_gained": 6,
                    "notes": "Recovered",
                    "ai_confidence": 0.9,
                    "stage2_status": "done",
                }
            },
            [],
        )

    ga._run_stage2_analysis_entries(
        db=db,
        settings=settings,
        game_id=g["id"],
        job_id=job["id"],
        sliced_entries=[(p1, clips[0][1])],
        ana_model="models/gemini-3.8-flash",
        ana_thinking="high",
        rpm_delay_sec=13.0,
        stage2_batch_size=3,
        proxy_dir=tmp_path,
        team_profile={},
        roster=[],
        playbook_files=[],
        playbook_items=[],
        game_context={},
        stage2_prompt="",
        use_single_clip_override=False,
        active_stage2_clip_fn=ga.analyze_clip_with_gemini,
        active_stage2_batch_fn=_flaky_batch,
        s2_accepts_prompt=True,
        s2_accepts_playbook=True,
        s2_accepts_thinking=True,
        s2_accepts_on_retry=True,
        s2_accepts_sleep=True,
        sleep_fn=sleeps.append,
        video_processing_mode="static",
    )
    assert calls["n"] == 2
    assert sleeps == [52.0]


def test_playbook_migration_compact_dict_and_phase_gating(tmp_path: Path):
    # 1. Migration adds personnel and play_family to an older playbook_items table
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE playbook_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT NOT NULL,
            name TEXT NOT NULL,
            phase TEXT NOT NULL DEFAULT 'Offense',
            aliases TEXT DEFAULT '',
            alignment_description TEXT DEFAULT '',
            source_file_id INTEGER,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()

    db = Database(db_path)
    with db.connect() as conn_check:
        cols = {r["name"] for r in conn_check.execute("PRAGMA table_info(playbook_items)").fetchall()}
    assert "personnel" in cols and "play_family" in cols

    off_f = db.upsert_playbook_item(
        name="Trips Right",
        category="formation",
        phase="Offense",
        aliases="Trips Rt",
        alignment_description="3 WR right 1 back",
        personnel="10",
        play_family="Spread",
    )
    def_f = db.upsert_playbook_item(
        name="3-4 Base",
        category="front",
        phase="Defense",
        alignment_description="3 DL 4 LB",
        personnel="34",
        play_family="Base",
    )
    assert off_f["personnel"] == "10" and off_f["play_family"] == "Spread"
    assert def_f["personnel"] == "34"

    # 2. Compact dictionary: Jersey Identity FIRST, separate Offense & Defense tables, no raw 12k text
    items = db.list_playbook_items()
    compact = ga.build_compact_playbook_dictionary(
        team_profile={
            "team_name": "Buccaneers",
            "home_jersey_color": "Navy",
            "playbook_text": "RAW_NOISE " * 1400,
        },
        roster=[{"jersey_number": "24", "player_name": "Sam Smith", "position": "RB"}],
        playbook_items=items,
        game_context={"home_away": "Home", "opponent": "Eagles", "opponent_jersey_color": "Red"},
    )
    assert compact.index("Buccaneers jersey color (US): Navy") < compact.index("PLAYBOOK OFFENSE TABLE")
    assert compact.index("PLAYBOOK OFFENSE TABLE") < compact.index("PLAYBOOK DEFENSE TABLE")
    assert "Trips Right | formation | 10 | Spread" in compact
    assert "3-4 Base | front | 34 | Base" in compact
    assert "RAW_NOISE RAW_NOISE" not in compact

    # 3. Strict phase gating in resolve_playbook_match & normalize_play_record
    assert pe.resolve_playbook_match("Trips Right", "formation", items, phase="Offense") == ("Trips Right", "playbook")
    assert pe.resolve_playbook_match("Trips Right", "formation", items, phase="Defense") == ("Trips Right", "generic")
    assert pe.resolve_playbook_match("Trips Right", "formation", items, phase="Unknown") == ("Trips Right", "generic")
    assert pe.resolve_playbook_match("3-4 Base", "concept", items, phase="Defense") == ("3-4 Base", "playbook")
    assert pe.resolve_playbook_match("3-4 Base", "concept", items, phase="Offense") == ("3-4 Base", "generic")

    # Hallucinated formation_source="playbook" is forced back to "generic" on wrong phase or empty list
    norm_wrong = ga.normalize_play_record(
        {
            "start_sec": 1.0,
            "end_sec": 6.0,
            "phase": "Defense",
            "formation": "Trips Right",
            "formation_source": "playbook",
            "concept": "Ghost Play",
            "concept_source": "playbook",
        },
        playbook_items=items,
    )
    assert norm_wrong["formation_source"] == "generic"
    assert norm_wrong["concept_source"] == "generic"

    norm_empty = ga.normalize_play_record(
        {
            "start_sec": 1.0,
            "end_sec": 6.0,
            "phase": "Offense",
            "formation": "Fake Form",
            "formation_source": "playbook",
        },
        playbook_items=None,
    )
    assert norm_empty["formation_source"] == "generic"


def test_iou_dedup_tightened_clip_invalidation_and_orphan_unlink(tmp_path: Path):
    # 1. IoU dedup catches overlapping detections (IoU=0.60 >= 0.35) while keeping adjacent short plays
    assert round(ga.interval_iou(10.0, 18.0, 12.0, 20.0), 2) == 0.60
    assert ga.interval_iou(10.0, 13.0, 13.2, 16.5) == 0.0

    deduped = ga.deduplicate_plays(
        [
            {"start_sec": 10.0, "end_sec": 18.0, "ai_confidence": 0.70},
            {"start_sec": 12.0, "end_sec": 20.0, "ai_confidence": 0.92},
            {"start_sec": 10.0, "end_sec": 13.0, "ai_confidence": 0.80},
        ]
    )
    # (10,18) & (12,20) merge -> keep 0.92; check distinct adjacent pair separately
    adj = ga.deduplicate_plays(
        [
            {"start_sec": 10.0, "end_sec": 13.0, "ai_confidence": 0.8},
            {"start_sec": 13.2, "end_sec": 16.5, "ai_confidence": 0.85},
        ]
    )
    assert len(adj) == 2
    assert any(p["ai_confidence"] == 0.92 for p in deduped)

    # 2. bulk_insert_plays(..., replace_ai=True) unlinks old ai_suggested clips inside clips_dir
    #    while preserving confirmed clips and ignoring files outside clips_dir.
    settings = make_test_settings(tmp_path, gemini_key="fake-key")
    db = Database(settings.db_path)
    g = db.create_game(title="Cleanup Game", video_path="", duration_sec=60.0)
    gdir = settings.clips_dir / f"game_{g['id']}"
    gdir.mkdir(parents=True, exist_ok=True)
    ai_clip = gdir / "ai_old.mp4"
    conf_clip = gdir / "conf_keep.mp4"
    outside_clip = tmp_path / "outside.mp4"
    for fp in (ai_clip, conf_clip, outside_clip):
        fp.write_bytes(b"mp4")

    db.create_play(g["id"], {"start_sec": 1.0, "end_sec": 5.0, "status": "ai_suggested", "clip_path": str(ai_clip)})
    db.create_play(g["id"], {"start_sec": 10.0, "end_sec": 15.0, "status": "confirmed", "clip_path": str(conf_clip)})
    db.create_play(g["id"], {"start_sec": 20.0, "end_sec": 25.0, "status": "ai_suggested", "clip_path": str(outside_clip)})

    db.bulk_insert_plays(g["id"], [], replace_ai=True, clips_dir=settings.clips_dir)
    assert not ai_clip.exists()
    assert conf_clip.exists()
    assert outside_clip.exists()

    # 3. Stage 2 (both unified batch & staged Pass 2) clear clip_path and unlink stale clip inside clips_dir
    sr_clip = gdir / "sr_tight_old.mp4"
    sr_clip.write_bytes(b"mp4")
    p_sr = db.create_play(
        g["id"], {"start_sec": 30.0, "end_sec": 45.0, "status": "ai_suggested", "clip_path": str(sr_clip)}
    )
    sr_job = db.create_analysis_job(g["id"])
    sr.run_staged_review(
        db=db,
        settings=settings,
        game_id=g["id"],
        job_id=sr_job["id"],
        entries=[(p_sr, sr_clip)],
        stages=[2],
        model_name="models/gemini-3.5-flash-lite",
        rpm_delay_sec=0.0,
        team_profile={},
        game_context={},
        sleep_fn=lambda _s: None,
        stage_call_fn=lambda **_kw: {
            "is_real_play": True,
            "phase": "Offense",
            "snap_in_sec": 6.0,
            "whistle_out_sec": 12.0,
            "confidence": 0.9,
        },
    )
    sr_after = db.get_play(p_sr["id"])
    assert sr_after["clip_path"] == "" and sr_after["start_sec"] > 30.0
    assert not sr_clip.exists()

    tight_clip = gdir / "tight_old.mp4"
    tight_clip.write_bytes(b"mp4")
    p_tight = db.create_play(
        g["id"], {"start_sec": 30.0, "end_sec": 45.0, "status": "ai_suggested", "clip_path": str(tight_clip)}
    )

    job = db.create_analysis_job(g["id"])
    ga._run_stage2_analysis_entries(
        db=db,
        settings=settings,
        game_id=g["id"],
        job_id=job["id"],
        sliced_entries=[(p_tight, tight_clip)],
        ana_model="models/gemini-3.8-flash",
        ana_thinking="high",
        rpm_delay_sec=0.0,
        stage2_batch_size=3,
        proxy_dir=tmp_path,
        team_profile={},
        roster=[],
        playbook_files=[],
        playbook_items=[],
        game_context={},
        stage2_prompt="",
        use_single_clip_override=False,
        active_stage2_clip_fn=ga.analyze_clip_with_gemini,
        active_stage2_batch_fn=lambda entries, **_kw: (
            {
                p_tight["id"]: {
                    "play_id": p_tight["id"],
                    "start_sec": 32.0,
                    "end_sec": 41.0,
                    "_tightened_bounds": True,
                    "phase": "Offense",
                    "play_type": "Run",
                    "formation": "Shotgun",
                    "result": "Gain",
                    "yards_gained": 5,
                    "ai_confidence": 0.9,
                    "stage2_status": "done",
                }
            },
            [],
        ),
        s2_accepts_prompt=True,
        s2_accepts_playbook=True,
        s2_accepts_thinking=True,
        s2_accepts_on_retry=True,
        s2_accepts_sleep=True,
        sleep_fn=lambda _s: None,
        video_processing_mode="static",
    )
    after = db.get_play(p_tight["id"])
    assert after["start_sec"] == 32.0 and after["end_sec"] == 41.0
    assert after["clip_path"] == ""
    assert not tight_clip.exists()


def test_scoped_stats_and_plays_exports(tmp_path: Path):
    settings = make_test_settings(tmp_path, gemini_key="fake-key")
    app = create_app(settings=settings, seed_demo=False)
    with TestClient(app) as c:
        db: Database = app.state.db
        g1 = db.create_game(title="Week 1", opponent="Eagles", game_date="2026-08-01")
        g2 = db.create_game(title="Week 2", opponent="Tigers", game_date="2026-08-08")

        db.create_play(g1["id"], {"start_sec": 1, "end_sec": 6, "phase": "Offense", "play_type": "Run", "result": "Gain", "yards_gained": 5, "status": "confirmed"})
        db.create_play(g1["id"], {"start_sec": 10, "end_sec": 16, "phase": "Defense", "play_type": "Pass", "result": "Complete", "yards_gained": 12, "status": "confirmed"})
        db.create_play(g1["id"], {"start_sec": 20, "end_sec": 25, "phase": "Offense", "play_type": "Pass", "result": "Incomplete", "yards_gained": 0, "status": "ai_suggested"})
        db.create_play(g2["id"], {"start_sec": 1, "end_sec": 6, "phase": "Offense", "play_type": "Pass", "result": "Complete", "yards_gained": 15, "status": "confirmed"})

        # Season stats CSV includes all 4 plays across 2 games
        r_season = c.get("/api/stats/export.csv?scope=season")
        assert r_season.status_code == 200
        assert "SEASON SUMMARY" in r_season.text and "2 games" in r_season.text
        assert "Total Plays,4" in r_season.text

        # Opponent + Offense + confirmed_only stats CSV narrows to Eagles confirmed Offense (1 play)
        r_opp = c.get("/api/stats/export.csv?scope=opponent&opponent=Eagles&phase=Offense&confirmed_only=true")
        assert r_opp.status_code == 200
        assert "OPPONENT SUMMARY,Eagles,1 games" in r_opp.text
        assert "Total Plays,1" in r_opp.text

        # Scoped stats JSON mirrors filters
        r_json = c.get("/api/stats/export.json?scope=opponent&opponent=Eagles&phase=Offense&confirmed_only=true")
        assert r_json.status_code == 200
        payload = r_json.json()
        assert payload["scope"] == "opponent" and payload["opponent"] == "Eagles"
        assert payload["stats"]["summary"]["total_plays"] == 1

        # Scoped plays CSV includes Game,Opponent headers for season/opponent
        r_pcsv = c.get("/api/export/plays.csv?scope=season&confirmed_only=true")
        assert r_pcsv.status_code == 200
        lines = [ln for ln in r_pcsv.text.splitlines() if ln.strip()]
        assert lines[0].startswith("Game,Opponent,Play #")
        assert len(lines) == 4  # header + 3 confirmed plays

        # Scoped plays JSON matches opponent filter
        r_pjson = c.get("/api/export/plays.json?scope=opponent&opponent=Tigers")
        assert r_pjson.status_code == 200
        pdata = r_pjson.json()
        assert pdata["scope"] == "opponent" and pdata["opponent"] == "Tigers"
        assert pdata["play_count"] == 1


def test_staged_review_compact_playbook_and_tag_fields():
    pb_items = [
        {
            "category": "formation",
            "name": "Bunch Left",
            "phase": "Offense",
            "aliases": "Bunch Lt",
            "personnel": "11",
            "play_family": "Pass",
            "alignment_description": "3 WR tight left",
        },
        {
            "category": "front",
            "name": "Over 4-3",
            "phase": "Defense",
            "aliases": "4-3 Over",
            "personnel": "43",
            "play_family": "Base",
            "alignment_description": "4 DL shaded strong",
        },
    ]
    team_profile = {
        "team_name": "Buccaneers",
        "home_jersey_color": "Navy",
        "playbook_text": "NOISE_BLOCK " * 1200,
    }
    game_ctx = {"home_away": "Home", "opponent": "Eagles", "opponent_jersey_color": "White"}
    roster = [{"jersey_number": "7", "player_name": "Alex Doe", "position": "QB"}]

    prompt = sr.build_tag_prompt(
        team_profile, game_ctx, "Offense", playbook_items=pb_items, roster=roster
    )
    assert "PLAYBOOK OFFENSE TABLE" in prompt
    assert "PLAYBOOK DEFENSE TABLE" in prompt
    assert "Bunch Left | formation | 11 | Pass" in prompt
    assert "Over 4-3 | front | 43 | Base" in prompt
    assert "ROSTER: #7 Alex(QB)" in prompt
    assert "NOISE_BLOCK NOISE_BLOCK" not in prompt
    assert prompt.count("Buccaneers jersey color") == 0  # Jersey header is not duplicated

    # Matching phase -> formation_source/concept_source = 'playbook' + hash/field_zone/quarter written
    off_fields = sr.apply_tag_result(
        {"phase": "Offense", "formation": "", "review_stages": "2", "notes": ""},
        {
            "phase": "Offense",
            "play_type": "Pass",
            "result": "Complete",
            "formation": "Bunch Lt",
            "hash": "l",
            "field_zone": "Red Zone",
            "quarter": "3",
            "confidence": 0.9,
            "notes": "Quick out",
        },
        playbook_items=pb_items,
    )
    assert off_fields["formation"] == "Bunch Left"
    assert off_fields["formation_source"] == "playbook"
    assert off_fields["hash"] == "L"
    assert off_fields["field_zone"] == "Red Zone"
    assert off_fields["quarter"] == "3"

    # Wrong phase -> Offense formation downgraded to 'generic'; Defense front allowed on Defense
    def_fields = sr.apply_tag_result(
        {"phase": "Defense", "formation": "", "review_stages": "2", "notes": ""},
        {
            "phase": "Defense",
            "play_type": "Run",
            "result": "Gain",
            "formation": "Bunch Left",
            "concept": "4-3 Over",
            "confidence": 0.85,
            "notes": "Inside run",
        },
        playbook_items=pb_items,
    )
    assert def_fields["formation_source"] == "generic"
    assert def_fields["concept"] == "Over 4-3"
    assert def_fields["concept_source"] == "playbook"

    # Blank formation leaves existing formation untouched
    keep_fields = sr.apply_tag_result(
        {"phase": "Offense", "formation": "Custom Keep", "review_stages": "2", "notes": ""},
        {"phase": "Offense", "play_type": "Run", "result": "Gain", "pre_snap_set": "shotgun", "confidence": 0.8},
        playbook_items=pb_items,
    )
    assert "formation" not in keep_fields
