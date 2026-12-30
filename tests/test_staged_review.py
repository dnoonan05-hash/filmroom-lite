"""Tests for staged AI clip review (verify / tag / down&distance passes)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend import staged_review as sr
from backend.database import Database
from backend.main import create_app
from tests.test_api import make_test_settings


def _mk(db: Database, tmp_path: Path, n: int = 3):
    settings = make_test_settings(tmp_path, gemini_key="fake-key")
    g = db.create_game(title="Staged", video_path="", duration_sec=300.0)
    entries = []
    for i in range(n):
        clip = tmp_path / f"c{i}.mp4"
        clip.write_bytes(b"x")
        p = db.create_play(
            g["id"],
            {"start_sec": 10.0 + i * 40, "end_sec": 22.0 + i * 40, "stage2_status": "pending", "clip_path": str(clip)},
        )
        entries.append((p, clip))
    return settings, g, entries


def test_eligibility_gating():
    base = {"status": "ai_suggested", "review_stages": "", "stage2_status": "pending", "phase": "Offense"}
    assert sr.eligible_for_stage(base, 2)
    assert not sr.eligible_for_stage(base, 3)  # needs pass 2 first
    v = {**base, "review_stages": "2"}
    assert sr.eligible_for_stage(v, 3) and sr.eligible_for_stage(v, 4)
    assert not sr.eligible_for_stage({**v, "stage2_status": "dead_ball"}, 3)
    assert not sr.eligible_for_stage({**v, "phase": "Special Teams"}, 4)
    assert not sr.eligible_for_stage({**v, "review_stages": "2,3"}, 3)
    assert sr.eligible_for_stage({**v, "review_stages": "2,3"}, 3, force=True)
    conf = {**base, "status": "confirmed"}
    assert not sr.eligible_for_stage(conf, 2) and sr.eligible_for_stage(conf, 2, force=True)
    # Human-confirmed plays can go straight to passes 3/4 without a Pass 2 result
    assert sr.eligible_for_stage(conf, 3) and sr.eligible_for_stage(conf, 4)
    assert sr.eligible_for_stage({**conf, "stage2_status": "dead_ball"}, 3)
    assert not sr.eligible_for_stage({**conf, "review_stages": "3"}, 3)
    assert sr.eligible_for_stage({**conf, "review_stages": "3"}, 3, force=True)
    # Legacy/completed Stage 2 plays (stage2_status='done', review_stages='') are eligible for passes 3/4
    legacy_done = {**base, "stage2_status": "done", "review_stages": ""}
    assert sr.eligible_for_stage(legacy_done, 3) and sr.eligible_for_stage(legacy_done, 4)
    # Plays that errored in Stage 2 (even if confirmed or marked with review_stages='2') stay eligible for Pass 2
    err_play = {**conf, "stage2_status": "stage2_error", "review_stages": "2", "phase": ""}
    assert sr.eligible_for_stage(err_play, 2)
    assert sr.eligible_for_stage(err_play, 3)
    # Successful Pass 2 clears stale stage2_error/dead_ball status
    cleared = sr.apply_verify_result(
        {**err_play, "start_sec": 10.0, "end_sec": 20.0},
        {"is_real_play": True, "phase": "Offense", "confidence": 0.8},
    )
    assert cleared["stage2_status"] == "pending" and cleared["phase"] == "Offense"
    assert sr.parse_stages("2, 3,9") == [2, 3]


def test_explain_stage_ineligibility():
    msg_empty, can_force = sr.explain_stage_ineligibility([], 3)
    assert "0 plays" in msg_empty and not can_force

    need_p2 = [{"status": "ai_suggested", "review_stages": "", "stage2_status": "pending", "phase": ""}]
    msg_p2, can_force_p2 = sr.explain_stage_ineligibility(need_p2, 3)
    assert "Pass 2" in msg_p2 and not can_force_p2

    done_p3 = [
        {"status": "confirmed", "review_stages": "2,3", "stage2_status": "done", "phase": "Offense"},
        {"status": "confirmed", "review_stages": "2,3", "stage2_status": "done", "phase": "Special Teams"},
    ]
    msg_done, can_force_done = sr.explain_stage_ineligibility(done_p3, 3)
    assert "2 already completed Pass 3" in msg_done and "force=true" in msg_done and can_force_done

    st_only = [{"status": "confirmed", "review_stages": "2,3", "stage2_status": "done", "phase": "Special Teams"}]
    msg_st, can_force_st = sr.explain_stage_ineligibility(st_only, 4)
    assert "Special Teams" in msg_st and not can_force_st


def test_full_pipeline_with_stubbed_model(tmp_path: Path):
    sr.clear_model_quota_cooldowns()
    db = Database(tmp_path / "x.db")
    settings, g, entries = _mk(db, tmp_path)
    job = db.create_analysis_job(g["id"])
    calls: list[tuple[str, float, str]] = []

    def fake(**kw):
        schema = kw["schema"].__name__
        calls.append((schema, kw["fps"], kw["model_name"]))
        pid = Path(kw["clip_path"]).stem
        if schema == "VerifySchema":
            if pid == "c0":  # false positive
                return {"is_real_play": False, "phase": "Unknown", "confidence": 0.9}
            return {"is_real_play": True, "phase": "Offense", "snap_in_sec": 2.0, "whistle_out_sec": 9.0, "confidence": 0.8}
        if schema == "TagSchema":
            return {"play_type": "Pass", "result": "Complete", "direction": "Left", "yards_gained": 12,
                    "jersey_number": "#7", "confidence": 0.7, "notes": "slant"}
        return {"down": 3, "distance": 6, "confidence": "high"}

    failed = sr.run_staged_review(
        db=db, settings=settings, game_id=g["id"], job_id=job["id"], entries=entries, stages=[2, 3],
        model_name="models/gemini-3.8-flash", rpm_delay_sec=0, team_profile={}, game_context={},
        stage_call_fn=fake, sleep_fn=lambda s: None,
    )
    assert failed == []
    p0, p1, p2 = (db.get_play(p["id"]) for p, _ in entries)
    assert p0["stage2_status"] == "dead_ball" and p0["needs_review"] == 1 and "DEAD BALL" in p0["notes"]
    assert p0["review_stages"] == "2"  # pass 3 skipped for the dead ball
    for p in (p1, p2):
        assert p["phase"] == "Offense" and p["play_type"] == "Pass" and p["result"] == "Complete"
        assert p["review_stages"] == "2,3" and p["stage2_status"] == "done"
        assert p["jersey_number"] == "7" and (p["end_sec"] - p["start_sec"]) == 12.5  # 2.0-3.5 .. 9.0+2.0
    # Verify at 2 fps on flash-lite, tag at 6 fps starting on 3.8-flash (step-down chain); no D&D yet
    assert ("VerifySchema", settings.staged_fps_s2, "models/gemini-3.5-flash-lite") in calls
    assert ("TagSchema", settings.staged_fps_s3, "models/gemini-3.8-flash") in calls
    assert all(s != "DownDistanceSchema" for s, _, _ in calls)

    # Pass 4 on demand, honoring dd_locked, defaulting to flash-lite to protect Pass 3 quota/budget
    db.update_play(p2["id"], {"dd_locked": 1, "down": 1, "distance": 10})
    sr.run_staged_review(
        db=db, settings=settings, game_id=g["id"], job_id=job["id"], entries=entries, stages=[4],
        model_name="m", rpm_delay_sec=0, team_profile={}, game_context={}, stage_call_fn=fake,
        sleep_fn=lambda s: None,
    )
    assert ("DownDistanceSchema", settings.staged_fps_s4, "models/gemini-3.5-flash-lite") in calls
    d1, d2 = db.get_play(p1["id"]), db.get_play(p2["id"])
    assert (d1["down"], d1["distance"], d1["ai_dd_confidence"]) == (3, 6, "high")
    assert (d2["down"], d2["distance"]) == (1, 10) and d2["ai_down"] == 3  # locked D&D untouched


def test_error_flags_play_and_resume_picks_it_up(tmp_path: Path):
    db = Database(tmp_path / "x.db")
    settings, g, entries = _mk(db, tmp_path, n=2)
    job = db.create_analysis_job(g["id"])

    def boom(**kw):
        if kw["schema"].__name__ == "TagSchema" and Path(kw["clip_path"]).stem == "c1":
            raise ValueError("bad json")
        if kw["schema"].__name__ == "VerifySchema":
            return {"is_real_play": True, "phase": "Defense", "confidence": 0.6}
        return {"play_type": "Run", "result": "Gain", "confidence": 0.6}

    failed = sr.run_staged_review(
        db=db, settings=settings, game_id=g["id"], job_id=job["id"], entries=entries, stages=[2, 3],
        model_name="m", rpm_delay_sec=0, team_profile={}, game_context={}, stage_call_fn=boom,
        sleep_fn=lambda s: None,
    )
    assert failed == [entries[1][0]["id"]]
    bad = db.get_play(entries[1][0]["id"])
    assert bad["needs_review"] == 1 and "[stage3_error" in bad["notes"]
    assert [p["id"] for p in db.list_unanalyzed_stage2_plays(g["id"])] == [bad["id"]]
    # Re-run succeeds and clears the error note
    sr.run_staged_review(
        db=db, settings=settings, game_id=g["id"], job_id=job["id"], entries=entries, stages=[3],
        model_name="m", rpm_delay_sec=0, team_profile={}, game_context={},
        stage_call_fn=lambda **kw: {"play_type": "Pass", "result": "Incomplete", "confidence": 0.5},
        sleep_fn=lambda s: None,
    )
    fixed = db.get_play(bad["id"])
    assert "stage3_error" not in fixed["notes"] and fixed["review_stages"] == "2,3"
    assert db.list_unanalyzed_stage2_plays(g["id"]) == []


def test_review_stage_endpoint(tmp_path: Path, caplog, monkeypatch):
    import logging

    settings = make_test_settings(tmp_path, gemini_key="fake-key")
    app = create_app(settings=settings, seed_demo=False)
    monkeypatch.setattr(sr, "run_staged_review_job", lambda *a, **kw: {"status": "completed"})

    with caplog.at_level(logging.WARNING, logger="backend.main"):
        with TestClient(app) as c:
            db = Database(settings.db_path)
            g = db.create_game(title="E", video_path="", duration_sec=60.0)
            p1 = db.create_play(g["id"], {"start_sec": 1.0, "end_sec": 9.0})
            assert c.post(f"/api/games/{g['id']}/review-stage/7").status_code == 400
            r = c.post(f"/api/games/{g['id']}/review-stage/3")  # nothing verified yet
            assert r.status_code == 400 and "Pass 2" in r.json()["detail"]
            assert any("rejected (400)" in rec.message and "Pass 2" in rec.message for rec in caplog.records)

            # Game 4 scenario: confirmed plays with 2 stage2_error (review_stages='2') and 3 completed ('2,3')
            db.update_play(p1["id"], {"status": "confirmed", "stage2_status": "done", "review_stages": "2,3", "phase": "Offense"})
            p2 = db.create_play(
                g["id"],
                {"start_sec": 15.0, "end_sec": 24.0, "status": "confirmed", "stage2_status": "stage2_error", "review_stages": "2", "phase": ""},
            )
            # Pass 2 picks up the errored play; Pass 3 picks up the play missing Pass 3
            r2 = c.post(f"/api/games/{g['id']}/review-stage/2")
            assert r2.status_code == 200 and r2.json()["eligible_count"] == 1
            r3 = c.post(f"/api/games/{g['id']}/review-stage/3")
            assert r3.status_code == 200 and r3.json()["eligible_count"] == 1

            # Once all plays completed Pass 3, non-forced Pass 3 returns detailed 400 + logs warning,
            # while ?force=true re-runs cleanly on all eligible plays.
            db.update_play(p2["id"], {"stage2_status": "done", "review_stages": "2,3", "phase": "Offense"})
            caplog.clear()
            r3_done = c.post(f"/api/games/{g['id']}/review-stage/3")
            assert r3_done.status_code == 400
            detail = r3_done.json()["detail"]
            assert "2 already completed Pass 3" in detail and "force=true" in detail
            assert any("2 already completed Pass 3" in rec.message for rec in caplog.records)

            r3_force = c.post(f"/api/games/{g['id']}/review-stage/3?force=true")
            assert r3_force.status_code == 200 and r3_force.json()["eligible_count"] == 2

            # Frontend HTML exposes force toggle, inline error alert, and clear-all-plays button
            html = c.get("/").text
            assert 'id="chkReviewStageForce"' in html
            assert 'id="reviewStageAlert"' in html
            assert 'id="btnClearAllPlays"' in html


def test_kickoff_prompts_sync_phase_and_start_lead_in():
    v_prompt = sr.build_verify_prompt({}, {}, 20.0)
    assert "SPECIAL TEAMS FIRST" in v_prompt and "kickoff line" in v_prompt.lower()
    assert "pre-snap penalty" in v_prompt.lower()
    assert "7-15 yds" in v_prompt
    assert "WATCH THE ENTIRE CLIP" in v_prompt
    t_prompt = sr.build_tag_prompt({}, {}, "Defense")
    assert "Kickoff" in t_prompt and "NEVER tag a kick return as `Run`" in t_prompt
    assert "WHO HAS THE BALL" in t_prompt and "MULTIPLE DEFENDERS converge" in t_prompt
    assert "UNIT / PHASE CHECK" in t_prompt and 'phase MUST be "Defense"' in t_prompt
    assert "isolated QB, running back, or punter" in t_prompt
    assert "PRE-SNAP PENALTY" in t_prompt and 'result="Penalty"' in t_prompt
    assert "is_real_play=true" in v_prompt and "pre-snap penalty" in v_prompt.lower()
    assert "Decoy motion vs. Jet Sweep" in t_prompt
    assert "started WIDE near the numbers/sideline" in t_prompt
    assert "rugby/rollout punter" in t_prompt and "10-15 yds" in t_prompt
    assert "NOBODY is physically tackled" in t_prompt and "BEHIND the original line of scrimmage" in t_prompt
    assert "RELATIVE TO OFFENSE" in t_prompt
    assert "Unit on the ball (offense):" not in t_prompt

    # Pass 3 tagging Kickoff syncs phase to Special Teams even if Pass 2 mislabelled Defense
    tagged = sr.apply_tag_result(
        {"phase": "Defense", "review_stages": "2", "notes": ""},
        {"play_type": "Kickoff", "result": "Gain", "direction": "Middle", "yards_gained": 25, "confidence": 0.9},
    )
    assert tagged["play_type"] == "Kickoff" and tagged["phase"] == "Special Teams"

    # Force re-run of Pass 3 replaces stale Pass 3 note while preserving Stage 1 bracket prefix
    rerun_tagged = sr.apply_tag_result(
        {
            "phase": "Offense",
            "review_stages": "2,3",
            "notes": "[LOCAL Stage 1: motion 2.89->5.10] Pass completed downfield to the right.",
        },
        {"play_type": "Pass", "result": "Incomplete", "direction": "Right", "yards_gained": 0, "notes": "Deep pass incomplete right", "confidence": 0.95},
    )
    assert rerun_tagged["notes"] == "[LOCAL Stage 1: motion 2.89->5.10] Deep pass incomplete right"

    # Pass 2 bound tightening applies STAGE2_START_LEAD_BUFFER_SEC (3.5s) and STAGE2_END_TRAIL_BUFFER_SEC (2.0s)
    # and strips stale Long clip (>22s) note once tightened to <= 22s.
    v_fields = sr.apply_verify_result(
        {
            "start_sec": 100.0,
            "end_sec": 136.0,
            "review_stages": "",
            "notes": "[LOCAL Stage 1: motion 2.35->4.27] Long clip (>22s) - verify boundaries",
            "stage2_status": "pending",
        },
        {"is_real_play": True, "phase": "Offense", "snap_in_sec": 5.0, "whistle_out_sec": 12.0, "confidence": 0.9},
    )
    assert v_fields["start_sec"] == 101.5 and v_fields["end_sec"] == 114.0
    assert "Long clip" not in v_fields["notes"] and "[LOCAL Stage 1" in v_fields["notes"]
    assert v_fields["needs_review"] == 0

    # Still >22s after tightening keeps the Long clip note
    still_long = sr.apply_verify_result(
        {
            "start_sec": 100.0,
            "end_sec": 140.0,
            "review_stages": "",
            "notes": "[LOCAL Stage 1] Long clip (>22s) - verify boundaries",
            "stage2_status": "pending",
        },
        {"is_real_play": True, "phase": "Offense", "snap_in_sec": 2.0, "whistle_out_sec": 30.0, "confidence": 0.9},
    )
    assert "Long clip (>22s)" in still_long["notes"]

    # Pre-snap penalty dead ball preserves reason note alongside [DEAD BALL]
    dead_pen = sr.apply_verify_result(
        {"start_sec": 552.0, "end_sec": 559.6, "review_stages": "", "notes": "", "stage2_status": "pending"},
        {"is_real_play": False, "phase": "Unknown", "confidence": 0.8, "notes": "pre-snap penalty false start"},
    )
    assert dead_pen["stage2_status"] == "dead_ball"
    assert "[DEAD BALL] pre-snap penalty false start" in dead_pen["notes"]

    # Pass 3 can also demote a clip to dead_ball if no live snap occurs
    dead_p3 = sr.apply_tag_result(
        {"phase": "Offense", "review_stages": "2", "notes": "[LOCAL Stage 1]"},
        {"is_dead_ball": True, "play_type": "Unknown", "result": "Penalty", "confidence": 0.9, "notes": "Pre-snap penalty only"},
    )
    assert dead_p3["stage2_status"] == "dead_ball" and dead_p3["play_type"] == ""
    assert "[DEAD BALL] Pre-snap penalty only" in dead_p3["notes"]

    # When snap occurs early in clip (0.4s), Pass 2 expands start_sec earlier for formation lead-in (clamped at 0.0)
    expanded = sr.apply_verify_result(
        {"start_sec": 100.0, "end_sec": 120.0, "review_stages": "", "notes": "", "stage2_status": "pending"},
        {"is_real_play": True, "phase": "Offense", "snap_in_sec": 0.4, "whistle_out_sec": 8.0, "confidence": 0.9},
    )
    assert expanded["start_sec"] == 96.9 and expanded["end_sec"] == 110.0

    clamped_zero = sr.apply_verify_result(
        {"start_sec": 1.0, "end_sec": 12.0, "review_stages": "", "notes": "", "stage2_status": "pending"},
        {"is_real_play": True, "phase": "Offense", "snap_in_sec": 0.5, "whistle_out_sec": 8.0, "confidence": 0.9},
    )
    assert clamped_zero["start_sec"] == 0.0 and clamped_zero["end_sec"] == 11.0

    # End-of-play trail buffer expands past orig_end_sec and clamps cleanly to max_end_sec
    post_expanded = sr.apply_verify_result(
        {"start_sec": 100.0, "end_sec": 110.0, "review_stages": "", "notes": "", "stage2_status": "pending"},
        {"is_real_play": True, "phase": "Offense", "snap_in_sec": 3.5, "whistle_out_sec": 9.8, "confidence": 0.9},
        max_end_sec=111.2,
    )
    assert post_expanded["start_sec"] == 100.0 and post_expanded["end_sec"] == 111.2


def test_long_clip_badge_suppressed_on_short_clips_and_pass2_reslices(tmp_path: Path, monkeypatch):
    import backend.video as video_mod

    settings = make_test_settings(tmp_path, gemini_key="fake-key")
    app = create_app(settings=settings, seed_demo=False)
    raw_mp4 = settings.videos_dir / "game.mp4"
    raw_mp4.write_bytes(b"fake-raw-video")

    resliced: list[tuple[float, float, Path]] = []

    def fake_slice(video_path, start_sec, end_sec, out_path, accurate=False):
        resliced.append((start_sec, end_sec, Path(out_path)))
        Path(out_path).write_bytes(b"tightened")
        return Path(out_path)

    monkeypatch.setattr(video_mod, "slice_play_clip", fake_slice)

    with TestClient(app) as c:
        db = Database(settings.db_path)
        g = db.create_game(title="Tighten", video_path=str(raw_mp4), duration_sec=300.0)
        clip = tmp_path / "play_long.mp4"
        clip.write_bytes(b"orig-37s")
        # Short 4s play with legacy Long clip note should NOT show Long clip review badge
        p_short = db.create_play(
            g["id"],
            {
                "start_sec": 782.1,
                "end_sec": 786.1,
                "phase": "Offense",
                "play_type": "Run",
                "notes": "Long clip (>22s) - verify boundaries",
                "stage2_status": "done",
            },
        )
        # Actual 30s play SHOULD still show Long clip review badge
        p_long = db.create_play(
            g["id"],
            {
                "start_sec": 100.0,
                "end_sec": 135.0,
                "phase": "",
                "notes": "[LOCAL Stage 1] Long clip (>22s) - verify boundaries",
                "stage2_status": "pending",
                "clip_path": str(clip),
            },
        )
        plays_by_id = {p["id"]: p for p in c.get(f"/api/games/{g['id']}/plays").json()}
        assert not any("22s" in r for r in plays_by_id[p_short["id"]]["needs_review_reasons"])
        assert any("22s" in r for r in plays_by_id[p_long["id"]]["needs_review_reasons"])

        # Pass 2 tightening p_long (35s -> 10s) strips Long clip note and re-slices clip before Pass 3
        job = db.create_analysis_job(g["id"])
        sr.run_staged_review(
            db=db,
            settings=settings,
            game_id=g["id"],
            job_id=job["id"],
            entries=[(db.get_play(p_long["id"]), clip)],
            stages=[2, 3],
            model_name="m",
            rpm_delay_sec=0,
            team_profile={},
            game_context={},
            sleep_fn=lambda _: None,
            stage_call_fn=lambda **kw: (
                {"is_real_play": True, "phase": "Special Teams", "snap_in_sec": 6.0, "whistle_out_sec": 15.0, "confidence": 0.9}
                if kw["schema"].__name__ == "VerifySchema"
                else {"play_type": "Kickoff", "result": "Gain", "direction": "Middle", "yards_gained": 20, "confidence": 0.9}
            ),
        )
        assert len(resliced) == 1 and resliced[0][0] == 102.5 and resliced[0][1] == 117.0
        assert clip.read_bytes() == b"tightened"
        updated = db.get_play(p_long["id"])
        assert "Long clip" not in updated["notes"]
        assert updated["phase"] == "Special Teams" and updated["play_type"] == "Kickoff"


def test_clear_all_game_plays_preserves_raw_video(tmp_path: Path):
    settings = make_test_settings(tmp_path, gemini_key="fake-key")
    app = create_app(settings=settings, seed_demo=False)
    raw_mp4 = settings.videos_dir / "full_game.mp4"
    raw_mp4.write_bytes(b"raw-full-game-video")

    with TestClient(app) as c:
        db = Database(settings.db_path)
        g = db.create_game(title="ClearTest", video_path=str(raw_mp4), duration_sec=300.0)
        clip_dir = settings.clips_dir / f"game_{g['id']}"
        clip_dir.mkdir(parents=True, exist_ok=True)
        clip_file = clip_dir / "play_1.mp4"
        clip_file.write_bytes(b"clip-bytes")
        proxy_dir = settings.proxies_dir / f"seg_game_{g['id']}"
        proxy_dir.mkdir(parents=True, exist_ok=True)
        (proxy_dir / "local_stage1_curves_v2.npz").write_bytes(b"npz-cache")

        db.create_play(g["id"], {"start_sec": 10.0, "end_sec": 20.0, "status": "confirmed", "clip_path": str(clip_file)})
        db.create_play(g["id"], {"start_sec": 30.0, "end_sec": 40.0, "status": "ai_suggested"})

        res = c.delete(f"/api/games/{g['id']}/plays")
        assert res.status_code == 200
        body = res.json()
        assert body["deleted_count"] == 2
        assert body["clips_removed"] is True
        assert body["proxies_removed"] == 1
        assert body["plays"] == []
        assert db.list_plays(g["id"]) == []
        assert not clip_dir.exists()
        assert not proxy_dir.exists()
        # Raw full-game MP4 and game record are preserved
        assert raw_mp4.is_file()
        assert db.get_game(g["id"]) is not None


def test_cancel_buttons_wired_and_daily_quota_fails_fast(tmp_path: Path):
    import pytest

    from backend import gemini_analyzer as ga
    from backend.pipeline_status import PipelineTracker

    sr.clear_model_quota_cooldowns()

    # 1) Frontend binds both Cancel buttons to cancelPipelineJob
    app_js = (Path(__file__).resolve().parents[1] / "static" / "app.js").read_text(encoding="utf-8")
    assert '$("btnGlobalPipelineCancel").addEventListener("click", cancelPipelineJob)' in app_js
    assert '$("btnCardPipelineCancel").addEventListener("click", cancelPipelineJob)' in app_js

    # 2) Daily quota 429 fails fast on attempt 1 with zero retries/sleeps
    daily_err = RuntimeError(
        "429 RESOURCE_EXHAUSTED. Quota exceeded for metric: generate_content_free_tier_requests, "
        "limit: 20, model: gemini-3.8-flash, description: Generate content requests per day limit exceeded on Free Tier. "
        "Please retry in 21h11m47s."
    )
    assert ga.is_daily_quota_exhausted_error(daily_err)
    assert not ga.is_retryable_stage2_error(daily_err)
    sleeps: list[float] = []
    calls = 0

    def fail_daily():
        nonlocal calls
        calls += 1
        raise daily_err

    with pytest.raises(ga.DailyQuotaExhaustedError):
        ga.call_with_rate_limit_backoff(fail_daily, max_attempts=4, sleep_fn=sleeps.append)
    assert calls == 1 and sleeps == []

    # 3) Transient 429 aborts immediately when cancel_check flips True
    transient_err = RuntimeError("429 RESOURCE_EXHAUSTED: per-minute rate limit, retry in 10s")
    assert not ga.is_daily_quota_exhausted_error(transient_err)
    assert ga.is_retryable_stage2_error(transient_err)
    cancelled_flag = {"v": False}

    def fail_then_cancel():
        cancelled_flag["v"] = True
        raise transient_err

    with pytest.raises(ga._JobCancelledError):
        ga.call_with_rate_limit_backoff(
            fail_then_cancel,
            max_attempts=4,
            sleep_fn=sleeps.append,
            cancel_check=lambda: cancelled_flag["v"],
        )
    assert sleeps == []

    # 4) Staged review aborts remaining clips when all models in chain hit daily quota & preserves completed clips
    from dataclasses import replace

    db = Database(tmp_path / "dq.db")
    settings, g, entries = _mk(db, tmp_path, n=3)
    settings = replace(settings, staged_model_s3="models/gemini-3.8-flash")
    for p, _ in entries:
        db.update_play(p["id"], {"review_stages": "2", "phase": "Offense"})
    job = db.create_analysis_job(g["id"])
    seen_clips: list[str] = []

    def stub_daily(**kw):
        stem = Path(kw["clip_path"]).stem
        seen_clips.append(stem)
        if stem == "c0":
            return {"play_type": "Run", "result": "Gain", "direction": "Left", "yards_gained": 5, "confidence": 0.9}
        raise daily_err

    with pytest.raises(ga.DailyQuotaExhaustedError) as exc_info:
        sr.run_staged_review(
            db=db, settings=settings, game_id=g["id"], job_id=job["id"], entries=entries, stages=[3],
            model_name="models/gemini-3.8-flash", rpm_delay_sec=0, team_profile={}, game_context={},
            stage_call_fn=stub_daily, sleep_fn=lambda _: None,
        )
    assert "1 remaining clip(s) skipped" in str(exc_info.value)
    assert seen_clips == ["c0", "c1"]  # c2 was never attempted
    assert db.get_play(entries[0][0]["id"])["play_type"] == "Run"
    assert "Daily quota exhausted" in db.get_play(entries[1][0]["id"])["notes"]

    # 5) Staged review aborts mid-retry when tracker.request_cancel() is called
    sr.clear_model_quota_cooldowns()
    tracker = PipelineTracker()
    tracker.start(job_type="staged_review", title="CancelTest", game_id=g["id"])
    retry_attempts = 0

    def fail_transient_and_cancel(**kw):
        nonlocal retry_attempts
        retry_attempts += 1
        tracker.request_cancel()
        raise RuntimeError("503 UNAVAILABLE")

    with pytest.raises(ga._JobCancelledError):
        sr.run_staged_review(
            db=db, settings=settings, game_id=g["id"], job_id=job["id"], entries=entries[1:], stages=[3],
            model_name="models/gemini-3.8-flash", rpm_delay_sec=0, team_profile={}, game_context={},
            tracker=tracker, stage_call_fn=fail_transient_and_cancel, sleep_fn=lambda _: None,
        )
    assert retry_attempts == 1
    sr.clear_model_quota_cooldowns()


def test_model_step_down_ladder_on_quota_404_and_503(tmp_path: Path):
    from backend import gemini_analyzer as ga

    sr.clear_model_quota_cooldowns()
    try:
        db = Database(tmp_path / "ladder.db")
        settings, g, entries = _mk(db, tmp_path, n=3)
        for p, _ in entries:
            db.update_play(p["id"], {"review_stages": "2", "phase": "Offense"})
        job = db.create_analysis_job(g["id"])

        assert sr.resolve_stage_model_chain(settings, 3, "m") == [
            "models/gemini-3.8-flash",
            "models/gemini-3.6-flash",
            "models/gemini-3.5-flash-lite",
        ]

        attempts: list[tuple[str, str]] = []
        daily_429 = RuntimeError(
            "429 RESOURCE_EXHAUSTED: Generate content requests per day limit exceeded. Please retry in 12h30m0s."
        )
        not_found_404 = RuntimeError("404 NOT_FOUND: models/gemini-3.6-flash is not found for API version v1beta")

        def ladder_stub(**kw):
            stem = Path(kw["clip_path"]).stem
            m = kw["model_name"]
            attempts.append((stem, m))
            if stem == "c0":
                return {"play_type": "Run", "result": "Gain", "direction": "Middle", "yards_gained": 4, "confidence": 0.9}
            if m == "models/gemini-3.8-flash":
                raise daily_429
            if m == "models/gemini-3.6-flash":
                raise not_found_404
            return {"play_type": "Pass", "result": "Complete", "direction": "Right", "yards_gained": 11, "confidence": 0.85}

        tok: dict = {}
        failed = sr.run_staged_review(
            db=db, settings=settings, game_id=g["id"], job_id=job["id"], entries=entries, stages=[3],
            model_name="m", rpm_delay_sec=0, team_profile={}, game_context={},
            stage_call_fn=ladder_stub, sleep_fn=lambda _: None, tokens_summary_out=tok,
        )
        assert failed == []
        # c0 -> 3.8-flash ok; c1 -> 3.8-flash (429 daily) -> 3.6-flash (404) -> 3.5-flash-lite ok;
        # c2 -> goes straight to 3.5-flash-lite (sticky step-down, no wasted calls!)
        assert attempts == [
            ("c0", "models/gemini-3.8-flash"),
            ("c1", "models/gemini-3.8-flash"),
            ("c1", "models/gemini-3.6-flash"),
            ("c1", "models/gemini-3.5-flash-lite"),
            ("c2", "models/gemini-3.5-flash-lite"),
        ]
        assert tok["models_used"][3] == ["models/gemini-3.8-flash", "models/gemini-3.5-flash-lite"]
        assert db.get_play(entries[1][0]["id"])["play_type"] == "Pass"
        assert db.get_play(entries[2][0]["id"])["play_type"] == "Pass"
        assert sr.is_model_on_cooldown("models/gemini-3.8-flash")
        assert sr.is_model_on_cooldown("models/gemini-3.6-flash")
        assert not sr.is_model_on_cooldown("models/gemini-3.5-flash-lite")

        # Subsequent job skips cooled-down 3.8-flash & 3.6-flash immediately
        next_calls: list[str] = []
        sr.run_staged_review(
            db=db, settings=settings, game_id=g["id"], job_id=job["id"], entries=entries[:1], stages=[3],
            model_name="m", rpm_delay_sec=0, team_profile={}, game_context={}, force=True,
            stage_call_fn=lambda **kw: (
                next_calls.append(kw["model_name"])
                or {"play_type": "Run", "result": "Gain", "direction": "Left", "yards_gained": 3, "confidence": 0.8}
            ),
            sleep_fn=lambda _: None,
        )
        assert next_calls == ["models/gemini-3.5-flash-lite"]

        # Transient 503 falls back for that clip only without permanently benching the primary model
        sr.clear_model_quota_cooldowns()
        s503_calls: list[tuple[str, str]] = []

        def transient_503_stub(**kw):
            stem = Path(kw["clip_path"]).stem
            m = kw["model_name"]
            s503_calls.append((stem, m))
            if stem == "c0" and m == "models/gemini-3.8-flash":
                raise RuntimeError("503 UNAVAILABLE")
            return {"play_type": "Run", "result": "Gain", "direction": "Left", "yards_gained": 6, "confidence": 0.8}

        failed2 = sr.run_staged_review(
            db=db, settings=settings, game_id=g["id"], job_id=job["id"], entries=entries[:2], stages=[3],
            model_name="m", rpm_delay_sec=0, team_profile={}, game_context={}, force=True,
            stage_call_fn=transient_503_stub, sleep_fn=lambda _: None,
        )
        assert failed2 == []
        # c0 fell back to 3.6-flash after 3.8-flash 503 retries; c1 returned to primary 3.8-flash
        assert ("c0", "models/gemini-3.6-flash") in s503_calls
        assert ("c1", "models/gemini-3.8-flash") in s503_calls
        assert not sr.is_model_on_cooldown("models/gemini-3.8-flash")
        assert ga.extract_daily_quota_cooldown_sec(daily_429) == 12 * 3600 + 30 * 60
    finally:
        sr.clear_model_quota_cooldowns()


def test_budget_cap_and_long_clip_fps_cap(tmp_path: Path):
    from dataclasses import replace

    import pytest

    sr.clear_model_quota_cooldowns()
    db = Database(tmp_path / "budget.db")
    settings, g, entries = _mk(db, tmp_path, n=3)
    # Make c0 a 25s clip so Pass 3 caps FPS from 6 -> 4; cap job budget at $0.05
    db.update_play(entries[0][0]["id"], {"start_sec": 10.0, "end_sec": 35.0, "review_stages": "2", "phase": "Offense"})
    for p, _ in entries[1:]:
        db.update_play(p["id"], {"review_stages": "2", "phase": "Offense"})
    settings = replace(settings, staged_max_job_cost_usd=0.05)
    job = db.create_analysis_job(g["id"])

    seen_fps: list[tuple[str, float]] = []

    def costly_stub(**kw):
        stem = Path(kw["clip_path"]).stem
        seen_fps.append((stem, kw["fps"]))
        if kw.get("usage_out") is not None:
            # 20k input ($0.03) + 4k thought/out ($0.03) = $0.06 on 3.8-flash -> crosses $0.05 cap after clip 1
            kw["usage_out"].update({"total_tokens": 24000, "input_tokens": 20000, "output_tokens": 500, "thought_tokens": 3500})
        return {"play_type": "Run", "result": "Gain", "direction": "Middle", "yards_gained": 4, "confidence": 0.9}

    tok: dict = {}
    with pytest.raises(sr.BudgetLimitReachedError) as exc_info:
        sr.run_staged_review(
            db=db, settings=settings, game_id=g["id"], job_id=job["id"], entries=entries, stages=[3],
            model_name="m", rpm_delay_sec=0, team_profile={}, game_context={},
            stage_call_fn=costly_stub, sleep_fn=lambda _: None, tokens_summary_out=tok,
        )
    assert "budget cap" in str(exc_info.value) and "2 clip(s) left" in str(exc_info.value)
    # Only clip 0 ran (and its 25s duration capped Pass 3 FPS to 4); clips 1 & 2 were not called
    assert seen_fps == [("c0", 4)]
    assert db.get_play(entries[0][0]["id"])["play_type"] == "Run"
    assert tok["est_cost_usd"] == 0.06
    assert round(sr.estimate_call_cost_usd("models/gemini-3.5-flash-lite", {"input_tokens": 10000, "output_tokens": 1000}), 6) == 0.0055


def test_pass3_phase_override_incomplete_zero_yards_and_tail_rescue(tmp_path: Path):
    sr.clear_model_quota_cooldowns()

    # 1) Pass 3 overrides Pass 2's wrong Offense -> Defense when opponent snaps the ball
    fixed_def = sr.apply_tag_result(
        {"phase": "Offense", "review_stages": "2", "notes": ""},
        {"phase": "Defense", "play_type": "Run", "result": "Gain", "direction": "Left", "yards_gained": 4, "confidence": 0.9},
    )
    assert fixed_def["phase"] == "Defense"

    # 2) Incomplete forces yards_gained=0; Sack forces negative yards if positive was returned
    inc = sr.apply_tag_result(
        {"phase": "Offense", "review_stages": "2", "notes": ""},
        {"phase": "Offense", "play_type": "Pass", "result": "Incomplete", "direction": "Right", "yards_gained": 7, "confidence": 0.8},
    )
    assert inc["yards_gained"] == 0
    sack = sr.apply_tag_result(
        {"phase": "Offense", "review_stages": "2", "notes": ""},
        {"phase": "Defense", "play_type": "Pass", "result": "Sack", "direction": "Middle", "yards_gained": 6, "confidence": 0.9},
    )
    assert sack["yards_gained"] == -6 and sack["phase"] == "Defense"

    # 3) Pass 2 tail rescue recovers a late snap hiding at the end of a 35s clip
    db = Database(tmp_path / "tail.db")
    settings, g, entries = _mk(db, tmp_path, n=1)
    p0, clip0 = entries[0]
    db.update_play(p0["id"], {"start_sec": 485.0, "end_sec": 520.0})  # 35s clip like #9
    job = db.create_analysis_job(g["id"])
    call_offsets: list[tuple[float | None, float | None]] = []

    def tail_stub(**kw):
        so = kw.get("start_offset_sec")
        eo = kw.get("end_offset_sec")
        call_offsets.append((so, eo))
        if so is None:
            return {"is_real_play": False, "phase": "Unknown", "confidence": 0.25, "notes": "huddle walkup"}
        # Late snap at 6.0s into the 15s tail (i.e. 26.0s into the 35s clip)
        return {"is_real_play": True, "phase": "Offense", "snap_in_sec": 6.0, "whistle_out_sec": 13.0, "confidence": 0.9}

    failed = sr.run_staged_review(
        db=db, settings=settings, game_id=g["id"], job_id=job["id"], entries=[(db.get_play(p0["id"]), clip0)],
        stages=[2], model_name="m", rpm_delay_sec=0, team_profile={}, game_context={},
        stage_call_fn=tail_stub, sleep_fn=lambda _: None,
    )
    assert failed == []
    assert call_offsets == [(None, None), (20.0, 35.0)]
    rescued = db.get_play(p0["id"])
    assert rescued["stage2_status"] == "pending" and rescued["phase"] == "Offense"
    # 485.0 + (20.0 + 6.0 - 3.5) = 507.5 .. 485.0 + (20.0 + 13.0 + 2.0) = 520.0
    assert rescued["start_sec"] == 507.5 and rescued["end_sec"] == 520.0

    # 4) Frontend exposes gap warning rows, safe jumpToGap/freeSeekMode, and long dead-ball warning
    app_js = (Path(__file__).resolve().parents[1] / "static" / "app.js").read_text(encoding="utf-8")
    assert "gap-warning-row" in app_js and "Possible missed play" in app_js
    assert "hide a late snap" in app_js
    assert "mobile-gap-chip" in app_js
    assert "getActiveGame(" not in app_js
    assert "function jumpToGap(" in app_js and "state.freeSeekMode" in app_js
    assert "(current .env)" in app_js

    # 5) Pass 2 live rescue strips stale [DEAD BALL] tag so bulk delete won't remove a rescued play
    rescued_live = sr.apply_verify_result(
        {"start_sec": 100.0, "end_sec": 120.0, "stage2_status": "dead_ball", "notes": "[LOCAL Stage 1] [DEAD BALL] huddle only"},
        {"is_real_play": True, "phase": "Defense", "snap_in_sec": 5.0, "whistle_out_sec": 12.0, "confidence": 0.9},
    )
    assert "DEAD BALL" not in rescued_live["notes"] and rescued_live["stage2_status"] == "pending" and rescued_live["needs_review"] == 0

    # 6) Pass 3 prompt omits Pass 2's faulty phase guess, adds ol_jersey_color, flags Unknown phase & ST contradictions, and negates Loss yards
    tag_p = sr.build_tag_prompt({}, {}, "Offense")
    assert "Prior low-fps unit guess" not in tag_p and "ol_jersey_color" in tag_p
    unk_phase = sr.apply_tag_result(
        {"phase": "Offense", "review_stages": "2", "notes": ""},
        {"phase": "Unknown", "play_type": "Run", "result": "Loss", "yards_gained": 4, "confidence": 0.8},
    )
    assert unk_phase["needs_review"] == 1 and unk_phase["yards_gained"] == -4
    st_contra = sr.apply_tag_result(
        {"phase": "Offense", "review_stages": "2", "notes": ""},
        {"pre_snap_set": "punt_deep", "phase": "Offense", "play_type": "Pass", "result": "Incomplete", "yards_gained": 0, "confidence": 0.8},
    )
    assert st_contra["needs_review"] == 1


def test_longer_trials_orphan_whistle_presnap_set_and_drive_coherence(tmp_path: Path):
    import numpy as np

    from backend import local_stage1 as ls1

    # 1) Trial dropdown offers 15m, 30m, 1h, and Full Game (no 2m/5m/10m clutter)
    html = (Path(__file__).resolve().parents[1] / "static" / "index.html").read_text(encoding="utf-8")
    assert 'value="900">Trial: first 15 min<' in html
    assert 'value="1800">Trial: first 30 min<' in html
    assert 'value="3600">Trial: first 1 hour<' in html
    assert 'value="300">Trial: first 5 min' not in html
    assert 'value="600">Trial: first 10 min' not in html

    # 2) Orphan-whistle fallback catches a play during constant camera pan, picks cluster peak, and never overlaps earlier play
    fps = 5
    dur_sec = 90
    diffs = np.full(dur_sec * fps, 5.0, dtype=np.float32)  # constant pan prevents motion SET->SNAP trigger
    ratios = np.full(dur_sec, 1.0, dtype=np.float32)
    ratios[42] = 2.7  # minor whistle earlier in cluster
    ratios[45] = 4.5  # peak play-end whistle 3s later -> peak should win
    found = ls1.detect_plays_from_curves(diffs, ratios, fps=fps)
    assert len(found) == 1
    assert found[0]["whistle_detected"] is True and found[0]["whistle_sec"] == 45.0
    assert found[0]["start_sec"] == 33.0 and found[0]["end_sec"] == 48.0
    assert "whistle-only" in found[0]["notes"]
    # Legacy quirk mode stays strictly unchanged (0 plays when motion never settled)
    assert ls1.detect_plays_from_curves(diffs, ratios, fps=fps, legacy_quirk_mode=True) == []

    # Motion play after frozen black frame (base == 0.0) is NOT mislabelled whistle-only,
    # and a nearby orphan whistle 9s after its end is clamped so it never overlaps!
    diffs2 = np.zeros(90 * fps, dtype=np.float32)
    diffs2[20 * fps : 24 * fps] = 6.0  # burst at t=20s after base=0.0
    ratios2 = np.full(90, 1.0, dtype=np.float32)
    ratios2[25] = 3.0  # play-end whistle at 25s -> play ends at 28.0s
    ratios2[37] = 3.5  # orphan whistle at 37s (9s after 28s) -> start clamped to 28.0s (no overlap!)
    found2 = ls1.detect_plays_from_curves(diffs2, ratios2, fps=fps)
    assert len(found2) == 2
    assert "whistle-only" not in found2[0]["notes"]
    assert "whistle-only" in found2[1]["notes"]
    assert found2[1]["start_sec"] >= found2[0]["end_sec"]

    # 3) pre_snap_set populates generic formation when blank (and does not overwrite existing formation)
    p_shot = sr.apply_tag_result(
        {"phase": "Offense", "formation": "", "review_stages": "2", "notes": ""},
        {"pre_snap_set": "shotgun", "phase": "Offense", "play_type": "Pass", "result": "Complete", "yards_gained": 9, "confidence": 0.9},
    )
    assert p_shot["formation"] == "Shotgun" and p_shot["formation_source"] == "generic"
    p_keep = sr.apply_tag_result(
        {"phase": "Offense", "formation": "Trips Right", "review_stages": "2", "notes": ""},
        {"pre_snap_set": "shotgun", "phase": "Offense", "play_type": "Pass", "result": "Complete", "yards_gained": 9, "confidence": 0.9},
    )
    assert "formation" not in p_keep

    # 4) Pass 3 passes drive context of previous live play, flags isolated flip, and clears stale flip tag once fixed
    sr.clear_model_quota_cooldowns()
    db = Database(tmp_path / "drive.db")
    settings, g, entries = _mk(db, tmp_path, n=3)
    for idx_e, (p, _) in enumerate(entries):
        db.update_play(p["id"], {"start_sec": 100.0 + idx_e * 45.0, "end_sec": 108.0 + idx_e * 45.0, "review_stages": "2", "phase": "Defense"})
    job = db.create_analysis_job(g["id"])
    seen_prompts: list[str] = []
    call_i = 0

    def drive_stub(**kw):
        nonlocal call_i
        seen_prompts.append(kw["prompt"])
        phase = "Offense" if call_i == 1 else "Defense"  # middle play erroneously flips to Offense
        call_i += 1
        return {"pre_snap_set": "shotgun", "phase": phase, "play_type": "Run", "result": "Gain", "direction": "Middle", "yards_gained": 3, "confidence": 0.85}

    sr.run_staged_review(
        db=db, settings=settings, game_id=g["id"], job_id=job["id"], entries=entries, stages=[3],
        model_name="m", rpm_delay_sec=0, team_profile={}, game_context={},
        stage_call_fn=drive_stub, sleep_fn=lambda _: None,
    )
    assert "Previous live play context" not in seen_prompts[0]
    assert "Previous live play context" not in seen_prompts[1]
    mid = db.get_play(entries[1][0]["id"])
    assert mid["needs_review"] == 1 and "Check Off/Def: isolated Offense between Defense plays" in mid["notes"]

    # Fixing the middle play clears the stale [Check Off/Def: ...] warning automatically
    db.update_play(entries[1][0]["id"], {"phase": "Defense"})
    assert sr.flag_isolated_phase_flips(db, g["id"]) == []
    assert "Check Off/Def" not in db.get_play(entries[1][0]["id"])["notes"]

    # Subset Pass 3 run on ONLY clip 2 stays isolated from prev_play_context (no drive-wide phase lock)
    subset_prompts: list[str] = []
    sr.run_staged_review(
        db=db, settings=settings, game_id=g["id"], job_id=job["id"], entries=[entries[2]], stages=[3],
        model_name="m", rpm_delay_sec=0, team_profile={}, game_context={}, force=True,
        stage_call_fn=lambda **kw: (
            subset_prompts.append(kw["prompt"])
            or {"pre_snap_set": "shotgun", "phase": "Defense", "play_type": "Run", "result": "Gain", "direction": "Middle", "yards_gained": 2, "confidence": 0.85}
        ),
        sleep_fn=lambda _: None,
    )
    assert len(subset_prompts) == 1 and "Previous live play context" not in subset_prompts[0]

    # 5) Speed buttons include 2x, 3x, 4x; cache-buster bumped to 20261230c
    assert 'data-speed="2">2x<' in html
    assert 'data-speed="3">3x<' in html
    assert 'data-speed="4">4x<' in html
    assert "?v=20261230d" in html

    # 6) Calm-rewind catches a real snap burst occurring 2.0s after a huddle-break clip settles into calm
    diffs_h = np.full(40 * fps, 2.0, dtype=np.float32)  # calm baseline = 2.0
    diffs_h[5 * fps : 9 * fps] = 6.0                   # huddle break burst 5s..9s
    # 9s..14s stays calm (2.0); ends via calm at ~14s (wait: calm_start_off=3.0s, calm_steps=2.0s)
    diffs_h[14 * fps : 18 * fps] = 7.0                 # real snap burst right after calm!
    ratios_h = np.full(40, 1.0, dtype=np.float32)
    huddle_plays = ls1.detect_plays_from_curves(diffs_h, ratios_h, fps=fps)
    assert len(huddle_plays) == 2
    assert huddle_plays[1]["start_sec"] <= 14.0 <= huddle_plays[1]["end_sec"]

    # 7) extract_clip_keyframes_jpeg returns [] gracefully when ffmpeg is unavailable or clip missing
    assert sr.extract_clip_keyframes_jpeg(tmp_path / "missing.mp4", 10.0) == []


def test_local_camera_pan_telemetry_inline_resize_and_extra_guidelines(tmp_path: Path, monkeypatch):
    import numpy as np

    # 1) Synthetic fast sustained pan right: vertical stripe shifts LEFT 6px/frame (camera pans RIGHT)
    n_frames, h, w = 16, 90, 160
    pan_frames = np.zeros((n_frames, h, w), dtype=np.float32)
    for i in range(n_frames):
        col = (120 - i * 6) % w
        pan_frames[i, 15:75, col : min(w, col + 6)] = 220.0
    m_pan = sr.compute_horizontal_pan_metrics(pan_frames)
    assert m_pan["net_pan_pct"] > 0.45
    h_pan = sr.format_camera_pan_hint(m_pan)
    assert "fast sustained pan" in h_pan and "right" in h_pan and "Punt, Kickoff, or Deep Pass" in h_pan

    # 2) Stationary frames: camera parked near LOS
    still_frames = np.zeros((n_frames, h, w), dtype=np.float32)
    still_frames[:, 15:75, 76:84] = 200.0
    m_still = sr.compute_horizontal_pan_metrics(still_frames)
    assert m_still["total_abs_pan_pct"] <= 0.18
    h_still = sr.format_camera_pan_hint(m_still)
    assert "parked near LOS" in h_still and "Inside Run, Sack" in h_still

    # 3) Helpers degrade gracefully when ffmpeg is unavailable
    monkeypatch.setattr(sr.shutil, "which", lambda _: None)
    fake_clip = tmp_path / "big.mp4"
    fake_clip.write_bytes(b"0" * 2048)
    assert sr.extract_clip_camera_pan_hint(fake_clip) == ""
    assert sr.transcode_clip_for_inline_upload(fake_clip, max_height=720, max_bytes=1024) is None

    # 4) New macro football cues appear in Pass 3 prompt
    t_prompt = sr.build_tag_prompt({}, {}, "")
    assert "VEO CAMERA CUES" in t_prompt
    assert "walking straight back to the exact same yard line" in t_prompt or "walks straight back to the exact same yard line" in t_prompt
    assert "Turnover (INT / Fumble)" in t_prompt
    assert "play-action bootleg" in t_prompt
    assert "interior OL pulling laterally behind the line" in t_prompt


def test_punt_cues_horizon_pan_and_possession_flip_recheck(tmp_path: Path):
    import numpy as np

    # 1) Horizon-band phase-normalized FFT ignores opposite-moving foreground bench clutter (y>=55%)
    n_frames, h, w = 12, 135, 240
    frames = np.zeros((n_frames, h, w), dtype=np.float32)
    for i in range(n_frames):
        # Background upper-field stripe shifts LEFT 7px/frame -> camera pans RIGHT
        bg_col = (150 - i * 7) % w
        frames[i, 24:62, bg_col : min(w, bg_col + 6)] = 200.0
        # Near-sideline foreground bench player shifts RIGHT 12px/frame in bottom half (y >= 75)
        fg_col = (40 + i * 12) % w
        frames[i, 78:130, fg_col : min(w, fg_col + 24)] = 250.0
    m_hor = sr.compute_horizontal_pan_metrics(frames)
    assert m_hor["net_pan_pct"] > 0.28  # 11 * 7 / 240 = +0.3208

    # 2) Moderate sustained pan hint explicitly includes Punt
    h_mod = sr.format_camera_pan_hint({"frames": 10.0, "net_pan_pct": -0.25, "total_abs_pan_pct": 0.26, "max_step_pct": 0.05})
    assert "Punt" in h_mod and "left" in h_mod

    # 3) Painted 5-yard stripe and anti-handoff Punt cues appear in Pass 3 prompt
    t_prompt = sr.build_tag_prompt({}, {}, "")
    assert "2 to 3 full 5-yard stripes" in t_prompt
    assert "NEVER hallucinate a 'handoff / Run'" in t_prompt
    assert "mass downfield release" in t_prompt

    # 4) find_possession_flip_candidates catches sustained flip, skips ST/INT/Fumble/TD/Penalty and 1-play blips
    sample = [
        {"id": 1, "start_sec": 10.0, "end_sec": 20.0, "stage2_status": "done", "phase": "Defense", "play_type": "Run", "result": "Gain", "status": "ai_suggested"},
        {"id": 2, "start_sec": 60.0, "end_sec": 70.0, "stage2_status": "done", "phase": "Defense", "play_type": "Run", "result": "Gain", "status": "ai_suggested"},
        {"id": 3, "start_sec": 110.0, "end_sec": 120.0, "stage2_status": "done", "phase": "Offense", "play_type": "Pass", "result": "Incomplete", "status": "ai_suggested"},
        {"id": 4, "start_sec": 150.0, "end_sec": 160.0, "stage2_status": "done", "phase": "Offense", "play_type": "Run", "result": "Gain", "status": "ai_suggested"},
    ]
    cands = sr.find_possession_flip_candidates(sample)
    assert [(a["id"], b["id"]) for a, b in cands] == [(2, 3)]
    # Explaining plays & 1-play isolated blip are skipped
    explained = [
        {**sample[1], "result": "INT"},
        sample[2],
    ]
    assert sr.find_possession_flip_candidates(explained) == []
    blip = [
        {"id": 1, "start_sec": 10.0, "end_sec": 20.0, "stage2_status": "done", "phase": "Defense", "play_type": "Run", "result": "Gain", "status": "ai_suggested"},
        {"id": 2, "start_sec": 50.0, "end_sec": 60.0, "stage2_status": "done", "phase": "Offense", "play_type": "Run", "result": "Gain", "status": "ai_suggested"},
        {"id": 3, "start_sec": 90.0, "end_sec": 100.0, "stage2_status": "done", "phase": "Defense", "play_type": "Run", "result": "Gain", "status": "ai_suggested"},
    ]
    assert sr.find_possession_flip_candidates(blip) == []

    # 5) End-to-end run_staged_review re-checks Defense Run +13 before two Offense plays and upgrades to Special Teams / Punt
    sr.clear_model_quota_cooldowns()
    db = Database(tmp_path / "flip.db")
    settings, g, entries = _mk(db, tmp_path, n=4)
    for idx_e, (p, _) in enumerate(entries):
        db.update_play(p["id"], {"start_sec": 100.0 + idx_e * 45.0, "end_sec": 110.0 + idx_e * 45.0, "review_stages": "2", "phase": "Defense"})
    job = db.create_analysis_job(g["id"])
    seen: list[tuple[str, bool]] = []

    def flip_stub(**kw):
        stem = Path(kw["clip_path"]).stem
        is_recheck = "POSSESSION-FLIP RE-CHECK" in kw["prompt"]
        seen.append((stem, is_recheck))
        if stem == "c0":
            return {"pre_snap_set": "shotgun", "phase": "Defense", "play_type": "Run", "result": "Gain", "direction": "Middle", "yards_gained": 3, "confidence": 0.9}
        if stem == "c1":
            if is_recheck:
                return {"pre_snap_set": "punt_deep", "phase": "Special Teams", "play_type": "Punt", "result": "Gain", "direction": "Middle", "yards_gained": 35, "confidence": 0.95, "notes": "Punt downed downfield"}
            return {"pre_snap_set": "shotgun", "phase": "Defense", "play_type": "Run", "result": "Gain", "direction": "Left", "yards_gained": 13, "confidence": 0.95, "notes": "Handoff left"}
        return {"pre_snap_set": "shotgun", "phase": "Offense", "play_type": "Pass", "result": "Complete", "direction": "Right", "yards_gained": 8, "confidence": 0.9}

    failed = sr.run_staged_review(
        db=db, settings=settings, game_id=g["id"], job_id=job["id"], entries=entries, stages=[3],
        model_name="m", rpm_delay_sec=0, team_profile={}, game_context={},
        stage_call_fn=flip_stub, sleep_fn=lambda _: None,
    )
    assert failed == []
    assert seen == [("c0", False), ("c1", False), ("c2", False), ("c3", False), ("c1", True)]
    upgraded = db.get_play(entries[1][0]["id"])
    assert upgraded["phase"] == "Special Teams" and upgraded["play_type"] == "Punt" and upgraded["yards_gained"] == 35


def test_staged_tag_modes_hybrid_pro_and_overnight_batch(tmp_path: Path, monkeypatch):
    import json

    from google import genai
    from google.genai import types

    from backend import gemini_analyzer as ga

    # 1) resolve_tag_mode_config for all 4 presets
    settings_base = make_test_settings(tmp_path, gemini_key="fake-key")
    assert sr.resolve_tag_mode_config("baseline", settings_base) == {
        "mode": "baseline", "fps_s3": settings_base.staged_fps_s3, "keyframe_count": 2,
        "use_pro_escalation": False, "use_batch_api": False,
    }
    assert sr.resolve_tag_mode_config("hybrid", settings_base) == {
        "mode": "hybrid", "fps_s3": 2, "keyframe_count": 5,
        "use_pro_escalation": False, "use_batch_api": False,
    }
    assert sr.resolve_tag_mode_config("hybrid_pro", settings_base) == {
        "mode": "hybrid_pro", "fps_s3": settings_base.staged_fps_s3, "keyframe_count": 2,
        "use_pro_escalation": True, "use_batch_api": False,
    }
    assert sr.resolve_tag_mode_config("hybrid_pro_batch", settings_base) == {
        "mode": "hybrid_pro_batch", "fps_s3": settings_base.staged_fps_s3, "keyframe_count": 2,
        "use_pro_escalation": True, "use_batch_api": True,
    }

    # 1b) Gemini 2.5 Pro uses thinking_budget while Gemini 3.x keeps thinking_level
    cfg_25 = ga.build_gemini_generation_config(thinking_level="medium", response_schema=sr.TagSchema, max_output_tokens=4096, model_name="models/gemini-2.5-pro")
    assert cfg_25.thinking_config.thinking_budget == 2048
    assert cfg_25.thinking_config.thinking_level is None
    cfg_3x = ga.build_gemini_generation_config(thinking_level="medium", response_schema=sr.TagSchema, max_output_tokens=4096, model_name="models/gemini-3.8-flash")
    assert str(cfg_3x.thinking_config.thinking_level).lower().endswith("medium")

    # 2) find_hard_escalation_candidates skips confirmed, exclude_ids, and clear pre-snap penalties
    cands = sr.find_hard_escalation_candidates(
        [
            {"id": 1, "start_sec": 10.0, "stage2_status": "done", "status": "ai_suggested", "phase": "Offense", "play_type": "Run", "result": "Gain", "ai_confidence": 0.90, "needs_review": 0},
            {"id": 2, "start_sec": 20.0, "stage2_status": "done", "status": "ai_suggested", "phase": "Offense", "play_type": "Unknown", "result": "Penalty", "ai_confidence": 0.90, "needs_review": 0},
            {"id": 3, "start_sec": 30.0, "stage2_status": "done", "status": "ai_suggested", "phase": "Offense", "play_type": "Unknown", "result": "Gain", "ai_confidence": 0.90, "needs_review": 0},
            {"id": 4, "start_sec": 40.0, "stage2_status": "done", "status": "ai_suggested", "phase": "Defense", "play_type": "Run", "result": "Gain", "ai_confidence": 0.60, "needs_review": 0},
            {"id": 5, "start_sec": 50.0, "stage2_status": "done", "status": "confirmed", "phase": "Defense", "play_type": "Unknown", "result": "Gain", "ai_confidence": 0.30, "needs_review": 1},
            {"id": 6, "start_sec": 60.0, "stage2_status": "done", "status": "ai_suggested", "phase": "Defense", "play_type": "Pass", "result": "Complete", "ai_confidence": 0.85, "needs_review": 1},
            {"id": 7, "start_sec": 70.0, "stage2_status": "done", "status": "ai_suggested", "phase": "Defense", "play_type": "Run", "result": "Gain", "ai_confidence": 0.50, "needs_review": 0},
        ],
        exclude_ids={7},
    )
    assert [p["id"] for p in cands] == [3, 4, 6]

    # 3) hybrid mode passes fps=2 and keyframe_count=5
    sr.clear_model_quota_cooldowns()
    db_h = Database(tmp_path / "hybrid.db")
    settings, g, entries = _mk(db_h, tmp_path, n=1)
    db_h.update_play(entries[0][0]["id"], {"review_stages": "2", "phase": "Offense"})
    job_h = db_h.create_analysis_job(g["id"])
    seen_h: list[tuple[float, int]] = []
    sr.run_staged_review(
        db=db_h, settings=settings, game_id=g["id"], job_id=job_h["id"], entries=entries, stages=[3],
        model_name="m", rpm_delay_sec=0, team_profile={}, game_context={}, staged_tag_mode="hybrid",
        stage_call_fn=lambda **kw: (
            seen_h.append((kw["fps"], kw.get("keyframe_count")))
            or {"pre_snap_set": "shotgun", "phase": "Offense", "play_type": "Run", "result": "Gain", "direction": "Middle", "yards_gained": 4, "confidence": 0.9}
        ),
        sleep_fn=lambda _: None,
    )
    assert seen_h == [(2, 5)]

    # 4) hybrid_pro escalates possession flip AND low-confidence clip to 3.8-flash (high thinking + 5 stills), with 404 step-down and no double escalation
    assert "NEVER force a normal Incomplete Pass into a" in sr.build_possession_flip_addendum("Offense", "Defense", "Pass", "Incomplete")
    sr.clear_model_quota_cooldowns()
    db_p = Database(tmp_path / "pro.db")
    settings, g, entries = _mk(db_p, tmp_path, n=4)
    for idx_e, (p, _) in enumerate(entries):
        db_p.update_play(p["id"], {"start_sec": 100.0 + idx_e * 45.0, "end_sec": 110.0 + idx_e * 45.0, "review_stages": "2", "phase": "Defense"})
    job_p = db_p.create_analysis_job(g["id"])
    calls_p: list[tuple[str, str, bool, bool, str, int | None]] = []

    def pro_stub(**kw):
        stem = Path(kw["clip_path"]).stem
        m = kw["model_name"]
        is_flip = "POSSESSION-FLIP RE-CHECK" in kw["prompt"]
        is_esc = "PRO SECOND-OPINION ESCALATION" in kw["prompt"]
        calls_p.append((stem, m, is_flip, is_esc, kw["thinking_level"], kw.get("keyframe_count")))
        if (is_flip or is_esc) and m == "models/gemini-3.8-flash":
            raise RuntimeError("404 NOT_FOUND: simulated escalation 404")
        if stem == "c0":
            if is_esc:
                return {"pre_snap_set": "shotgun", "phase": "Defense", "play_type": "Screen", "result": "Loss", "direction": "Left", "yards_gained": -2, "confidence": 0.92}
            return {"pre_snap_set": "shotgun", "phase": "Defense", "play_type": "Run", "result": "Gain", "direction": "Left", "yards_gained": 2, "confidence": 0.55}
        if stem == "c1":
            if is_flip:
                return {"pre_snap_set": "punt_deep", "phase": "Special Teams", "play_type": "Punt", "result": "Gain", "direction": "Middle", "yards_gained": 38, "confidence": 0.95}
            return {"pre_snap_set": "shotgun", "phase": "Defense", "play_type": "Run", "result": "Gain", "direction": "Left", "yards_gained": 13, "confidence": 0.60}
        return {"pre_snap_set": "shotgun", "phase": "Offense", "play_type": "Pass", "result": "Complete", "direction": "Right", "yards_gained": 8, "confidence": 0.9}

    tok_p: dict = {}
    failed_p = sr.run_staged_review(
        db=db_p, settings=settings, game_id=g["id"], job_id=job_p["id"], entries=entries, stages=[3],
        model_name="m", rpm_delay_sec=0, team_profile={}, game_context={}, staged_tag_mode="hybrid_pro",
        stage_call_fn=pro_stub, sleep_fn=lambda _: None, tokens_summary_out=tok_p,
    )
    assert failed_p == []
    assert tok_p["staged_tag_mode"] == "hybrid_pro"
    # c1 escalated via flip (high thinking + 5 stills; steps down 3.8-flash -> 3.6-flash), NOT double-escalated by hard check
    assert ("c1", "models/gemini-3.8-flash", True, False, "high", 5) in calls_p
    assert ("c1", "models/gemini-3.6-flash", True, False, "high", 5) in calls_p
    assert not any(c[0] == "c1" and c[3] for c in calls_p)
    assert ("c0", "models/gemini-3.6-flash", False, True, "high", 5) in calls_p
    assert db_p.get_play(entries[0][0]["id"])["play_type"] == "Screen"
    assert db_p.get_play(entries[1][0]["id"])["play_type"] == "Punt"

    # 4a) Boundary-next fallback: when cur_p stays Defense Run +10, next_p (misread Offense Pass Inc) gets checked -> Punt & clears cur_p flag
    sr.clear_model_quota_cooldowns()
    db_n = Database(tmp_path / "bnext.db")
    settings, g_n, entries_n = _mk(db_n, tmp_path, n=4)
    for idx_e, (p, _) in enumerate(entries_n):
        db_n.update_play(p["id"], {"start_sec": 100.0 + idx_e * 45.0, "end_sec": 110.0 + idx_e * 45.0, "review_stages": "2", "phase": "Defense"})
    job_n = db_n.create_analysis_job(g_n["id"])
    bnext_seen: list[tuple[str, bool, bool]] = []

    def bnext_stub(**kw):
        stem = Path(kw["clip_path"]).stem
        is_flip = "POSSESSION-FLIP RE-CHECK" in kw["prompt"]
        is_bnext = "BOUNDARY-NEXT RE-CHECK" in kw["prompt"]
        bnext_seen.append((stem, is_flip, is_bnext))
        if stem in ("c0", "c1"):
            return {"pre_snap_set": "shotgun", "phase": "Defense", "play_type": "Run", "result": "Gain", "direction": "Right", "yards_gained": 10, "confidence": 0.95}
        if stem == "c2":
            if is_bnext:
                return {"pre_snap_set": "punt_deep", "phase": "Special Teams", "play_type": "Punt", "result": "Gain", "direction": "Left", "yards_gained": 35, "confidence": 0.95}
            return {"pre_snap_set": "shotgun", "phase": "Offense", "play_type": "Pass", "result": "Incomplete", "direction": "Left", "yards_gained": 0, "confidence": 0.85}
        return {"pre_snap_set": "shotgun", "phase": "Offense", "play_type": "Pass", "result": "Complete", "direction": "Right", "yards_gained": 8, "confidence": 0.95}

    sr.run_staged_review(
        db=db_n, settings=settings, game_id=g_n["id"], job_id=job_n["id"], entries=entries_n, stages=[3],
        model_name="m", rpm_delay_sec=0, team_profile={}, game_context={}, staged_tag_mode="hybrid_pro",
        stage_call_fn=bnext_stub, sleep_fn=lambda _: None,
    )
    assert ("c1", True, False) in bnext_seen
    assert ("c2", False, True) in bnext_seen
    assert db_n.get_play(entries_n[2][0]["id"])["play_type"] == "Punt"
    assert db_n.get_play(entries_n[2][0]["id"])["phase"] == "Special Teams"
    assert "Check possession flip" not in db_n.get_play(entries_n[1][0]["id"])["notes"]
    assert db_n.get_play(entries_n[1][0]["id"])["needs_review"] == 0

    # 4b) Unverified TD followed by regular scrimmage play triggers re-check -> flipped to Incomplete 0 yd
    td_pairs = sr.find_unverified_td_candidates(
        [
            {"id": 1, "start_sec": 10.0, "end_sec": 20.0, "stage2_status": "done", "status": "ai_suggested", "phase": "Offense", "play_type": "Pass", "result": "TD"},
            {"id": 2, "start_sec": 80.0, "end_sec": 90.0, "stage2_status": "done", "status": "ai_suggested", "phase": "Offense", "play_type": "Run", "result": "Gain"},
            {"id": 3, "start_sec": 120.0, "end_sec": 130.0, "stage2_status": "done", "status": "ai_suggested", "phase": "Offense", "play_type": "Pass", "result": "TD"},
            {"id": 4, "start_sec": 160.0, "end_sec": 170.0, "stage2_status": "done", "status": "ai_suggested", "phase": "Special Teams", "play_type": "PAT", "result": "Gain"},
        ]
    )
    assert [(a["id"], b["id"]) for a, b in td_pairs] == [(1, 2)]

    sr.clear_model_quota_cooldowns()
    db_td = Database(tmp_path / "td.db")
    settings, g_td, entries_td = _mk(db_td, tmp_path, n=2)
    db_td.update_play(entries_td[0][0]["id"], {"start_sec": 100.0, "end_sec": 110.0, "review_stages": "2", "phase": "Offense"})
    db_td.update_play(entries_td[1][0]["id"], {"start_sec": 165.0, "end_sec": 175.0, "review_stages": "2", "phase": "Offense"})
    job_td = db_td.create_analysis_job(g_td["id"])
    td_seen: list[tuple[str, bool]] = []

    def td_stub(**kw):
        stem = Path(kw["clip_path"]).stem
        is_td_re = "UNVERIFIED TD RE-CHECK" in kw["prompt"]
        td_seen.append((stem, is_td_re))
        if stem == "c0":
            if is_td_re:
                return {"pre_snap_set": "shotgun", "phase": "Offense", "play_type": "Pass", "result": "Incomplete", "direction": "Right", "yards_gained": 0, "confidence": 0.95}
            return {"pre_snap_set": "shotgun", "phase": "Offense", "play_type": "Pass", "result": "TD", "direction": "Right", "yards_gained": 36, "confidence": 0.9}
        return {"pre_snap_set": "shotgun", "phase": "Offense", "play_type": "Run", "result": "Gain", "direction": "Middle", "yards_gained": 2, "confidence": 0.9}

    sr.run_staged_review(
        db=db_td, settings=settings, game_id=g_td["id"], job_id=job_td["id"], entries=entries_td, stages=[3],
        model_name="m", rpm_delay_sec=0, team_profile={}, game_context={}, staged_tag_mode="baseline",
        stage_call_fn=td_stub, sleep_fn=lambda _: None,
    )
    assert td_seen == [("c0", False), ("c1", False), ("c0", True)]
    fixed_td = db_td.get_play(entries_td[0][0]["id"])
    assert fixed_td["result"] == "Incomplete" and fixed_td["yards_gained"] == 0

    # 4c) INT vs. Punt re-check: unconfirmed Pass/INT gets high-thinking + 5-still re-check -> Punt
    int_cands = sr.find_unverified_int_candidates(
        [
            {"id": 1, "start_sec": 10.0, "stage2_status": "done", "status": "ai_suggested", "phase": "Offense", "play_type": "Pass", "result": "INT"},
            {"id": 2, "start_sec": 50.0, "stage2_status": "done", "status": "confirmed", "phase": "Offense", "play_type": "Pass", "result": "INT"},
            {"id": 3, "start_sec": 90.0, "stage2_status": "done", "status": "ai_suggested", "phase": "Offense", "play_type": "Pass", "result": "INT"},
        ],
        exclude_ids={3},
    )
    assert [p["id"] for p in int_cands] == [1]

    sr.clear_model_quota_cooldowns()
    db_int = Database(tmp_path / "intpunt.db")
    settings, g_int, entries_int = _mk(db_int, tmp_path, n=1)
    db_int.update_play(entries_int[0][0]["id"], {"review_stages": "2", "phase": "Offense"})
    job_int = db_int.create_analysis_job(g_int["id"])
    int_seen: list[tuple[bool, str, int | None]] = []

    def int_stub(**kw):
        is_int_re = "INT vs. PUNT RE-CHECK" in kw["prompt"]
        int_seen.append((is_int_re, kw["thinking_level"], kw.get("keyframe_count")))
        if is_int_re:
            return {"pre_snap_set": "punt_deep", "phase": "Special Teams", "play_type": "Punt", "result": "Gain", "direction": "Right", "yards_gained": 34, "confidence": 0.95}
        return {"pre_snap_set": "shotgun", "phase": "Offense", "play_type": "Pass", "result": "INT", "direction": "Right", "yards_gained": 0, "confidence": 0.9}

    sr.run_staged_review(
        db=db_int, settings=settings, game_id=g_int["id"], job_id=job_int["id"], entries=entries_int, stages=[3],
        model_name="m", rpm_delay_sec=0, team_profile={}, game_context={}, staged_tag_mode="hybrid_pro",
        stage_call_fn=int_stub, sleep_fn=lambda _: None,
    )
    assert int_seen == [(False, "medium", 2), (True, "high", 5)]
    fixed_int = db_int.get_play(entries_int[0][0]["id"])
    assert fixed_int["phase"] == "Special Teams" and fixed_int["play_type"] == "Punt" and fixed_int["result"] == "Gain"

    # 5) hybrid_pro_batch: 50% cost discount, JSONL serializer RFC 4648 base64, post-batch Pro escalation
    sr.clear_model_quota_cooldowns()
    client = genai.Client(api_key="test")
    cfg = ga.build_gemini_generation_config(thinking_level="medium", response_schema=sr.TagSchema, max_output_tokens=4096)
    jline = sr._serialize_batch_jsonl_line(
        "play_42",
        ["[PRE-SNAP]", types.Part.from_bytes(data=b"\xff\xd8\xff\xd9", mime_type="image/jpeg"), "tag"],
        cfg,
        client._api_client,
    )
    parsed_j = json.loads(jline)
    assert parsed_j["key"] == "play_42"
    assert parsed_j["request"]["contents"][0]["parts"][1]["inlineData"]["data"] == "/9j/2Q=="
    assert "properties" in parsed_j["request"]["generationConfig"]["responseSchema"]
    full_cost = sr.estimate_call_cost_usd("models/gemini-3.8-flash", {"input_tokens": 10000, "output_tokens": 1000})
    half_cost = sr.estimate_call_cost_usd("models/gemini-3.8-flash", {"input_tokens": 10000, "output_tokens": 1000}, batch_discount=True)
    assert abs(half_cost - full_cost * 0.5) < 1e-9

    db_b = Database(tmp_path / "batch.db")
    settings, g, entries = _mk(db_b, tmp_path, n=2)
    for p, _ in entries:
        db_b.update_play(p["id"], {"review_stages": "2", "phase": "Offense"})
    job_b = db_b.create_analysis_job(g["id"])
    esc_calls: list[str] = []

    def fake_batch_runner(**kw):
        p0_id, p1_id = entries[0][0]["id"], entries[1][0]["id"]
        sr._save_active_batch_state(db_b, g["id"], {"batch_name": "batches/test-123"})
        sr._clear_active_batch_state(db_b, g["id"])
        return (
            {
                p0_id: {"pre_snap_set": "shotgun", "phase": "Offense", "play_type": "Run", "result": "Gain", "yards_gained": 5, "confidence": 0.9},
                p1_id: {"pre_snap_set": "shotgun", "phase": "Offense", "play_type": "Unknown", "result": "Gain", "yards_gained": 0, "confidence": 0.4},
            },
            {
                p0_id: {"total_tokens": 6000, "input_tokens": 5000, "output_tokens": 1000},
                p1_id: {"total_tokens": 6000, "input_tokens": 5000, "output_tokens": 1000},
            },
            {},
        )

    tok_b: dict = {}
    failed_b = sr.run_staged_review(
        db=db_b, settings=settings, game_id=g["id"], job_id=job_b["id"], entries=entries, stages=[3],
        model_name="m", rpm_delay_sec=0, team_profile={}, game_context={}, staged_tag_mode="hybrid_pro_batch",
        batch_runner_fn=fake_batch_runner,
        stage_call_fn=lambda **kw: (
            esc_calls.append(f"{Path(kw['clip_path']).stem}:{kw['model_name']}")
            or {"pre_snap_set": "shotgun", "phase": "Offense", "play_type": "Pass", "result": "Incomplete", "yards_gained": 0, "confidence": 0.9}
        ),
        sleep_fn=lambda _: None, tokens_summary_out=tok_b,
    )
    assert failed_b == [] and tok_b["staged_tag_mode"] == "hybrid_pro_batch"
    assert sr._load_active_batch_state(db_b, g["id"]) is None
    assert esc_calls == ["c1:models/gemini-3.8-flash"]
    assert db_b.get_play(entries[1][0]["id"])["play_type"] == "Pass"
    assert db_b.get_play(entries[1][0]["id"])["result"] == "Incomplete"

    # 6) API endpoints, HTML dropdown, and backwards compatibility with video_processing_mode
    app = create_app(settings=settings, seed_demo=False)
    monkeypatch.setattr(sr, "run_staged_review_job", lambda *a, **kw: {"status": "completed"})
    with TestClient(app) as c:
        html = c.get("/").text
        assert 'id="selStagedTagMode"' in html
        for val in ("baseline", "hybrid", "hybrid_pro", "hybrid_pro_batch"):
            assert f'value="{val}"' in html
        assert c.post("/api/settings", json={"staged_tag_mode": "invalid"}).status_code == 400
        for val in ("baseline", "hybrid", "hybrid_pro", "hybrid_pro_batch"):
            r = c.post("/api/settings", json={"staged_tag_mode": val})
            assert r.status_code == 200 and r.json()["staged_tag_mode"] == val
        assert c.post("/api/settings", json={"video_processing_mode": "agentic"}).status_code == 200
        assert c.post("/api/settings", json={"video_processing_mode": "static"}).status_code == 200
        g_api = Database(settings.db_path).create_game(title="Modes", video_path="", duration_sec=60.0)
        Database(settings.db_path).create_play(g_api["id"], {"start_sec": 1.0, "end_sec": 9.0, "status": "confirmed"})
        assert c.post(f"/api/games/{g_api['id']}/review-stage/3?staged_tag_mode=bogus").status_code == 400
        assert c.post(f"/api/games/{g_api['id']}/review-stage/3?staged_tag_mode=hybrid_pro").status_code == 200


def test_spending_cap_fast_fail_and_pass35_graceful_bailout(tmp_path: Path):
    import pytest

    from backend import gemini_analyzer as ga

    cap_exc = RuntimeError(
        "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'Your project has exceeded its spending cap.'}}"
    )
    assert ga.is_project_billing_or_spending_cap_error(cap_exc)
    assert ga.is_daily_quota_exhausted_error(cap_exc)
    assert not ga.is_retryable_stage2_error(cap_exc)

    # call_with_rate_limit_backoff raises immediately on attempt 1 (no 4x inner retry loop)
    backoff_calls = 0

    def fail_cap():
        nonlocal backoff_calls
        backoff_calls += 1
        raise cap_exc

    with pytest.raises(ga.DailyQuotaExhaustedError):
        ga.call_with_rate_limit_backoff(fail_cap, sleep_fn=lambda _: None)
    assert backoff_calls == 1

    # Normal Pass 3 + Pass 3.5 run: Pass 3 succeeds, Pass 3.5 hits project spending cap ->
    # 1 escalation call total (no retry, no step-down), Pass 3 tags preserved, returns cleanly,
    # escalation_stopped_reason set, and flag_isolated_phase_flips still runs.
    sr.clear_model_quota_cooldowns()
    db = Database(tmp_path / "bailout.db")
    settings, g, entries = _mk(db, tmp_path, n=3)
    for p, _ in entries:
        db.update_play(p["id"], {"review_stages": "2", "phase": "Offense"})
    job = db.create_analysis_job(g["id"])
    esc_models: list[str] = []

    def stub_bail(**kw):
        is_esc = (
            "POSSESSION-FLIP" in kw["prompt"]
            or "BOUNDARY-NEXT" in kw["prompt"]
            or "PRO SECOND-OPINION" in kw["prompt"]
            or "INT vs. PUNT" in kw["prompt"]
            or "UNVERIFIED TD" in kw["prompt"]
        )
        if is_esc:
            esc_models.append(kw["model_name"])
            raise cap_exc
        stem = Path(kw["clip_path"]).stem
        # Create an isolated flip on c1 (Offense / Defense / Offense) so flag_isolated_phase_flips flags c1
        if stem == "c1":
            return {"pre_snap_set": "shotgun", "phase": "Defense", "play_type": "Run", "result": "Gain", "yards_gained": 4, "confidence": 0.9}
        return {"pre_snap_set": "shotgun", "phase": "Offense", "play_type": "Run", "result": "Gain", "yards_gained": 3, "confidence": 0.9}

    tok: dict = {}
    failed = sr.run_staged_review(
        db=db, settings=settings, game_id=g["id"], job_id=job["id"], entries=entries, stages=[3],
        model_name="m", rpm_delay_sec=0, team_profile={}, game_context={}, staged_tag_mode="hybrid_pro",
        stage_call_fn=stub_bail, sleep_fn=lambda _: None, tokens_summary_out=tok,
    )
    assert failed == []
    assert len(esc_models) == 1  # aborted immediately with no retries or fallback step-down
    assert "spending" in tok.get("escalation_stopped_reason", "").lower()
    p0, p1, p2 = (db.get_play(p["id"]) for p, _ in entries)
    assert p0["review_stages"] == "2,3" and p0["play_type"] == "Run"
    assert p1["review_stages"] == "2,3" and p1["needs_review"] == 1
    assert "[Check Off/Def:" in p1["notes"]
    assert p2["review_stages"] == "2,3" and p2["play_type"] == "Run"


def test_count_stage35_candidates_and_escalate_only_mode(tmp_path: Path, monkeypatch):
    from backend import gemini_analyzer as ga

    sr.clear_model_quota_cooldowns()
    db = Database(tmp_path / "esc35.db")
    settings, g, entries = _mk(db, tmp_path, n=5)
    # c0: Offense Run Gain (flip boundary -> c1/c2 Defense)
    # c1: Defense Run Gain
    # c2: Defense Pass INT (INT vs Punt)
    # c3: Offense Pass TD (followed by Offense Run Gain c4 -> unverified TD)
    # c4: Offense Run Gain with low confidence (hard escalation)
    db.update_play(entries[0][0]["id"], {"review_stages": "2,3", "stage2_status": "done", "phase": "Offense", "play_type": "Run", "result": "Gain", "ai_confidence": 0.9})
    db.update_play(entries[1][0]["id"], {"review_stages": "2,3", "stage2_status": "done", "phase": "Defense", "play_type": "Run", "result": "Gain", "ai_confidence": 0.9})
    db.update_play(entries[2][0]["id"], {"review_stages": "2,3", "stage2_status": "done", "phase": "Defense", "play_type": "Pass", "result": "INT", "ai_confidence": 0.9})
    db.update_play(entries[3][0]["id"], {"review_stages": "2,3", "stage2_status": "done", "phase": "Offense", "play_type": "Pass", "result": "TD", "ai_confidence": 0.9})
    db.update_play(entries[4][0]["id"], {"review_stages": "2,3", "stage2_status": "done", "phase": "Offense", "play_type": "Run", "result": "Gain", "ai_confidence": 0.5})

    counts = sr.count_stage35_candidates(db.list_plays(g["id"]))
    assert counts["s3_live"] == 5
    assert counts["flips"] == 1
    assert counts["tds"] == 1
    assert counts["ints"] == 1
    assert counts["hard"] == 1
    assert counts["total"] == 4

    # Verify standalone Pass 3.5 skips primary Pass 3 and runs ONLY high-thinking + 5-still re-checks
    seen: list[tuple[str, str, int | None]] = []

    def esc_stub(**kw):
        seen.append((Path(kw["clip_path"]).stem, kw["thinking_level"], kw.get("keyframe_count")))
        if "POSSESSION-FLIP" in kw["prompt"]:
            return {"pre_snap_set": "punt_deep", "phase": "Special Teams", "play_type": "Punt", "result": "Gain", "yards_gained": 35, "confidence": 0.95}
        if "UNVERIFIED TD" in kw["prompt"]:
            return {"pre_snap_set": "shotgun", "phase": "Offense", "play_type": "Pass", "result": "Incomplete", "yards_gained": 0, "confidence": 0.95}
        if "INT vs. PUNT" in kw["prompt"]:
            return {"pre_snap_set": "shotgun", "phase": "Defense", "play_type": "Pass", "result": "INT", "yards_gained": 0, "confidence": 0.92}
        return {"pre_snap_set": "shotgun", "phase": "Offense", "play_type": "Pass", "result": "Complete", "yards_gained": 6, "confidence": 0.9}

    job_ok = db.create_analysis_job(g["id"])
    res_ok = sr.run_staged_review_job(
        db, settings, g["id"], job_ok["id"], [3], escalate_only=True, stage_call_fn=esc_stub, sleep_fn=lambda _: None
    )
    assert res_ok["status"] == "completed"
    assert "Pass 3.5 (Second Look) complete" in res_ok["message"]
    assert "rechecked=4" in res_ok["message"]
    assert all(lvl == "high" and kf == 5 for _, lvl, kf in seen)
    assert {stem for stem, _, _ in seen} == {"c0", "c2", "c3", "c4"}
    assert db.get_play(entries[0][0]["id"])["play_type"] == "Punt"
    assert db.get_play(entries[3][0]["id"])["result"] == "Incomplete"

    # Standalone Pass 3.5 fails cleanly if project quota hits with 0 rechecked
    db.update_play(entries[4][0]["id"], {"ai_confidence": 0.4, "needs_review": 1})
    job_fail = db.create_analysis_job(g["id"])
    cap_exc = RuntimeError(
        "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'Your project has exceeded its spending cap.'}}"
    )
    res_fail = sr.run_staged_review_job(
        db, settings, g["id"], job_fail["id"], [3], escalate_only=True,
        stage_call_fn=lambda **kw: (_ for _ in ()).throw(cap_exc), sleep_fn=lambda _: None,
    )
    assert res_fail["status"] == "failed"
    assert "spending" in res_fail["error"].lower()

    # API endpoint validation + HTML button check
    app = create_app(settings=settings, seed_demo=False)
    monkeypatch.setattr(sr, "run_staged_review_job", lambda *a, **kw: {"status": "completed"})
    with TestClient(app) as c:
        html = c.get("/").text
        assert 'data-escalate-only="1"' in html
        assert "Pass 3.5: Second Look" in html
        assert c.post(f"/api/games/{g['id']}/review-stage/2?escalate_only=true").status_code == 400
        db_api = Database(settings.db_path)
        g_empty = db_api.create_game(title="NoS3", video_path="", duration_sec=60.0)
        assert c.post(f"/api/games/{g_empty['id']}/review-stage/3?escalate_only=true").status_code == 400
        pa = db_api.create_play(g_empty["id"], {"start_sec": 1.0, "end_sec": 9.0})
        db_api.update_play(pa["id"], {"review_stages": "2,3", "stage2_status": "done", "phase": "Offense", "play_type": "Run", "result": "Gain", "ai_confidence": 0.95})
        assert c.post(f"/api/games/{g_empty['id']}/review-stage/3?escalate_only=true").status_code == 400
        pb = db_api.create_play(g_empty["id"], {"start_sec": 20.0, "end_sec": 29.0})
        db_api.update_play(pb["id"], {"review_stages": "2,3", "stage2_status": "done", "phase": "Defense", "play_type": "Run", "result": "Gain", "ai_confidence": 0.95})
        r_ok = c.post(f"/api/games/{g_empty['id']}/review-stage/3?escalate_only=true")
        assert r_ok.status_code == 200
        assert r_ok.json()["escalate_only"] is True
        assert r_ok.json()["eligible_count"] == 1


def test_precomputed_stills_cached_on_retry_and_client_closed(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace

    from google import genai

    from backend import gemini_analyzer as ga

    # 1) _call_with_model_ladder extracts stills + pan hint ONCE per clip even across retries
    sr.clear_model_quota_cooldowns()
    db = Database(tmp_path / "cache.db")
    settings, g, entries = _mk(db, tmp_path, n=1)
    db.update_play(entries[0][0]["id"], {"review_stages": "2", "phase": "Offense"})
    job = db.create_analysis_job(g["id"])

    extract_counts = {"stills": 0, "pan": 0, "calls": 0, "closed": 0}

    def fake_stills(path, dur, num_stills=2):
        extract_counts["stills"] += 1
        return [("[PRE-SNAP]", b"\xff\xd8\xff\xd9")] * num_stills

    def fake_pan(path, **kw):
        extract_counts["pan"] += 1
        return "[LOCAL CAMERA PAN TELEMETRY: camera parked near LOS]"

    class FakeClient:
        def __init__(self, *a, **kw):
            self.models = SimpleNamespace(generate_content=self._gen)

        def _gen(self, *a, **kw):
            extract_counts["calls"] += 1
            if extract_counts["calls"] == 1:
                raise RuntimeError("503 UNAVAILABLE temporary blip")
            return SimpleNamespace(
                text='{"pre_snap_set":"shotgun","phase":"Offense","play_type":"Run","result":"Gain","direction":"Middle","yards_gained":4,"confidence":0.9,"notes":"ok"}',
                usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=20, total_token_count=120),
            )

        def close(self):
            extract_counts["closed"] += 1

    monkeypatch.setattr(sr, "extract_clip_keyframes_jpeg", fake_stills)
    monkeypatch.setattr(sr, "extract_clip_camera_pan_hint", fake_pan)
    monkeypatch.setattr(genai, "Client", FakeClient)
    monkeypatch.setattr(ga, "call_with_rate_limit_backoff", lambda fn, **kw: fn())
    monkeypatch.setattr(ga, "_run_with_hard_timeout", lambda fn, **kw: fn())

    failed = sr.run_staged_review(
        db=db, settings=settings, game_id=g["id"], job_id=job["id"], entries=entries, stages=[3],
        model_name="models/gemini-3.8-flash", rpm_delay_sec=0, team_profile={}, game_context={},
        staged_tag_mode="baseline", sleep_fn=lambda _: None,
    )
    assert failed == []
    assert extract_counts["calls"] == 2
    assert extract_counts["stills"] == 1
    assert extract_counts["pan"] == 1
    assert extract_counts["closed"] == 2
