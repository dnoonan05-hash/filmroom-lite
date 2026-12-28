"""Seeded mock football game with 10 realistic sample plays and playable demo film."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.config import Settings
from backend.database import Database
from backend.video import generate_demo_video, probe_video

DEMO_EXTERNAL_ID = "demo-westlake-vs-oakridge-2026"

DEMO_PLAYS: list[dict[str, Any]] = [
    {
        "play_number": 1,
        "start_sec": 1.0,
        "end_sec": 6.0,
        "quarter": "1",
        "phase": "Offense",
        "down": 1,
        "distance": 10,
        "ai_down": 1,
        "ai_distance": 10,
        "ai_dd_confidence": "high",
        "hash": "L",
        "play_type": "Run",
        "formation": "Shotgun",
        "direction": "Right",
        "result": "Gain",
        "yards_gained": 6,
        "jersey_number": "24",
        "notes": "Inside zone cutback off right guard seal.",
        "status": "confirmed",
        "ai_confidence": 0.94,
    },
    {
        "play_number": 2,
        "start_sec": 7.0,
        "end_sec": 12.0,
        "quarter": "1",
        "phase": "Offense",
        "down": 2,
        "distance": 4,
        "ai_down": 2,
        "ai_distance": 4,
        "ai_dd_confidence": "high",
        "hash": "R",
        "play_type": "Pass",
        "formation": "Shotgun",
        "direction": "Left",
        "result": "Complete",
        "yards_gained": 16,
        "jersey_number": "11",
        "notes": "Play-action dig route into Cover 3 void.",
        "status": "confirmed",
        "ai_confidence": 0.91,
    },
    {
        "play_number": 3,
        "start_sec": 13.0,
        "end_sec": 18.0,
        "quarter": "1",
        "phase": "Offense",
        "down": 1,
        "distance": 10,
        "ai_down": 1,
        "ai_distance": 10,
        "ai_dd_confidence": "high",
        "hash": "M",
        "play_type": "Run",
        "formation": "Pistol",
        "direction": "Middle",
        "result": "Gain",
        "yards_gained": 12,
        "jersey_number": "24",
        "notes": "Duo straight downhill; broke arm tackle at MLB level.",
        "status": "confirmed",
        "ai_confidence": 0.89,
    },
    {
        "play_number": 4,
        "start_sec": 19.0,
        "end_sec": 24.0,
        "quarter": "2",
        "phase": "Offense",
        "down": 2,
        "distance": 8,
        "ai_down": 2,
        "ai_distance": 8,
        "ai_dd_confidence": "medium",
        "hash": "L",
        "play_type": "Pass",
        "formation": "Empty",
        "direction": "Right",
        "result": "TD",
        "yards_gained": 24,
        "jersey_number": "7",
        "notes": "Smash-corner concept vs quarters coverage for TD.",
        "status": "confirmed",
        "ai_confidence": 0.96,
    },
    {
        "play_number": 5,
        "start_sec": 25.0,
        "end_sec": 30.0,
        "quarter": "2",
        "phase": "Offense",
        "down": 3,
        "distance": 3,
        "ai_down": 3,
        "ai_distance": 3,
        "ai_dd_confidence": "medium",
        "hash": "R",
        "play_type": "Run",
        "formation": "Under Center",
        "direction": "Left",
        "result": "Loss",
        "yards_gained": -2,
        "jersey_number": "24",
        "notes": "Toss sweep strung out by boundary force defender.",
        "status": "ai_suggested",
        "ai_confidence": 0.83,
    },
    {
        "play_number": 6,
        "start_sec": 31.0,
        "end_sec": 36.0,
        "quarter": "2",
        "phase": "Special Teams",
        "down": 4,
        "distance": 5,
        "ai_down": 4,
        "ai_distance": 5,
        "ai_dd_confidence": "high",
        "hash": "M",
        "play_type": "Punt",
        "formation": "Special",
        "direction": "Middle",
        "result": "Gain",
        "yards_gained": 41,
        "jersey_number": "88",
        "notes": "4.2s hang time punt downed inside the 12-yard line.",
        "status": "ai_suggested",
        "ai_confidence": 0.88,
    },
    {
        "play_number": 7,
        "start_sec": 37.0,
        "end_sec": 42.0,
        "quarter": "3",
        "phase": "Offense",
        "down": 1,
        "distance": 10,
        "ai_down": 1,
        "ai_distance": 10,
        "ai_dd_confidence": "high",
        "hash": "M",
        "play_type": "Pass",
        "formation": "Shotgun",
        "direction": "Middle",
        "result": "Sack",
        "yards_gained": -7,
        "jersey_number": "4",
        "notes": "Weakside nickel blitz unblocked; RB scanned opposite.",
        "status": "confirmed",
        "ai_confidence": 0.90,
    },
    {
        "play_number": 8,
        "start_sec": 43.0,
        "end_sec": 48.0,
        "quarter": "3",
        "phase": "Offense",
        "down": 3,
        "distance": 9,
        "ai_down": 3,
        "ai_distance": 9,
        "ai_dd_confidence": "medium",
        "hash": "L",
        "play_type": "Pass",
        "formation": "Trips",
        "direction": "Left",
        "result": "INT",
        "yards_gained": 0,
        "jersey_number": "11",
        "notes": "Seam route forced into robber safety.",
        "status": "ai_suggested",
        "ai_confidence": 0.81,
    },
    {
        "play_number": 9,
        "start_sec": 49.0,
        "end_sec": 54.0,
        "quarter": "4",
        "phase": "Offense",
        "down": 2,
        "distance": 6,
        "ai_down": None,
        "ai_distance": None,
        "ai_dd_confidence": "none",
        "penalty_effect": "repeat_down",
        "hash": "R",
        "play_type": "Run",
        "formation": "I-Form",
        "direction": "Right",
        "result": "Penalty",
        "yards_gained": -10,
        "jersey_number": "24",
        "notes": "Offensive holding on backside guard wiped out 8-yd gain.",
        "status": "ai_suggested",
        "ai_confidence": 0.78,
    },
    {
        "play_number": 10,
        "start_sec": 54.5,
        "end_sec": 59.5,
        "quarter": "4",
        "phase": "Defense",
        "down": 3,
        "distance": 2,
        "ai_down": 3,
        "ai_distance": 2,
        "ai_dd_confidence": "high",
        "hash": "M",
        "play_type": "Run",
        "formation": "Goal Line",
        "direction": "Middle",
        "result": "Fumble",
        "yards_gained": -3,
        "jersey_number": "52",
        "notes": "MLB #52 shoots A-gap and punches ball loose; Westlake recovers.",
        "status": "confirmed",
        "ai_confidence": 0.92,
    },
]


def ensure_demo_seed(db: Database, settings: Settings) -> dict[str, Any] | None:
    """Seed the demo game & 60s MP4 only once when DB is empty and demo_seeded flag is unset."""
    from backend.down_distance import recompute_all_calculated_dd

    existing = db.get_game_by_external_id(DEMO_EXTERNAL_ID)
    demo_video_path = settings.videos_dir / "demo_westlake_oakridge.mp4"

    if existing:
        db.set_setting("demo_seeded", "1")
        # Regenerate demo video only if not intentionally deleted and file missing
        if not existing.get("raw_video_deleted") and not Path(existing["video_path"]).is_file():
            meta = generate_demo_video(demo_video_path, duration_sec=60)
            db.update_game(
                existing["id"],
                video_path=str(demo_video_path),
                duration_sec=meta.duration_sec,
                width=meta.width,
                height=meta.height,
            )
        # Backfill D&D redundancy on existing demo plays if newly migrated
        plays = db.list_plays(existing["id"])
        if plays and all(p.get("calculated_down") is None for p in plays):
            demo_by_num = {p["play_number"]: p for p in DEMO_PLAYS}
            for p in plays:
                src = demo_by_num.get(p["play_number"])
                if src:
                    db.update_play(
                        p["id"],
                        {
                            "ai_down": src.get("ai_down"),
                            "ai_distance": src.get("ai_distance"),
                            "ai_dd_confidence": src.get("ai_dd_confidence", "none"),
                            "penalty_effect": src.get("penalty_effect", ""),
                        },
                    )
            recompute_all_calculated_dd(db, existing["id"], update_unlocked_active=False)
        ensure_demo_team_profile(db)
        return db.get_game(existing["id"])  # type: ignore[return-value]

    # Never re-seed if demo was already seeded once OR if the user already has games in SQLite
    if db.get_setting("demo_seeded", "") == "1":
        return None
    if db.list_games():
        db.set_setting("demo_seeded", "1")
        return None

    if demo_video_path.is_file():
        meta = probe_video(demo_video_path)
    else:
        meta = generate_demo_video(demo_video_path, duration_sec=60)

    game = db.create_game(
        title="Westlake Varsity vs. Oakridge (Demo Film)",
        opponent="Oakridge Eagles",
        game_date="2026-10-16",
        video_path=str(demo_video_path),
        video_source="demo",
        external_id=DEMO_EXTERNAL_ID,
        duration_sec=meta.duration_sec,
        width=meta.width,
        height=meta.height,
    )

    for play_data in DEMO_PLAYS:
        db.create_play(game["id"], play_data)

    recompute_all_calculated_dd(db, game["id"], update_unlocked_active=False)
    ensure_demo_team_profile(db)
    db.set_setting("demo_seeded", "1")
    return db.get_game(game["id"])  # type: ignore[return-value]


DEMO_ROSTER = [
    ("4", "Jake Dawson", "QB"),
    ("7", "Malik Carter", "WR"),
    ("11", "Devon Brooks", "WR"),
    ("24", "Marcus Cole", "RB"),
    ("52", "Carter Reed", "MLB"),
    ("88", "Liam Hayes", "TE/P"),
]


def ensure_demo_team_profile(db: Database) -> None:
    """Seed sample Team Profile & Roster once if none configured yet."""
    profile = db.get_team_profile()
    if not profile.get("updated_at"):
        db.save_team_profile(
            {
                "team_name": "Westlake Varsity",
                "home_jersey_color": "Forest Green jerseys / White numbers",
                "away_jersey_color": "White jerseys / Forest Green numbers",
                "helmet_pants_notes": "Matte Black helmets, White pants with green stripe",
                "custom_formations": "Trips Right, Deuce Close, Duo Pistol, Bunch Strong",
                "playbook_text": (
                    "Base Offense: Spread Pistol & Shotgun.\n"
                    "- Inside Zone (IZ): RB aims backside A-gap, cuts frontside or bounces outside.\n"
                    "- Duo: Downhill double-teams at point of attack from Pistol or Under Center.\n"
                    "- Smash-Corner: Outside WR hitch at 5 yds, slot WR corner route at 12-15 yds.\n"
                    "- PA Dig: Play-action fake to #24, #11 runs 12-yd dig across middle."
                ),
            }
        )
    if not db.list_roster():
        for jersey, name, pos in DEMO_ROSTER:
            db.upsert_roster_player(jersey, name, pos)

