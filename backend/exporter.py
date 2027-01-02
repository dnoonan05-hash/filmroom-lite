"""One-click CSV exporters for full play sheets and coaching summary stats."""

from __future__ import annotations

import csv
import io
from typing import Any

from backend.stats import compute_coaching_stats


def format_mmss(sec: float) -> str:
    sec = max(0.0, float(sec or 0.0))
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins:02d}:{rem:04.1f}"


def export_plays_csv(
    game: dict[str, Any],
    plays: list[dict[str, Any]],
    *,
    include_game_col: bool = False,
) -> str:
    """Export the full play-by-play breakdown sheet as CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    header = []
    if include_game_col:
        header.extend(["Game", "Opponent"])
    header.extend(
        [
            "Play #",
            "Start Time",
            "End Time",
            "Start (s)",
            "End (s)",
            "Quarter",
            "Phase",
            "Down",
            "Distance",
            "Hash",
            "Field Zone",
            "Play Type",
            "Formation",
            "Formation Source",
            "Concept / Front",
            "Concept Source",
            "Direction",
            "Result",
            "Yards Gained",
            "Jersey #",
            "Status",
            "AI Confidence",
            "Score Flag",
            "2-Pt Try",
            "2-Pt Result",
            "Notes",
        ]
    )
    writer.writerow(header)
    for p in plays:
        row = []
        if include_game_col:
            row.extend([p.get("game_title", game.get("title", "")), p.get("opponent", game.get("opponent", ""))])
        row.extend(
            [
                p.get("play_number", ""),
                format_mmss(p.get("start_sec", 0.0)),
                format_mmss(p.get("end_sec", 0.0)),
                p.get("start_sec", 0.0),
                p.get("end_sec", 0.0),
                p.get("quarter", ""),
                p.get("phase", ""),
                p.get("down") if p.get("down") is not None else "",
                p.get("distance") if p.get("distance") is not None else "",
                p.get("hash", ""),
                p.get("field_zone", ""),
                p.get("play_type", ""),
                p.get("formation", ""),
                p.get("formation_source", "generic"),
                p.get("concept", ""),
                p.get("concept_source", "generic"),
                p.get("direction", ""),
                p.get("result", ""),
                p.get("yards_gained", 0),
                f"#{p['jersey_number']}" if p.get("jersey_number") else "",
                p.get("status", ""),
                p.get("ai_confidence") if p.get("ai_confidence") is not None else "",
                p.get("score_flag", ""),
                "Yes" if p.get("is_two_pt") else "",
                p.get("two_pt_result", ""),
                p.get("notes", ""),
            ]
        )
        writer.writerow(row)
    return buf.getvalue()


def export_plays_json(
    game: dict[str, Any],
    plays: list[dict[str, Any]],
    *,
    scope: str = "game",
    opponent: str = "",
    games_included: int = 1,
) -> str:
    """Export active game (or season/opponent scope) metadata and tagged plays as formatted JSON."""
    import json
    from datetime import datetime, timezone

    payload: dict[str, Any] = {
        "exported_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "scope": scope,
        "opponent": opponent,
        "games_included": games_included,
        "game": {
            "id": game.get("id"),
            "title": game.get("title", ""),
            "opponent": game.get("opponent", ""),
            "game_date": game.get("game_date", ""),
            "home_away": game.get("home_away", "Home"),
            "opponent_jersey_color": game.get("opponent_jersey_color", ""),
            "duration_sec": game.get("duration_sec", 0.0),
        },
        "play_count": len(plays),
        "plays": plays,
    }
    return json.dumps(payload, indent=2)


def export_stats_json(
    game: dict[str, Any],
    plays: list[dict[str, Any]],
    *,
    scope: str = "game",
    opponent: str = "",
    games_included: int = 1,
    phase: str = "All",
    confirmed_only: bool = False,
    confirmed_players_only: bool = True,
    jersey_filter: str = "",
    formation_source: str = "All",
    field_zone: str = "All",
    roster_map: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Export coaching tendency stats matching the active scope and filters as formatted JSON."""
    import json
    from datetime import datetime, timezone

    stats = compute_coaching_stats(
        plays,
        phase=phase,
        confirmed_only=confirmed_only,
        confirmed_players_only=confirmed_players_only,
        jersey_filter=jersey_filter,
        roster_map=roster_map,
        formation_source=formation_source,
        field_zone=field_zone,
    )
    payload = {
        "exported_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "scope": scope,
        "game_id": game.get("id"),
        "game_title": game.get("title", ""),
        "opponent": opponent,
        "games_included": games_included,
        "filters": {
            "phase": phase,
            "confirmed_only": confirmed_only,
            "confirmed_players_only": confirmed_players_only,
            "jersey": jersey_filter,
            "formation_source": formation_source,
            "field_zone": field_zone,
        },
        "stats": stats,
    }
    return json.dumps(payload, indent=2)


def export_stats_csv(
    game: dict[str, Any],
    plays: list[dict[str, Any]],
    phase: str = "All",
    confirmed_only: bool = False,
    roster_map: dict[str, dict[str, Any]] | None = None,
    *,
    scope: str = "game",
    opponent: str = "",
    games_included: int = 1,
    formation_source: str = "All",
    field_zone: str = "All",
    jersey_filter: str = "",
    confirmed_players_only: bool = True,
) -> str:
    """Export all coaching tendency summaries and player breakdown as structured CSV sections."""
    stats = compute_coaching_stats(
        plays,
        phase=phase,
        confirmed_only=confirmed_only,
        confirmed_players_only=confirmed_players_only,
        jersey_filter=jersey_filter,
        roster_map=roster_map,
        formation_source=formation_source,
        field_zone=field_zone,
    )
    buf = io.StringIO()
    w = csv.writer(buf)

    if scope == "season":
        w.writerow(["SEASON SUMMARY", game.get("title", "All Games"), f"{games_included} games"])
    elif scope == "opponent":
        w.writerow(["OPPONENT SUMMARY", opponent or game.get("opponent", ""), f"{games_included} games"])
    else:
        w.writerow(["GAME SUMMARY", game.get("title", ""), game.get("game_date", "")])
    w.writerow(
        [
            "Scope",
            scope,
            "Opponent",
            opponent,
            "Phase Filter",
            phase,
            "Confirmed Only",
            str(confirmed_only),
            "Formation Source",
            formation_source,
            "Field Zone",
            field_zone,
            "Jersey Filter",
            jersey_filter,
        ]
    )
    w.writerow([])

    w.writerow(["OVERALL METRICS", "Value"])
    s = stats["summary"]
    rp = stats["run_pass_overall"]
    ex = stats["explosive"]
    dc = stats["discipline"]
    tp = stats.get("two_point_conversions", {})
    w.writerow(["Total Plays", s["total_plays"]])
    w.writerow(["Confirmed Plays", f"{s['confirmed_plays']} ({s['confirmed_pct']}%)"])
    w.writerow(["Scrimmage Plays (Run+Pass)", s["scrimmage_plays"]])
    w.writerow(["Run %", f"{rp['run_pct']}% ({rp['run_count']})"])
    w.writerow(["Pass %", f"{rp['pass_pct']}% ({rp['pass_count']})"])
    w.writerow(["Avg Yards / Play", s["avg_yards_per_play"]])
    w.writerow(["Overall Success Rate", f"{s['overall_success_rate']}%"])
    w.writerow(["Explosive Play Rate (Run>=10 / Pass>=15)", f"{ex['rate_pct']}% ({ex['total']})"])
    w.writerow(["Turnovers (INT / Fumble)", f"{dc['turnovers']} ({dc['interceptions']} INT, {dc['fumbles']} FUM)"])
    w.writerow(["Sacks", dc["sacks"]])
    w.writerow(["Penalties", f"{dc['penalties']} ({dc['penalty_yards']} yds)"])
    w.writerow(["Touchdowns", dc["touchdowns"]])
    if tp.get("attempts"):
        w.writerow(
            [
                "2-Pt Conversions (Separate)",
                f"{tp.get('good', 0)}/{tp.get('attempts', 0)} ({tp.get('conversion_pct', 0.0)}%)",
            ]
        )
    w.writerow([])

    w.writerow(["RUN / PASS BY DOWN"])
    w.writerow(["Down", "Total", "Run", "Run %", "Pass", "Pass %", "Success %"])
    for row in stats["run_pass_by_down"]:
        w.writerow(
            [row["label"], row["total"], row["run_count"], row["run_pct"], row["pass_count"], row["pass_pct"], row["success_rate"]]
        )
    w.writerow([])

    w.writerow(["RUN / PASS BY DISTANCE"])
    w.writerow(["Distance", "Total", "Run", "Run %", "Pass", "Pass %", "Success %"])
    for row in stats["run_pass_by_distance"]:
        w.writerow(
            [row["bucket"], row["total"], row["run_count"], row["run_pct"], row["pass_count"], row["pass_pct"], row["success_rate"]]
        )
    w.writerow([])

    w.writerow(["RUN DIRECTION BY HASH"])
    w.writerow(["Hash", "Total Runs", "Left", "Left %", "Middle", "Middle %", "Right", "Right %"])
    for row in stats["run_direction_by_hash"]:
        w.writerow(
            [
                row["label"],
                row["total_runs"],
                row["left_count"],
                row["left_pct"],
                row["middle_count"],
                row["middle_pct"],
                row["right_count"],
                row["right_pct"],
            ]
        )
    w.writerow([])

    w.writerow(["FORMATION FREQUENCY & SUCCESS RATE"])
    w.writerow(["Formation", "Plays", "Share %", "Run %", "Pass %", "Avg Yards", "Success %"])
    for row in stats["formations"]:
        w.writerow(
            [
                row["formation"],
                row["count"],
                row["frequency_pct"],
                row["run_pct"],
                row["pass_pct"],
                row["avg_yards"],
                row["success_rate"],
            ]
        )
    w.writerow([])

    w.writerow(["PER-PLAYER SUMMARY (CONFIRMED JERSEYS)"])
    w.writerow(["Jersey #", "Player", "Pos", "Plays", "Runs", "Passes", "Total Yards", "Avg Yards", "TDs", "Explosive", "Turnovers"])
    for row in stats["players"]:
        w.writerow(
            [
                f"#{row['jersey_number']}",
                row.get("player_name", ""),
                row.get("position", ""),
                row["plays"],
                row["runs"],
                row["passes"],
                row["total_yards"],
                row["avg_yards"],
                row["tds"],
                row["explosive_plays"],
                row["turnovers"],
            ]
        )

    return buf.getvalue()
