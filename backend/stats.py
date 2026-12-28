"""Coaching tendencies, efficiency, and per-player statistics calculator."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

TURNOVER_RESULTS = {"INT", "Fumble"}
NEGATIVE_FAIL_RESULTS = {"INT", "Fumble", "Sack", "Penalty"}


def pct(num: int | float, den: int | float) -> float:
    if not den:
        return 0.0
    return round((float(num) / float(den)) * 100.0, 1)


def is_successful_play(play: dict[str, Any]) -> bool:
    """Standard football success rate: 1st >=40%, 2nd >=60%, 3rd/4th >=100% (or TD)."""
    result = str(play.get("result") or "")
    if result == "TD":
        return True
    if result in NEGATIVE_FAIL_RESULTS or result == "Incomplete":
        return False

    yards = int(play.get("yards_gained") or 0)
    down = play.get("down")
    distance = play.get("distance")

    if down == 1:
        needed = (0.4 * distance) if distance is not None else 4.0
        return yards >= needed
    if down == 2:
        needed = (0.6 * distance) if distance is not None else 5.0
        return yards >= needed
    if down in (3, 4):
        needed = float(distance) if distance is not None else 1.0
        return yards >= needed
    return yards > 0


def is_explosive_play(play: dict[str, Any]) -> bool:
    """Explosive play threshold: Runs >= 10 yards, Passes >= 15 yards."""
    result = str(play.get("result") or "")
    if result in NEGATIVE_FAIL_RESULTS:
        return False
    play_type = str(play.get("play_type") or "")
    yards = int(play.get("yards_gained") or 0)
    if play_type == "Run":
        return yards >= 10
    if play_type == "Pass":
        return yards >= 15
    return False


def distance_bucket(distance: int | None) -> str:
    if distance is None:
        return "Unknown"
    if distance <= 3:
        return "Short (1-3)"
    if distance <= 7:
        return "Medium (4-7)"
    return "Long (8+)"


def compute_coaching_stats(
    plays: list[dict[str, Any]],
    phase: str = "All",
    confirmed_only: bool = False,
    confirmed_players_only: bool = True,
    jersey_filter: str = "",
    roster_map: dict[str, dict[str, Any]] | None = None,
    formation_source: str = "All",
    field_zone: str = "All",
) -> dict[str, Any]:
    """Compute coaching stats, tendencies, and per-player summary from saved plays."""
    r_map = roster_map or {}
    # Exclude unanalyzed Stage 1 clips (placeholder/empty tags before Stage 2 runs)
    filtered = [
        p
        for p in plays
        if not (
            str(p.get("stage2_status") or "").strip().lower() == "pending"
            or (
                str(p.get("status") or "") == "ai_suggested"
                and not str(p.get("play_type") or "").strip()
            )
        )
    ]
    if phase and phase != "All":
        filtered = [p for p in filtered if p.get("phase") == phase]
    if confirmed_only:
        filtered = [p for p in filtered if p.get("status") == "confirmed"]
    fsrc_clean = str(formation_source or "All").strip().lower()
    if fsrc_clean in ("playbook", "generic"):
        filtered = [
            p for p in filtered
            if (str(p.get("formation_source") or "generic").strip().lower() == fsrc_clean)
        ]
    fz_clean = str(field_zone or "All").strip()
    if fz_clean and fz_clean != "All":
        filtered = [
            p for p in filtered
            if str(p.get("field_zone") or "").strip().lower() == fz_clean.lower()
        ]

    # Keep 2-point conversion tries separate from regular drive stats
    two_pt_plays = [p for p in filtered if p.get("is_two_pt") or p.get("score_flag") == "likely_2pt"]
    regular_plays = [p for p in filtered if not (p.get("is_two_pt") or p.get("score_flag") == "likely_2pt")]

    total_plays = len(regular_plays)
    confirmed_plays = sum(1 for p in regular_plays if p.get("status") == "confirmed")
    scrimmage_plays = [p for p in regular_plays if p.get("play_type") in ("Run", "Pass")]
    run_plays = [p for p in scrimmage_plays if p.get("play_type") == "Run"]
    pass_plays = [p for p in scrimmage_plays if p.get("play_type") == "Pass"]

    scrimmage_count = len(scrimmage_plays)
    total_yards = sum(int(p.get("yards_gained") or 0) for p in scrimmage_plays)
    avg_yards = round(total_yards / scrimmage_count, 2) if scrimmage_count else 0.0

    # Overall Run/Pass split
    overall_run_pass = {
        "total": scrimmage_count,
        "run_count": len(run_plays),
        "pass_count": len(pass_plays),
        "run_pct": pct(len(run_plays), scrimmage_count),
        "pass_pct": pct(len(pass_plays), scrimmage_count),
    }

    # Run/Pass by Down
    by_down: list[dict[str, Any]] = []
    for d in (1, 2, 3, 4):
        subset = [p for p in scrimmage_plays if p.get("down") == d]
        r_cnt = sum(1 for p in subset if p.get("play_type") == "Run")
        p_cnt = sum(1 for p in subset if p.get("play_type") == "Pass")
        succ = sum(1 for p in subset if is_successful_play(p))
        by_down.append(
            {
                "down": d,
                "label": f"{d}{'st' if d == 1 else 'nd' if d == 2 else 'rd' if d == 3 else 'th'} Down",
                "total": len(subset),
                "run_count": r_cnt,
                "pass_count": p_cnt,
                "run_pct": pct(r_cnt, len(subset)),
                "pass_pct": pct(p_cnt, len(subset)),
                "success_rate": pct(succ, len(subset)),
            }
        )

    # Run/Pass by Distance Bucket
    bucket_order = ["Short (1-3)", "Medium (4-7)", "Long (8+)"]
    by_distance: list[dict[str, Any]] = []
    for label in bucket_order:
        subset = [p for p in scrimmage_plays if distance_bucket(p.get("distance")) == label]
        r_cnt = sum(1 for p in subset if p.get("play_type") == "Run")
        p_cnt = sum(1 for p in subset if p.get("play_type") == "Pass")
        succ = sum(1 for p in subset if is_successful_play(p))
        by_distance.append(
            {
                "bucket": label,
                "total": len(subset),
                "run_count": r_cnt,
                "pass_count": p_cnt,
                "run_pct": pct(r_cnt, len(subset)),
                "pass_pct": pct(p_cnt, len(subset)),
                "success_rate": pct(succ, len(subset)),
            }
        )

    # Run Direction Tendencies by Hash (L / M / R -> Left / Middle / Right)
    run_direction_by_hash: list[dict[str, Any]] = []
    hash_labels = [("L", "Left Hash"), ("M", "Middle"), ("R", "Right Hash")]
    for h_code, h_label in hash_labels:
        h_runs = [p for p in run_plays if (p.get("hash") or "") == h_code]
        left_c = sum(1 for p in h_runs if p.get("direction") == "Left")
        mid_c = sum(1 for p in h_runs if p.get("direction") == "Middle")
        right_c = sum(1 for p in h_runs if p.get("direction") == "Right")
        tot_h = len(h_runs)
        run_direction_by_hash.append(
            {
                "hash": h_code,
                "label": h_label,
                "total_runs": tot_h,
                "left_count": left_c,
                "middle_count": mid_c,
                "right_count": right_c,
                "left_pct": pct(left_c, tot_h),
                "middle_pct": pct(mid_c, tot_h),
                "right_pct": pct(right_c, tot_h),
            }
        )

    # Formation Frequency & Success Rate (regular drive plays only)
    form_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in regular_plays:
        form = (p.get("formation") or "Unknown").strip() or "Unknown"
        form_groups[form].append(p)

    formations: list[dict[str, Any]] = []
    for form, items in sorted(form_groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        f_scrim = [p for p in items if p.get("play_type") in ("Run", "Pass")]
        r_cnt = sum(1 for p in f_scrim if p.get("play_type") == "Run")
        p_cnt = sum(1 for p in f_scrim if p.get("play_type") == "Pass")
        succ = sum(1 for p in items if is_successful_play(p))
        yds = sum(int(p.get("yards_gained") or 0) for p in items)
        pb_cnt = sum(1 for p in items if str(p.get("formation_source") or "generic").lower() == "playbook")
        gen_cnt = len(items) - pb_cnt
        formations.append(
            {
                "formation": form,
                "formation_source": "playbook" if pb_cnt > 0 else "generic",
                "playbook_count": pb_cnt,
                "generic_count": gen_cnt,
                "count": len(items),
                "frequency_pct": pct(len(items), total_plays),
                "run_count": r_cnt,
                "pass_count": p_cnt,
                "run_pct": pct(r_cnt, len(f_scrim)),
                "pass_pct": pct(p_cnt, len(f_scrim)),
                "success_count": succ,
                "success_rate": pct(succ, len(items)),
                "avg_yards": round(yds / len(items), 1) if items else 0.0,
            }
        )

    # Concept / Front Frequency & Success Rate
    concept_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in regular_plays:
        c_name = str(p.get("concept") or "").strip()
        if c_name:
            concept_groups[c_name].append(p)

    concepts: list[dict[str, Any]] = []
    for cname, items in sorted(concept_groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        c_scrim = [p for p in items if p.get("play_type") in ("Run", "Pass")]
        r_cnt = sum(1 for p in c_scrim if p.get("play_type") == "Run")
        p_cnt = sum(1 for p in c_scrim if p.get("play_type") == "Pass")
        succ = sum(1 for p in items if is_successful_play(p))
        yds = sum(int(p.get("yards_gained") or 0) for p in items)
        pb_cnt = sum(1 for p in items if str(p.get("concept_source") or "generic").lower() == "playbook")
        concepts.append(
            {
                "concept": cname,
                "concept_source": "playbook" if pb_cnt > 0 else "generic",
                "count": len(items),
                "frequency_pct": pct(len(items), total_plays),
                "run_count": r_cnt,
                "pass_count": p_cnt,
                "run_pct": pct(r_cnt, len(c_scrim)),
                "pass_pct": pct(p_cnt, len(c_scrim)),
                "success_count": succ,
                "success_rate": pct(succ, len(items)),
                "avg_yards": round(yds / len(items), 1) if items else 0.0,
            }
        )

    # Field Zone Tendencies
    zone_order = ["Backed Up", "Own Half", "Midfield", "Red Zone", "Goal Line"]
    field_zones: list[dict[str, Any]] = []
    for z_label in zone_order:
        z_items = [p for p in regular_plays if str(p.get("field_zone") or "").strip().lower() == z_label.lower()]
        z_scrim = [p for p in z_items if p.get("play_type") in ("Run", "Pass")]
        r_cnt = sum(1 for p in z_scrim if p.get("play_type") == "Run")
        p_cnt = sum(1 for p in z_scrim if p.get("play_type") == "Pass")
        succ = sum(1 for p in z_scrim if is_successful_play(p))
        yds = sum(int(p.get("yards_gained") or 0) for p in z_scrim)
        z_tds = sum(1 for p in z_items if p.get("result") == "TD")
        field_zones.append(
            {
                "zone": z_label,
                "total": len(z_items),
                "scrimmage_total": len(z_scrim),
                "run_count": r_cnt,
                "pass_count": p_cnt,
                "run_pct": pct(r_cnt, len(z_scrim)),
                "pass_pct": pct(p_cnt, len(z_scrim)),
                "avg_yards": round(yds / len(z_scrim), 1) if z_scrim else 0.0,
                "success_rate": pct(succ, len(z_scrim)),
                "tds": z_tds,
            }
        )

    # Explosive Plays
    explosive_runs = [p for p in run_plays if is_explosive_play(p)]
    explosive_passes = [p for p in pass_plays if is_explosive_play(p)]
    explosive_total = len(explosive_runs) + len(explosive_passes)
    explosive_stats = {
        "total": explosive_total,
        "rate_pct": pct(explosive_total, scrimmage_count),
        "run_explosives": len(explosive_runs),
        "run_explosive_rate": pct(len(explosive_runs), len(run_plays)),
        "pass_explosives": len(explosive_passes),
        "pass_explosive_rate": pct(len(explosive_passes), len(pass_plays)),
        "thresholds": {"run_yards": 10, "pass_yards": 15},
    }

    # Turnovers, Sacks, Penalties (regular drive plays only)
    ints = sum(1 for p in regular_plays if p.get("result") == "INT")
    fumbles = sum(1 for p in regular_plays if p.get("result") == "Fumble")
    sacks = sum(1 for p in regular_plays if p.get("result") == "Sack")
    penalties_list = [p for p in regular_plays if p.get("result") == "Penalty"]
    tds = sum(1 for p in regular_plays if p.get("result") == "TD")
    discipline = {
        "turnovers": ints + fumbles,
        "interceptions": ints,
        "fumbles": fumbles,
        "sacks": sacks,
        "penalties": len(penalties_list),
        "penalty_yards": sum(abs(int(p.get("yards_gained") or 0)) for p in penalties_list),
        "touchdowns": tds,
    }

    # Separate 2-Point Conversion Summary (kept out of regular drive stats)
    two_pt_good = sum(1 for p in two_pt_plays if p.get("two_pt_result") == "Good")
    two_pt_no_good = sum(1 for p in two_pt_plays if p.get("two_pt_result") == "No Good")
    two_pt_unconfirmed = len(two_pt_plays) - two_pt_good - two_pt_no_good
    two_pt_decided = two_pt_good + two_pt_no_good
    two_point_conversions = {
        "attempts": len(two_pt_plays),
        "good": two_pt_good,
        "no_good": two_pt_no_good,
        "unconfirmed": two_pt_unconfirmed,
        "conversion_pct": pct(two_pt_good, two_pt_decided if two_pt_decided else len(two_pt_plays)),
    }

    # Per-Player Summary (regular drive plays; filtered by confirmed jersey # by default)
    player_source = regular_plays
    if confirmed_players_only:
        player_source = [p for p in player_source if p.get("status") == "confirmed"]

    jersey_clean = jersey_filter.replace("#", "").strip().lower()
    player_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in player_source:
        j = str(p.get("jersey_number") or "").replace("#", "").strip()
        if not j:
            continue
        if jersey_clean and j.lower() != jersey_clean:
            continue
        player_groups[j].append(p)

    players: list[dict[str, Any]] = []
    for jersey, items in sorted(
        player_groups.items(),
        key=lambda kv: (-len(kv[1]), int(kv[0]) if kv[0].isdigit() else 999, kv[0]),
    ):
        yds = sum(int(p.get("yards_gained") or 0) for p in items)
        runs = sum(1 for p in items if p.get("play_type") == "Run")
        passes = sum(1 for p in items if p.get("play_type") == "Pass")
        special = sum(1 for p in items if p.get("play_type") in ("Kick", "Punt", "Kickoff", "PAT"))
        p_tds = sum(1 for p in items if p.get("result") == "TD")
        p_exp = sum(1 for p in items if is_explosive_play(p))
        p_to = sum(1 for p in items if p.get("result") in TURNOVER_RESULTS)
        p_conf = sum(1 for p in items if p.get("status") == "confirmed")
        roster_info = r_map.get(jersey, {})
        players.append(
            {
                "jersey_number": jersey,
                "player_name": roster_info.get("player_name", ""),
                "position": roster_info.get("position", ""),
                "plays": len(items),
                "runs": runs,
                "passes": passes,
                "special": special,
                "total_yards": yds,
                "avg_yards": round(yds / len(items), 1) if items else 0.0,
                "tds": p_tds,
                "explosive_plays": p_exp,
                "turnovers": p_to,
                "confirmed_plays": p_conf,
            }
        )

    # All available jerseys (for filter chips in UI)
    all_confirmed_jerseys = sorted(
        {
            str(p.get("jersey_number") or "").replace("#", "").strip()
            for p in regular_plays
            if p.get("status") == "confirmed" and str(p.get("jersey_number") or "").strip()
        },
        key=lambda x: (int(x) if x.isdigit() else 999, x),
    )

    overall_success_count = sum(1 for p in scrimmage_plays if is_successful_play(p))

    return {
        "filters": {
            "phase": phase,
            "confirmed_only": confirmed_only,
            "confirmed_players_only": confirmed_players_only,
            "jersey": jersey_clean,
            "formation_source": fsrc_clean if fsrc_clean in ("playbook", "generic") else "All",
            "field_zone": fz_clean or "All",
        },
        "summary": {
            "total_plays": total_plays,
            "confirmed_plays": confirmed_plays,
            "confirmed_pct": pct(confirmed_plays, total_plays),
            "scrimmage_plays": scrimmage_count,
            "total_yards": total_yards,
            "avg_yards_per_play": avg_yards,
            "overall_success_rate": pct(overall_success_count, scrimmage_count),
        },
        "run_pass_overall": overall_run_pass,
        "run_pass_by_down": by_down,
        "run_pass_by_distance": by_distance,
        "run_direction_by_hash": run_direction_by_hash,
        "formations": formations,
        "concepts": concepts,
        "field_zones": field_zones,
        "explosive": explosive_stats,
        "discipline": discipline,
        "two_point_conversions": two_point_conversions,
        "players": players,
        "confirmed_jerseys": all_confirmed_jerseys,
    }
