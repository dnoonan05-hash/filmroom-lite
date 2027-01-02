"""SQLite persistence layer for FilmRoom Lite."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS games (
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
    home_away TEXT NOT NULL DEFAULT 'Home',
    opponent_jersey_color TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS plays (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id INTEGER NOT NULL REFERENCES games(id) ON DELETE CASCADE,
    play_number INTEGER NOT NULL,
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    quarter TEXT DEFAULT '1',
    phase TEXT DEFAULT 'Offense',
    down INTEGER,
    distance INTEGER,
    calculated_down INTEGER,
    calculated_distance INTEGER,
    ai_down INTEGER,
    ai_distance INTEGER,
    ai_dd_confidence TEXT NOT NULL DEFAULT 'none',
    dd_locked INTEGER NOT NULL DEFAULT 0,
    penalty_effect TEXT NOT NULL DEFAULT '',
    is_two_pt INTEGER NOT NULL DEFAULT 0,
    two_pt_result TEXT NOT NULL DEFAULT '',
    score_flag TEXT NOT NULL DEFAULT '',
    hash TEXT DEFAULT 'M',
    field_zone TEXT NOT NULL DEFAULT '',
    play_type TEXT DEFAULT 'Run',
    formation TEXT DEFAULT 'Shotgun',
    formation_source TEXT NOT NULL DEFAULT 'generic',
    concept TEXT NOT NULL DEFAULT '',
    concept_source TEXT NOT NULL DEFAULT 'generic',
    direction TEXT DEFAULT 'Middle',
    result TEXT DEFAULT 'Gain',
    yards_gained INTEGER DEFAULT 0,
    jersey_number TEXT DEFAULT '',
    notes TEXT DEFAULT '',
    status TEXT NOT NULL DEFAULT 'ai_suggested',
    ai_confidence REAL,
    clip_path TEXT DEFAULT '',
    needs_review INTEGER NOT NULL DEFAULT 0,
    stage2_status TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_plays_game_order ON plays(game_id, play_number, start_sec);

CREATE TABLE IF NOT EXISTS analysis_jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id INTEGER NOT NULL REFERENCES games(id) ON DELETE CASCADE,
    status TEXT NOT NULL DEFAULT 'queued',
    progress_pct INTEGER NOT NULL DEFAULT 0,
    message TEXT DEFAULT '',
    total_segments INTEGER NOT NULL DEFAULT 0,
    completed_segments INTEGER NOT NULL DEFAULT 0,
    plays_detected INTEGER NOT NULL DEFAULT 0,
    proxies_cleaned INTEGER NOT NULL DEFAULT 0,
    error TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS team_profile (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    team_name TEXT DEFAULT '',
    home_jersey_color TEXT DEFAULT '',
    away_jersey_color TEXT DEFAULT '',
    helmet_pants_notes TEXT DEFAULT '',
    custom_formations TEXT DEFAULT '',
    playbook_text TEXT DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS roster (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    jersey_number TEXT NOT NULL UNIQUE,
    player_name TEXT NOT NULL DEFAULT '',
    position TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS playbook_files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    original_name TEXT NOT NULL,
    stored_path TEXT NOT NULL,
    mime_type TEXT NOT NULL,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    label TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS playbook_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    category TEXT NOT NULL DEFAULT 'formation',
    name TEXT NOT NULL,
    phase TEXT NOT NULL DEFAULT 'Offense',
    personnel TEXT NOT NULL DEFAULT '',
    play_family TEXT NOT NULL DEFAULT '',
    aliases TEXT NOT NULL DEFAULT '',
    alignment_description TEXT NOT NULL DEFAULT '',
    source_file_id INTEGER REFERENCES playbook_files(id) ON DELETE SET NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_playbook_items_cat ON playbook_items(category, phase, name);

CREATE TABLE IF NOT EXISTS cutup_playlists (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    game_id INTEGER REFERENCES games(id) ON DELETE CASCADE,
    filters_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

GAME_MIGRATION_COLUMNS: list[tuple[str, str]] = [
    ("home_away", "TEXT NOT NULL DEFAULT 'Home'"),
    ("opponent_jersey_color", "TEXT NOT NULL DEFAULT ''"),
]

PLAY_MIGRATION_COLUMNS: list[tuple[str, str]] = [
    ("calculated_down", "INTEGER"),
    ("calculated_distance", "INTEGER"),
    ("ai_down", "INTEGER"),
    ("ai_distance", "INTEGER"),
    ("ai_dd_confidence", "TEXT NOT NULL DEFAULT 'none'"),
    ("dd_locked", "INTEGER NOT NULL DEFAULT 0"),
    ("penalty_effect", "TEXT NOT NULL DEFAULT ''"),
    ("is_two_pt", "INTEGER NOT NULL DEFAULT 0"),
    ("two_pt_result", "TEXT NOT NULL DEFAULT ''"),
    ("score_flag", "TEXT NOT NULL DEFAULT ''"),
    ("field_zone", "TEXT NOT NULL DEFAULT ''"),
    ("formation_source", "TEXT NOT NULL DEFAULT 'generic'"),
    ("concept", "TEXT NOT NULL DEFAULT ''"),
    ("concept_source", "TEXT NOT NULL DEFAULT 'generic'"),
    ("needs_review", "INTEGER NOT NULL DEFAULT 0"),
    ("stage2_status", "TEXT NOT NULL DEFAULT ''"),
    ("review_stages", "TEXT NOT NULL DEFAULT ''"),
]

PLAYBOOK_ITEM_MIGRATION_COLUMNS: list[tuple[str, str]] = [
    ("personnel", "TEXT NOT NULL DEFAULT ''"),
    ("play_family", "TEXT NOT NULL DEFAULT ''"),
]

PLAY_EDITABLE_FIELDS = {
    "play_number",
    "start_sec",
    "end_sec",
    "quarter",
    "phase",
    "down",
    "distance",
    "calculated_down",
    "calculated_distance",
    "ai_down",
    "ai_distance",
    "ai_dd_confidence",
    "dd_locked",
    "penalty_effect",
    "is_two_pt",
    "two_pt_result",
    "score_flag",
    "hash",
    "field_zone",
    "play_type",
    "formation",
    "formation_source",
    "concept",
    "concept_source",
    "direction",
    "result",
    "yards_gained",
    "jersey_number",
    "notes",
    "status",
    "ai_confidence",
    "clip_path",
    "needs_review",
    "stage2_status",
    "review_stages",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class Database:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            game_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(games)").fetchall()
            }
            for col_name, col_def in GAME_MIGRATION_COLUMNS:
                if col_name not in game_cols:
                    conn.execute(f"ALTER TABLE games ADD COLUMN {col_name} {col_def}")
            play_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(plays)").fetchall()
            }
            for col_name, col_def in PLAY_MIGRATION_COLUMNS:
                if col_name not in play_cols:
                    conn.execute(f"ALTER TABLE plays ADD COLUMN {col_name} {col_def}")
            pb_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(playbook_items)").fetchall()
            }
            for col_name, col_def in PLAYBOOK_ITEM_MIGRATION_COLUMNS:
                if col_name not in pb_cols:
                    conn.execute(f"ALTER TABLE playbook_items ADD COLUMN {col_name} {col_def}")

    # ---------- App Settings ----------

    def get_setting(self, key: str, default: str = "") -> str:
        with self.connect() as conn:
            row = conn.execute("SELECT value FROM app_settings WHERE key = ?", (key,)).fetchone()
            return row["value"] if row else default

    def set_setting(self, key: str, value: str) -> None:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO app_settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, value, now),
            )

    def get_all_settings(self) -> dict[str, str]:
        with self.connect() as conn:
            rows = conn.execute("SELECT key, value FROM app_settings").fetchall()
            return {r["key"]: r["value"] for r in rows}

    # ---------- Games ----------

    def list_games(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT g.*,
                       COUNT(p.id) AS play_count,
                       SUM(CASE WHEN p.status = 'confirmed' THEN 1 ELSE 0 END) AS confirmed_count
                FROM games g
                LEFT JOIN plays p ON p.game_id = g.id
                GROUP BY g.id
                ORDER BY g.id DESC
                """
            ).fetchall()
            result = []
            for r in rows:
                d = dict(r)
                d["confirmed_count"] = d["confirmed_count"] or 0
                result.append(d)
            return result

    def get_game(self, game_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT g.*,
                       COUNT(p.id) AS play_count,
                       SUM(CASE WHEN p.status = 'confirmed' THEN 1 ELSE 0 END) AS confirmed_count
                FROM games g
                LEFT JOIN plays p ON p.game_id = g.id
                WHERE g.id = ?
                GROUP BY g.id
                """,
                (game_id,),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["confirmed_count"] = d["confirmed_count"] or 0
            return d

    def get_game_by_external_id(self, external_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM games WHERE external_id = ?", (external_id,)).fetchone()
            return dict(row) if row else None

    def create_game(
        self,
        title: str,
        opponent: str = "",
        game_date: str = "",
        video_path: str = "",
        video_source: str = "upload",
        external_id: str | None = None,
        duration_sec: float = 0.0,
        width: int = 0,
        height: int = 0,
        home_away: str = "Home",
        opponent_jersey_color: str = "",
    ) -> dict[str, Any]:
        now = utc_now_iso()
        ha = "Away" if str(home_away or "").strip().lower() == "away" else "Home"
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO games (
                    title, opponent, game_date, video_path, video_source,
                    external_id, duration_sec, width, height, raw_video_deleted,
                    home_away, opponent_jersey_color, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                """,
                (
                    title,
                    opponent,
                    game_date,
                    video_path,
                    video_source,
                    external_id,
                    duration_sec,
                    width,
                    height,
                    ha,
                    str(opponent_jersey_color or "").strip(),
                    now,
                ),
            )
            game_id = cur.lastrowid
        return self.get_game(int(game_id))  # type: ignore[return-value]

    def update_game(self, game_id: int, **fields: Any) -> dict[str, Any] | None:
        allowed = {
            "title",
            "opponent",
            "game_date",
            "video_path",
            "video_source",
            "duration_sec",
            "width",
            "height",
            "raw_video_deleted",
            "home_away",
            "opponent_jersey_color",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        if "home_away" in updates:
            updates["home_away"] = "Away" if str(updates["home_away"] or "").strip().lower() == "away" else "Home"
        if "opponent_jersey_color" in updates:
            updates["opponent_jersey_color"] = str(updates["opponent_jersey_color"] or "").strip()
        if not updates:
            return self.get_game(game_id)
        clause = ", ".join(f"{k} = ?" for k in updates)
        values = list(updates.values()) + [game_id]
        with self.connect() as conn:
            conn.execute(f"UPDATE games SET {clause} WHERE id = ?", values)
        return self.get_game(game_id)

    def delete_game(self, game_id: int) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM games WHERE id = ?", (game_id,))
            return cur.rowcount > 0

    # ---------- Plays ----------

    def list_plays(self, game_id: int) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM plays
                WHERE game_id = ?
                ORDER BY play_number ASC, start_sec ASC, id ASC
                """,
                (game_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_all_plays(
        self,
        *,
        game_id: int | None = None,
        opponent: str | None = None,
    ) -> list[dict[str, Any]]:
        """List plays across one game, one opponent, or the full season with parent game metadata."""
        clauses: list[str] = []
        params: list[Any] = []
        if game_id is not None:
            clauses.append("p.game_id = ?")
            params.append(int(game_id))
        if opponent is not None and opponent.strip():
            clauses.append("LOWER(TRIM(g.opponent)) = LOWER(TRIM(?))")
            params.append(opponent.strip())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT p.*, g.title AS game_title, g.opponent AS game_opponent,
                       g.game_date AS game_date, g.video_path AS game_video_path,
                       g.raw_video_deleted AS game_raw_video_deleted
                FROM plays p
                JOIN games g ON g.id = p.game_id
                {where_sql}
                ORDER BY g.game_date DESC, g.id DESC, p.play_number ASC, p.start_sec ASC, p.id ASC
                """,
                params,
            ).fetchall()
            return [dict(r) for r in rows]

    def get_play(self, play_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM plays WHERE id = ?", (play_id,)).fetchone()
            return dict(row) if row else None

    def next_play_number(self, game_id: int) -> int:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(play_number), 0) AS max_num FROM plays WHERE game_id = ?",
                (game_id,),
            ).fetchone()
            return int(row["max_num"]) + 1 if row else 1

    def create_play(self, game_id: int, data: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        play_num = data.get("play_number")
        if play_num is None:
            play_num = self.next_play_number(game_id)
        start_sec = float(data.get("start_sec", 0.0))
        end_sec = float(data.get("end_sec", max(start_sec + 5.0, 5.0)))
        if end_sec <= start_sec:
            end_sec = start_sec + 2.0

        form_src = "playbook" if str(data.get("formation_source") or "").strip().lower() == "playbook" else "generic"
        conc_src = "playbook" if str(data.get("concept_source") or "").strip().lower() == "playbook" else "generic"

        def _opt_str(key: str, default: str) -> str:
            if key not in data:
                return default
            val = data.get(key)
            return "" if val is None else str(val).strip()

        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO plays (
                    game_id, play_number, start_sec, end_sec, quarter, phase,
                    down, distance, calculated_down, calculated_distance,
                    ai_down, ai_distance, ai_dd_confidence, dd_locked, penalty_effect,
                    is_two_pt, two_pt_result, score_flag,
                    hash, field_zone, play_type, formation, formation_source,
                    concept, concept_source, direction,
                    result, yards_gained, jersey_number, notes, status,
                    ai_confidence, clip_path, needs_review, stage2_status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    game_id,
                    int(play_num),
                    round(start_sec, 2),
                    round(end_sec, 2),
                    _opt_str("quarter", "1"),
                    _opt_str("phase", "Offense"),
                    int(data["down"]) if data.get("down") not in (None, "") else None,
                    int(data["distance"]) if data.get("distance") not in (None, "") else None,
                    int(data["calculated_down"]) if data.get("calculated_down") not in (None, "") else None,
                    int(data["calculated_distance"]) if data.get("calculated_distance") not in (None, "") else None,
                    int(data["ai_down"]) if data.get("ai_down") not in (None, "") else None,
                    int(data["ai_distance"]) if data.get("ai_distance") not in (None, "") else None,
                    str(data.get("ai_dd_confidence") or "none").lower(),
                    1 if data.get("dd_locked") else 0,
                    str(data.get("penalty_effect") or "").strip().lower(),
                    1 if data.get("is_two_pt") else 0,
                    str(data.get("two_pt_result") or "").strip(),
                    str(data.get("score_flag") or "").strip().lower(),
                    _opt_str("hash", "M"),
                    str(data.get("field_zone") or "").strip(),
                    _opt_str("play_type", "Run"),
                    _opt_str("formation", "Shotgun"),
                    form_src,
                    str(data.get("concept") or "").strip(),
                    conc_src,
                    _opt_str("direction", "Middle"),
                    _opt_str("result", "Gain"),
                    int(data.get("yards_gained") or 0),
                    str(data.get("jersey_number") or "").strip(),
                    str(data.get("notes") or "").strip(),
                    str(data.get("status") or "manual"),
                    float(data["ai_confidence"]) if data.get("ai_confidence") is not None else None,
                    str(data.get("clip_path") or ""),
                    1 if data.get("needs_review") else 0,
                    str(data.get("stage2_status") or "").strip().lower(),
                    now,
                    now,
                ),
            )
            play_id = cur.lastrowid
        return self.get_play(int(play_id))  # type: ignore[return-value]

    def list_unanalyzed_stage2_plays(self, game_id: int) -> list[dict[str, Any]]:
        """Return non-confirmed plays that still need Stage 2 analysis (pending, blank play_type, or stage2_error)."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM plays
                WHERE game_id = ?
                  AND status != 'confirmed'
                  AND (
                    LOWER(COALESCE(stage2_status, '')) IN ('pending', 'stage2_error')
                    OR TRIM(COALESCE(play_type, '')) = ''
                    OR notes LIKE '%[stage2_error%'
                    OR notes LIKE '%[Stage 2 AI incomplete%'
                    OR (
                      review_stages LIKE '%2%' AND review_stages NOT LIKE '%3%'
                      AND LOWER(COALESCE(stage2_status, '')) != 'dead_ball'
                    )
                  )
                ORDER BY play_number ASC, start_sec ASC, id ASC
                """,
                (game_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def update_play(self, play_id: int, data: dict[str, Any]) -> dict[str, Any] | None:
        existing = self.get_play(play_id)
        if not existing:
            return None

        updates: dict[str, Any] = {}
        for k, v in data.items():
            if k not in PLAY_EDITABLE_FIELDS:
                continue
            if k in ("start_sec", "end_sec") and v is not None:
                updates[k] = round(float(v), 2)
            elif k in ("down", "distance", "calculated_down", "calculated_distance", "ai_down", "ai_distance"):
                updates[k] = int(v) if v not in (None, "") else None
            elif k in ("dd_locked", "is_two_pt", "needs_review"):
                updates[k] = 1 if v else 0
            elif k == "review_stages":
                updates[k] = str(v or "").strip()
            elif k in ("ai_dd_confidence", "penalty_effect", "score_flag", "stage2_status"):
                updates[k] = str(v or "").strip().lower()
            elif k in ("formation_source", "concept_source"):
                updates[k] = "playbook" if str(v or "").strip().lower() == "playbook" else "generic"
            elif k in ("two_pt_result", "field_zone", "concept"):
                updates[k] = str(v or "").strip()
            elif k in ("play_number", "yards_gained") and v is not None:
                updates[k] = int(v)
            elif k == "ai_confidence":
                updates[k] = float(v) if v is not None else None
            elif k in ("jersey_number", "notes"):
                updates[k] = str(v or "").strip()
            else:
                updates[k] = "" if v is None else v

        # Ensure end_sec > start_sec
        new_start = updates.get("start_sec", existing["start_sec"])
        new_end = updates.get("end_sec", existing["end_sec"])
        if new_end <= new_start:
            updates["end_sec"] = round(new_start + 1.0, 2)

        if not updates:
            return existing

        updates["updated_at"] = utc_now_iso()
        clause = ", ".join(f"{k} = ?" for k in updates)
        values = list(updates.values()) + [play_id]
        with self.connect() as conn:
            conn.execute(f"UPDATE plays SET {clause} WHERE id = ?", values)
        return self.get_play(play_id)

    def delete_play(self, play_id: int) -> bool:
        play = self.get_play(play_id)
        if not play:
            return False
        game_id = play["game_id"]
        with self.connect() as conn:
            conn.execute("DELETE FROM plays WHERE id = ?", (play_id,))
        self.renumber_plays(game_id)
        return True

    def delete_dead_ball_plays(self, game_id: int) -> list[dict[str, Any]]:
        """Delete all non-confirmed plays flagged DEAD BALL (stage2_status='dead_ball' or notes containing DEAD BALL)."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM plays
                WHERE game_id = ?
                  AND status != 'confirmed'
                  AND (
                    LOWER(COALESCE(stage2_status, '')) = 'dead_ball'
                    OR UPPER(COALESCE(notes, '')) LIKE '%DEAD BALL%'
                  )
                ORDER BY play_number ASC, id ASC
                """,
                (game_id,),
            ).fetchall()
            deleted = [dict(r) for r in rows]
            if deleted:
                ids = [int(r["id"]) for r in deleted]
                placeholders = ",".join("?" for _ in ids)
                conn.execute(f"DELETE FROM plays WHERE id IN ({placeholders})", ids)
        if deleted:
            self.renumber_plays(game_id)
        return deleted

    def delete_all_plays(self, game_id: int) -> list[dict[str, Any]]:
        """Delete ALL plays (including confirmed) for a game and return the deleted rows."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM plays WHERE game_id = ? ORDER BY play_number ASC, id ASC",
                (game_id,),
            ).fetchall()
            deleted = [dict(r) for r in rows]
            if deleted:
                conn.execute("DELETE FROM plays WHERE game_id = ?", (game_id,))
        return deleted

    def renumber_plays(self, game_id: int) -> None:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT id FROM plays WHERE game_id = ? ORDER BY start_sec ASC, id ASC",
                (game_id,),
            ).fetchall()
            for idx, r in enumerate(rows, start=1):
                conn.execute("UPDATE plays SET play_number = ? WHERE id = ?", (idx, r["id"]))

    def bulk_insert_plays(
        self,
        game_id: int,
        plays: list[dict[str, Any]],
        replace_ai: bool = True,
        clips_dir: Path | None = None,
    ) -> list[dict[str, Any]]:
        if replace_ai:
            effective_clips_dir = (
                Path(clips_dir) if clips_dir is not None else (self.db_path.parent / "clips")
            ).resolve()
            with self.connect() as conn:
                old_rows = conn.execute(
                    "SELECT id, clip_path FROM plays WHERE game_id = ? AND status = 'ai_suggested'",
                    (game_id,),
                ).fetchall()
                conn.execute(
                    "DELETE FROM plays WHERE game_id = ? AND status = 'ai_suggested'",
                    (game_id,),
                )
            for row in old_rows:
                candidates: list[Path] = []
                raw_clip = str(row["clip_path"] or "").strip()
                if raw_clip:
                    candidates.append(Path(raw_clip))
                candidates.append(effective_clips_dir / f"game_{game_id}" / f"play_{row['id']}.mp4")
                for cand in candidates:
                    try:
                        resolved = cand.resolve()
                        resolved.relative_to(effective_clips_dir)
                        resolved.unlink(missing_ok=True)
                    except (ValueError, OSError):
                        pass
        created = []
        for p in sorted(plays, key=lambda x: float(x.get("start_sec", 0.0))):
            created.append(self.create_play(game_id, p))
        self.renumber_plays(game_id)
        return self.list_plays(game_id)

    # ---------- Analysis Jobs ----------

    def create_analysis_job(self, game_id: int, message: str = "Queued") -> dict[str, Any]:
        now = utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO analysis_jobs (
                    game_id, status, progress_pct, message,
                    total_segments, completed_segments, plays_detected,
                    proxies_cleaned, error, created_at, updated_at
                ) VALUES (?, 'queued', 0, ?, 0, 0, 0, 0, '', ?, ?)
                """,
                (game_id, message, now, now),
            )
            job_id = cur.lastrowid
        return self.get_analysis_job(int(job_id))  # type: ignore[return-value]

    def get_analysis_job(self, job_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM analysis_jobs WHERE id = ?", (job_id,)).fetchone()
            return dict(row) if row else None

    def get_latest_analysis_job(self, game_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM analysis_jobs WHERE game_id = ? ORDER BY id DESC LIMIT 1",
                (game_id,),
            ).fetchone()
            return dict(row) if row else None

    def update_analysis_job(self, job_id: int, **fields: Any) -> dict[str, Any] | None:
        allowed = {
            "status",
            "progress_pct",
            "message",
            "total_segments",
            "completed_segments",
            "plays_detected",
            "proxies_cleaned",
            "error",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return self.get_analysis_job(job_id)
        updates["updated_at"] = utc_now_iso()
        clause = ", ".join(f"{k} = ?" for k in updates)
        values = list(updates.values()) + [job_id]
        with self.connect() as conn:
            conn.execute(f"UPDATE analysis_jobs SET {clause} WHERE id = ?", values)
        return self.get_analysis_job(job_id)

    def cancel_stale_active_jobs(
        self,
        message: str = "Job interrupted by server restart and marked cancelled.",
    ) -> int:
        """Mark any queued/running analysis_jobs rows as cancelled; never auto-resume on startup."""
        now = utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                UPDATE analysis_jobs
                SET status = 'cancelled', error = '', message = ?, updated_at = ?
                WHERE status IN ('queued', 'running', 'chunking', 'uploading', 'analyzing', 'slicing', 'cancelling', 'cleanup')
                """,
                (message, now),
            )
            return int(cur.rowcount or 0)

    # ---------- Team Profile & Playbook ----------

    def get_team_profile(self) -> dict[str, Any]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM team_profile WHERE id = 1").fetchone()
            if row:
                return dict(row)
        return {
            "id": 1,
            "team_name": "",
            "home_jersey_color": "",
            "away_jersey_color": "",
            "helmet_pants_notes": "",
            "custom_formations": "",
            "playbook_text": "",
            "updated_at": "",
        }

    def save_team_profile(self, data: dict[str, Any]) -> dict[str, Any]:
        existing = self.get_team_profile()
        now = utc_now_iso()
        merged = {
            "team_name": str(data.get("team_name", existing["team_name"]) or "").strip(),
            "home_jersey_color": str(data.get("home_jersey_color", existing["home_jersey_color"]) or "").strip(),
            "away_jersey_color": str(data.get("away_jersey_color", existing["away_jersey_color"]) or "").strip(),
            "helmet_pants_notes": str(data.get("helmet_pants_notes", existing["helmet_pants_notes"]) or "").strip(),
            "custom_formations": str(data.get("custom_formations", existing["custom_formations"]) or "").strip(),
            "playbook_text": str(data.get("playbook_text", existing["playbook_text"]) or "").strip(),
        }
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO team_profile (
                    id, team_name, home_jersey_color, away_jersey_color,
                    helmet_pants_notes, custom_formations, playbook_text, updated_at
                ) VALUES (1, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    team_name = excluded.team_name,
                    home_jersey_color = excluded.home_jersey_color,
                    away_jersey_color = excluded.away_jersey_color,
                    helmet_pants_notes = excluded.helmet_pants_notes,
                    custom_formations = excluded.custom_formations,
                    playbook_text = excluded.playbook_text,
                    updated_at = excluded.updated_at
                """,
                (
                    merged["team_name"],
                    merged["home_jersey_color"],
                    merged["away_jersey_color"],
                    merged["helmet_pants_notes"],
                    merged["custom_formations"],
                    merged["playbook_text"],
                    now,
                ),
            )
        return self.get_team_profile()

    def list_roster(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM roster").fetchall()
            items = [dict(r) for r in rows]
        items.sort(
            key=lambda r: (
                int(r["jersey_number"]) if str(r["jersey_number"]).isdigit() else 999,
                str(r["jersey_number"]),
            )
        )
        return items

    def upsert_roster_player(
        self,
        jersey_number: str,
        player_name: str,
        position: str = "",
        notes: str = "",
    ) -> dict[str, Any]:
        jersey = str(jersey_number or "").replace("#", "").strip()
        if not jersey:
            raise ValueError("Jersey number is required.")
        name = str(player_name or "").strip()
        pos = str(position or "").strip().upper()[:16]
        note = str(notes or "").strip()[:200]
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO roster (jersey_number, player_name, position, notes, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(jersey_number) DO UPDATE SET
                    player_name = excluded.player_name,
                    position = excluded.position,
                    notes = excluded.notes
                """,
                (jersey, name, pos, note, now),
            )
            row = conn.execute("SELECT * FROM roster WHERE jersey_number = ?", (jersey,)).fetchone()
            return dict(row)  # type: ignore[arg-type]

    def delete_roster_player(self, entry_id: int) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM roster WHERE id = ?", (entry_id,))
            return cur.rowcount > 0

    def list_playbook_files(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM playbook_files ORDER BY id DESC").fetchall()
            return [dict(r) for r in rows]

    def get_playbook_file(self, file_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM playbook_files WHERE id = ?", (file_id,)).fetchone()
            return dict(row) if row else None

    def create_playbook_file(
        self,
        original_name: str,
        stored_path: str,
        mime_type: str,
        size_bytes: int,
        label: str = "",
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO playbook_files (
                    original_name, stored_path, mime_type, size_bytes, label, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (original_name, stored_path, mime_type, int(size_bytes), label.strip(), now),
            )
            fid = cur.lastrowid
        return self.get_playbook_file(int(fid))  # type: ignore[return-value]

    def delete_playbook_file(self, file_id: int) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM playbook_files WHERE id = ?", (file_id,))
            return cur.rowcount > 0

    # ---------- Playbook Items (Formations, Concepts & Defensive Fronts) ----------

    def list_playbook_items(self, category: str | None = None) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if category:
                rows = conn.execute(
                    """
                    SELECT * FROM playbook_items
                    WHERE category = ?
                    ORDER BY phase ASC, LOWER(name) ASC, id ASC
                    """,
                    (category.strip().lower(),),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM playbook_items
                    ORDER BY
                        CASE category WHEN 'formation' THEN 0 WHEN 'concept' THEN 1 ELSE 2 END,
                        phase ASC, LOWER(name) ASC, id ASC
                    """
                ).fetchall()
            return [dict(r) for r in rows]

    def get_playbook_item(self, item_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM playbook_items WHERE id = ?", (item_id,)).fetchone()
            return dict(row) if row else None

    def upsert_playbook_item(
        self,
        *,
        name: str,
        category: str = "formation",
        phase: str = "Offense",
        aliases: str = "",
        alignment_description: str = "",
        personnel: str = "",
        play_family: str = "",
        source_file_id: int | None = None,
    ) -> dict[str, Any]:
        clean_name = str(name or "").strip()[:60]
        if not clean_name:
            raise ValueError("Playbook item name is required.")
        cat = str(category or "formation").strip().lower()
        if cat not in ("formation", "concept", "front"):
            cat = "formation"
        ph_raw = str(phase or "Offense").strip().lower()
        if ph_raw.startswith("def"):
            clean_phase = "Defense"
        elif ph_raw.startswith("spec") or ph_raw == "st":
            clean_phase = "Special Teams"
        else:
            clean_phase = "Offense"

        clean_aliases = ", ".join(
            dict.fromkeys(a.strip() for a in str(aliases or "").replace(";", ",").split(",") if a.strip())
        )[:200]
        clean_desc = str(alignment_description or "").strip()[:300]
        clean_personnel = str(personnel or "").strip()[:24]
        clean_family = str(play_family or "").strip()[:24]
        now = utc_now_iso()

        with self.connect() as conn:
            existing = conn.execute(
                "SELECT * FROM playbook_items WHERE category = ? AND LOWER(name) = LOWER(?)",
                (cat, clean_name),
            ).fetchone()
            if existing:
                old = dict(existing)
                merged_aliases = ", ".join(
                    dict.fromkeys(
                        a.strip()
                        for a in (old.get("aliases", "") + "," + clean_aliases).split(",")
                        if a.strip() and a.strip().lower() != clean_name.lower()
                    )
                )[:200]
                merged_desc = clean_desc or old.get("alignment_description", "")
                merged_personnel = clean_personnel or old.get("personnel", "")
                merged_family = clean_family or old.get("play_family", "")
                conn.execute(
                    """
                    UPDATE playbook_items
                    SET name = ?, phase = ?, aliases = ?, alignment_description = ?,
                        personnel = ?, play_family = ?,
                        source_file_id = COALESCE(?, source_file_id), updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        clean_name,
                        clean_phase,
                        merged_aliases,
                        merged_desc,
                        merged_personnel,
                        merged_family,
                        source_file_id,
                        now,
                        old["id"],
                    ),
                )
                item_id = int(old["id"])
            else:
                cur = conn.execute(
                    """
                    INSERT INTO playbook_items (
                        category, name, phase, aliases, alignment_description,
                        personnel, play_family,
                        source_file_id, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cat,
                        clean_name,
                        clean_phase,
                        clean_aliases,
                        clean_desc,
                        clean_personnel,
                        clean_family,
                        source_file_id,
                        now,
                        now,
                    ),
                )
                item_id = int(cur.lastrowid)
        return self.get_playbook_item(item_id)  # type: ignore[return-value]

    def update_playbook_item(self, item_id: int, data: dict[str, Any]) -> dict[str, Any] | None:
        existing = self.get_playbook_item(item_id)
        if not existing:
            return None
        updates: dict[str, Any] = {}
        if "name" in data and str(data["name"] or "").strip():
            updates["name"] = str(data["name"]).strip()[:60]
        if "category" in data:
            cat = str(data["category"] or "").strip().lower()
            if cat in ("formation", "concept", "front"):
                updates["category"] = cat
        if "phase" in data:
            ph_raw = str(data["phase"] or "").strip().lower()
            if ph_raw.startswith("def"):
                updates["phase"] = "Defense"
            elif ph_raw.startswith("spec") or ph_raw == "st":
                updates["phase"] = "Special Teams"
            else:
                updates["phase"] = "Offense"
        if "aliases" in data:
            updates["aliases"] = ", ".join(
                dict.fromkeys(a.strip() for a in str(data["aliases"] or "").replace(";", ",").split(",") if a.strip())
            )[:200]
        if "alignment_description" in data:
            updates["alignment_description"] = str(data["alignment_description"] or "").strip()[:300]
        if "personnel" in data:
            updates["personnel"] = str(data["personnel"] or "").strip()[:24]
        if "play_family" in data:
            updates["play_family"] = str(data["play_family"] or "").strip()[:24]

        if not updates:
            return existing
        updates["updated_at"] = utc_now_iso()
        old_name = existing["name"]
        new_name = updates.get("name", old_name)
        cat = updates.get("category", existing["category"])

        clause = ", ".join(f"{k} = ?" for k in updates)
        with self.connect() as conn:
            conn.execute(f"UPDATE playbook_items SET {clause} WHERE id = ?", list(updates.values()) + [item_id])
            # Propagate rename to already-tagged plays cleanly
            if new_name != old_name:
                if cat == "formation":
                    conn.execute(
                        "UPDATE plays SET formation = ?, formation_source = 'playbook' WHERE LOWER(formation) = LOWER(?)",
                        (new_name, old_name),
                    )
                else:
                    conn.execute(
                        "UPDATE plays SET concept = ?, concept_source = 'playbook' WHERE LOWER(concept) = LOWER(?)",
                        (new_name, old_name),
                    )
        return self.get_playbook_item(item_id)

    def delete_playbook_item(self, item_id: int) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM playbook_items WHERE id = ?", (item_id,))
            return cur.rowcount > 0

    def merge_playbook_items(self, source_id: int, target_id: int) -> dict[str, Any]:
        """Merge source playbook item into target, combining aliases/cues and rewriting matching plays."""
        if source_id == target_id:
            raise ValueError("Cannot merge an item into itself.")
        src = self.get_playbook_item(source_id)
        tgt = self.get_playbook_item(target_id)
        if not src or not tgt:
            raise ValueError("Source or target playbook item not found.")

        src_names = [src["name"]] + [a.strip() for a in (src.get("aliases") or "").split(",") if a.strip()]
        tgt_aliases = [a.strip() for a in (tgt.get("aliases") or "").split(",") if a.strip()]
        combined_aliases = ", ".join(
            dict.fromkeys(
                a for a in (tgt_aliases + src_names) if a and a.lower() != tgt["name"].lower()
            )
        )[:200]
        combined_desc = tgt.get("alignment_description") or ""
        src_desc = src.get("alignment_description") or ""
        if src_desc and src_desc.lower() not in combined_desc.lower():
            combined_desc = f"{combined_desc}; {src_desc}".strip("; ")[:300]
        merged_personnel = tgt.get("personnel") or src.get("personnel") or ""
        merged_family = tgt.get("play_family") or src.get("play_family") or ""

        now = utc_now_iso()
        plays_updated = 0
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE playbook_items
                SET aliases = ?, alignment_description = ?, personnel = ?, play_family = ?, updated_at = ?
                WHERE id = ?
                """,
                (combined_aliases, combined_desc, merged_personnel, merged_family, now, target_id),
            )
            for alias_name in src_names:
                if tgt["category"] == "formation":
                    cur = conn.execute(
                        "UPDATE plays SET formation = ?, formation_source = 'playbook' WHERE LOWER(formation) = LOWER(?)",
                        (tgt["name"], alias_name),
                    )
                else:
                    cur = conn.execute(
                        "UPDATE plays SET concept = ?, concept_source = 'playbook' WHERE LOWER(concept) = LOWER(?)",
                        (tgt["name"], alias_name),
                    )
                plays_updated += max(0, cur.rowcount)
            conn.execute("DELETE FROM playbook_items WHERE id = ?", (source_id,))
        return {
            "target": self.get_playbook_item(target_id),
            "plays_updated": plays_updated,
        }

    # ---------- Cut-Up Playlists ----------

    def list_playlists(self, game_id: int | None = None) -> list[dict[str, Any]]:
        import json

        with self.connect() as conn:
            if game_id is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM cutup_playlists
                    WHERE game_id IS NULL OR game_id = ?
                    ORDER BY id DESC
                    """,
                    (int(game_id),),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM cutup_playlists ORDER BY id DESC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["filters"] = json.loads(d.get("filters_json") or "{}")
            except Exception:
                d["filters"] = {}
            out.append(d)
        return out

    def get_playlist(self, playlist_id: int) -> dict[str, Any] | None:
        import json

        with self.connect() as conn:
            row = conn.execute("SELECT * FROM cutup_playlists WHERE id = ?", (playlist_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        try:
            d["filters"] = json.loads(d.get("filters_json") or "{}")
        except Exception:
            d["filters"] = {}
        return d

    def create_playlist(
        self,
        *,
        name: str,
        game_id: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        import json

        clean_name = str(name or "").strip()[:80]
        if not clean_name:
            raise ValueError("Playlist name is required.")
        now = utc_now_iso()
        f_json = json.dumps(filters or {})
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO cutup_playlists (name, game_id, filters_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (clean_name, int(game_id) if game_id is not None else None, f_json, now, now),
            )
            pid = int(cur.lastrowid)
        return self.get_playlist(pid)  # type: ignore[return-value]

    def delete_playlist(self, playlist_id: int) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM cutup_playlists WHERE id = ?", (playlist_id,))
            return cur.rowcount > 0


