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
"""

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
    "play_type",
    "formation",
    "direction",
    "result",
    "yards_gained",
    "jersey_number",
    "notes",
    "status",
    "ai_confidence",
    "clip_path",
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
            existing_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(plays)").fetchall()
            }
            for col_name, col_def in PLAY_MIGRATION_COLUMNS:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE plays ADD COLUMN {col_name} {col_def}")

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
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO games (
                    title, opponent, game_date, video_path, video_source,
                    external_id, duration_sec, width, height, raw_video_deleted, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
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
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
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

        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO plays (
                    game_id, play_number, start_sec, end_sec, quarter, phase,
                    down, distance, calculated_down, calculated_distance,
                    ai_down, ai_distance, ai_dd_confidence, dd_locked, penalty_effect,
                    is_two_pt, two_pt_result, score_flag,
                    hash, play_type, formation, direction,
                    result, yards_gained, jersey_number, notes, status,
                    ai_confidence, clip_path, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    game_id,
                    int(play_num),
                    round(start_sec, 2),
                    round(end_sec, 2),
                    str(data.get("quarter") or "1"),
                    str(data.get("phase") or "Offense"),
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
                    str(data.get("hash") or "M"),
                    str(data.get("play_type") or "Run"),
                    str(data.get("formation") or "Shotgun"),
                    str(data.get("direction") or "Middle"),
                    str(data.get("result") or "Gain"),
                    int(data.get("yards_gained") or 0),
                    str(data.get("jersey_number") or "").strip(),
                    str(data.get("notes") or "").strip(),
                    str(data.get("status") or "manual"),
                    float(data["ai_confidence"]) if data.get("ai_confidence") is not None else None,
                    str(data.get("clip_path") or ""),
                    now,
                    now,
                ),
            )
            play_id = cur.lastrowid
        return self.get_play(int(play_id))  # type: ignore[return-value]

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
            elif k in ("dd_locked", "is_two_pt"):
                updates[k] = 1 if v else 0
            elif k in ("ai_dd_confidence", "penalty_effect", "score_flag"):
                updates[k] = str(v or "").strip().lower()
            elif k == "two_pt_result":
                updates[k] = str(v or "").strip()
            elif k in ("play_number", "yards_gained") and v is not None:
                updates[k] = int(v)
            elif k == "ai_confidence":
                updates[k] = float(v) if v is not None else None
            elif k in ("jersey_number", "notes"):
                updates[k] = str(v or "").strip()
            else:
                updates[k] = v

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

    def renumber_plays(self, game_id: int) -> None:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT id FROM plays WHERE game_id = ? ORDER BY start_sec ASC, id ASC",
                (game_id,),
            ).fetchall()
            for idx, r in enumerate(rows, start=1):
                conn.execute("UPDATE plays SET play_number = ? WHERE id = ?", (idx, r["id"]))

    def bulk_insert_plays(self, game_id: int, plays: list[dict[str, Any]], replace_ai: bool = True) -> list[dict[str, Any]]:
        if replace_ai:
            with self.connect() as conn:
                conn.execute(
                    "DELETE FROM plays WHERE game_id = ? AND status = 'ai_suggested'",
                    (game_id,),
                )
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

