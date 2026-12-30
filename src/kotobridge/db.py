"""SQLite-backed job state for discovered media files.

Tracks every file the crawler finds so work is never redone: each row
records which pipeline stage a file has reached, and the pipeline also
verifies that the expected .srt artifacts exist on disk before treating
a stage as done.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Iterable, Optional

DEFAULT_DB_PATH = Path(
    os.environ.get(
        "KOTOBRIDGE_DB", Path.home() / ".kotobridge" / "kotobridge.db"
    )
)

STATUS_DISCOVERED = 0
STATUS_TRANSCRIBED = 1
STATUS_COMPLETED = 2
STATUS_FAILED = 3

STATUS_NAMES = {
    STATUS_DISCOVERED: "discovered",
    STATUS_TRANSCRIBED: "transcribed",
    STATUS_COMPLETED: "completed",
    STATUS_FAILED: "failed",
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path TEXT NOT NULL UNIQUE,
    file_size INTEGER,
    mtime REAL,
    status INTEGER NOT NULL DEFAULT 0 CHECK (status IN (0, 1, 2, 3)),
    asr_model TEXT,
    translator TEXT,
    translator_model TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_videos_status ON videos(status);
"""


class Database:
    def __init__(self, path: Optional[os.PathLike | str] = None):
        self.path = Path(path) if path else DEFAULT_DB_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)

    def close(self):
        self.conn.close()

    def query(self, sql: str, params: Iterable = ()) -> list[sqlite3.Row]:
        return self.conn.execute(sql, tuple(params)).fetchall()

    def execute(self, sql: str, params: Iterable = ()) -> sqlite3.Cursor:
        cur = self.conn.execute(sql, tuple(params))
        self.conn.commit()
        return cur

    def upsert_video(
        self,
        file_path: str,
        size: int,
        mtime: float,
        asr_model: str,
        translator: str,
        translator_model: Optional[str],
    ) -> str:
        """Register a file. Returns 'new', 'reset', or 'unchanged'.

        A file whose size or mtime changed since it was recorded is
        treated as replaced: its status goes back to discovered so the
        pipeline reprocesses it.
        """
        row = self.conn.execute(
            "SELECT id, file_size, mtime FROM videos WHERE file_path = ?",
            (file_path,),
        ).fetchone()
        if row is None:
            self.execute(
                """
                INSERT INTO videos
                    (file_path, file_size, mtime, status,
                     asr_model, translator, translator_model)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    file_path,
                    size,
                    mtime,
                    STATUS_DISCOVERED,
                    asr_model,
                    translator,
                    translator_model,
                ),
            )
            return "new"
        if row["file_size"] != size or row["mtime"] != mtime:
            self.execute(
                """
                UPDATE videos
                SET file_size = ?, mtime = ?, status = ?, attempts = 0,
                    error = NULL, updated_at = datetime('now')
                WHERE id = ?
                """,
                (size, mtime, STATUS_DISCOVERED, row["id"]),
            )
            return "reset"
        return "unchanged"

    def pending(
        self, retry_failed: bool = False, limit: Optional[int] = None
    ) -> list[sqlite3.Row]:
        statuses = (
            (STATUS_DISCOVERED, STATUS_TRANSCRIBED, STATUS_FAILED)
            if retry_failed
            else (STATUS_DISCOVERED, STATUS_TRANSCRIBED)
        )
        placeholders = ",".join("?" for _ in statuses)
        sql = f"SELECT * FROM videos WHERE status IN ({placeholders}) ORDER BY file_path"
        params: list = list(statuses)
        if limit:
            sql += " LIMIT ?"
            params.append(limit)
        return self.query(sql, params)

    def get_by_path(self, file_path: str) -> Optional[sqlite3.Row]:
        rows = self.query("SELECT * FROM videos WHERE file_path = ?", (file_path,))
        return rows[0] if rows else None

    def mark(self, video_id: int, status: int, error: Optional[str] = None):
        self.execute(
            """
            UPDATE videos
            SET status = ?, error = ?, updated_at = datetime('now')
            WHERE id = ?
            """,
            (status, error, video_id),
        )

    def mark_failed(self, video_id: int, error: str):
        self.execute(
            """
            UPDATE videos
            SET status = ?, error = ?, attempts = attempts + 1,
                updated_at = datetime('now')
            WHERE id = ?
            """,
            (STATUS_FAILED, error, video_id),
        )

    def counts(self) -> dict[str, int]:
        rows = self.query(
            "SELECT status, COUNT(*) AS n FROM videos GROUP BY status"
        )
        counts = {name: 0 for name in STATUS_NAMES.values()}
        for row in rows:
            counts[STATUS_NAMES[row["status"]]] = row["n"]
        return counts

    def clear(self):
        self.execute("DELETE FROM videos")
