"""SQLite persistence for seen item deduplication and brand fake-check caching."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path


class SnipeStorage:
    """Lightweight local SQLite store for deduplication and Tavily brand cache."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS seen_items (
                    item_id INTEGER PRIMARY KEY,
                    first_seen_at TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    score INTEGER,
                    title TEXT,
                    brand TEXT,
                    price_eur REAL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS brand_fake_cache (
                    brand_key TEXT PRIMARY KEY,
                    markers_summary TEXT NOT NULL,
                    fetched_at TEXT NOT NULL
                )
                """
            )

    def is_seen(self, item_id: int) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM seen_items WHERE item_id = ?", (item_id,)
        ).fetchone()
        return row is not None

    def mark_seen(
        self,
        item_id: int,
        stage: str,
        decision: str,
        score: int | None = None,
        title: str = "",
        brand: str = "",
        price_eur: float | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO seen_items
                    (item_id, first_seen_at, stage, decision, score, title, brand, price_eur)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (item_id, now, stage, decision, score, title, brand, price_eur),
            )

    def get_brand_fake_markers(self, brand: str, max_age_days: int = 30) -> str | None:
        key = brand.strip().lower()
        if not key:
            return None
        row = self._conn.execute(
            "SELECT markers_summary, fetched_at FROM brand_fake_cache WHERE brand_key = ?",
            (key,),
        ).fetchone()
        if not row:
            return None
        fetched_at = datetime.fromisoformat(row["fetched_at"])
        if datetime.now(timezone.utc) - fetched_at > timedelta(days=max_age_days):
            return None
        return str(row["markers_summary"])

    def set_brand_fake_markers(self, brand: str, markers_summary: str) -> None:
        key = brand.strip().lower()
        if not key:
            return
        now = datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO brand_fake_cache (brand_key, markers_summary, fetched_at)
                VALUES (?, ?, ?)
                """,
                (key, markers_summary, now),
            )

    def count_seen(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM seen_items").fetchone()
        return int(row["cnt"]) if row else 0

    def close(self) -> None:
        self._conn.close()
