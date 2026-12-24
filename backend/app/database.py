"""Small asynchronous SQLite adapter built on ``sqlite3`` and worker threads."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import TypeVar

_Result = TypeVar("_Result")


class Database:
    """Open short-lived SQLite connections without blocking the event loop."""

    def __init__(self, path: str | Path) -> None:
        """Store the database path used for all operations."""

        self.path = Path(path).expanduser().resolve()

    async def initialize(self) -> None:
        """Create the report table and supporting index when needed."""

        await asyncio.to_thread(self._initialize_sync)

    async def run(self, operation: Callable[[sqlite3.Connection], _Result]) -> _Result:
        """Run one synchronous database callback in a worker thread."""

        return await asyncio.to_thread(self._run_sync, operation)

    def _initialize_sync(self) -> None:
        """Create parent directories, table, index and WAL journaling."""

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS reports (
                    id TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_reports_created_at "
                "ON reports(created_at DESC)"
            )
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS benchmark_models (
                    model_key TEXT PRIMARY KEY, model_id TEXT UNIQUE NOT NULL,
                    display_name TEXT NOT NULL, vendor TEXT NOT NULL,
                    aliases TEXT NOT NULL, is_chinese INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS community_items (
                    source TEXT, url TEXT, revision TEXT, published TEXT,
                    observed TEXT, method TEXT, payload TEXT,
                    PRIMARY KEY(source, url)
                );
                CREATE TABLE IF NOT EXISTS community_sync (
                    source TEXT PRIMARY KEY, checked TEXT, error TEXT
                );
            """)
            # 老版本已有模型表，串行检查并补列，保留原有目录和报告。
            connection.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(benchmark_models)")}
            for column in ("release_date", "release_source"):
                if column not in columns:
                    connection.execute(f"ALTER TABLE benchmark_models ADD COLUMN {column} TEXT")
            connection.commit()

    def _run_sync(
        self,
        operation: Callable[[sqlite3.Connection], _Result],
    ) -> _Result:
        """Execute a callback with commit on success and rollback on failure."""

        with closing(self._connect()) as connection:
            try:
                result = operation(connection)
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            return result

    def _connect(self) -> sqlite3.Connection:
        """Create a configured SQLite connection."""

        connection = sqlite3.connect(
            self.path,
            timeout=30.0,
            isolation_level="DEFERRED",
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=30000")
        return connection
