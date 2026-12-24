"""Persistent catalog of releases observed on public leaderboards."""

import asyncio
import json
import logging
from collections.abc import Callable
from contextlib import aclosing
from sqlite3 import Connection

from app.benchmarks.models import BenchmarkResult
from app.benchmarks.public import BenchmarkFetcher
from app.database import Database
from app.reporting.catalog import CatalogModel, ModelCatalog, benchmark_key
from app.services.releases import ReleaseIndex, fetch_releases, with_release

logger = logging.getLogger(__name__)


def read_catalog(connection: Connection) -> ModelCatalog:
    """Load a consistent catalog snapshot.

    Args:
        connection: Application database connection.

    Returns:
        Newest releases first, then undated models, with names breaking ties.
    """
    rows = connection.execute(
        "SELECT * FROM benchmark_models ORDER BY release_date DESC, display_name COLLATE NOCASE"
    )
    return ModelCatalog(tuple(
        CatalogModel(
            row["model_id"], row["display_name"], row["vendor"],
            tuple(json.loads(row["aliases"])), bool(row["is_chinese"]),
            row["release_date"], row["release_source"],
        )
        for row in rows
    ))


async def merge_results(
    db: Database, results: list[BenchmarkResult], releases: ReleaseIndex | None = None
) -> ModelCatalog:
    """Persist new models and metadata without dropping missing releases.

    Args:
        db: Initialized application database.
        results: Completed leaderboard fetches.
        releases: Optional release metadata from the scheduled refresh.

    Returns:
        Merged catalog for report matching.
    """
    def merge(connection: Connection) -> ModelCatalog:
        """Serialize concurrent report and scheduler writes in one transaction."""
        # 先拿写锁再读旧目录，避免并发任务丢失别名或分配重复 ID。
        connection.execute("BEGIN IMMEDIATE")
        current = read_catalog(connection)
        updated = current.with_benchmark_models(results)
        if releases:
            # 同步历史模型，报告单独抓榜时沿用已有日期。
            updated = ModelCatalog(tuple(with_release(m, releases) for m in updated.models))
        known = set(current.models)
        connection.executemany(
            """INSERT INTO benchmark_models
               (model_key, model_id, display_name, vendor, aliases, is_chinese,
                release_date, release_source)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(model_key) DO UPDATE SET
                   vendor=excluded.vendor, aliases=excluded.aliases,
                   is_chinese=excluded.is_chinese, release_date=excluded.release_date,
                   release_source=excluded.release_source""",
            [
                (benchmark_key(m.display_name), m.model_id, m.display_name,
                 m.vendor, json.dumps(m.aliases, ensure_ascii=False), m.is_chinese,
                 m.release_date, m.release_source)
                for m in updated.models if m not in known
            ],
        )
        return updated

    return await db.run(merge)


async def sync_catalog(
    db: Database, hours: int, fetcher_factory: Callable[[], BenchmarkFetcher]
) -> None:
    """Refresh on startup and wait between completed rounds.

    Args:
        db: Initialized application database.
        hours: Delay between rounds, zero disables collection.
        fetcher_factory: Creates a fresh client for each round.
    """
    while hours > 0:
        try:
            async with aclosing(fetcher_factory()) as fetcher:
                results, releases = await asyncio.gather(fetcher.fetch_all(), fetch_releases())
            for result in results:
                if result.status != "ok" or not result.entries:
                    logger.warning("模型同步未获取条目 %s (%s)", result.source_id, result.status)
            catalog = await merge_results(db, results, releases)
            logger.info("模型目录同步完成，共 %d 个模型", len(catalog.models))
        except Exception:
            logger.exception("模型目录同步失败，保留已有数据，下轮重试")
        await asyncio.sleep(hours * 3600)
