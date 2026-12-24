"""Release metadata matching and SQLite migration checks."""

import sqlite3
from pathlib import Path

import httpx
import pytest

from app.database import Database
from app.reporting.catalog import CatalogModel
from app.services.catalog import merge_results, read_catalog
from app.services.releases import fetch_releases, index_releases, with_release


def test_match_requires_unique_lab_and_version() -> None:
    """Reject other labs, preview variants, invalid dates and conflicting aliases."""
    model = CatalogModel("k", "Kimi K3.2 Flash", "Kimi", ("K3.2 Flash",))
    data = {
        "other/kimi-k3.2-flash": {"release_date": "2026-10-10"},
        "moonshotai/kimi-k3.2-flash-preview": {"release_date": "2026-10-11"},
        "moonshotai/kimi-k3.2-flash": {"release_date": "2026-02-30"},
    }
    assert with_release(model, index_releases(data)).release_date is None
    data["moonshotai/kimi-k3.2-flash"]["release_date"] = "2026-12"
    assert with_release(model, index_releases(data)).release_date == "2026-12"
    data["moonshotai/k3.2-flash"] = {"release_date": "2026-01-02"}
    assert with_release(model, index_releases(data)).release_date is None


async def test_upgrade_and_sort_existing_catalog(tmp_path: Path) -> None:
    """Upgrade existing rows and preserve dates when an update is unavailable."""
    db = Database(tmp_path / "old.db")
    with sqlite3.connect(db.path) as conn:
        conn.execute("""CREATE TABLE benchmark_models (
            model_key TEXT PRIMARY KEY, model_id TEXT UNIQUE, display_name TEXT,
            vendor TEXT, aliases TEXT, is_chinese INTEGER)""")
        conn.executemany(
            "INSERT INTO benchmark_models VALUES (?, ?, ?, 'Lab', '[]', 0)",
            [(name.lower(), name, name) for name in "ABCD"],
        )
    conn.close()
    await db.initialize()
    releases = index_releases({
        "lab/d": {"release_date": "2026-12-02"},
        "lab/c": {"release_date": "2026-11"},
        "lab/b": {"release_date": "2026-11"},
    })
    await merge_results(db, [], releases)
    await merge_results(db, [], {})
    await db.initialize()
    models = (await db.run(read_catalog)).models
    assert [model.display_name for model in models] == list("DBCA")
    assert models[0].release_source == "models.dev/lab/d"
    assert models[-1].release_date is None


async def test_metadata_timeout_is_nonfatal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep leaderboard collection usable during metadata outages."""
    async def timeout(client: httpx.AsyncClient, url: str) -> None:
        """Simulate a failed request without external network access."""
        raise httpx.ReadTimeout(url)

    monkeypatch.setattr(httpx.AsyncClient, "get", timeout)
    assert await fetch_releases() == {}
