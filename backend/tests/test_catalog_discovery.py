"""Tests for models discovered from live benchmark rows."""

from __future__ import annotations

from app.benchmarks.models import BenchmarkEntry, BenchmarkResult
from app.reporting.catalog import ModelCatalog
from pathlib import Path

from app.database import Database
from app.services.catalog import merge_results, read_catalog


def _observed_result() -> BenchmarkResult:
    """Build one benchmark result containing a previously unseen model."""

    return BenchmarkResult(
        source_id="example",
        name="Example Leaderboard",
        status="ok",
        entries=[
            BenchmarkEntry(
                source_id="example",
                name="Example Leaderboard",
                rank=1,
                total=2,
                score=88.0,
                model_name="Zeta Frontier 9",
                vendor="Zeta Labs",
                evidence_url="https://example.test/leaderboard",
                observed_at="2026-12-21",
            )
        ],
    )


def test_benchmark_models_are_added_without_duplicating_known_entries() -> None:
    """Observed models augment the catalog while known models stay once."""

    base_catalog = ModelCatalog().with_benchmark_models([_observed_result()])
    result = _observed_result()
    result.entries.append(
        BenchmarkEntry(
            source_id="example",
            name="Example Leaderboard",
            rank=2,
            total=2,
            score=80.0,
            model_name="GPT-6.2 Astra",
            vendor="OpenAI",
            observed_at="2026-12-21",
        )
    )

    expanded = base_catalog.with_benchmark_models([result])

    assert len(expanded.models) == len(base_catalog.models) + 1
    observed = expanded.resolve("Zeta Frontier 9")
    assert observed.display_name == "Zeta Frontier 9"
    assert observed.vendor == "Zeta Labs"
    assert expanded.best_entry("GPT-6.2 Astra", result.entries) is not None


async def test_catalog_survives_restart_and_failed_fetch(tmp_path: Path) -> None:
    """Keep aliases and stable IDs across repeated fetches and restarts."""
    db = Database(tmp_path / "models.db")
    await db.initialize()
    assert not (await db.run(read_catalog)).models
    first = _observed_result()
    first.entries[0].vendor = None
    original = await merge_results(db, [first])
    second = _observed_result()
    second.source_id = "other"
    second.entries[0].model_name = "zeta-frontier-9"
    await merge_results(db, [second, second])
    second.status = "error"
    second.entries[0].model_name = "Invalid"
    await merge_results(db, [second])
    reopened = Database(db.path)
    await reopened.initialize()
    model, = (await reopened.run(read_catalog)).models
    assert model.model_id == original.models[0].model_id
    assert model.vendor == "Zeta Labs"
    assert model.aliases == ("Zeta Frontier 9", "zeta-frontier-9")
