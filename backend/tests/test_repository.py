"""Tests for settings, schemas and SQLite report persistence."""

from __future__ import annotations

import asyncio
import sqlite3
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings
from app.repository import ReportAlreadyExistsError, ReportRepository
from app.schemas import (
    CreateReportRequest,
    ModelProfile,
    Report,
    ReportSource,
    ReportSummary,
    get_benchmark_sources,
)


def _report(
    report_id: str,
    created_at: datetime,
    *,
    status: str = "queued",
) -> Report:
    """Build a complete frontend-compatible report."""

    return Report(
        id=report_id,
        model=ModelProfile(
            id="fable-5.2",
            name="Claude Fable 5.2",
            provider="Anthropic",
            country="美国",
            is_chinese=False,
            tags=["Coding"],
            aliases=["fable 5.2"],
        ),
        status=status,
        progress=5,
        stage="任务已创建",
        mode="real",
        created_at=created_at,
        sources=[
            ReportSource(
                source_id="bughunt",
                name="Bug Hunt",
                category="Debugging",
                kind="api",
                status="pending",
            )
        ],
    )


def test_settings_load_database_cors_and_llm_configuration() -> None:
    """Environment settings support SQLite URL, CORS and LLM configuration."""

    settings = Settings(
        _env_file=None,
        report_database_url="sqlite:///./work/test-reports.db",
        cors_origins="https://one.example, https://two.example",
        llm_base_url="https://llm.example/v1",
        llm_api_key="secret",
        llm_model="summary-model",
    )

    assert settings.cors_origins == [
        "https://one.example",
        "https://two.example",
    ]
    assert settings.database_path.name == "test-reports.db"
    assert settings.database_path.parent.name == "work"
    assert settings.llm_model == "summary-model"


def test_db_path_takes_precedence_and_rejects_non_sqlite_url(tmp_path: Path) -> None:
    """DB_PATH overrides REPORT_DATABASE_URL and unsupported schemes fail."""

    target = tmp_path / "override.db"
    settings = Settings(
        _env_file=None,
        db_path=target,
        report_database_url="sqlite:///ignored.db",
    )
    assert settings.database_path == target.resolve()

    invalid = Settings(
        _env_file=None,
        report_database_url="postgresql://localhost/rank_mosaic",
    )
    with pytest.raises(ValueError, match="sqlite:///"):
        _ = invalid.database_path


def test_create_report_request_excludes_api_key_from_serialization() -> None:
    """Incoming credentials are accessible in memory but never serialized."""

    request = CreateReportRequest(
        model_id="fable-5.2",
        llm_enabled=True,
        llm_base_url="https://llm.example/v1/",
        llm_api_key="top-secret",
        llm_model="summary-model",
    )

    payload = request.model_dump()
    assert request.llm_api_key == "top-secret"
    assert request.llm_base_url == "https://llm.example/v1"
    assert "llm_api_key" not in payload
    assert "top-secret" not in request.model_dump_json()


def test_create_report_request_rejects_unsafe_or_excess_inputs() -> None:
    """报告请求不再接受手工视频地址。"""
    with pytest.raises(ValidationError, match="video_urls"):
        CreateReportRequest(
            model_id="fable-5.2",
            video_urls=["https://www.bilibili.com/video/BV1TEST00001"],
        )


def test_catalog_helpers_provide_scheduled_sources() -> None:
    """Static sources are available without database rows."""

    sources = get_benchmark_sources()

    assert len(sources) == 14
    assert {source.id for source in sources} >= {
        "frontiercode",
        "terminal_bench",
        "bughunt",
        "aicodingdaily",
        "modeldial",
        "epoch_eci",
    }


@pytest.mark.asyncio
async def test_repository_round_trip_listing_and_atomic_update(tmp_path: Path) -> None:
    """Reports persist as JSON, list newest-first and update without data loss."""

    repository = ReportRepository(tmp_path / "reports.db")
    await repository.initialize()
    base_time = datetime(2026, 12, 21, 8, 0, tzinfo=UTC)
    older = _report("older", base_time)
    newer = _report("newer", base_time + timedelta(minutes=1))

    await repository.create_report(older)
    await repository.create_report(newer)
    assert await repository.get_report("older") == older
    assert [item.id for item in await repository.list_reports()] == ["newer", "older"]

    summary = ReportSummary(
        overview="模型位于第一梯队。",
        consensus=["多个来源排名靠前"],
        dissensus=["不同榜单存在差异"],
        ranking_position="综合排名靠前",
        confidence="medium",
        caveats=["不能跨测试集简单平均"],
        recommendations=["结合实际任务验证"],
        source_ids=["bughunt"],
    )
    updated = await repository.update_report(
        "older",
        status="completed",
        progress=100,
        stage="已完成",
        completed_at=base_time + timedelta(minutes=5),
        summary=summary.model_dump(mode="json"),
        warnings=["一个来源暂不可用"],
        llm_api_key="must-not-persist",
    )

    assert updated is not None
    assert updated.status == "completed"
    assert updated.progress == 100
    assert updated.summary == summary
    assert updated.model.name == "Claude Fable 5.2"
    loaded = await repository.get_report("older")
    assert loaded == updated
    assert await repository.update_report("missing", status="failed") is None


@pytest.mark.asyncio
async def test_api_key_is_removed_from_create_and_update_payloads(
    tmp_path: Path,
) -> None:
    """Credential-shaped fields are stripped before reaching SQLite JSON."""

    database_path = tmp_path / "secure.db"
    repository = ReportRepository(database_path)
    await repository.initialize()
    base = _report("secure", datetime(2026, 12, 21, 8, 0, tzinfo=UTC))
    raw = base.model_dump(mode="json")
    raw["api_key"] = "create-secret"

    created = await repository.create_report(raw)
    await repository.update_report(
        created.id,
        {"llm_api_key": "update-secret"},
        stage="updated",
    )

    connection = sqlite3.connect(database_path)
    try:
        payload = connection.execute(
            "SELECT payload FROM reports WHERE id = ?",
            (created.id,),
        ).fetchone()[0]
    finally:
        connection.close()
    assert "create-secret" not in payload
    assert "update-secret" not in payload
    assert "api_key" not in payload


@pytest.mark.asyncio
async def test_duplicate_create_and_concurrent_updates_are_safe(tmp_path: Path) -> None:
    """Duplicate ids fail and concurrent updates serialize through the lock."""

    repository = ReportRepository(tmp_path / "concurrent.db")
    await repository.initialize()
    report = _report("same", datetime(2026, 12, 21, 8, 0, tzinfo=UTC))
    await repository.create_report(report)
    with pytest.raises(ReportAlreadyExistsError):
        await repository.create_report(report)

    await asyncio.gather(
        repository.update_report("same", progress=20),
        repository.update_report("same", stage="抓取中"),
    )
    loaded = await repository.get_report("same")
    assert loaded is not None
    assert loaded.progress == 20
    assert loaded.stage == "抓取中"


def test_report_schema_matches_frontend_contract() -> None:
    """Report JSON exposes the fields and default list values expected by Vue."""

    report = _report("schema", datetime(2026, 12, 21, 8, 0, tzinfo=UTC))
    payload = report.model_dump(mode="json")

    assert set(payload) == {
        "id",
        "model",
        "status",
        "progress",
        "stage",
        "mode",
        "created_at",
        "completed_at",
        "summary",
        "sources",
        "warnings",
        "error",
    }
    assert payload["warnings"] == []
    assert payload["summary"] is None
    assert payload["completed_at"] is None
    assert payload["error"] is None
