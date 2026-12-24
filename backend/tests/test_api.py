"""End-to-end API tests against a temporary SQLite-backed FastAPI app."""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import main
from app.benchmarks.models import BenchmarkEntry, BenchmarkResult
from app.config import Settings
from app.services.llm import LLMSummary


def _benchmark_results(*, include_error: bool = False) -> list[BenchmarkResult]:
    """Return deterministic public benchmark evidence for MiniMax M4."""

    results = [
        BenchmarkResult(
            source_id="frontiercode",
            name="FrontierCode 2.0",
            status="ok",
            url="https://cognition.com/frontiercode",
            observed_at="2026-12-21",
            entries=[
                BenchmarkEntry(
                    source_id="frontiercode",
                    name="FrontierCode 2.0",
                    rank=1,
                    total=None,
                    score=58.2,
                    model_name="MiniMax M4",
                    harness="MiniMax Code",
                    effort="max",
                    evidence_url="https://cognition.com/frontiercode",
                    observed_at="2026-12-21",
                ),
                BenchmarkEntry(
                    source_id="frontiercode",
                    name="FrontierCode 2.0",
                    rank=2,
                    total=None,
                    score=54.1,
                    model_name="Claude Fable 5.2",
                    harness="Claude Code",
                    effort="xhigh",
                    evidence_url="https://cognition.com/frontiercode",
                    observed_at="2026-12-21",
                ),
            ],
        ),
        BenchmarkResult(
            source_id="bughunt",
            name="Bug Hunt",
            status="ok",
            url="https://bughunt.productcompass.pm/",
            observed_at="2026-12-21",
            entries=[
                BenchmarkEntry(
                    source_id="bughunt",
                    name="Bug Hunt",
                    rank=2,
                    total=15,
                    score=64.7,
                    model_name="GPT-6.3 Astra",
                    vendor="OpenAI",
                    harness="Codex CLI",
                    effort="max",
                    evidence_url="https://bughunt.productcompass.pm/",
                    observed_at="2026-12-21",
                ),
                BenchmarkEntry(
                    source_id="bughunt",
                    name="Bug Hunt",
                    rank=3,
                    total=15,
                    score=60.1,
                    model_name="MiniMax M4",
                    vendor="Moonshot AI",
                    harness="MiniMax Code",
                    effort="max",
                    evidence_url="https://bughunt.productcompass.pm/",
                    observed_at="2026-12-21",
                ),
            ],
        ),
    ]
    if include_error:
        results.append(
            BenchmarkResult(
                source_id="terminal_bench",
                name="Terminal-Bench 4.1",
                status="error",
                error="上游站点暂时不可用",
                url="https://www.tbench.ai/",
            )
        )
    for sid in ("wangyue_top10", "quillux_debug"):
        results.append(
            BenchmarkResult(
                sid,
                sid,
                "ok",
                entries=[BenchmarkEntry(sid, sid, 1, 1, 88, "MiniMax M4")],
            )
        )
    results.append(
        BenchmarkResult(
            "nao_agentic",
            "NAO Agentic",
            "ok",
            observed_at="2026-12",
            method="致知月榜 CSV",
            entries=[
                BenchmarkEntry(
                    "nao_agentic",
                    "NAO Agentic",
                    None,
                    None,
                    None,
                    "MiniMax M4",
                    raw={"tasks": "Debug(O) 22/C"},
                )
            ],
        )
    )
    return results


class _FakeBenchmarkFetcher:
    """Offline replacement for the concurrent public benchmark fetcher."""

    include_error = False
    raise_error = False
    instances: ClassVar[list[_FakeBenchmarkFetcher]] = []

    def __init__(self) -> None:
        """Register this fetcher instance for assertions."""

        self.closed = False
        self.__class__.instances.append(self)

    async def fetch_all(self) -> list[BenchmarkResult]:
        """Return canned results without making network requests."""

        if self.__class__.raise_error:
            raise RuntimeError("provider echoed secret: runtime-secret-echo")
        return _benchmark_results(include_error=self.include_error)

    async def aclose(self) -> None:
        """Record resource cleanup."""

        self.closed = True


class _FakeLLMSummarizer:
    """Offline Chat Completions replacement that records runtime credentials."""

    instances: ClassVar[list[_FakeLLMSummarizer]] = []

    def __init__(self, **kwargs: Any) -> None:
        """Capture per-request LLM configuration without persisting it."""

        self.kwargs = kwargs
        self.closed = False
        self.sources: list[object] = []
        self.__class__.instances.append(self)

    async def summarize(self, model: str, sources: list[object]) -> LLMSummary:
        """Return a grounded summary citing only labels seen in evidence."""

        self.sources = list(sources)
        return LLMSummary(
            overview="MiniMax M4 在公开榜单中的编程表现均处于第一梯队。",
            consensus=["两个独立来源均给出靠前排名。"],
            dissensus=["社区榜单的模型集合与公开榜单并不完全一致。"],
            ranking_position="公开榜单第 1-3 名。",
            confidence="medium",
            caveats=["不同榜单测试方法不同，不能直接求平均。"],
            recommendations=["结合实际编码任务和成本进行二次实测。"],
            source_ids=[
                str(getattr(source, "source_id", ""))
                for source in self.sources
                if getattr(source, "status", "") == "success"
            ],
            generated_by=self.kwargs.get("model", model),
        )

    async def aclose(self) -> None:
        """Record resource cleanup."""

        self.closed = True


@pytest.fixture
def api_client(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Iterator[tuple[TestClient, Path]]:
    """Create an isolated app with all external collectors replaced."""

    main._ACTIVE_TASKS.clear()
    _FakeBenchmarkFetcher.instances.clear()
    _FakeBenchmarkFetcher.include_error = False
    _FakeBenchmarkFetcher.raise_error = False
    _FakeLLMSummarizer.instances.clear()
    monkeypatch.setattr(main, "BenchmarkFetcher", _FakeBenchmarkFetcher)
    async def fake_releases() -> dict:
        """Return deterministic release metadata without accessing Models.dev."""
        return {("moonshotai", "minimaxm4"): {("moonshotai/minimax-m4", "2026-11")}}

    monkeypatch.setattr("app.services.catalog.fetch_releases", fake_releases)
    monkeypatch.setattr(main, "LLMSummarizer", _FakeLLMSummarizer)
    database_path = tmp_path / "api-reports.db"
    settings = Settings(
        _env_file=None,
        db_path=database_path,
        community_interval_hours=0,
        catalog_interval_hours=6,
        llm_base_url="https://server-default.example/v1",
        llm_api_key="server-default-secret",
        llm_model="server-default-model",
    )
    application = main.create_app(settings)
    with TestClient(application) as client:
        deadline = time.monotonic() + 5
        while not client.get("/api/models").json()["models"]:
            assert time.monotonic() < deadline, "startup sync did not populate models"
            time.sleep(0.01)
        assert _FakeBenchmarkFetcher.instances.pop().closed
        yield client, database_path
    main._ACTIVE_TASKS.clear()


def _wait_for_report(
    client: TestClient,
    report_id: str,
    *,
    timeout: float = 5.0,
) -> dict[str, object]:
    """Poll one background report until it reaches a terminal status."""

    deadline = time.monotonic() + timeout
    latest: dict[str, object] = {}
    while time.monotonic() < deadline:
        response = client.get(f"/api/reports/{report_id}")
        assert response.status_code == 200
        latest = response.json()
        if latest["status"] in {"completed", "failed"}:
            return latest
        time.sleep(0.02)
    raise AssertionError(f"report {report_id} did not finish in {timeout}s: {latest}")


def _sqlite_payloads(database_path: Path) -> list[str]:
    """Read every persisted report payload from SQLite."""

    connection = sqlite3.connect(database_path)
    try:
        rows = connection.execute("SELECT payload FROM reports").fetchall()
    finally:
        connection.close()
    return [str(row[0]) for row in rows]


def test_health_models_and_sources_return_public_catalog_data(
    api_client: tuple[TestClient, Path],
) -> None:
    """GET metadata endpoints return the frontend contract without database rows."""

    client, _ = api_client

    health = client.get("/api/health")
    models = client.get("/api/models")
    sources = client.get("/api/sources")

    assert health.status_code == 200
    assert health.json() == {"status": "ok"}
    assert models.status_code == 200
    model_ids = {item["id"] for item in models.json()["models"]}
    assert models.json()["models"][0]["release_date"] == "2026-11"
    assert model_ids == {"minimax-m4"}
    minimax = next(
        item for item in models.json()["models"] if item["id"] == "minimax-m4"
    )
    assert minimax["name"] == "MiniMax M4"
    assert minimax["is_chinese"] is True
    assert minimax["country"] == "中国"
    assert sources.status_code == 200
    source_items = sources.json()["sources"]
    assert len(source_items) == 14
    epoch = next(item for item in source_items if item["id"] == "epoch_eci")
    assert epoch["url"] == "https://epoch.ai/benchmarks"
    assert not any(s["kind"] == "video" for s in source_items)
    assert {s["id"] for s in source_items if s["scheduled"]} == {
        "saint_city",
    }
    assert {item["id"] for item in source_items} >= {
        "frontiercode",
        "terminal_bench",
        "bughunt",
        "aicodingdaily",
        "modeldial",
    }


def test_post_report_runs_background_job_and_exposes_complete_report(
    api_client: tuple[TestClient, Path],
) -> None:
    """POST accepts a request, runs collection, and persists a rich report."""

    client, database_path = api_client
    # 旧版快照不应再参与模型发现，也不能覆盖实时报表。
    with sqlite3.connect(database_path) as db:
        db.execute(
            "INSERT INTO community_items VALUES ('wangyue_top10','old','','','','','invalid legacy snapshot')"
        )
        db.execute(
            "INSERT INTO community_items VALUES ('nao_agentic','old','abc','','','','invalid legacy article')"
        )
        db.execute("INSERT INTO community_sync VALUES ('nao_agentic','','HTTP 403')")
    assert client.get("/api/models").status_code == 200
    secret = "sk-runtime-only-secret-123"
    payload = {
        "model_id": "minimax-m4",
        "llm_enabled": True,
        "llm_base_url": "https://user-llm.example/v1",
        "llm_api_key": secret,
        "llm_model": "override-summary-model",
    }

    response = client.post("/api/reports", json=payload)

    assert response.status_code == 202
    accepted = response.json()
    assert set(accepted) == {"id", "status"}
    assert accepted["status"] == "queued"
    assert len(accepted["id"]) == 32
    assert secret not in response.text

    report = _wait_for_report(client, accepted["id"])
    assert report["status"] == "completed"
    assert report["progress"] == 100
    assert report["mode"] == "real"
    assert report["error"] is None
    assert report["model"]["id"] == "minimax-m4"
    assert report["model"]["name"] == "MiniMax M4"
    assert report["created_at"]
    assert report["completed_at"] is None

    sources = {source["source_id"]: source for source in report["sources"]}
    assert set(sources) == {
        "frontiercode",
        "bughunt",
        "saint_city",
        "nao_agentic",
        "quillux_debug",
        "wangyue_top10",
    }
    assert sources["nao_agentic"]["rank"] is None
    assert sources["nao_agentic"]["peers"] is None
    assert "Debug(O) 22/C" in sources["nao_agentic"]["notes"]
    assert sum(s["source_id"] == "nao_agentic" for s in report["sources"]) == 1
    assert sources["wangyue_top10"]["score"] == 88
    assert sources["quillux_debug"]["score"] == 88
    assert sources["frontiercode"]["status"] == "success"
    assert sources["frontiercode"]["rank"] == 1
    assert sources["frontiercode"]["chinese_rank"] == 1
    assert sources["frontiercode"]["score"] == 58.2
    assert sources["frontiercode"]["kind"] == "web"
    assert sources["frontiercode"]["peers"] == [
        {"model": "Claude Fable 5.2", "rank": 2, "relation": "single"}
    ]
    assert sources["bughunt"]["rank"] == 3
    assert sources["bughunt"]["total"] == 15
    assert sources["bughunt"]["chinese_rank"] == 1
    summary = report["summary"]
    assert summary["overview"] == "MiniMax M4 在公开榜单中的编程表现均处于第一梯队。"
    assert summary["consensus"] == ["两个独立来源均给出靠前排名。"]
    assert summary["ranking_position"] == "公开榜单第 1-3 名。"
    assert summary["confidence"] == "medium"
    assert set(summary["source_ids"]) == {
        "frontiercode",
        "bughunt",
        "wangyue_top10",
        "quillux_debug",
        "nao_agentic",
    }
    assert secret not in json.dumps(report, ensure_ascii=False)

    llm = _FakeLLMSummarizer.instances[0]
    assert llm.kwargs == {
        "api_key": secret,
        "base_url": "https://user-llm.example/v1",
        "model": "override-summary-model",
        "video_chunk_chars": 12000,
        "video_chunk_overlap": 800,
        "video_chunk_workers": 3,
    }
    assert len(llm.sources) == 6
    assert llm.closed is True
    assert _FakeBenchmarkFetcher.instances[0].closed is True
    persisted_payloads = _sqlite_payloads(database_path)
    assert len(persisted_payloads) == 1
    assert secret not in persisted_payloads[0]
    assert "llm_api_key" not in persisted_payloads[0]

    history = client.get("/api/reports")
    assert history.status_code == 200
    assert [item["id"] for item in history.json()["reports"]] == [accepted["id"]]
    assert history.json()["reports"][0]["sources"] == report["sources"]


@pytest.mark.parametrize("override", [False, True])
def test_summary_uses_server_key_only_for_server_endpoint(
    api_client: tuple[TestClient, Path], override: bool
) -> None:
    """Verify the web request uses credentials only at the configured server."""

    client, _ = api_client
    payload = {"model_id": "minimax-m4"}
    if override:
        payload["llm_base_url"] = "https://custom.example/v1"
    response = client.post("/api/reports", json=payload)
    report = _wait_for_report(client, response.json()["id"])
    assert _FakeLLMSummarizer.instances[0].kwargs["api_key"] == (
        "" if override else "server-default-secret"
    )
    assert "server-default-secret" not in json.dumps(report)
    assert report["summary"]["fallback"] is False


def test_failed_public_source_is_reported_as_partial_evidence(
    api_client: tuple[TestClient, Path],
) -> None:
    """A failed benchmark remains visible while successful sources still complete."""

    client, _ = api_client
    _FakeBenchmarkFetcher.include_error = True

    response = client.post(
        "/api/reports",
        json={
            "model_id": "minimax-m4",
            "llm_enabled": False,
        },
    )

    assert response.status_code == 202
    report = _wait_for_report(client, response.json()["id"])
    assert report["status"] == "completed"
    sources = {source["source_id"]: source for source in report["sources"]}
    assert sources["terminal_bench"]["status"] == "failed"
    assert "上游站点暂时不可用" in sources["terminal_bench"]["error"]
    assert sources["frontiercode"]["status"] == "success"
    assert any("部分来源未成功获取" in warning for warning in report["warnings"])
    assert _FakeLLMSummarizer.instances[0].kwargs["api_key"] == ""
    assert _FakeLLMSummarizer.instances[0].sources is not None
    assert report["summary"] is None
    assert (
        _FakeLLMSummarizer.instances[0].kwargs["base_url"]
        == "https://server-default.example/v1"
    )
    assert _FakeLLMSummarizer.instances[0].kwargs["model"] == "server-default-model"


@pytest.mark.parametrize("identifier", ["Acme Custom-Model X", "gpt-6-3-astra", "GPT-6.3 Astra"])
def test_undated_model_cannot_start_report(
    api_client: tuple[TestClient, Path],
    identifier: str,
) -> None:
    """Reject missing release dates even for direct API and alias submissions."""

    client, _ = api_client
    response = client.post(
        "/api/reports",
        json={
            "model_id": identifier,
            "llm_enabled": False,
        },
    )

    assert response.status_code == 422
    assert "发布日期" in response.json()["detail"]
    assert not _FakeBenchmarkFetcher.instances


def test_llm_disabled_never_calls_summarizer_and_returns_raw_report(
    api_client: tuple[TestClient, Path],
) -> None:
    """The off switch prevents even a locally configured LLM request."""

    client, _ = api_client
    response = client.post(
        "/api/reports",
        json={
            "model_id": "minimax-m4",
            "llm_enabled": False,
            "llm_base_url": "http://127.0.0.1:11434/v1",
            "llm_api_key": "must-not-be-used",
            "llm_model": "must-not-be-used",
        },
    )

    assert response.status_code == 202
    report = _wait_for_report(client, response.json()["id"])
    assert report["status"] == "completed"
    assert report["summary"] is None
    assert report["sources"]
    kinds = {source["source_id"]: source["kind"] for source in report["sources"]}
    assert kinds["frontiercode"] == "web"
    assert kinds["bughunt"] == "api"
    summarizer = _FakeLLMSummarizer.instances[0]
    assert summarizer.sources == []
    assert summarizer.kwargs["api_key"] == ""


def test_background_exception_is_persisted_as_failed_with_secret_redacted(
    api_client: tuple[TestClient, Path],
) -> None:
    """Unexpected worker errors are terminal failures without leaking credentials."""

    client, database_path = api_client
    _FakeBenchmarkFetcher.raise_error = True
    secret = "runtime-secret-echo"
    response = client.post(
        "/api/reports",
        json={
            "model_id": "minimax-m4",
            "llm_enabled": True,
            "llm_api_key": secret,
        },
    )

    assert response.status_code == 202
    report = _wait_for_report(client, response.json()["id"])
    assert report["status"] == "failed"
    assert report["progress"] == 100
    assert report["stage"] == "报告生成失败"
    assert "RuntimeError" in report["error"]
    assert secret not in report["error"]
    assert "[REDACTED]" in report["error"]
    assert secret not in _sqlite_payloads(database_path)[0]
    assert _FakeBenchmarkFetcher.instances[0].closed is True
    assert _FakeLLMSummarizer.instances[0].closed is True


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"model_id": ""},
        {"model_id": "minimax-m4", "video_urls": ["file:///secret.mp4"]},
        {
            "model_id": "minimax-m4",
            "video_urls": ["https://www.youtube.com/watch?v=test"],
        },
        {
            "model_id": "minimax-m4",
            "video_urls": [
                f"https://www.bilibili.com/video/BV1TEST{index:05d}"
                for index in range(7)
            ],
        },
        {
            "model_id": "minimax-m4",
            "llm_base_url": "not-a-url",
        },
        {
            "model_id": "minimax-m4",
            "unexpected_field": "must-be-rejected",
        },
    ],
)
def test_create_report_rejects_invalid_requests_with_422(
    api_client: tuple[TestClient, Path],
    payload: dict[str, object],
) -> None:
    """Schema validation returns 422 for unsupported URLs or invalid fields."""

    client, _ = api_client

    response = client.post("/api/reports", json=payload)

    assert response.status_code == 422
    assert _FakeBenchmarkFetcher.instances == []
    assert _FakeLLMSummarizer.instances == []


def test_missing_report_and_invalid_pagination_return_404_and_422(
    api_client: tuple[TestClient, Path],
) -> None:
    """Unknown identifiers return 404 and invalid query bounds return 422."""

    client, _ = api_client

    missing = client.get("/api/reports/not-found")
    bad_limit = client.get("/api/reports", params={"limit": 0})
    bad_offset = client.get("/api/reports", params={"offset": -1})

    assert missing.status_code == 404
    assert missing.json() == {"detail": "报告不存在"}
    assert bad_limit.status_code == 422
    assert bad_offset.status_code == 422
