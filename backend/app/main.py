"""FastAPI entry point for benchmark reports and background collection."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware

from app.benchmarks.public import BenchmarkFetcher
from app.config import Settings, get_settings
from app.database import Database
from app.reporting import ModelCatalog, ProgressEvent, ReportDraft, run_report
from app.repository import ReportRepository
from app.schemas import (
    CreateReportRequest,
    CreateReportResponse,
    HealthResponse,
    ModelProfile,
    ModelsResponse,
    Report,
    ReportSource,
    ReportsResponse,
    ReportSummary,
    SourcesResponse,
    get_benchmark_sources,
    get_model_profiles,
)
from app.services.catalog import merge_results, read_catalog, sync_catalog
from app.services.community import Collector, read_evidence
from app.services.llm import LLMSummarizer

_ACTIVE_TASKS: set[asyncio.Task[None]] = set()


def _map_source(
    source: Any,
    *,
    kinds: dict[str, str],
    benchmark_urls: dict[str, str],
) -> ReportSource:
    """Convert an orchestrator evidence object into the public API schema."""

    metadata = (
        source.metadata if isinstance(getattr(source, "metadata", None), dict) else {}
    )
    kind = kinds.get(
        source.source_id,
        "video" if source.source_id.startswith("video-") else "web",
    )
    status = str(source.status)
    if status == "missing":
        status = "skipped"
    elif status == "needs_review" or status not in {
        "success",
        "partial",
        "failed",
        "skipped",
    }:
        status = "partial"

    excerpt = str(getattr(source, "evidence", "") or "")
    if excerpt == "NOT_FOUND":
        excerpt = ""
    url = str(getattr(source, "url", "") or benchmark_urls.get(source.source_id, ""))
    summary = str(getattr(source, "summary", "") or "")
    observations = [
        item
        for item in (summary, excerpt)
        if item and (item == summary or item not in summary)
    ]
    return ReportSource(
        source_id=source.source_id,
        name=source.name,
        category=source.category or "公开榜单",
        kind=kind,
        status=status,
        method=str(
            metadata.get("transcript_step")
            or metadata.get("fetch_method")
            or ("video" if kind == "video" else "公开页面/API")
        ),
        rank=source.rank,
        total=source.total,
        chinese_rank=_optional_int(metadata.get("chinese_rank")),
        chinese_total=_optional_int(metadata.get("chinese_total")),
        score=_optional_float(metadata.get("score")),
        evidence_url=url or None,
        excerpt=excerpt[:800] or None,
        error=None if status != "failed" else summary,
        notes=summary or None,
        observations=observations,
        peers=source.peers,
    )


def _optional_int(value: object) -> int | None:
    """Convert an integer-like metadata value without accepting booleans."""

    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_float(value: object) -> float | None:
    """Convert a numeric metadata value without accepting booleans."""

    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _report_from_draft(
    report_id: str,
    request: CreateReportRequest,
    draft: ReportDraft,
    model_profile: ModelProfile,
    benchmark_urls: dict[str, str],
    source_kinds: dict[str, str],
) -> Report:
    """Map an in-memory draft to the persisted API report model."""

    sources = [
        _map_source(
            source,
            kinds=source_kinds,
            benchmark_urls=benchmark_urls,
        )
        for source in draft.sources
    ]
    summary = None
    if request.llm_enabled:
        summary = ReportSummary(
            overview=draft.summary.overview,
            consensus=draft.summary.consensus,
            dissensus=draft.summary.dissensus,
            ranking_position=draft.summary.ranking_position,
            confidence=draft.summary.confidence,
            caveats=draft.summary.caveats,
            recommendations=draft.summary.recommendations,
            source_ids=draft.summary.source_ids,
            fallback=draft.summary.fallback,
            generated_by=None if draft.summary.fallback else draft.summary.generated_by,
        )
    return Report(
        id=report_id,
        model=model_profile,
        status="completed",
        progress=100,
        stage="报告生成完成",
        mode="real",
        sources=sources,
        summary=summary,
        warnings=draft.warnings,
    )


async def _run_report_task(
    app: FastAPI,
    report_id: str,
    request: CreateReportRequest,
    model_profile: ModelProfile,
) -> None:
    """Collect evidence, generate summary and persist progress for one report."""

    settings: Settings = app.state.settings
    repository: ReportRepository = app.state.repository
    request_secret = request.llm_api_key or ""
    if request.llm_enabled and not request.llm_base_url and not request_secret:
        request_secret = settings.llm_api_key
    configured_sources = get_benchmark_sources()
    benchmark_urls = {source.id: source.url or "" for source in configured_sources}
    source_kinds = {source.id: source.kind for source in configured_sources}
    fetcher = BenchmarkFetcher()
    summarizer = LLMSummarizer(
        api_key=request_secret if request.llm_enabled else "",
        base_url=request.llm_base_url or settings.llm_base_url,
        model=request.llm_model or settings.llm_model,
        video_chunk_chars=settings.llm_video_chunk_chars,
        video_chunk_overlap=settings.llm_video_chunk_overlap_chars,
        video_chunk_workers=settings.llm_video_chunk_workers,
    )
    try:
        await repository.update_report(
            report_id,
            status="running",
            progress=5,
            stage="正在并发抓取公开榜单…",
        )

        async def on_progress(event: ProgressEvent) -> None:
            """Persist throttled progress events under the API status values."""

            if event.stage == "benchmarks":
                return
            await repository.update_report(
                report_id,
                status="running",
                progress=event.progress,
                stage=event.message,
            )

        results = await fetcher.fetch_all()
        articles, warnings = await read_evidence(
            Database(settings.database_path), model_profile.name
        )
        observed_catalog = await merge_results(app.state.database, results)
        await repository.update_report(
            report_id,
            status="running",
            progress=35,
            stage="正在匹配榜单和社区评测…",
        )
        draft = await run_report(
            model_profile.name,
            [],
            results,
            None,
            summarizer if request.llm_enabled else None,
            progress_callback=on_progress,
            catalog=observed_catalog,
            community_sources=articles,
            collection_warnings=warnings,
        )
        completed = _report_from_draft(
            report_id,
            request,
            draft,
            model_profile,
            benchmark_urls,
            source_kinds,
        )
        if draft.status == "partial":
            completed.status = "completed"
            completed.warnings = [
                *completed.warnings,
                "部分来源未成功获取或未能确认明确排名，请结合证据逐项判断。",
            ]
        await repository.update_report(
            report_id,
            completed.model_dump(mode="json"),
        )
    except asyncio.CancelledError:
        await repository.update_report(
            report_id,
            status="failed",
            progress=100,
            stage="报告任务已取消",
            error="服务关闭或任务被取消",
        )
        raise
    except Exception as exc:  # noqa: BLE001 - async boundary must persist failure
        # 仅持久化异常类型和经过密钥脱敏的简短信息，避免上游异常回显凭证。
        secrets = [
            request_secret,
            request.llm_api_key or "",
            settings.llm_api_key,
        ]
        safe_detail = _redact_secrets(str(exc), secrets)
        if len(safe_detail) > 500:
            safe_detail = f"{safe_detail[:499]}…"
        await repository.update_report(
            report_id,
            status="failed",
            progress=100,
            stage="报告生成失败",
            error=f"{type(exc).__name__}: {safe_detail}"
            if safe_detail
            else type(exc).__name__,
        )
    finally:
        await fetcher.aclose()
        await summarizer.aclose()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create a fully configured FastAPI application."""

    runtime_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        """Initialize SQLite and cancel outstanding tasks on shutdown."""

        database = Database(runtime_settings.database_path)
        application.state.database = database
        repository = ReportRepository(database)
        await repository.initialize()
        application.state.repository = repository
        application.state.settings = runtime_settings
        if runtime_settings.catalog_interval_hours > 0:
            task = asyncio.create_task(
                sync_catalog(database, runtime_settings.catalog_interval_hours, BenchmarkFetcher),
                name="catalog-sync",
            )
            _ACTIVE_TASKS.add(task)
            task.add_done_callback(_ACTIVE_TASKS.discard)
        if runtime_settings.community_interval_hours > 0:
            collector = Collector(runtime_settings)
            task = asyncio.create_task(collector.run())
            _ACTIVE_TASKS.add(task)
            task.add_done_callback(_ACTIVE_TASKS.discard)
        try:
            yield
        finally:
            tasks = list(_ACTIVE_TASKS)
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            _ACTIVE_TASKS.clear()
            await repository.close()

    application = FastAPI(
        title="RankMosaic API",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=runtime_settings.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/api/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        """Return a lightweight process and storage health check."""

        return HealthResponse(
            status="ok",
        )

    @application.get("/api/models", response_model=ModelsResponse)
    async def models() -> ModelsResponse:
        """Return selectable models with a known provider."""

        catalog = await application.state.database.run(read_catalog)
        # 仅过滤选择列表，历史报告仍可按完整目录解析模型。
        return ModelsResponse(models=[
            profile for profile in get_model_profiles(catalog)
            if profile.provider.strip() not in {"", "未知厂商"}
        ])

    @application.get("/api/sources", response_model=SourcesResponse)
    async def sources() -> SourcesResponse:
        """Return all configured benchmark and video source metadata."""

        return SourcesResponse(sources=get_benchmark_sources())

    @application.post(
        "/api/reports",
        response_model=CreateReportResponse,
        status_code=202,
    )
    async def create_report(
        request: CreateReportRequest,
        fastapi_request: Request,
    ) -> CreateReportResponse:
        """Create a report, persist its queue state and schedule collection."""

        repository: ReportRepository = fastapi_request.app.state.repository
        catalog = await application.state.database.run(read_catalog)
        profile = _resolve_model_profile(request.model_id, catalog)
        report = Report(
            id=uuid4().hex,
            model=profile,
            status="queued",
            progress=2,
            stage="任务已创建，等待开始",
            mode="real",
        )
        await repository.create_report(report)
        task = asyncio.create_task(
            _run_report_task(
                fastapi_request.app,
                report.id,
                request,
                profile,
            ),
            name=f"report-{report.id}",
        )
        _ACTIVE_TASKS.add(task)
        task.add_done_callback(_ACTIVE_TASKS.discard)
        return CreateReportResponse(id=report.id, status=report.status)

    @application.get("/api/reports", response_model=ReportsResponse)
    async def list_reports(
        fastapi_request: Request,
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> ReportsResponse:
        """Return recent reports, newest first."""

        repository: ReportRepository = fastapi_request.app.state.repository
        return ReportsResponse(
            reports=await repository.list_reports(limit=limit, offset=offset)
        )

    @application.get("/api/reports/{report_id}", response_model=Report)
    async def get_report(
        report_id: str,
        fastapi_request: Request,
    ) -> Report:
        """Return one report or a 404 when it does not exist."""

        repository: ReportRepository = fastapi_request.app.state.repository
        report = await repository.get_report(report_id)
        if report is None:
            raise HTTPException(status_code=404, detail="报告不存在")
        return report

    return application


def _redact_secrets(message: str, secrets: list[str]) -> str:
    """Remove every configured credential from a persisted task error."""

    cleaned = message.strip()
    patterns = sorted(
        (f"{prefix}{item}" for item in secrets if item for prefix in ("", "Bearer ")),
        key=len,
        reverse=True,
    )
    for pattern in patterns:
        cleaned = cleaned.replace(pattern, "[REDACTED]")
    for item in sorted({item for item in secrets if item}, key=len, reverse=True):
        cleaned = cleaned.replace(item, "[REDACTED]")
    return cleaned


def _resolve_model_profile(model_identifier: str, stored: ModelCatalog) -> ModelProfile:
    """Match a submitted identifier against the public catalog."""

    profiles = get_model_profiles(stored)
    normalized = model_identifier.strip().casefold()
    for profile in profiles:
        aliases = {profile.id.casefold(), profile.name.casefold()}
        aliases.update(alias.casefold() for alias in profile.aliases)
        if normalized in aliases:
            return profile
    catalog = ModelCatalog().resolve(model_identifier)
    return ModelProfile(
        id=model_identifier,
        name=catalog.display_name or model_identifier,
        provider=catalog.vendor or "未知厂商",
        country="中国" if catalog.is_chinese else "海外",
        is_chinese=catalog.is_chinese,
        tags=["自定义查询"],
        aliases=[model_identifier],
    )


app = create_app()
