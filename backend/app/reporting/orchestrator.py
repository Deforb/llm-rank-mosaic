"""Pure in-memory orchestration for benchmark performance reports."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal

from app.benchmarks.models import BenchmarkEntry, BenchmarkResult
from app.reporting.catalog import ModelCatalog
from app.reporting.comparisons import attach_peer_ranks
from app.services.llm import (
    LLMSummarizer,
    LLMSummary,
    ReportSource,
)
from app.services.video import VideoTranscriptService

ReportStatus = Literal["pending", "running", "completed", "partial", "failed"]
ProgressCallback = Callable[["ProgressEvent"], Awaitable[None] | None]


@dataclass(slots=True)
class ProgressEvent:
    """One monotonic report-generation progress update."""

    stage: str
    progress: int
    message: str
    source_id: str | None = None
    status: str = "running"


@dataclass(slots=True)
class VideoEvidence:
    """Transcript-derived evidence retained alongside a report source."""

    url: str
    title: str
    step: str
    language: str
    excerpt: str
    method: str
    transcript_chars: int
    error: str | None = None
    summary: str = ""


@dataclass(slots=True)
class ReportDraft:
    """A complete, serializable report before any persistence layer."""

    model_query: str
    status: ReportStatus
    progress: int
    sources: list[ReportSource]
    warnings: list[str]
    summary: LLMSummary
    videos: list[VideoEvidence] = field(default_factory=list)
    model_id: str = ""
    display_name: str = ""
    vendor: str = ""
    is_chinese: bool = False


async def run_report(
    model: str,
    video_urls: list[str],
    benchmark_results: list[BenchmarkResult],
    video_service: VideoTranscriptService | None,
    summarizer: LLMSummarizer | None,
    *,
    community_sources: list[ReportSource] | None = None,
    collection_warnings: list[str] | None = None,
    progress_callback: ProgressCallback | None = None,
    catalog: ModelCatalog | None = None,
) -> ReportDraft:
    """Aggregate public benchmarks and videos into a summarized report.

    Args:
        model: User-entered target model name.
        video_urls: Explicit video URLs to inspect.
        benchmark_results: Already-collected public benchmark results.
        video_service: Injected transcript provider.
        summarizer: OpenAI-compatible evidence summarizer, or ``None`` to skip
            narrative synthesis while retaining all collected evidence.
        community_sources: Cached community articles.
        collection_warnings: Scheduled collection diagnostics.
        progress_callback: Optional sync or async progress observer.
        catalog: Optional custom model catalog for tests or extensions.

    Returns:
        A report draft. Partial collection failures do not abort the report;
        only invalid input or total summarizer failure raises/propagates.
    """

    selected_catalog = catalog or ModelCatalog()
    query = " ".join(model.split())
    if not query:
        raise ValueError("模型名称不能为空")
    resolved = selected_catalog.resolve(query)
    warnings = list(collection_warnings or [])
    if video_urls and video_service is None:
        raise ValueError("视频服务未启用")
    sources: list[ReportSource] = []
    videos: list[VideoEvidence] = []
    non_empty_video_count = sum(bool(url.strip()) for url in video_urls)
    total_steps = max(1, non_empty_video_count + 2)
    completed_steps = 0

    await _emit(
        progress_callback,
        ProgressEvent(
            stage="starting",
            progress=2,
            message=f"开始生成 {resolved.display_name} 的性能报告",
        ),
    )

    # 先选定含目标模型的最近版本，确保排名和同榜对比使用同一批参评项。
    benchmark_results = list(benchmark_results)
    for index, board in enumerate(benchmark_results):
        if not board.previous_versions:
            continue
        for version in (board, *board.previous_versions):
            if selected_catalog.best_entry(query, list(version.entries)) is not None:
                benchmark_results[index] = version
                break

    benchmark_sources = _build_benchmark_sources(
        query,
        resolved,
        benchmark_results,
        selected_catalog,
        warnings,
    )
    comparison = attach_peer_ranks(benchmark_results, benchmark_sources)
    sources.extend(benchmark_sources)
    sources.extend(community_sources or [])
    completed_steps = 1
    await _emit(
        progress_callback,
        ProgressEvent(
            stage="benchmarks",
            progress=_progress(completed_steps, total_steps),
            message=f"已整理 {len(benchmark_sources)} 个公开榜单来源",
            status="completed",
        ),
    )

    for index, raw_url in enumerate(video_urls, start=1):
        url = raw_url.strip()
        if not url:
            warning = f"第 {index} 个视频 URL 为空，已跳过"
            warnings.append(warning)
            continue
        source_id = f"video-{index}"
        await _emit(
            progress_callback,
            ProgressEvent(
                stage="video",
                progress=_progress(completed_steps, total_steps),
                message=f"正在解析视频来源 {index}/{len(video_urls)}",
                source_id=source_id,
            ),
        )
        source, evidence = await _build_video_source(
            source_id,
            url,
            resolved.display_name,
            video_service,
            summarizer,
        )
        sources.append(source)
        videos.append(evidence)
        if evidence.error:
            warnings.append(f"{source.name}：{evidence.error}")
        completed_steps += 1

    await _emit(
        progress_callback,
        ProgressEvent(
            stage="summarizing",
            progress=_progress(completed_steps, total_steps),
            message="正在结合证据生成 LLM 总结",
        ),
    )
    if summarizer is None:
        summary = LLMSummary(
            overview="本次报告未开启 LLM 总结，仅展示已采集的榜单证据。",
            consensus=[],
            dissensus=[],
            ranking_position="请直接查看下方来源证据",
            confidence="low",
            caveats=["未开启 LLM 总结，结果未经过跨榜单归纳。"],
            recommendations=["如需综合结论，请开启 LLM 后重新生成。"],
            source_ids=[],
            generated_by="",
            fallback=True,
        )
    else:
        try:
            summary = await summarizer.summarize(resolved.display_name, sources)
        except Exception as exc:  # noqa: BLE001 - boundary preserves report diagnostics
            generated_by = str(getattr(summarizer, "_model", "") or "")
            summary = LLMSummarizer._fallback_summary(
                sources, generated_by, f"LLM 总结调用异常：{type(exc).__name__}"
            )
            warnings.append("LLM 总结失败，已返回本地证据聚合结果")
        if comparison:
            summary.overview = f"{summary.overview}\n{comparison}"
            summary.source_ids = _deduplicate(
                summary.source_ids
                + [
                    source.source_id
                    for source in sources
                    if any(peer.relation != "single" for peer in source.peers or [])
                ]
            )

    completed_steps += 1
    progress = _progress(completed_steps, total_steps)
    successful = sum(source.status == "success" for source in sources)
    failed = len(sources) - successful
    status: ReportStatus = "completed"
    if failed and successful:
        status = "partial"
    elif failed and not successful:
        status = "failed"
    await _emit(
        progress_callback,
        ProgressEvent(
            stage="completed",
            progress=progress,
            message=f"报告生成完成：{successful} 个来源成功，{failed} 个失败",
            status=status,
        ),
    )
    return ReportDraft(
        model_query=query,
        status=status,
        progress=progress,
        sources=sources,
        warnings=_deduplicate(warnings),
        summary=summary,
        videos=videos,
        model_id=resolved.model_id,
        display_name=resolved.display_name,
        vendor=resolved.vendor,
        is_chinese=resolved.is_chinese,
    )


def _build_benchmark_sources(
    query: str,
    resolved: object,
    benchmark_results: list[BenchmarkResult],
    catalog: ModelCatalog,
    warnings: list[str],
) -> list[ReportSource]:
    """Convert each public benchmark into a matched or diagnostic source."""

    sources: list[ReportSource] = []
    for result in benchmark_results:
        if result.status != "ok":
            reason = result.error or "来源暂不可用"
            warnings.append(f"{result.name}：{reason}")
            sources.append(
                ReportSource(
                    source_id=result.source_id,
                    name=result.name,
                    url=result.url,
                    category="公开榜单",
                    status="failed" if result.status == "error" else "missing",
                    summary=f"抓取未成功：{reason}",
                    metadata={
                        "benchmark_status": result.status,
                        "observed_at": result.observed_at,
                    },
                )
            )
            continue

        entry, match = catalog._best_entry(query, list(result.entries))
        if entry is None:
            sources.append(
                ReportSource(
                    source_id=result.source_id,
                    name=result.name,
                    url=result.url,
                    category="公开榜单",
                    status="missing",
                    summary="榜单抓取成功，但未找到该模型或近似别名",
                    metadata={
                        "entry_count": len(result.entries),
                        "observed_at": result.observed_at,
                    },
                )
            )
            warnings.append(f"{result.name}：未匹配到 {resolved.display_name}")
            continue

        source = _entry_to_source(result, entry, match.matched_alias, catalog)
        sources.append(source)
    return sources


def _entry_to_source(
    result: BenchmarkResult,
    entry: BenchmarkEntry,
    matched_alias: str,
    catalog: ModelCatalog,
) -> ReportSource:
    """Normalize one matched benchmark entry into LLM-ready evidence."""

    chinese_entry_count, chinese_rank = _calculate_chinese_rank(
        entry, result.entries, catalog
    )
    score_text = f"{entry.score:g}" if entry.score is not None else "未提供"
    rank_text = f"第 {entry.rank} 名" if entry.rank is not None else "未提供名次"
    total_text = f"/{entry.total}" if entry.total is not None else ""
    segments = [
        f"模型：{entry.model_name}，{rank_text}{total_text}，得分：{score_text}",
    ]
    if result.source_id == "nao_agentic":
        segments = [
            f"{entry.model_name} · {result.observed_at} Agentic 月榜",
            "按任务评级，无总排名。斜杠前为扣分点，Skip 和 Pending 不代表失败",
            str(entry.raw["tasks"]),
        ]
    if result.source_id in {"quillux_debug", "epoch_eci"}:
        segments.append(result.method)
    if result.source_id == "bughunt":
        segments.append("按各模型未被替代的最佳配置修复缺陷数自行排序，同分并列")
    if entry.harness:
        segments.append(f"Harness：{entry.harness}")
    if entry.effort:
        segments.append(f"推理档位：{entry.effort}")
    if entry.vendor:
        segments.append(f"厂商标注：{entry.vendor}")
    if chinese_entry_count:
        chinese_scope = f"共 {chinese_entry_count} 个已识别国产参评项"
        if chinese_rank is not None:
            segments.append(f"国产模型排名：第 {chinese_rank} 名（{chinese_scope}）")
        else:
            segments.append(f"国产模型范围：{chinese_scope}，目标模型不计入")
    if entry.evidence_url:
        segments.append(f"证据：{entry.evidence_url}")
    return ReportSource(
        source_id=result.source_id,
        name=result.name,
        url=result.url or entry.evidence_url,
        category="公开榜单",
        status="success",
        summary="；".join(segments),
        evidence=result.observed_at,
        rank=entry.rank,
        total=entry.total,
        metadata={
            "matched_model": entry.model_name,
            "matched_alias": matched_alias,
            "fetch_method": result.method,
            "harness": entry.harness,
            "effort": entry.effort,
            "vendor": entry.vendor,
            "score": entry.score,
            "chinese_rank": chinese_rank,
            "chinese_total": chinese_entry_count,
            "observed_at": entry.observed_at or result.observed_at,
        },
    )


def _calculate_chinese_rank(
    entry: BenchmarkEntry,
    entries: list[BenchmarkEntry],
    catalog: ModelCatalog,
) -> tuple[int, int | None]:
    """Calculate the Chinese-model field size and target entry's position.

    Returns:
        A tuple of ``(chinese_total, chinese_rank)``. The rank is ``None`` for
        non-Chinese or unrecognized models while the field size remains usable
        in the report context.
    """

    if entry.rank is None:
        return 0, None
    chinese_entries = [
        candidate
        for candidate in entries
        if candidate.rank is not None
        and catalog.is_chinese_model(f"{candidate.vendor or ''} {candidate.model_name}")
    ]
    if not chinese_entries:
        return 0, None
    if entry not in chinese_entries:
        return len(chinese_entries), None
    ahead = sum(candidate.rank < entry.rank for candidate in chinese_entries)
    return len(chinese_entries), ahead + 1


async def _build_video_source(
    source_id: str,
    url: str,
    model: str,
    video_service: VideoTranscriptService,
    summarizer: LLMSummarizer | None,
) -> tuple[ReportSource, VideoEvidence]:
    """Fetch one transcript and analyze its ranking evidence with the LLM."""

    try:
        transcript = await video_service.fetch(url)
    except Exception as exc:  # noqa: BLE001 - one broken video cannot abort the report
        message = f"视频抓取异常：{type(exc).__name__}: {exc}"
        return (
            ReportSource(
                source_id=source_id,
                name="视频来源",
                url=url,
                category="视频评测",
                status="failed",
                summary=message,
                evidence="NOT_FOUND",
            ),
            VideoEvidence(
                url=url,
                title="",
                step="failed",
                language="",
                excerpt="",
                method="llm_video_analysis",
                transcript_chars=0,
                error=message,
            ),
        )

    title = transcript.title or "视频来源"
    if transcript.step == "failed" or not transcript.text.strip():
        error = transcript.error or "未获得字幕或转录文本"
        return (
            ReportSource(
                source_id=source_id,
                name=title,
                url=url,
                category="视频评测",
                status="failed",
                summary=f"视频内容获取失败：{error}",
                evidence="NOT_FOUND",
            ),
            VideoEvidence(
                url=url,
                title=title,
                step=transcript.step,
                language=transcript.language,
                excerpt="",
                method="llm_video_analysis",
                transcript_chars=0,
                error=error,
            ),
        )

    if summarizer is None:
        return _video_review_source(
            source_id=source_id,
            url=url,
            title=title,
            transcript_step=transcript.step,
            transcript_language=transcript.language,
            transcript_text=transcript.text,
            error="未启用 LLM，无法分析视频字幕与转写内容",
        )

    try:
        extracted = await summarizer.analyze_video(
            model,
            transcript.text,
            title=title,
        )
    except Exception as exc:  # noqa: BLE001 - video failure must not abort the report
        message = f"LLM 视频分析异常：{type(exc).__name__}: {exc}"
        return _video_review_source(
            source_id=source_id,
            url=url,
            title=title,
            transcript_step=transcript.step,
            transcript_language=transcript.language,
            transcript_text=transcript.text,
            error=message,
        )
    if extracted.error or not extracted.summary.strip():
        return _video_review_source(
            source_id=source_id,
            url=url,
            title=title,
            transcript_step=transcript.step,
            transcript_language=transcript.language,
            transcript_text=transcript.text,
            error=extracted.error or "LLM 未返回视频摘要",
        )

    evidence = VideoEvidence(
        url=url,
        title=title,
        step=transcript.step,
        language=transcript.language,
        excerpt=_video_excerpt(extracted.summary),
        method=extracted.method,
        transcript_chars=len(transcript.text),
        error=None,
        summary=extracted.summary,
    )
    caveats = list(extracted.caveats or [])
    summary_text = extracted.summary
    if extracted.rank is not None:
        rank_scope = (
            f"{extracted.rank}/{extracted.total}"
            if extracted.total is not None
            else str(extracted.rank)
        )
        summary_text = f"视频内排名：{rank_scope}；{summary_text}"
    if caveats:
        summary_text = f"{summary_text}；限制：{'；'.join(caveats)}"
    return (
        ReportSource(
            source_id=source_id,
            name=title,
            url=url,
            category="视频评测",
            status="success",
            summary=summary_text,
            evidence=extracted.summary,
            rank=extracted.rank,
            total=extracted.total,
            metadata={
                "transcript_step": transcript.step,
                "transcript_language": transcript.language,
                "transcript_chars": len(transcript.text),
                "analysis_method": extracted.method,
                "analysis_model": extracted.generated_by,
                "analysis_confidence": extracted.confidence,
            },
        ),
        evidence,
    )


def _video_review_source(
    *,
    source_id: str,
    url: str,
    title: str,
    transcript_step: str,
    transcript_language: str,
    transcript_text: str,
    error: str,
) -> tuple[ReportSource, VideoEvidence]:
    """Keep raw transcript evidence when LLM video analysis is unavailable.

    Args:
        source_id: Stable report source identifier.
        url: Original video URL.
        title: Video title.
        transcript_step: Subtitle or transcription method that produced text.
        transcript_language: Detected or requested transcript language.
        transcript_text: Raw transcript content.
        error: User-safe explanation for why analysis did not complete.

    Returns:
        A review-marked report source and its retained transcript metadata.
    """

    excerpt = _video_excerpt(transcript_text)
    return (
        ReportSource(
            source_id=source_id,
            name=title,
            url=url,
            category="视频评测",
            status="needs_review",
            summary=f"已通过 {transcript_step} 获取转录，但{error}",
            evidence=transcript_text,
            metadata={
                "transcript_step": transcript_step,
                "transcript_language": transcript_language,
                "transcript_chars": len(transcript_text),
                "analysis_method": "llm_video_analysis",
                "analysis_error": error,
            },
        ),
        VideoEvidence(
            url=url,
            title=title,
            step=transcript_step,
            language=transcript_language,
            excerpt=excerpt,
            method="llm_video_analysis",
            transcript_chars=len(transcript_text),
            error=error,
        ),
    )


def _video_excerpt(text: str, limit: int = 420) -> str:
    """Compact long transcript content for report metadata and previews."""

    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return f"{compact[: limit - 1].rstrip()}…"


async def _emit(
    callback: ProgressCallback | None,
    event: ProgressEvent,
) -> None:
    """Invoke an optional synchronous or asynchronous progress callback."""

    if callback is None:
        return
    result = callback(event)
    if isinstance(result, Awaitable):
        await result


def _progress(completed_steps: int, total_steps: int) -> int:
    """Scale completed phases into a bounded percentage."""

    return min(100, max(0, round(completed_steps / total_steps * 100)))


def _deduplicate(items: list[str]) -> list[str]:
    """Keep the first occurrence of each warning while preserving order."""

    return list(dict.fromkeys(item for item in items if item))
