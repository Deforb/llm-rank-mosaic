"""Tests for model matching, video rank extraction and report orchestration."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.benchmarks.models import BenchmarkEntry, BenchmarkResult
from app.reporting import (
    CatalogModel,
    ModelCatalog,
    ProgressEvent,
    normalize_model_name,
    run_report,
)
from app.services.llm import LLMSummary, ReportSource, VideoAnalysis
from app.services.video import VideoTranscript


def _entry(
    model_name: str,
    rank: int | None,
    *,
    total: int | None = 10,
    score: float | None = 80.0,
    effort: str | None = "high",
) -> BenchmarkEntry:
    """Create one benchmark entry with compact defaults."""

    return BenchmarkEntry(
        source_id="source",
        name="Source",
        rank=rank,
        total=total,
        score=score,
        model_name=model_name,
        effort=effort,
        evidence_url="https://example.test/bench",
        observed_at="2026-12-21",
    )


def _result(
    source_id: str,
    name: str,
    entries: list[BenchmarkEntry],
    *,
    status: str = "ok",
) -> BenchmarkResult:
    """Create one benchmark result for report orchestration tests."""

    return BenchmarkResult(
        source_id=source_id,
        name=name,
        status=status,  # type: ignore[arg-type]
        entries=entries,
        error="source timed out" if status == "error" else None,
        url=f"https://example.test/{source_id}",
        observed_at="2026-12-21",
    )


class _VideoService:
    """Deterministic transcript service for orchestration tests."""

    def __init__(self, transcripts: dict[str, VideoTranscript]) -> None:
        """Store transcripts keyed by requested URL."""

        self.transcripts = transcripts
        self.calls: list[str] = []

    async def fetch(self, url: str) -> VideoTranscript:
        """Return the configured transcript or a failed result."""

        self.calls.append(url)
        if url in self.transcripts:
            return self.transcripts[url]
        return VideoTranscript(
            url=url,
            title="失败视频",
            step="failed",
            language="",
            text="",
            error="三级抓取全部失败",
        )


class _Summarizer:
    """Capture summaries while returning a fixed grounded response."""

    def __init__(self, *, fail: bool = False) -> None:
        """Optionally simulate a summarizer boundary exception."""

        self.fail = fail
        self.calls: list[tuple[str, list[ReportSource]]] = []
        self.video_calls: list[tuple[str, str, str]] = []

    async def analyze_video(
        self,
        model: str,
        transcript: str,
        *,
        title: str = "",
    ) -> VideoAnalysis:
        """Record transcript content and return deterministic video evidence."""

        self.video_calls.append((model, transcript, title))
        return VideoAnalysis(
            summary="目标模型在视频测试中表现靠前。",
            rank=2,
            total=12,
            caveats=[],
            confidence="medium",
            method="llm_video_analysis",
            generated_by="test-model",
        )

    async def summarize(
        self,
        model: str,
        sources: list[ReportSource],
    ) -> LLMSummary:
        """Record evidence and return a deterministic summary."""

        self.calls.append((model, sources))
        if self.fail:
            raise RuntimeError("provider unavailable")
        return LLMSummary(
            overview="整体表现较强。",
            consensus=["两个榜单均靠前。"],
            dissensus=[],
            ranking_position="第一梯队。",
            confidence="medium",
            caveats=[],
            recommendations=["结合任务实测。"],
            source_ids=[
                source.source_id for source in sources if source.status == "success"
            ],
            generated_by="test-model",
        )


def test_catalog_matches_aliases_and_fuzzy_names() -> None:
    """Catalog resolves vendor aliases, punctuation and one-character typos."""

    catalog = ModelCatalog((
        CatalogModel("minimax-m4", "MiniMax M4", "MiniMax"),
        CatalogModel("opus-5.5", "Claude Opus 5.5", "Anthropic"),
        CatalogModel("gpt-6.3-astra", "GPT-6.3 Astra", "OpenAI"),
        CatalogModel("Hy4", "腾讯混元 4", "腾讯", ("HY4",)),
    ))

    assert catalog.resolve("MiniMax M4").model_id == "minimax-m4"
    assert catalog.resolve("claude opus 5.5 (max)").model_id == "opus-5.5"
    assert catalog.resolve("GPT 6.3 Astra High").model_id == "gpt-6.3-astra"
    assert catalog.resolve("HY4").model_id == "Hy4"
    assert catalog.search("minimax")
    assert normalize_model_name("Claude Fable 5.2 (xhigh)") == "fable 5.2"


def test_catalog_preserves_unknown_freeform_model() -> None:
    """A model missing from the catalog remains searchable and reportable."""

    catalog = ModelCatalog()
    resolved = catalog.resolve("Acme Strange-Model 9 Preview")

    assert resolved.model_id == "acme-strange-model-9-preview"
    assert resolved.display_name == "Acme Strange-Model 9 Preview"
    assert resolved.is_chinese is False
    assert catalog.resolve("自定义国产星火模型").display_name == "自定义国产星火模型"


def test_target_build_never_inherits_another_build_rank() -> None:
    """Require a matching release when selecting a dated benchmark model."""

    catalog = ModelCatalog()
    entries = [
        _entry("DeepSeek V4.1 Flash 1017", 1),
        _entry("DeepSeek V4.1 Flash", 2),
    ]
    query = "DeepSeek V4.1 Flash 1214"
    assert catalog.best_entry(query, entries) is None
    entries.append(_entry("DeepSeek V4.1 Flash (1214)", 3))
    assert catalog.best_entry(query, entries) is entries[2]


def test_catalog_prefers_best_ranked_variant_for_same_model() -> None:
    """The model's highest-performing variant supplies its benchmark rank."""

    catalog = ModelCatalog()
    entries = [
        _entry("GPT-6.3 Astra", 3, score=71),
        _entry("GPT-6.3 Astra", 1, score=75),
    ]

    selected = catalog.best_entry("gpt 6.3 astra", entries)

    assert selected is entries[1]


@pytest.mark.asyncio
async def test_peer_comparison_uses_shared_best_ranks_and_preserves_versions() -> None:
    """Check the same ranks and relations reach the report and the LLM."""

    results = [
        _result(
            name,
            name,
            [
                _entry("MiniMax M4", 6),
                _entry("MiniMax-M4", 4),
                _entry("Claude Opus 5.5", 9),
                _entry("Opus-5.5", opus_rank),
                _entry("GLM 5", 2),
                _entry("Peer A", 5),
                _entry("Peer B", split_rank),
                _entry("Peer A Preview", 8),
                _entry("No Rank", None),
                _entry("Invalid Rank", 11),
            ],
        )
        for name, opus_rank, split_rank in [("first", 8, 2), ("second", 7, 8)]
    ]
    results[0].entries.append(_entry("Solo", 1))
    results.append(_result("missing", "Missing", [_entry("MiniMax M3", 1)]))
    results.append(_result("failed", "Failed", [], status="error"))
    summarizer = _Summarizer()
    draft = await run_report("MiniMax M4", [], results, _VideoService({}), summarizer)
    first, second, missing, failed = draft.sources
    assert first.rank == 4
    assert first.peers and second.peers
    assert {peer.model: (peer.rank, peer.relation) for peer in first.peers} == {
        "Claude Opus 5.5": (8, "ahead"),
        "GLM 5": (2, "behind"),
        "Peer A": (5, "close"),
        "Peer B": (2, "split"),
        "Peer A Preview": (8, "ahead"),
        "Solo": (1, "single"),
    }
    assert missing.peers is failed.peers is None
    assert missing.status == "missing"
    prompt = summarizer.calls[0][1][1].as_prompt_dict()
    assert prompt["peer_ranks"]["ahead"]["Claude Opus 5.5"] == 7
    assert "single" not in first.as_prompt_dict()["peer_ranks"]
    assert "多数榜领先于" in draft.summary.overview
    assert "多数榜落后于 GLM 5" in draft.summary.overview
    assert "与 Peer A 的名次接近" in draft.summary.overview
    assert "Solo" not in draft.summary.overview


@pytest.mark.asyncio
async def test_peer_comparison_handles_ties_and_reversals_without_llm() -> None:
    """Two wins in three shared boards suffice unless relative ranks are close."""

    results = [
        _result(
            name,
            name,
            [
                _entry("MiniMax M4", 3, total=None),
                _entry("Other", rank, total=None),
                _entry("Equal", 3, total=None),
            ],
        )
        for name, rank in [("first", 4), ("second", 6), ("third", 2)]
    ]
    draft = await run_report("MiniMax M4", [], results, _VideoService({}), None)
    assert draft.sources[2].peers
    assert {peer.model: peer.relation for peer in draft.sources[2].peers} == {
        "Other": "ahead",
        "Equal": "close",
    }


@pytest.mark.asyncio
async def test_chinese_rank_uses_full_benchmark_and_exposes_field_size() -> None:
    """Chinese rank uses all entries, including peers not being queried."""

    results = [
        _result(
            "frontiercode",
            "FrontierCode",
            [
                _entry("GLM-5", 1, total=3),
                _entry("MiniMax M4", 2, total=3),
                _entry("GPT-6.2 Astra", 3, total=3),
            ],
        )
    ]
    minimum_summary = _Summarizer()
    overseas_summary = _Summarizer()

    minimum_draft = await run_report(
        "MiniMax M4",
        [],
        results,
        _VideoService({}),
        minimum_summary,
    )
    overseas_draft = await run_report(
        "GPT-6.2 Astra",
        [],
        results,
        _VideoService({}),
        overseas_summary,
    )

    minimum = minimum_draft.sources[0]
    overseas = overseas_draft.sources[0]
    assert minimum.metadata is not None
    assert minimum.metadata["chinese_rank"] == 2
    assert minimum.metadata["chinese_total"] == 2
    assert overseas.metadata is not None
    assert overseas.metadata["chinese_rank"] is None
    assert overseas.metadata["chinese_total"] == 2


@pytest.mark.asyncio
async def test_run_report_aggregates_public_and_video_sources() -> None:
    """Benchmark matching, LLM video analysis and summary flow end to end."""

    results = [
        _result(
            "frontiercode",
            "FrontierCode",
            [
                _entry("GPT-6.3 Astra", 2, total=None, score=80),
                _entry("MiniMax M4", 1, total=None, score=83),
            ],
        ),
        _result(
            "bughunt",
            "Bug Hunt",
            [_entry("Opus 5.5", 1), _entry("MiniMax M4", 3)],
        ),
        _result("failed-source", "Broken Bench", [], status="error"),
    ]
    url = "https://www.bilibili.com/video/BV1TEST00001"
    video_service = _VideoService(
        {
            url: VideoTranscript(
                url=url,
                title="MiniMax M4 深度评测",
                step="bilibili_subtitle",
                language="zh-CN",
                text="MiniMax M4 在个人榜单排名第 2 名，共 12 个模型。",
            )
        }
    )
    summarizer = _Summarizer()
    progress: list[ProgressEvent] = []

    draft = await run_report(
        "MiniMax M4",
        [url, ""],
        results,
        video_service,  # type: ignore[arg-type]
        summarizer,  # type: ignore[arg-type]
        progress_callback=progress.append,
    )

    assert draft.status == "partial"
    assert draft.progress == 100
    assert draft.model_id == "minimax-m4"
    assert draft.is_chinese is True
    assert draft.display_name == "MiniMax M4"
    by_id = {source.source_id: source for source in draft.sources}
    assert by_id["frontiercode"].rank == 1
    assert by_id["frontiercode"].metadata is not None
    assert by_id["frontiercode"].metadata["chinese_rank"] == 1
    assert by_id["bughunt"].rank == 3
    assert by_id["bughunt"].metadata is not None
    assert by_id["bughunt"].metadata["chinese_rank"] == 1
    assert by_id["video-1"].rank == 2
    assert by_id["video-1"].total == 12
    assert by_id["video-1"].status == "success"
    assert by_id["failed-source"].status == "failed"
    assert draft.videos[0].step == "bilibili_subtitle"
    assert draft.videos[0].excerpt == "目标模型在视频测试中表现靠前。"
    assert summarizer.video_calls == [
        (
            "MiniMax M4",
            "MiniMax M4 在个人榜单排名第 2 名，共 12 个模型。",
            "MiniMax M4 深度评测",
        )
    ]
    assert any("Broken Bench" in warning for warning in draft.warnings)
    assert any("URL 为空" in warning for warning in draft.warnings)
    assert progress[0].stage == "starting"
    assert progress[-1].stage == "completed"
    assert progress[-1].progress == 100
    assert summarizer.calls[0][0] == "MiniMax M4"
    assert len(summarizer.calls[0][1]) == 4


@pytest.mark.asyncio
async def test_run_report_marks_failed_video_for_review_not_success() -> None:
    """Failed video retrieval stays visible as failed evidence."""

    url = "https://www.bilibili.com/video/BV1TEST00009"
    draft = await run_report(
        "Unknown Model X",
        [url],
        [],
        _VideoService({}),  # type: ignore[arg-type]
        _Summarizer(),  # type: ignore[arg-type]
    )

    assert draft.status == "failed"
    assert draft.sources[0].status == "failed"
    assert draft.sources[0].evidence == "NOT_FOUND"
    assert draft.videos[0].error == "三级抓取全部失败"
    assert draft.summary.fallback is False


@pytest.mark.asyncio
async def test_video_without_llm_keeps_raw_transcript_without_guessing_rank() -> None:
    """Without an LLM, a transcript stays reviewable and no rank is invented."""

    url = "https://www.bilibili.com/video/BV1TEST00003"
    transcript_text = "视频明确写着 MiniMax M4 排名第 2 名，但这次不允许启发式抽取。"
    video_service = _VideoService(
        {
            url: VideoTranscript(
                url=url,
                title="无 LLM 的视频",
                step="bilibili_subtitle",
                language="zh-CN",
                text=transcript_text,
            )
        }
    )

    draft = await run_report(
        "MiniMax M4",
        [url],
        [],
        video_service,  # type: ignore[arg-type]
        None,
    )

    source = draft.sources[0]
    assert source.status == "needs_review"
    assert source.rank is None
    assert source.total is None
    assert source.evidence == transcript_text
    assert source.metadata is not None
    assert source.metadata["analysis_method"] == "llm_video_analysis"
    assert source.metadata["analysis_error"] == "未启用 LLM，无法分析视频字幕与转写内容"
    assert draft.status == "failed"


@pytest.mark.asyncio
async def test_transcript_without_rank_needs_review() -> None:
    """LLM analysis turns ranking-free transcript content into report evidence."""

    url = "https://www.bilibili.com/video/BV1TEST00002"
    transcript = VideoTranscript(
        url=url,
        title="泛谈视频",
        step="yt_dlp_subtitle",
        language="zh-CN",
        text="今天聊聊代码模型的整体趋势。",
    )
    draft = await run_report(
        "MiniMax M4",
        [url],
        [],
        _VideoService({url: transcript}),  # type: ignore[arg-type]
        _Summarizer(),  # type: ignore[arg-type]
    )

    assert draft.sources[0].status == "success"
    assert draft.sources[0].rank == 2
    assert draft.sources[0].total == 12
    assert draft.sources[0].metadata is not None
    assert draft.sources[0].metadata["transcript_step"] == "yt_dlp_subtitle"
    assert draft.videos[0].error is None
    assert draft.status == "completed"


@pytest.mark.asyncio
async def test_summarizer_exception_returns_local_fallback_report() -> None:
    """Unexpected summarizer failures become a safe fallback report draft."""

    draft = await run_report(
        "MiniMax M4",
        [],
        [_result("bench", "Bench", [_entry("MiniMax M4", 2)])],
        _VideoService({}),  # type: ignore[arg-type]
        _Summarizer(fail=True),  # type: ignore[arg-type]
    )

    assert draft.summary.fallback is True
    assert "RuntimeError" in draft.summary.caveats[0]
    assert any("LLM 总结失败" in warning for warning in draft.warnings)
    assert draft.status == "completed"


@pytest.mark.asyncio
async def test_empty_model_query_is_rejected() -> None:
    """An empty model request fails before touching external services."""

    with pytest.raises(ValueError, match="模型名称不能为空"):
        await run_report(
            "  ",
            [],
            [],
            _VideoService({}),  # type: ignore[arg-type]
            _Summarizer(),  # type: ignore[arg-type]
        )
