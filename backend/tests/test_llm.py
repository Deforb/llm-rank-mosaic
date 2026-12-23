"""Tests for grounded OpenAI-compatible benchmark summaries."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.llm import LLMSummarizer, ReportSource


@dataclass
class _Response:
    """In-memory HTTP response returned by a mocked Chat Completions API."""

    payload: dict[str, object]
    status_code: int = 200

    def json(self) -> dict[str, object]:
        """Return the configured response payload."""

        return self.payload


class _Poster:
    """Async mock transport that records one outgoing request."""

    def __init__(
        self,
        payload: dict[str, object] | None = None,
        *,
        error: Exception | None = None,
        status_code: int = 200,
    ) -> None:
        """Configure a successful payload, HTTP failure or transport exception."""

        self.payload = payload or {}
        self.error = error
        self.status_code = status_code
        self.calls: list[dict[str, object]] = []

    async def __call__(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, object],
        timeout: float,
    ) -> _Response:
        """Record request metadata and return or raise the configured outcome."""

        self.calls.append(
            {
                "url": url,
                "headers": headers,
                "payload": payload,
                "timeout": timeout,
            }
        )
        if self.error is not None:
            raise self.error
        return _Response(self.payload, self.status_code)


def _chat_payload(content: str) -> dict[str, object]:
    """Build a minimal OpenAI Chat Completions response envelope."""

    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


def _valid_summary() -> dict[str, object]:
    """Return a complete grounded summary object matching the public schema."""

    return {
        "overview": "该模型在多个编程榜单中处于第一梯队。",
        "consensus": ["两个独立来源都认为其编程能力靠前。"],
        "dissensus": ["小众榜单的样本和档位不同，排名差异较大。"],
        "ranking_position": "综合排名大致靠前，但不能跨测试集简单平均。",
        "confidence": "medium",
        "caveats": ["部分来源未成功抓取。"],
        "recommendations": ["结合具体编码任务进一步实测。"],
        "source_ids": ["src-a", "src-b"],
    }


@pytest.mark.asyncio
async def test_successful_summary_sends_evidence_and_parses_json() -> None:
    """A valid response produces the fixed schema and sends grounding evidence."""

    poster = _Poster(_chat_payload(json.dumps(_valid_summary(), ensure_ascii=False)))
    summarizer = LLMSummarizer(
        api_key="secret-key",
        base_url="https://llm.example/v1",
        model="summary-model",
        poster=poster,
    )
    sources = [
        ReportSource(
            source_id="src-a",
            name="Coding Bench A",
            url="https://a.example",
            status="success",
            rank=2,
            total=20,
            summary="模型 A 排名第 2。",
        ),
        ReportSource(
            source_id="src-b",
            name="Coding Bench B",
            url="https://b.example",
            status="success",
            summary="模型 A 排名第 3。",
        ),
    ]

    result = await summarizer.summarize("Model A", sources)

    assert result.overview == _valid_summary()["overview"]
    assert result.consensus == _valid_summary()["consensus"]
    assert result.ranking_position == _valid_summary()["ranking_position"]
    assert result.confidence == "medium"
    assert result.source_ids == ["src-a", "src-b"]
    assert result.fallback is False
    assert result.generated_by == "summary-model"
    call = poster.calls[0]
    assert call["url"] == "https://llm.example/v1/chat/completions"
    assert call["headers"] == {
        "Authorization": "Bearer secret-key",
        "Content-Type": "application/json",
    }
    request_payload = call["payload"]
    assert request_payload["model"] == "summary-model"
    assert request_payload["response_format"] == {"type": "json_object"}
    assert request_payload["temperature"] == 0.1
    assert "不得补造" in request_payload["messages"][0]["content"]
    assert "Coding Bench A" in request_payload["messages"][1]["content"]
    await summarizer.aclose()


@pytest.mark.asyncio
async def test_mapping_sources_and_fenced_json_are_supported() -> None:
    """Dictionary sources and fenced JSON are normalized without data loss."""

    fenced = f"```json\n{json.dumps(_valid_summary(), ensure_ascii=False)}\n```"
    poster = _Poster(_chat_payload(fenced))
    summarizer = LLMSummarizer(
        api_key="secret-key",
        base_url="https://llm.example/v1",
        model="summary-model",
        poster=poster,
    )
    sources = [
        {
            "id": "src-a",
            "title": "Bench A",
            "rank": "2",
            "evidence": "模型排第 2。",
        },
        {"source_id": "src-b", "name": "Bench B", "text": "模型排第 3。"},
    ]

    result = await summarizer.summarize("Model A", sources)

    assert result.fallback is False
    assert result.source_ids == ["src-a", "src-b"]
    prompt = poster.calls[0]["payload"]["messages"][1]["content"]
    assert '"rank":2' in prompt
    assert "模型排第 3。" in prompt
    await summarizer.aclose()


@pytest.mark.asyncio
async def test_http_error_returns_grounded_fallback_without_key() -> None:
    """HTTP failures degrade to local aggregation and never expose the API key."""

    poster = _Poster({}, status_code=401)
    summarizer = LLMSummarizer(
        api_key="very-secret-key",
        base_url="https://llm.example/v1",
        model="summary-model",
        poster=poster,
    )
    sources = [
        ReportSource(
            source_id="ok",
            name="Successful Bench",
            rank=1,
            total=10,
            summary="排名第 1。",
        ),
        ReportSource(
            source_id="bad",
            name="Failed Bench",
            status="failed",
            summary="",
        ),
    ]

    result = await summarizer.summarize("Model A", sources)

    assert result.fallback is True
    assert result.confidence == "low"
    assert result.source_ids == ["ok"]
    assert "第 1 名" in result.overview
    assert "Successful Bench" in result.overview
    rendered = json.dumps(result.as_dict(), ensure_ascii=False)
    assert "very-secret-key" not in rendered
    assert "HTTP 401" in rendered
    await summarizer.aclose()


@pytest.mark.asyncio
async def test_timeout_returns_explicit_fallback() -> None:
    """Timeout exceptions are translated to a stable low-confidence result."""

    poster = _Poster(error=httpx.ReadTimeout("timed out"))
    summarizer = LLMSummarizer(
        api_key="secret",
        base_url="https://llm.example/v1",
        model="summary-model",
        timeout=2.5,
        poster=poster,
    )

    result = await summarizer.summarize(
        "Model A",
        [{"source_id": "a", "name": "A", "summary": "排名第 2。"}],
    )

    assert result.fallback is True
    assert result.caveats == [
        "LLM 总结不可用：LLM 请求超时。当前内容由本地证据聚合生成。"
    ]
    assert poster.calls[0]["timeout"] == 2.5
    await summarizer.aclose()


@pytest.mark.asyncio
async def test_invalid_json_returns_fallback() -> None:
    """Non-JSON assistant content produces a safe fallback with diagnostic caveat."""

    poster = _Poster(_chat_payload("这里不是 JSON"))
    summarizer = LLMSummarizer(
        api_key="secret",
        base_url="https://llm.example/v1",
        model="summary-model",
        poster=poster,
    )

    result = await summarizer.summarize(
        "Model A",
        [{"source_id": "a", "name": "A", "summary": "有效证据"}],
    )

    assert result.fallback is True
    assert "LLM 输出不是有效 JSON" in result.caveats[0]
    assert "这里不是 JSON" in result.caveats[1]
    await summarizer.aclose()


@pytest.mark.asyncio
async def test_missing_fields_or_unknown_source_ids_return_fallback() -> None:
    """Schema violations and hallucinated source IDs cannot become normal output."""

    missing = _valid_summary()
    missing.pop("caveats")
    poster = _Poster(_chat_payload(json.dumps(missing, ensure_ascii=False)))
    summarizer = LLMSummarizer(
        api_key="secret",
        base_url="https://llm.example/v1",
        model="summary-model",
        poster=poster,
    )
    sources = [{"source_id": "a", "name": "A", "summary": "有效证据"}]

    missing_result = await summarizer.summarize("Model A", sources)
    assert missing_result.fallback is True
    assert "缺少字段" in missing_result.caveats[0]

    hallucinated = _valid_summary()
    hallucinated["source_ids"] = ["a", "not-real"]
    poster.payload = _chat_payload(json.dumps(hallucinated, ensure_ascii=False))
    hallucinated_result = await summarizer.summarize("Model A", sources)

    assert hallucinated_result.fallback is True
    assert "不存在的来源" in hallucinated_result.caveats[0]
    await summarizer.aclose()


@pytest.mark.asyncio
async def test_missing_api_key_skips_remote_request() -> None:
    """Remote endpoints without a key return fallback without sending HTTP."""

    poster = _Poster(_chat_payload(json.dumps(_valid_summary())))
    summarizer = LLMSummarizer(
        api_key="",
        base_url="https://remote.example/v1",
        model="summary-model",
        poster=poster,
    )

    result = await summarizer.summarize(
        "Model A",
        [{"source_id": "a", "name": "A", "summary": "有效证据"}],
    )

    assert result.fallback is True
    assert "未配置 LLM API Key" in result.caveats[0]
    assert poster.calls == []
    await summarizer.aclose()


@pytest.mark.asyncio
async def test_local_endpoint_can_run_without_api_key() -> None:
    """Local OpenAI-compatible servers may be called without authentication."""

    poster = _Poster(_chat_payload(json.dumps(_valid_summary(), ensure_ascii=False)))
    summarizer = LLMSummarizer(
        api_key="",
        base_url="http://127.0.0.1:11434/v1",
        model="qwen-local",
        poster=poster,
    )

    result = await summarizer.summarize(
        "Model A",
        [
            {"source_id": "src-a", "name": "A", "summary": "证据一"},
            {"source_id": "src-b", "name": "B", "summary": "证据二"},
        ],
    )

    assert result.fallback is False
    assert "Authorization" not in poster.calls[0]["headers"]
    await summarizer.aclose()


@pytest.mark.asyncio
async def test_fallback_compares_performance_across_tasks() -> None:
    """Reproduce a failed LLM summary for a model with uneven coding results."""

    summarizer = LLMSummarizer(api_key="", base_url="https://remote.example/v1")
    sources = [
        ReportSource("terminal", "Terminal-Bench", rank=18, total=74),
        ReportSource("daily", "AI Coding Daily", rank=18, total=73),
        ReportSource("dial", "ModelDial", rank=49, total=125),
        ReportSource("bad", "Bug Hunt", rank=200, total=105, summary="错误排名"),
    ]
    result = await summarizer.summarize("DeepSeek V4.1 Flash 1214", sources)
    assert result.fallback
    assert "已收集" not in result.overview
    assert "前 25%" in result.overview
    assert "Terminal-Bench" in result.consensus[0]
    assert "AI Coding Daily" in result.consensus[0]
    assert "ModelDial" in result.dissensus[0]
    assert "200" not in result.ranking_position
    assert result.source_ids == ["terminal", "daily", "dial"]


@pytest.mark.asyncio
async def test_collection_counts_cannot_replace_a_performance_summary() -> None:
    """Reject a collection receipt even when the rest of the JSON is valid."""

    response = _valid_summary()
    response["overview"] = "已收集 2 个来源，其中 2 个含有效证据。"
    poster = _Poster(_chat_payload(json.dumps(response, ensure_ascii=False)))
    summarizer = LLMSummarizer(
        api_key="secret", base_url="https://llm.example/v1", model="test", poster=poster
    )
    result = await summarizer.summarize(
        "Model A",
        [
            ReportSource("src-a", "A", rank=2, total=20),
            ReportSource("src-b", "B", rank=3, total=20),
        ],
    )
    assert result.fallback
    assert "已收集" not in result.overview
    assert "前 25%" in result.overview


@pytest.mark.asyncio
async def test_failed_source_ids_are_rejected_as_grounding_violation() -> None:
    """A model cannot cite a failed source as evidence for its summary."""

    response = _valid_summary()
    response["source_ids"] = ["src-a", "src-b"]
    poster = _Poster(_chat_payload(json.dumps(response, ensure_ascii=False)))
    summarizer = LLMSummarizer(
        api_key="secret",
        base_url="https://llm.example/v1",
        model="summary-model",
        poster=poster,
    )
    sources = [
        {"source_id": "src-a", "name": "A", "summary": "有效证据"},
        {"source_id": "src-b", "name": "B", "status": "failed"},
    ]

    result = await summarizer.summarize("Model A", sources)

    assert result.fallback is True
    assert "失败来源" in result.caveats[0]
    assert result.source_ids == ["src-a"]
    await summarizer.aclose()


@pytest.mark.asyncio
async def test_failed_sources_are_disclosed_as_caveat() -> None:
    """Failed sources are explicitly disclosed even when not cited by the LLM."""

    poster = _Poster(_chat_payload(json.dumps(_valid_summary(), ensure_ascii=False)))
    summarizer = LLMSummarizer(
        api_key="secret",
        base_url="https://llm.example/v1",
        model="summary-model",
        poster=poster,
    )
    sources = [
        {"source_id": "src-a", "name": "A", "summary": "有效证据"},
        {"source_id": "src-b", "name": "B", "summary": "有效证据"},
        {"source_id": "src-c", "name": "失败来源 C", "status": "failed"},
    ]

    result = await summarizer.summarize("Model A", sources)

    assert result.fallback is False
    assert "失败来源 C" in result.caveats[-1]
    assert "未计入共识" in result.caveats[-1]
    await summarizer.aclose()


@pytest.mark.asyncio
async def test_skipped_and_partial_sources_cannot_enter_summary_or_prompt() -> None:
    """Skipped and unconfirmed sources are omitted from model input and citations."""

    response = _valid_summary()
    response["source_ids"] = ["src-a"]
    poster = _Poster(_chat_payload(json.dumps(response, ensure_ascii=False)))
    summarizer = LLMSummarizer(
        api_key="secret",
        base_url="https://llm.example/v1",
        model="summary-model",
        poster=poster,
    )
    sources = [
        {"source_id": "src-a", "name": "A", "summary": "有效证据"},
        {"source_id": "src-b", "name": "B", "status": "skipped", "summary": "未匹配"},
        {
            "source_id": "src-c",
            "name": "C",
            "status": "partial",
            "summary": "待人工确认",
        },
    ]

    result = await summarizer.summarize("Model A", sources)

    assert result.fallback is False
    assert result.source_ids == ["src-a"]
    assert result.caveats[-1] == "以下来源缺失或抓取失败，未计入共识：B、C。"
    prompt = poster.calls[0]["payload"]["messages"][1]["content"]
    assert '"source_id":"src-a"' in prompt
    assert '"source_id":"src-b"' not in prompt
    assert '"source_id":"src-c"' not in prompt
    await summarizer.aclose()


@pytest.mark.asyncio
async def test_all_non_evidence_sources_skip_remote_llm_request() -> None:
    """No remote call occurs when every source is skipped, failed or partial."""

    poster = _Poster(_chat_payload(json.dumps(_valid_summary(), ensure_ascii=False)))
    summarizer = LLMSummarizer(
        api_key="secret",
        base_url="https://llm.example/v1",
        model="summary-model",
        poster=poster,
    )
    sources = [
        {"source_id": "src-a", "name": "A", "status": "skipped", "summary": "未匹配"},
        {"source_id": "src-b", "name": "B", "status": "failed", "summary": "抓取失败"},
    ]

    result = await summarizer.summarize("Model A", sources)

    assert result.fallback is True
    assert "没有可用于总结的成功来源" in result.caveats[0]
    assert result.source_ids == []
    assert poster.calls == []
    await summarizer.aclose()


@pytest.mark.asyncio
async def test_video_analysis_sends_full_transcript_for_short_input() -> None:
    """Short video text is sent directly to the LLM without heuristic parsing."""

    response = {
        "rank": 2,
        "total": 12,
        "summary": "模型在视频榜单中排名靠前。",
        "caveats": ["只比较了编程任务"],
        "confidence": "medium",
    }
    poster = _Poster(_chat_payload(json.dumps(response, ensure_ascii=False)))
    summarizer = LLMSummarizer(
        api_key="secret-key",
        base_url="https://llm.example/v1",
        model="summary-model",
        poster=poster,
        video_chunk_chars=1000,
    )
    transcript = "本期评测依次分析了多个模型，目标模型排在第二名，共十二款模型。"

    result = await summarizer.analyze_video(
        "MiniMax M4",
        transcript,
        title="视频测评",
    )

    assert result.rank == 2
    assert result.total == 12
    assert result.summary == "模型在视频榜单中排名靠前。"
    assert result.caveats == ["只比较了编程任务"]
    assert result.method == "llm_video_analysis"
    assert result.fallback is False
    assert len(poster.calls) == 1
    prompt = poster.calls[0]["payload"]["messages"][1]["content"]
    assert transcript in prompt
    await summarizer.aclose()


@pytest.mark.asyncio
async def test_long_video_is_summarized_in_chunks_before_ranking() -> None:
    """Long video text is split, summarized, then combined into JSON evidence."""

    class ChunkPoster(_Poster):
        """Return prose for chunk summaries and JSON for the final analysis."""

        async def __call__(self, url, *, headers, payload, timeout):
            self.calls.append(
                {
                    "url": url,
                    "headers": headers,
                    "payload": payload,
                    "timeout": timeout,
                }
            )
            if payload.get("response_format") == {"type": "json_object"}:
                return _Response(
                    _chat_payload(
                        json.dumps(
                            {
                                "rank": 3,
                                "total": 10,
                                "summary": "模型在综合测试中排名靠前。",
                                "caveats": [],
                                "confidence": "high",
                            },
                            ensure_ascii=False,
                        )
                    )
                )
            chunk_number = len(self.calls)
            return _Response(_chat_payload(f"第{chunk_number}块文字评价摘要"))

    poster = ChunkPoster()
    summarizer = LLMSummarizer(
        api_key="secret-key",
        base_url="https://llm.example/v1",
        model="summary-model",
        poster=poster,
        video_chunk_chars=500,
        video_chunk_overlap=50,
        video_chunk_workers=2,
    )
    transcript = "评测内容。" * 180

    result = await summarizer.analyze_video(
        "MiniMax M4",
        transcript,
        title="长视频测评",
    )

    assert result.rank == 3
    assert result.total == 10
    assert result.method == "llm_video_chunked_analysis"
    chunk_calls = poster.calls[:-1]
    assert len(chunk_calls) > 1
    assert all(
        call["payload"].get("response_format") is None for call in chunk_calls
    )
    final_prompt = poster.calls[-1]["payload"]["messages"][1]["content"]
    assert "第1块文字评价摘要" in final_prompt
    await summarizer.aclose()


@pytest.mark.asyncio
async def test_video_analysis_failure_does_not_guess_rank() -> None:
    """A failed LLM video call returns an explicit error and no invented rank."""

    poster = _Poster(_chat_payload("不是 JSON"))
    summarizer = LLMSummarizer(
        api_key="secret-key",
        base_url="https://llm.example/v1",
        model="summary-model",
        poster=poster,
        video_chunk_chars=1000,
    )

    result = await summarizer.analyze_video(
        "MiniMax M4",
        "视频明确写着目标模型排名第 2 名。",
    )

    assert result.rank is None
    assert result.total is None
    assert result.fallback is True
    assert result.error is not None
    assert "不是有效 JSON" in result.error
    await summarizer.aclose()
