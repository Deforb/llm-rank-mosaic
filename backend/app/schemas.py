"""Pydantic API schemas shared by HTTP handlers, catalog and persistence."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.benchmarks.models import PeerRank
from app.reporting.catalog import ModelCatalog


class ModelProfile(BaseModel):
    """Public model metadata shown in the model picker."""

    id: str
    name: str
    provider: str
    country: str
    is_chinese: bool
    tags: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    release_date: str | None = None
    release_source: str | None = None


class BenchmarkSource(BaseModel):
    """Description of a configured benchmark or video source."""

    id: str
    name: str
    category: str
    kind: Literal["web", "api", "video"] | str
    description: str | None = None
    url: str | None = None
    enabled: bool = True
    scheduled: bool = False


class ReportSource(BaseModel):
    """Evidence collected for one source in a generated report."""

    source_id: str
    name: str
    category: str
    kind: str
    status: str
    method: str | None = None
    rank: int | None = None
    total: int | None = None
    chinese_rank: int | None = None
    chinese_total: int | None = None
    score: float | None = None
    evidence_url: str | None = None
    excerpt: str | None = None
    error: str | None = None
    notes: str | list[str] | None = None
    observations: str | list[str] | None = None
    peers: list[PeerRank] | None = None


class ReportSummary(BaseModel):
    """LLM-generated synthesis grounded in successful report sources."""

    overview: str
    consensus: str | list[str]
    dissensus: str | list[str]
    ranking_position: str
    confidence: str
    caveats: str | list[str]
    recommendations: str | list[str]
    source_ids: list[str] = Field(default_factory=list)
    fallback: bool | None = None
    generated_by: str | None = None


class Report(BaseModel):
    """Persisted report document stored as JSON in SQLite."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: uuid4().hex)
    model: ModelProfile
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    progress: int = Field(default=0, ge=0, le=100)
    stage: str | None = None
    mode: Literal["real", "demo"] = "real"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    completed_at: datetime | None = None
    summary: ReportSummary | None = None
    sources: list[ReportSource] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class CreateReportRequest(BaseModel):
    """Request body for starting a new report task."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    model_id: str = Field(min_length=1, max_length=200)
    llm_enabled: bool = True
    llm_base_url: str | None = Field(default=None, max_length=500)
    llm_api_key: str | None = Field(
        default=None, max_length=1000, exclude=True, repr=False
    )
    llm_model: str | None = Field(default=None, max_length=200)

    @field_validator("llm_base_url")
    @classmethod
    def _validate_llm_base_url(cls, value: str | None) -> str | None:
        """Reject non-HTTP LLM endpoint URLs when provided."""

        if value is None:
            return None
        cleaned = value.strip().rstrip("/")
        if not cleaned:
            return None
        if not cleaned.lower().startswith(("http://", "https://")):
            raise ValueError("LLM Base URL 必须使用 http 或 https")
        return cleaned

    @field_validator("llm_model")
    @classmethod
    def _normalize_optional_text(cls, value: str | None) -> str | None:
        """Convert blank optional LLM model values to ``None``."""

        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class CreateReportResponse(BaseModel):
    """Minimal response returned after a report task is queued."""

    id: str
    status: str


class ModelsResponse(BaseModel):
    """Envelope for the model catalog endpoint."""

    models: list[ModelProfile]


class SourcesResponse(BaseModel):
    """Envelope for the benchmark source catalog endpoint."""

    sources: list[BenchmarkSource]


class ReportsResponse(BaseModel):
    """Envelope for the report history endpoint."""

    reports: list[Report]


class HealthResponse(BaseModel):
    """Envelope returned by the service health check."""

    status: str


_CHINESE_VENDORS = {
    "Moonshot AI",
    "DeepSeek",
    "智谱 AI",
    "阿里云",
    "腾讯",
    "MiniMax",
    "百度",
    "字节跳动",
}


def _country_for_vendor(vendor: str, is_chinese: bool) -> str:
    """Map known vendors to country labels for display."""

    if is_chinese or vendor in _CHINESE_VENDORS:
        return "中国"
    if vendor in {"OpenAI", "Anthropic", "Google", "Muse", "Meta", "xAI"}:
        return "美国"
    return "海外"


def get_model_profiles(catalog: ModelCatalog) -> list[ModelProfile]:
    """Convert a persisted catalog to picker profiles.

    Args:
        catalog: Models observed on public leaderboards.

    Returns:
        Selectable models with a known vendor and release date.
    """
    profiles: list[ModelProfile] = []
    for model in catalog.models:
        # 列表和创建报告共用准入条件，未补全的记录仍留在数据库中。
        if not model.release_date or model.vendor.strip() in {"", "未知厂商"}:
            continue
        tags = ["国产"] if model.is_chinese else []
        profiles.append(
            ModelProfile(
                id=model.model_id,
                name=model.display_name,
                provider=model.vendor or "未知厂商",
                country=_country_for_vendor(model.vendor, model.is_chinese),
                is_chinese=model.is_chinese,
                tags=tags,
                aliases=list(model.aliases),
                release_date=model.release_date,
                release_source=model.release_source,
            )
        )
    return profiles


def get_benchmark_sources() -> list[BenchmarkSource]:
    """Return the static list of public and video benchmark sources."""

    return [
        BenchmarkSource(
            id="frontiercode",
            name="FrontierCode 2.0",
            category="Coding",
            kind="web",
            description="Cognition 官方 FrontierCode 排行榜。",
            url="https://cognition.com/frontiercode",
        ),
        BenchmarkSource(
            id="terminal_bench",
            name="Terminal-Bench 4.1",
            category="Agent Coding",
            kind="web",
            description="终端任务与 Agent 工作流评测。",
            url="https://www.tbench.ai/",
        ),
        BenchmarkSource(
            id="vals_coding",
            name="Vals Coding",
            category="Coding Harness",
            kind="web",
            description="Vals AI coding harness 评测。",
            url="https://www.vals.ai/benchmarks",
        ),
        BenchmarkSource(
            id="livebench_coding",
            name="LiveBench Coding",
            category="Coding",
            kind="web",
            description="LiveBench 编程能力子榜。",
            url="https://livebench.ai/",
        ),
        BenchmarkSource(
            id="arena_agent_coding",
            name="Arena Agent Coding",
            category="Agent Coding",
            kind="web",
            description="Arena Agent 编程榜单。",
            url="https://arena.ai/leaderboard/agent",
        ),
        BenchmarkSource(
            id="arena_webdev",
            name="Arena WebDev",
            category="Web Coding",
            kind="web",
            description="Arena WebDev 前端能力榜单。",
            url="https://arena.ai/leaderboard/code",
        ),
        BenchmarkSource(
            id="bughunt",
            name="Bug Hunt",
            category="Debugging",
            kind="api",
            description="真实生产仓库缺陷定位与修复评测。",
            url="https://bughunt.productcompass.pm/",
        ),
        BenchmarkSource(
            id="nao_agentic",
            name="NAO Agentic",
            category="Agent Coding",
            kind="web",
            url="https://llm2014.github.io/llm_benchmark/#category=code_v3",
            description="致知 Agentic 最新月榜，按任务展示等级和扣分点。",
        ),
        BenchmarkSource(
            id="modeldial",
            name="阿江 ModelDial",
            category="综合实测",
            kind="api",
            description="中文模型综合与分项实测榜。",
            url="https://modeldial.com/",
        ),
        BenchmarkSource(
            id="epoch_eci",
            name="Epoch AI ECI",
            category="综合能力",
            kind="web",
            description="Epoch Capabilities Index，按综合能力指数降序排名，同分并列。",
            url="https://epoch.ai/benchmarks",
        ),
        BenchmarkSource(
            id="aicodingdaily",
            name="AI Coding Daily",
            category="Coding",
            kind="web",
            description="多项目 AI 编程模型实测榜。",
            url="https://aicodingdaily.com/leaderboard",
        ),
        BenchmarkSource(
            id="quillux_debug",
            name="Quillux Debug",
            category="Debugging",
            kind="api",
            url="https://llmpk.shuzhipic.top/",
            description="Debug 与代码直出测试",
        ),
        BenchmarkSource(
            id="wangyue_top10",
            name="望月十项",
            category="综合实测",
            kind="api",
            url="https://octathlon.wendystars.com/",
            description="AI 十项全能",
        ),
        BenchmarkSource(
            id="saint_city",
            name="圣徒城",
            category="社区评测",
            kind="web",
            url="https://github.com/leaveWhite9088/xiaonuo-notes/tree/main/02-视频归档",
            scheduled=True,
            description="圣徒城的小诺评测归档",
        ),
    ]
