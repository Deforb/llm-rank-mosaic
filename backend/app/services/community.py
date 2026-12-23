"""定时收集社区评测，报告仅从 SQLite 读取。"""

import asyncio
import hashlib
import json
import logging
from datetime import UTC, datetime

import httpx

from app.config import Settings
from app.database import Database
from app.reporting.catalog import benchmark_key
from app.schemas import BenchmarkSource, get_benchmark_sources
from app.services.community_feeds import (
    Publication,
    article,
    publications,
)
from app.services.llm import LLMSummarizer, ReportSource, VideoAnalysisError


def sources() -> list[BenchmarkSource]:
    """只调度已启用的社区来源。"""
    return [s for s in get_benchmark_sources() if s.scheduled and s.enabled]


def now() -> str:
    """生成统一的 UTC 采集时间。"""
    return datetime.now(UTC).isoformat(timespec="seconds")


def diagnostic(exc: Exception) -> str:
    """仅持久化可公开的错误类型，避免泄露凭证。"""
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    if isinstance(exc, VideoAnalysisError):
        return str(exc)
    return type(exc).__name__


class Collector:
    """独立于用户请求的采集任务，复用服务端配置。"""

    def __init__(self, settings: Settings) -> None:
        """绑定同一份报告数据库和固定服务端配置。"""
        self.settings = settings
        self.db = Database(settings.database_path)
        self.client = httpx.AsyncClient(timeout=30)
        self.llm = LLMSummarizer(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            video_chunk_chars=settings.llm_video_chunk_chars,
            video_chunk_overlap=settings.llm_video_chunk_overlap_chars,
        )
        self.limit = asyncio.Semaphore(2)

    async def close(self) -> None:
        """关闭后台任务持有的连接。"""
        await asyncio.gather(self.client.aclose(), self.llm.aclose())

    async def save(
        self,
        source: str,
        url: str,
        revision: str,
        published: str,
        method: str,
        payload: dict,
    ) -> None:
        """原子替换一份完整结果，失败时保留旧记录。"""
        args = (
            source,
            url,
            revision,
            published,
            now(),
            method,
            json.dumps(payload, ensure_ascii=False),
        )
        await self.db.run(
            lambda c: (
                c.execute(
                    "INSERT OR REPLACE INTO community_items VALUES (?,?,?,?,?,?,?)",
                    args,
                ).rowcount
            )
        )

    async def collect_item(
        self, source: BenchmarkSource, item: Publication, previous: str | None
    ) -> None:
        """按文章内容去重，保留已处理但无实测的标记。"""
        text = await article(self.client, item)
        if not text:
            raise VideoAnalysisError("未读取到文章正文")
        method = "GitHub 归档"
        revision = hashlib.sha256(text.encode()).hexdigest()
        if previous == revision:
            return
        async with self.limit:
            items = await self.llm.collect_conclusions(item.title, text)
        await self.save(
            source.id,
            item.url,
            revision,
            item.published,
            method,
            {"title": item.title, "items": items},
        )

    async def refresh(self, source: BenchmarkSource) -> None:
        """隔离单篇和单站故障，记录本轮状态。"""
        errors = []
        try:
            feed = await publications(self.client, source)
            if not feed:
                raise VideoAnalysisError("未读取到公开评测列表")
            known = await self.db.run(
                lambda c: dict(
                    c.execute(
                        "SELECT url,revision FROM community_items WHERE source=?",
                        (source.id,),
                    )
                )
            )
            for item in feed:
                try:
                    await self.collect_item(source, item, known.get(item.url))
                except (
                    httpx.HTTPError,
                    RuntimeError,
                    ValueError,
                    KeyError,
                    TypeError,
                    AttributeError,
                ) as exc:
                    errors.append(diagnostic(exc))
                    if isinstance(exc, VideoAnalysisError) and "LLM" in str(exc):
                        break
        except (
            httpx.HTTPError,
            RuntimeError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
        ) as exc:
            errors.append(diagnostic(exc))
        error = "、".join(dict.fromkeys(errors))
        await self.db.run(
            lambda c: (
                c.execute(
                    "INSERT OR REPLACE INTO community_sync VALUES (?,?,?)",
                    (source.id, now(), error),
                ).rowcount
            )
        )

    async def run(self) -> None:
        """启动即采集，每站独立等待，避免慢速来源阻塞其他站点。"""

        async def loop(source: BenchmarkSource) -> None:
            """单源串行执行，下一轮重试失败项。"""
            while True:
                try:
                    await self.refresh(source)
                except Exception:
                    logging.getLogger(__name__).exception(
                        "社区数据写入失败 %s", source.id
                    )
                await asyncio.sleep(self.settings.community_interval_hours * 3600)

        try:
            await asyncio.gather(*(loop(s) for s in sources()))
        finally:
            await self.close()


async def read_evidence(
    db: Database, model: str
) -> tuple[list[ReportSource], list[str]]:
    """读取每位作者最近一次提到目标版本的文章结论。"""
    rows = await db.run(
        lambda c: c.execute(
            "SELECT * FROM community_items WHERE source = 'saint_city' ORDER BY published DESC, observed DESC"
        ).fetchall()
    )
    status = await db.run(
        lambda c: dict(
            c.execute(
                "SELECT source,error FROM community_sync WHERE source = 'saint_city'"
            )
        )
    )
    evidence = []
    warnings = []
    for source in sources():
        records = [row for row in rows if row["source"] == source.id]
        error = status.get(source.id)
        if error:
            warnings.append(
                f"{source.name}：最近采集异常（{error}），仅使用已保存的结果"
            )
        for row in records:
            data = json.loads(row["payload"])
            matches = [
                i
                for i in data["items"]
                if benchmark_key(i["model"]) == benchmark_key(model)
            ]
            if not matches:
                continue
            summary = "；".join(dict.fromkeys(i["summary"] for i in matches))
            evidence.append(
                ReportSource(
                    source.id,
                    source.name,
                    row["url"],
                    source.category,
                    summary=f"《{data['title']}》{summary[:1000]}",
                    evidence=matches[0]["quote"],
                    metadata={
                        "fetch_method": row["method"],
                        "observed_at": row["observed"],
                    },
                )
            )
            break
        else:
            reason = (
                "尚未完成首次采集" if error is None else "已采集内容中未匹配到该模型"
            )
            if error and not records:
                reason = f"采集失败（{error}）"
            evidence.append(
                ReportSource(
                    source.id,
                    source.name,
                    source.url or "",
                    source.category,
                    status="failed" if error and not records else "missing",
                    summary=reason,
                    metadata={"fetch_method": "定时采集"},
                )
            )
    return evidence, warnings
