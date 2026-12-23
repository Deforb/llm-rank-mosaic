"""定时来源与报告证据的离线回归。"""

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from app.config import Settings
from app.reporting.catalog import benchmark_key
from app.services.community import Collector, read_evidence, sources


async def test_archive_refresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """正文未变不重复计费，失败不覆盖已核对结论，型号须精确匹配。"""
    collector = Collector(
        Settings(_env_file=None, db_path=tmp_path / "cache.db", llm_api_key="test")
    )
    await collector.db.initialize()
    source = next(s for s in sources() if s.id == "saint_city")
    body = "MiniMax M4 修复成功"
    calls = []

    def handle(request: httpx.Request) -> httpx.Response:
        """模拟目录和会更新的单篇评测。"""
        if "261219" in str(request.url):
            return httpx.Response(200, text=body)
        return httpx.Response(
            200, text="[评测](./261219-test/)\n## 三、教程\n[跳过](./261218-other/)"
        )

    async def extract(**kwargs: str) -> str:
        """让真实解析器验证引用。"""
        calls.append(kwargs["user_prompt"])
        return json.dumps(
            {
                "items": [
                    {"model": "MiniMax M4", "summary": "测试通过", "quote": "修复成功"}
                ]
            }
        )

    monkeypatch.setattr(collector.llm, "_request_json", extract)
    await collector.client.aclose()
    collector.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    try:
        await collector.refresh(source)
        await collector.refresh(source)
        assert len(calls) == 1
        body = "更新后无法核对引文"
        await collector.refresh(source)
        assert len(calls) == 2
        articles, warnings = await read_evidence(collector.db, "minimax-m4")
        hit = next(s for s in articles if s.status == "success")
        assert hit.url.endswith("/261219-test/") and hit.evidence == "修复成功"
        assert "圣徒城" in warnings[0]
        others, _ = await read_evidence(collector.db, "minimax-m4.1")
        assert not any(s.status == "success" for s in others)
    finally:
        await collector.close()


async def test_schedule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """验证启动、重复执行、来源范围和关闭。"""
    collector = Collector(Settings(_env_file=None, db_path=tmp_path / "cache.db"))
    calls = []
    ready = asyncio.Event()

    async def refresh(source: object) -> None:
        """记录每轮同步的来源。"""
        calls.append(source)
        if len(calls) > len(sources()):
            ready.set()

    monkeypatch.setattr(collector, "refresh", refresh)
    collector.settings.community_interval_hours = 0
    task = asyncio.create_task(collector.run())
    try:
        await asyncio.wait_for(ready.wait(), timeout=2)
        assert calls[: len(sources())] == sources()
        assert {s.id for s in sources()} == {"saint_city"}
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert collector.client.is_closed


def test_helium_alias() -> None:
    """望月、Quillux 与归档中的同款型号可合并，其他版本保持独立。"""
    assert benchmark_key("Gemini 4 Helium") == benchmark_key("Gemini Helium")
    assert benchmark_key("gemini-4-helium(high)") == benchmark_key("Gemini Helium")
    assert benchmark_key("Gemini 4 Hydrogen") != benchmark_key("Gemini Helium")
