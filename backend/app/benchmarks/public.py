"""Fetch and normalize public LLM coding benchmark leaderboards."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import math
import re
import zipfile
import zlib
from datetime import UTC, datetime
from typing import cast

import httpx
from bs4 import BeautifulSoup, Tag

from app.benchmarks.models import BenchmarkEntry, BenchmarkResult

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
_FRONTIERCODE_URL = "https://cognition.com/frontiercode"
_TERMINAL_BENCH_URL = "https://www.tbench.ai/"
_BUGHUNT_URL = "https://bughunt.productcompass.pm/data/benchmark.json"
_AI_CODING_DAILY_URL = "https://aicodingdaily.com/leaderboard"
_MODELDIAL_URL = "https://modeldial.com/data/overview.json"
_EPOCH_URL = "https://epoch.ai/benchmarks"
_EPOCH_DATA_URL = "https://epoch.ai/data/benchmark_data.zip"
_EPOCH_CSV = "epoch_capabilities_index/eci_scores.csv"
_EPOCH_NAME = "Epoch AI ECI"
_NAO_URL = "https://llm2014.github.io/llm_benchmark/"
_WANGYUE_URL = "https://octathlon.wendystars.com/decathlon/"
_QUILLUX_URL = "https://llmpk.shuzhipic.top/"
_VALS_URL = "https://www.vals.ai/benchmarks"
_LIVEBENCH_URL = "https://livebench.ai/"
_ARENA_AGENT_URL = "https://arena.ai/leaderboard/agent"
_ARENA_WEBDEV_URL = "https://arena.ai/leaderboard/code"


class BenchmarkParseError(ValueError):
    """Raised when a source succeeds at HTTP level but changes its data shape."""


def _today() -> str:
    """Return the current UTC date in ISO format."""

    return datetime.now(UTC).date().isoformat()


def _date_prefix(value: object, fallback: str) -> str:
    """Extract an ISO date from an arbitrary timestamp-like value."""

    if not isinstance(value, str):
        return fallback
    match = re.match(r"(\d{4}-\d{2}-\d{2})", value.strip())
    return match.group(1) if match else fallback


def _clean_text(value: object) -> str:
    """Collapse HTML and source whitespace into a single trimmed string."""

    return " ".join(str(value or "").split())


def _optional_text(value: object) -> str | None:
    """Return cleaned text or ``None`` when the value is empty."""

    text = _clean_text(value)
    return text or None


def _parse_float(value: object) -> float | None:
    """Parse a numeric value while ignoring currency and percentage suffixes."""

    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None
    cleaned = value.replace("**", "").replace(",", "").replace("$", "").strip()
    match = re.search(r"-?\d+(?:\.\d+)?", cleaned)
    return float(match.group(0)) if match else None


def _parse_int(value: object) -> int | None:
    """Parse an integer value, accepting values such as ``"1.0"``."""

    parsed = _parse_float(value)
    return int(parsed) if parsed is not None and parsed.is_integer() else None


def _row_cells(row: Tag) -> list[str]:
    """Return cleaned cell text for a table row."""

    return [
        _clean_text(cell.get_text(" ", strip=True))
        for cell in row.find_all(["th", "td"])
    ]


def _require_entries(
    source_id: str,
    name: str,
    entries: list[BenchmarkEntry],
    *,
    url: str,
    observed_at: str,
    method: str = "",
) -> BenchmarkResult:
    """Build a successful result and reject a silently empty parsed leaderboard."""

    if not entries:
        raise BenchmarkParseError(f"{name} 页面或 JSON 中没有可解析的模型排名")
    ranked = [entry for entry in entries if entry.rank is not None]
    if all(1 <= entry.rank <= len(ranked) for entry in ranked):
        for entry in ranked:
            entry.total = len(ranked)
    return BenchmarkResult(
        source_id=source_id,
        name=name,
        status="ok",
        entries=entries,
        error=None,
        url=url,
        observed_at=observed_at,
        method=method,
    )


def parse_frontiercode(
    html: str,
    *,
    observed_at: str | None = None,
) -> BenchmarkResult:
    """Parse the server-rendered FrontierCode leaderboard table."""

    source_id = "frontiercode"
    name = "FrontierCode 2.0"
    date = observed_at or _today()
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table")
    if not isinstance(table, Tag):
        raise BenchmarkParseError("FrontierCode 页面未找到排名表格")

    entries: list[BenchmarkEntry] = []
    for row in table.find_all("tr"):
        cells = row.find_all("td")
        if len(cells) < 4:
            continue
        texts = _row_cells(row)
        rank = _parse_int(texts[0])
        if rank is None:
            continue
        model_cell = cells[1]
        spans = [
            _clean_text(span.get_text(" ", strip=True))
            for span in model_cell.find_all("span")
            if _clean_text(span.get_text(" ", strip=True))
        ]
        effort = spans[-1] if spans else None
        model_name = texts[1]
        if effort and model_name.endswith(effort):
            model_name = model_name[: -len(effort)].strip()
        if not model_name:
            raise BenchmarkParseError(f"FrontierCode 第 {rank} 名缺少模型名称")
        entries.append(
            BenchmarkEntry(
                source_id=source_id,
                name=name,
                rank=rank,
                total=None,
                score=_parse_float(texts[3]),
                model_name=model_name,
                vendor=None,
                harness=_optional_text(texts[2]),
                effort=effort,
                evidence_url=_FRONTIERCODE_URL,
                observed_at=date,
                raw={
                    "cells": texts,
                    "pass_rate": texts[4] if len(texts) > 4 else None,
                    "flag_rate": texts[5] if len(texts) > 5 else None,
                    "cost_per_rollout": texts[6] if len(texts) > 6 else None,
                    "output_tokens": texts[7] if len(texts) > 7 else None,
                },
            )
        )
    return _require_entries(
        source_id,
        name,
        entries,
        url=_FRONTIERCODE_URL,
        observed_at=date,
        method="HTML 表格",
    )


def _extract_terminal_leaderboard(html: str) -> dict[str, object]:
    """Decode the Terminal-Bench leaderboard object from Next.js flight data."""

    chunks = re.findall(r'self\.__next_f\.push\(\[1,"(.*?)"\]\)', html, re.DOTALL)
    if not chunks:
        raise BenchmarkParseError("Terminal-Bench 页面缺少 Next.js flight 数据")
    decoded_parts: list[str] = []
    for chunk in chunks:
        try:
            decoded_parts.append(cast(str, json.loads(f'"{chunk}"')))
        except json.JSONDecodeError as exc:
            raise BenchmarkParseError(
                "Terminal-Bench flight 数据字符串无法解码"
            ) from exc
    flight = "".join(decoded_parts)
    marker = '"leaderboard":'
    decoder = json.JSONDecoder()
    saw_marker = False
    search_from = 0
    while True:
        marker_index = flight.find(marker, search_from)
        if marker_index < 0:
            break
        saw_marker = True
        search_from = marker_index + len(marker)
        value_index = search_from
        while value_index < len(flight) and flight[value_index].isspace():
            value_index += 1
        if value_index >= len(flight) or flight[value_index] != "{":
            continue
        try:
            candidate, search_from = decoder.raw_decode(flight, value_index)
        except json.JSONDecodeError as exc:
            raise BenchmarkParseError(
                "Terminal-Bench leaderboard JSON 解析失败"
            ) from exc
        if isinstance(candidate, dict) and isinstance(candidate.get("rows"), list):
            return candidate
        if isinstance(candidate, dict):
            rows_marker = ',"rows":'
            rows_index = flight.find(rows_marker, search_from)
            if rows_index < 0:
                continue
            rows_start = rows_index + len(rows_marker)
            while rows_start < len(flight) and flight[rows_start].isspace():
                rows_start += 1
            try:
                rows, _ = decoder.raw_decode(flight, rows_start)
            except json.JSONDecodeError as exc:
                raise BenchmarkParseError(
                    "Terminal-Bench leaderboard rows JSON 解析失败"
                ) from exc
            if isinstance(rows, list):
                return {**candidate, "rows": rows}
    if saw_marker:
        raise BenchmarkParseError("Terminal-Bench leaderboard 字段不是包含 rows 的对象")
    raise BenchmarkParseError("Terminal-Bench flight 数据缺少 leaderboard 对象")


def _display_label(value: object) -> str | None:
    """Extract a label from a string or a display-object value."""

    if isinstance(value, str):
        return _optional_text(value)
    if isinstance(value, dict):
        for key in ("label", "name", "display_name", "title"):
            label = _optional_text(value.get(key))
            if label:
                return label
    return None


def parse_terminal_bench(
    html: str,
    *,
    observed_at: str | None = None,
) -> BenchmarkResult:
    """Parse Terminal-Bench 4.1 rows embedded in the Next.js homepage."""

    source_id = "terminal_bench"
    name = "Terminal-Bench 4.1"
    fallback_date = observed_at or _today()
    leaderboard = _extract_terminal_leaderboard(html)
    title = _optional_text(leaderboard.get("title")) or name
    rows = leaderboard.get("rows")
    if not isinstance(rows, list):
        raise BenchmarkParseError("Terminal-Bench leaderboard 缺少 rows 数组")
    date = _date_prefix(leaderboard.get("updated_at"), fallback_date)

    entries: list[BenchmarkEntry] = []
    for raw_row in rows:
        if not isinstance(raw_row, dict):
            continue
        metadata = raw_row.get("metadata")
        metrics = raw_row.get("metrics")
        if not isinstance(metadata, dict) or not isinstance(metrics, dict):
            continue
        model_name = _display_label(metadata.get("model_display"))
        rank = _parse_int(raw_row.get("rank"))
        if not model_name or rank is None:
            continue
        entries.append(
            BenchmarkEntry(
                source_id=source_id,
                name=title,
                rank=rank,
                total=None,
                score=_parse_float(metrics.get("accuracy")),
                model_name=model_name,
                vendor=_display_label(metadata.get("model_org")),
                harness=_display_label(metadata.get("agent_display")),
                effort=_optional_text(metadata.get("reasoning_effort")),
                evidence_url=_TERMINAL_BENCH_URL,
                observed_at=date,
                raw=raw_row,
            )
        )
    return _require_entries(
        source_id,
        title,
        entries,
        url=_TERMINAL_BENCH_URL,
        observed_at=date,
        method="内嵌榜单数据",
    )


def parse_bughunt(
    payload: object,
    *,
    observed_at: str | None = None,
) -> BenchmarkResult:
    """Rank each model's best current run by fixed bugs, preserving ties."""

    source_id = "bughunt"
    name = "Bug Hunt"
    if not isinstance(payload, dict):
        raise BenchmarkParseError("Bug Hunt 数据顶层不是 JSON 对象")
    meta = payload.get("meta")
    runs = payload.get("runs")
    if not isinstance(meta, dict) or not isinstance(runs, list):
        raise BenchmarkParseError("Bug Hunt JSON 缺少 meta 或 runs")
    title = _optional_text(meta.get("title")) or name
    date = _date_prefix(meta.get("updated"), observed_at or _today())

    best_runs: dict[str, BenchmarkEntry] = {}
    for raw_run in runs:
        if not isinstance(raw_run, dict) or raw_run.get("superseded"):
            continue
        model_name = _optional_text(raw_run.get("model"))
        score = _parse_float(raw_run.get("fixed"))
        if not model_name or score is None:
            continue
        previous = best_runs.get(model_name)
        if previous and previous.score is not None and previous.score >= score:
            continue
        best_runs[model_name] = BenchmarkEntry(
            source_id=source_id,
            name=title,
            rank=None,
            total=None,
            score=score,
            model_name=model_name,
            vendor=_optional_text(raw_run.get("vendor")),
            harness=_optional_text(raw_run.get("harness")),
            effort=_optional_text(raw_run.get("effort")),
            evidence_url=_BUGHUNT_URL,
            observed_at=date,
            raw=raw_run,
        )
    entries = sorted(best_runs.values(), key=lambda entry: -(entry.score or 0))
    for index, entry in enumerate(entries):
        if index and entry.score == entries[index - 1].score:
            entry.rank = entries[index - 1].rank
        else:
            entry.rank = index + 1
    return _require_entries(
        source_id,
        title,
        entries,
        url=_BUGHUNT_URL,
        observed_at=date,
        method="按各模型最佳修复数排序",
    )


def parse_aicodingdaily(
    html: str,
    *,
    observed_at: str | None = None,
) -> BenchmarkResult:
    """Parse ranked model rows from the AI Coding Daily leaderboard table."""

    source_id = "aicodingdaily"
    name = "AI Coding Daily"
    date = observed_at or _today()
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table")
    if not isinstance(table, Tag):
        raise BenchmarkParseError("AI Coding Daily 页面未找到排名表格")

    entries: list[BenchmarkEntry] = []
    for row in table.find_all("tr"):
        cells = _row_cells(row)
        if len(cells) < 3:
            continue
        if not re.fullmatch(r"\d+", cells[0]):
            continue
        rank = int(cells[0])
        raw_model = cells[1]
        model_match = re.fullmatch(r"(.*?)\s*\((?!\d{4}\))([^()]*)\)\s*", raw_model)
        model_name = model_match.group(1).strip() if model_match else raw_model
        effort = model_match.group(2).strip() if model_match else None
        if not model_name:
            raise BenchmarkParseError(f"AI Coding Daily 第 {rank} 名缺少模型名称")
        entries.append(
            BenchmarkEntry(
                source_id=source_id,
                name=name,
                rank=rank,
                total=None,
                score=_parse_float(cells[2]),
                model_name=model_name,
                vendor=None,
                harness=_optional_text(cells[6]) if len(cells) > 6 else None,
                effort=effort,
                evidence_url=_AI_CODING_DAILY_URL,
                observed_at=date,
                raw={
                    "cells": cells,
                    "cost_per_prompt": cells[3] if len(cells) > 3 else None,
                    "avg_time": cells[4] if len(cells) > 4 else None,
                    "video": cells[5] if len(cells) > 5 else None,
                    "project_scores": cells[7:] if len(cells) > 7 else [],
                },
            )
        )
    return _require_entries(
        source_id,
        name,
        entries,
        url=_AI_CODING_DAILY_URL,
        observed_at=date,
        method="HTML 表格",
    )


def parse_modeldial(
    payload: object,
    *,
    observed_at: str | None = None,
) -> BenchmarkResult:
    """Parse ModelDial snapshot entries and derive their score ranks."""

    source_id = "modeldial"
    name = "ModelDial"
    if not isinstance(payload, dict):
        raise BenchmarkParseError("ModelDial 数据顶层不是 JSON 对象")
    snapshot = payload.get("snapshot")
    if not isinstance(snapshot, dict):
        raise BenchmarkParseError("ModelDial JSON 缺少 snapshot 对象")
    raw_entries = snapshot.get("entries")
    if not isinstance(raw_entries, list):
        raise BenchmarkParseError("ModelDial snapshot 缺少 entries 数组")
    display_names = payload.get("displayNames")
    names = display_names if isinstance(display_names, dict) else {}
    date = _date_prefix(snapshot.get("published_at"), observed_at or _today())

    candidates: list[tuple[float, int, dict[str, object]]] = []
    for index, raw_entry in enumerate(raw_entries):
        if not isinstance(raw_entry, dict):
            continue
        score = _parse_float(raw_entry.get("overall_score"))
        candidates.append(
            (score if score is not None else float("-inf"), index, raw_entry)
        )
    candidates.sort(key=lambda item: (-item[0], item[1]))

    entries: list[BenchmarkEntry] = []
    ranked_count = 0
    current_rank = 0
    previous_score = None
    for score, _, raw_entry in candidates:
        model_id = _optional_text(raw_entry.get("model_id"))
        if not model_id:
            continue
        display_name = _display_label(names.get(model_id)) or model_id
        has_score = score != float("-inf")
        if has_score:
            ranked_count += 1
            if score != previous_score:
                current_rank = ranked_count
                previous_score = score
        entries.append(
            BenchmarkEntry(
                source_id=source_id,
                name=name,
                rank=current_rank if has_score else None,
                total=None,
                score=_parse_float(raw_entry.get("overall_score")),
                model_name=display_name,
                vendor=None,
                harness=_optional_text(raw_entry.get("connection_id")),
                effort=_optional_text(raw_entry.get("reasoning_effort")),
                evidence_url=_MODELDIAL_URL,
                observed_at=date,
                raw=raw_entry,
            )
        )
    return _require_entries(
        source_id,
        name,
        entries,
        url=_MODELDIAL_URL,
        observed_at=date,
        method="公开 JSON",
    )


def parse_epoch_eci(data: bytes, *, observed_at: str | None = None) -> BenchmarkResult:
    """从 Epoch AI 官方数据包读取模型综合能力指数。

    Args:
        data: 官方 ZIP 数据包。
        observed_at: 抓取日期，默认使用 UTC 当天。

    Returns:
        按 ECI 降序排列的模型榜单。

    Raises:
        BenchmarkParseError: 数据包损坏、表结构变化或没有有效成绩。
    """
    date = observed_at or _today()
    candidates: list[tuple[float, str, dict]] = []
    try:
        # 只读取综合指数表，避免解压其他评测和大体积的抽样数据。
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if archive.getinfo(_EPOCH_CSV).file_size > 5_000_000:
                raise BenchmarkParseError("Epoch AI ECI 表超过 5 MB")
            content = archive.read(_EPOCH_CSV).decode("utf-8-sig")
        rows = csv.DictReader(io.StringIO(content), strict=True)
        fields = set(rows.fieldnames or [])
        if "eci" not in fields or not fields.intersection({"Model", "Display name"}):
            raise BenchmarkParseError("Epoch AI ECI 表缺少模型名或 eci 列")
        for row in rows:
            model = _clean_text(row.get("Display name")) or _clean_text(row.get("Model"))
            try:
                score = float(row.get("eci") or "")
            except ValueError:
                continue
            if model and math.isfinite(score):
                candidates.append((score, model, row))
    except (zipfile.BadZipFile, KeyError, RuntimeError, EOFError, zlib.error,
            UnicodeDecodeError, csv.Error) as exc:
        raise BenchmarkParseError(f"无法读取 Epoch AI {_EPOCH_CSV}：{exc}") from exc

    # 官方 CSV 提供指数值，按未取整的分数计算并列名次。
    candidates.sort(key=lambda item: item[0], reverse=True)
    entries: list[BenchmarkEntry] = []
    rank = 0
    for position, (score, model, row) in enumerate(candidates, 1):
        if not entries or entries[-1].score != score:
            rank = position
        entries.append(BenchmarkEntry(
            source_id="epoch_eci",
            name=_EPOCH_NAME,
            model_name=model,
            vendor=_optional_text(row.get("Organization")),
            rank=rank,
            total=None,
            score=score,
            evidence_url="https://epoch.ai/eci",
            observed_at=date,
            raw=row,
        ))
    return _require_entries(
        "epoch_eci", _EPOCH_NAME, entries, url=_EPOCH_URL, observed_at=date,
        method="Epoch AI 官方 CSV，按综合能力指数 ECI 降序排名，同分并列",
    )


def _unavailable(
    source_id: str, name: str, url: str, reason: str, date: str
) -> BenchmarkResult:
    """Create an explicit unavailable result for a source without a stable parser."""

    return BenchmarkResult(
        source_id=source_id,
        name=name,
        status="unavailable",
        entries=[],
        error=reason,
        url=url,
        observed_at=date,
    )


class BenchmarkFetcher:
    """Fetch all configured public leaderboards and normalize their results."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient | None = None,
        timeout: float = 45.0,
    ) -> None:
        """Store a reusable HTTP client or create an owned one on first use."""

        self._client = client
        self._owns_client = client is None
        self._timeout = timeout

    async def aclose(self) -> None:
        """Close the HTTP client when it is owned by this fetcher."""

        if not self._owns_client or self._client is None:
            return
        await self._client.aclose()
        self._client = None

    def _http_client(self) -> httpx.AsyncClient:
        """Return the configured async client, creating an owned one lazily."""

        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self._timeout,
                follow_redirects=True,
                headers={"User-Agent": _USER_AGENT},
            )
        return self._client

    async def fetch_all(self) -> list[BenchmarkResult]:
        """Fetch every stable source concurrently and return unavailable markers.

        Returns:
            One result per source. A network or parser error for one source does
            not prevent the other sources from returning their entries.
        """

        date = _today()
        tasks = [
            self._fetch_frontiercode(date),
            self._fetch_terminal_bench(date),
            self._fetch_bughunt(date),
            self._fetch_aicodingdaily(date),
            self._fetch_modeldial(date),
            self._fetch_epoch_eci(date),
            self._fetch_wangyue(date),
            self._fetch_quillux(date),
            self._fetch_nao(date),
        ]
        stable = await asyncio.gather(*tasks)
        return [
            *stable,
            _unavailable(
                "vals_coding",
                "Vals Coding",
                _VALS_URL,
                "Vals 榜单未提供当前版本可稳定验证的公开数据接口",
                date,
            ),
            _unavailable(
                "livebench_coding",
                "LiveBench Coding",
                _LIVEBENCH_URL,
                "LiveBench 页面为客户端渲染，当前版本未配置稳定解析器",
                date,
            ),
            _unavailable(
                "arena_agent_coding",
                "Arena Agent Coding",
                _ARENA_AGENT_URL,
                "Arena Agent 榜单受访问风控保护，当前版本未绕过限制",
                date,
            ),
            _unavailable(
                "arena_webdev",
                "Arena WebDev",
                _ARENA_WEBDEV_URL,
                "Arena WebDev 榜单受访问风控保护，当前版本未绕过限制",
                date,
            ),
        ]

    async def _get(
        self, url: str, headers: dict[str, str] | None = None
    ) -> httpx.Response:
        """Issue one GET request with configured browser defaults."""

        client = self._http_client()
        request_headers = {"Accept": "*/*"}
        if headers:
            request_headers.update(headers)
        response = await client.get(url, headers=request_headers)
        response.raise_for_status()
        return response

    async def _fetch_frontiercode(self, date: str) -> BenchmarkResult:
        """Fetch and parse FrontierCode, converting failures to result status."""

        try:
            response = await self._get(_FRONTIERCODE_URL, {"Accept": "text/html"})
            return parse_frontiercode(response.text, observed_at=date)
        except (httpx.HTTPError, BenchmarkParseError) as exc:
            return self._error(
                "frontiercode",
                "FrontierCode 2.0",
                _FRONTIERCODE_URL,
                date,
                exc,
            )

    async def _fetch_terminal_bench(self, date: str) -> BenchmarkResult:
        """Fetch and parse Terminal-Bench, converting failures to result status."""

        try:
            response = await self._get(_TERMINAL_BENCH_URL, {"Accept": "text/html"})
            return parse_terminal_bench(response.text, observed_at=date)
        except (httpx.HTTPError, BenchmarkParseError) as exc:
            return self._error(
                "terminal_bench",
                "Terminal-Bench 4.1",
                _TERMINAL_BENCH_URL,
                date,
                exc,
            )

    async def _fetch_bughunt(self, date: str) -> BenchmarkResult:
        """Fetch and parse Bug Hunt, converting failures to result status."""

        try:
            response = await self._get(
                _BUGHUNT_URL,
                {
                    "Accept": "application/json",
                    "Referer": "https://bughunt.productcompass.pm/",
                },
            )
            return parse_bughunt(response.json(), observed_at=date)
        except (httpx.HTTPError, BenchmarkParseError, ValueError) as exc:
            return self._error("bughunt", "Bug Hunt", _BUGHUNT_URL, date, exc)

    async def _fetch_aicodingdaily(self, date: str) -> BenchmarkResult:
        """Fetch and parse AI Coding Daily, converting failures to result status."""

        try:
            response = await self._get(_AI_CODING_DAILY_URL, {"Accept": "text/html"})
            return parse_aicodingdaily(response.text, observed_at=date)
        except (httpx.HTTPError, BenchmarkParseError) as exc:
            return self._error(
                "aicodingdaily",
                "AI Coding Daily",
                _AI_CODING_DAILY_URL,
                date,
                exc,
            )

    async def _fetch_epoch_eci(self, date: str) -> BenchmarkResult:
        """抓取 Epoch AI 官方数据包，并将失败原因保留在该来源中。

        Args:
            date: 本次抓取日期。

        Returns:
            ECI 榜单或独立的错误结果。
        """
        try:
            response = await self._get(_EPOCH_DATA_URL)
            return parse_epoch_eci(response.content, observed_at=date)
        except (httpx.HTTPError, BenchmarkParseError) as exc:
            return self._error("epoch_eci", _EPOCH_NAME, _EPOCH_URL, date, exc)

    async def _fetch_modeldial(self, date: str) -> BenchmarkResult:
        """Fetch and parse ModelDial, converting failures to result status."""

        try:
            response = await self._get(_MODELDIAL_URL, {"Accept": "application/json"})
            return parse_modeldial(response.json(), observed_at=date)
        except (httpx.HTTPError, BenchmarkParseError, ValueError) as exc:
            return self._error("modeldial", "ModelDial", _MODELDIAL_URL, date, exc)

    async def _fetch_nao(self, date: str) -> BenchmarkResult:
        """按致知的清单选择最新 Agentic 月榜，保留原始任务等级。"""
        board = BenchmarkResult("nao_agentic", "NAO Agentic", "ok", url=_NAO_URL)
        try:
            manifest = (await self._get(_NAO_URL + "data/datasets.json")).json()
            monthly = [
                d
                for d in manifest["datasets"]
                if d.get("category") == "code_v3"
                and d.get("tableIndex") == 0
                and re.fullmatch(r"\d{4}-(?:0[1-9]|1[0-2])", d["reportDate"])
            ]
            if not monthly:
                raise BenchmarkParseError("未找到 Agentic 月榜")
            latest = max(monthly, key=lambda d: d["reportDate"])
            month, path = latest["reportDate"], latest["csv"]
            # 发布月份和文件名不一定一致，仅允许清单指向本站的 Agentic CSV。
            if not re.fullmatch(r"data/code_v3/[\w-]+\.csv", path):
                raise BenchmarkParseError("Agentic 数据路径异常")
            board.url = f"{_NAO_URL}#category=code_v3&dataset=code_v3%7C{month}%7C0"
            board.method = "致知月榜 CSV"
            board.observed_at = month
            response = await self._get(_NAO_URL + path)
            rows = csv.DictReader(
                io.StringIO(response.content.decode("utf-8-sig")), strict=True
            )
            tasks = [
                key for key in rows.fieldnames or [] if re.search(r"\([A-Z]\)$", key)
            ]
            if not tasks or "Model" not in (rows.fieldnames or []):
                raise BenchmarkParseError("缺少型号或任务列")
            for row in rows:
                name = _clean_text(row["Model"])
                values = [
                    f"{key} {row[key].strip()}"
                    for key in tasks
                    if row.get(key) and row[key].strip()
                ]
                if not name or not values:
                    continue
                effort = re.search(r"\s*\(([^()]+)\)$", name)
                # 数字是单项扣分点，不能把它或 CSV 行号当作总排名。
                board.entries.append(
                    BenchmarkEntry(
                        board.source_id,
                        board.name,
                        None,
                        None,
                        None,
                        name[: effort.start()] if effort else name,
                        harness=_optional_text(row.get("Scaffold")),
                        effort=effort.group(1) if effort else None,
                        raw={"tasks": "；".join(values)},
                    )
                )
            if not board.entries:
                raise BenchmarkParseError("Agentic 月榜为空")
            return board
        except (
            httpx.HTTPError,
            csv.Error,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
        ) as exc:
            return self._error(board.source_id, board.name, board.url, date, exc)

    async def _fetch_wangyue(self, date: str) -> BenchmarkResult:
        """生成报告时读取望月十项，单站故障仅影响本榜单。"""
        board = BenchmarkResult("wangyue_top10", "望月十项", "ok", url=_WANGYUE_URL)
        try:
            model_response, scores = await asyncio.gather(
                self._get(_WANGYUE_URL + "data/models.json"),
                self._get(_WANGYUE_URL + "data/scores.json"),
            )
            models = model_response.json()
            data = scores.json()
            by_id = {m["id"]: m for m in models}

            board.method = "十项全能 JSON"
            board.observed_at = _date_prefix(data.get("updated"), date)
            for rank, key in enumerate(data["order"], 1):
                model = by_id[key]
                board.entries.append(
                    BenchmarkEntry(
                        board.source_id,
                        board.name,
                        rank,
                        len(data["order"]),
                        float(data["scores"][key]["total"]),
                        model["name"],
                        model.get("vendor"),
                        model.get("agent"),
                        model.get("effort"),
                    )
                )

            if not board.entries:
                raise BenchmarkParseError("榜单为空")
            return board
        except (
            httpx.HTTPError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            OverflowError,
        ) as exc:
            return self._error(board.source_id, board.name, board.url, date, exc)

    async def _fetch_quillux(self, date: str) -> BenchmarkResult:
        """读取 Quillux Debug，按新到旧保留独立榜单。

        Args:
            date: 接口未提供更新时间时使用的日期。

        Returns:
            附带历史版本的最新榜单或抓取错误。
        """
        board = BenchmarkResult(
            "quillux_debug", "Quillux Debug", "ok", url=_QUILLUX_URL
        )
        try:
            data = (await self._get(_QUILLUX_URL + "api/models")).json()
            # 试题随版本变化，不跨版本选最高分。
            versions = sorted(
                (v["id"] for v in data["versions"] if v["count"]),
                key=lambda v: tuple(map(int, v.lstrip("v").split("."))),
                reverse=True,
            )
            board.observed_at = _date_prefix(data.get("updated_at"), date)
            boards = []
            for version in versions:
                rows = [
                    m for m in data["models"]
                    if m["board_version"] == version and m.get("rank")
                ]
                if not rows:
                    continue
                entries = [
                    BenchmarkEntry(
                        board.source_id,
                        board.name,
                        int(row["rank"]),
                        len(rows),
                        float(row["final_score"]),
                        row["name"],
                        row.get("provider"),
                        row.get("harness"),
                        row.get("effort"),
                    )
                    for row in rows
                ]
                boards.append(BenchmarkResult(
                    board.source_id, board.name, "ok", entries, url=board.url,
                    observed_at=board.observed_at, method=f"Debug {version} JSON",
                ))
            if not boards:
                raise BenchmarkParseError("榜单为空")
            boards[0].previous_versions = boards[1:]
            return boards[0]
        except (
            httpx.HTTPError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            OverflowError,
        ) as exc:
            return self._error(board.source_id, board.name, board.url, date, exc)

    @staticmethod
    def _error(
        source_id: str,
        name: str,
        url: str,
        date: str,
        exc: Exception,
    ) -> BenchmarkResult:
        """Convert an HTTP or parse exception into a diagnostic result."""

        detail = _clean_text(exc) or exc.__class__.__name__
        return BenchmarkResult(
            source_id=source_id,
            name=name,
            status="error",
            entries=[],
            error=f"{exc.__class__.__name__}: {detail}",
            url=url,
            observed_at=date,
        )
