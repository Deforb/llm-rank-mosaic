"""Offline parser and fetcher tests for public benchmark sources."""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.reporting import run_report
from app.benchmarks import (
    BenchmarkFetcher,
    BenchmarkParseError,
    parse_aicodingdaily,
    parse_bughunt,
    parse_epoch_eci,
    parse_frontiercode,
    parse_modeldial,
    parse_terminal_bench,
)


def _epoch_zip(content: str) -> bytes:
    """构造仅包含 ECI 表的离线数据包。

    Args:
        content: 模拟的 CSV 内容。

    Returns:
        压缩后的官方目录结构样本。
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("epoch_capabilities_index/eci_scores.csv", content)
    return buffer.getvalue()


def test_epoch_eci_ranks_unrounded_scores_and_ignores_invalid_rows() -> None:
    """验证原始分数并列、模型名回退和有效参评总数。"""
    data = _epoch_zip(
        "\ufeffModel,Display name,eci,Organization,date\n"
        "A,,174.66,X,2026-01-01\nB,B Max,174.7,Y,2026-01-02\n"
        "C,,174.70,Z,\nD,,NaN,,\nE,,N/A,,\nF,,inf,,\n,,180,,\n"
    )
    result = parse_epoch_eci(data, observed_at="2026-12-24")
    assert [(e.model_name, e.score, e.rank, e.total) for e in result.entries] == [
        ("B Max", 174.7, 1, 3), ("C", 174.7, 1, 3), ("A", 174.66, 3, 3)
    ]
    assert result.entries[0].vendor == "Y"
    assert result.entries[0].observed_at == "2026-12-24"


@pytest.mark.parametrize(
    "data", [b"bad zip", _epoch_zip("Model,score\nA,1"), _epoch_zip("Model,eci\nA,")]
)
def test_epoch_eci_rejects_invalid_data(data: bytes) -> None:
    """确保无效数据包和空榜显式报错。

    Args:
        data: 异常数据样本。
    """
    with pytest.raises(BenchmarkParseError, match="Epoch AI"):
        parse_epoch_eci(data)


def _frontiercode_html() -> str:
    """Return a compact fixture matching FrontierCode's server HTML."""

    return """
    <html><body><table>
      <thead><tr>
        <th>#</th><th>Model</th><th>Harness</th><th>Score</th>
        <th>Pass rate</th><th>Flag rate</th><th>Cost / rollout</th>
        <th>Output tokens</th>
      </tr></thead>
      <tbody>
        <tr>
          <td>1</td>
          <td><span>Fable 5.2</span><span>xhigh</span></td>
          <td>Claude Code</td><td>50.2%</td><td>54.7%</td>
          <td>0.0%</td><td>$17.73</td><td>156.0k</td>
        </tr>
        <tr>
          <td>2</td>
          <td><span>GPT-6.2 Astra</span><span>max</span></td>
          <td>Codex</td><td>44.2%</td><td>48.2%</td>
          <td>0.0%</td><td>$5.97</td><td>46.0k</td>
        </tr>
      </tbody>
    </table></body></html>
    """


def _terminal_bench_html() -> str:
    """Return Flight-encoded HTML containing a Terminal-Bench leaderboard."""

    leaderboard = {
        "title": "Terminal-Bench 4.1",
        "rows": [
            {
                "rank": 1,
                "metadata": {
                    "model_display": {
                        "label": "Copilot Fusion",
                        "url": "https://example.com",
                    },
                    "agent_display": {
                        "label": "GitHub Copilot",
                        "url": "https://example.com",
                    },
                    "model_org": {"label": "GitHub", "url": "https://example.com"},
                    "reasoning_effort": "max",
                },
                "metrics": {
                    "accuracy": 71.21,
                    "display_accuracy": "**71.2%** ± 2.9%",
                    "total_cost_usd": 1987.33,
                },
            },
            {
                "rank": 2,
                "metadata": {
                    "model_display": {"label": "GPT-6.3 Astra"},
                    "agent_display": {"label": "Codex"},
                    "model_org": {"label": "OpenAI"},
                    "reasoning_effort": "xhigh",
                },
                "metrics": {"accuracy": 68.18},
            },
        ],
    }
    metadata = {key: value for key, value in leaderboard.items() if key != "rows"}
    flight = (
        '22:{"leaderboard":["$","$L3f",null,{}]}\n'
        f"27:{json.dumps({'leaderboard': metadata}, ensure_ascii=False)}"
        f',"rows":{json.dumps(leaderboard["rows"], ensure_ascii=False)}}}'
    )
    encoded = json.dumps(flight, ensure_ascii=False)[1:-1]
    return (
        "<html><body>"
        f'<script>self.__next_f.push([1,"{encoded}"])</script>'
        "<table><tbody><tr><td>loading</td></tr></tbody></table>"
        "</body></html>"
    )


def _bughunt_payload() -> dict[str, object]:
    """Return two normalized Bug Hunt runs."""

    return {
        "meta": {
            "title": "Bug Hunt Bench",
            "updated": "2026-12-21",
            "planted_total": 105,
        },
        "runs": [
            {
                "group_rank": 1,
                "model": "GPT-6.3 Astra",
                "vendor": "OpenAI",
                "harness": "Codex CLI",
                "effort": "max",
                "fixed": 64.7,
            },
            {
                "group_rank": 2,
                "model": "Opus 5.5",
                "vendor": "Anthropic",
                "harness": "Claude Code",
                "effort": "max",
                "fixed": 60.1,
            },
        ],
    }


def _aicodingdaily_html() -> str:
    """Return a table with double headers, a progress row, and ranked rows."""

    return """
    <html><body><table>
      <thead>
        <tr><th rowspan="2">#</th><th rowspan="2">Model</th><th>Total points</th></tr>
        <tr><th>Laravel</th></tr>
      </thead>
      <tbody>
        <tr><td>—</td><td>Gemini 4 Helium New</td><td>Benchmark in progress</td></tr>
        <tr>
          <td>1</td><td>Fable 5.2 (Medium)</td><td>89.43</td>
          <td>$1.40</td><td>02:47</td><td></td>
          <td>2 weeks ago Claude Code</td><td>9.57</td><td>9.75</td>
          <td>19.04</td><td>17.8</td><td>13.52</td><td>19.75</td><td>0</td>
        </tr>
        <tr>
          <td>2</td><td>GPT-6.3-Astra (High)</td><td>89.18</td>
          <td>$0.79</td><td>04:30</td><td></td>
          <td>1 week ago Codex CLI</td><td>9.64</td><td>9.92</td>
          <td>16.08</td><td>18.5</td><td>15.04</td><td>20</td><td>0</td>
        </tr>
      </tbody>
    </table></body></html>
    """


def _modeldial_payload() -> dict[str, object]:
    """Return an unsorted ModelDial snapshot with a display-name mapping."""

    return {
        "displayNames": {
            "gpt-6-astra": "GPT-6 Astra",
            "claude-fable-5-1": "Claude Fable 5.1",
        },
        "snapshot": {
            "published_at": "2026-12-21T08:00:00Z",
            "entries": [
                {
                    "model_id": "claude-fable-5-1",
                    "connection_id": "Claude",
                    "reasoning_effort": "max",
                    "overall_score": 72.5,
                },
                {
                    "model_id": "gpt-6-astra",
                    "connection_id": "cloudflare-reference",
                    "reasoning_effort": "max",
                    "overall_score": 81.25,
                },
            ],
        },
    }


def test_parse_frontiercode_extracts_effort_and_metrics() -> None:
    """FrontierCode parsing retains model effort and auxiliary columns."""

    result = parse_frontiercode(_frontiercode_html(), observed_at="2026-12-21")

    assert result.status == "ok"
    assert result.entries[0].model_name == "Fable 5.2"
    assert result.entries[0].effort == "xhigh"
    assert result.entries[0].harness == "Claude Code"
    assert result.entries[0].score == 50.2
    assert result.entries[0].raw["cost_per_rollout"] == "$17.73"


async def test_quillux_selects_latest_board_with_target() -> None:
    """报告回退到包含目标的最近一版，保留该版的排名和分母。"""
    rows = [
        {"board_version": "v2.5", "name": f"Peer {i}", "rank": i, "final_score": 90 - i}
        for i in range(1, 21)
    ]
    rows.extend([
        {"board_version": "v2.5", "name": "Step5", "rank": 21, "final_score": 44.05},
        {"board_version": "v3", "name": "Peer 1", "rank": 1, "final_score": 30},
    ])
    data = {"versions": [{"id": "v2.5", "count": 21}, {"id": "v3", "count": 1}], "models": rows}
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=data))
    async with httpx.AsyncClient(transport=transport) as client:
        board = await BenchmarkFetcher(client=client)._fetch_quillux("2026-12-23")

    source = (await run_report("Step 5", [], [board], None, None)).sources[0]
    assert source.status == "success", source.summary
    assert (source.rank, source.total, source.metadata["score"]) == (21, 21, 44.05)
    assert "Debug v2.5" in source.summary
    latest = (await run_report("Peer 1", [], [board], None, None)).sources[0]
    assert latest.total == 1 and latest.metadata["score"] == 30


def test_parse_terminal_bench_decodes_flight_payload() -> None:
    """Terminal-Bench parsing ignores skeleton markup and decodes actual rows."""

    result = parse_terminal_bench(_terminal_bench_html(), observed_at="2026-12-21")

    assert result.name == "Terminal-Bench 4.1"
    assert len(result.entries) == 2
    assert result.entries[0].total == 2
    assert result.entries[0].model_name == "Copilot Fusion"
    assert result.entries[0].vendor == "GitHub"
    assert result.entries[0].harness == "GitHub Copilot"
    assert result.entries[0].score == 71.21
    assert result.entries[0].evidence_url == "https://www.tbench.ai/"


def test_parse_bughunt_keeps_run_configuration_context() -> None:
    """Bug Hunt parsing preserves harness and effort for each raw run."""

    result = parse_bughunt(_bughunt_payload(), observed_at="2026-12-21")

    assert result.status == "ok"
    assert result.entries[0].total == 2
    assert result.entries[0].score == 64.7
    assert result.entries[0].harness == "Codex CLI"
    assert result.entries[0].effort == "max"
    assert result.observed_at == "2026-12-21"


def test_bughunt_uses_best_current_fixed_score_per_model() -> None:
    """Group codes and planted bug counts cannot serve as model rankings."""

    payload = _bughunt_payload()
    payload["runs"] = [
        {"model": "A", "group_rank": 200, "fixed": 24},
        {"model": "A", "group_rank": 0, "fixed": 49},
        {"model": "B", "group_rank": 104, "fixed": 50},
        {"model": "C", "group_rank": 12, "fixed": 60, "superseded": "old"},
        {"model": "D", "group_rank": 2, "fixed": 49},
    ]
    entries = parse_bughunt(payload).entries
    assert [(entry.model_name, entry.rank, entry.total) for entry in entries] == [
        ("B", 1, 3),
        ("A", 2, 3),
        ("D", 2, 3),
    ]


def test_parse_aicodingdaily_skips_progress_and_splits_effort() -> None:
    """AI Coding Daily parsing filters non-ranked rows and splits parentheses."""

    result = parse_aicodingdaily(_aicodingdaily_html(), observed_at="2026-12-21")

    assert len(result.entries) == 2
    assert result.entries[0].model_name == "Fable 5.2"
    assert result.entries[0].effort == "Medium"
    assert result.entries[0].score == 89.43
    assert result.entries[0].total == 2
    assert result.entries[0].raw["project_scores"][0] == "9.57"


def test_modeldial_equal_scores_do_not_create_a_false_win() -> None:
    """Equal scores share a rank regardless of snapshot order."""

    payload = _modeldial_payload()
    payload["snapshot"]["entries"].append(
        {"model_id": "another", "overall_score": 81.25}
    )
    assert [entry.rank for entry in parse_modeldial(payload).entries] == [1, 1, 3]


def test_parse_modeldial_ranks_snapshot_and_maps_names() -> None:
    """ModelDial entries are rank-sorted by overall score and name-mapped."""

    result = parse_modeldial(_modeldial_payload(), observed_at="2026-12-21")

    assert [entry.model_name for entry in result.entries] == [
        "GPT-6 Astra",
        "Claude Fable 5.1",
    ]
    assert [entry.rank for entry in result.entries] == [1, 2]
    assert result.entries[0].total == 2
    assert result.entries[0].harness == "cloudflare-reference"
    assert result.observed_at == "2026-12-21"


@pytest.mark.parametrize(
    ("parser", "payload", "message"),
    [
        (parse_frontiercode, "<html><body>no table</body></html>", "排名表格"),
        (parse_terminal_bench, "<html></html>", "flight"),
        (parse_bughunt, {"meta": {}}, "meta 或 runs"),
        (parse_aicodingdaily, "<table><tr><td>1</td></tr></table>", "模型排名"),
        (parse_modeldial, {"snapshot": {"entries": []}}, "没有可解析"),
    ],
)
def test_parser_errors_are_diagnostic(
    parser: object,
    payload: object,
    message: str,
) -> None:
    """Malformed or changed sources raise human-readable parse errors."""

    with pytest.raises(BenchmarkParseError, match=message):
        parser(payload)  # type: ignore[operator]


@pytest.mark.asyncio
async def test_fetch_all_uses_transport_and_marks_unstable_sources() -> None:
    """The full fetcher returns eight stable sources and four unavailable ones."""

    score = 80

    def handler(request: httpx.Request) -> httpx.Response:
        """Serve local fixtures for every requested source."""
        path = request.url.path
        if path == "/llm_benchmark/data/datasets.json":
            return httpx.Response(
                200,
                json={
                    "datasets": [
                        {"category": "logic", "reportDate": "2027-01", "tableIndex": 0},
                        {
                            "category": "code_v3",
                            "reportDate": "2026-12",
                            "tableIndex": 0,
                            "csv": "data/code_v3/current.csv",
                        },
                        {
                            "category": "code_v3",
                            "reportDate": "2026-11",
                            "tableIndex": 0,
                            "csv": "data/code_v3/previous.csv",
                        },
                        {
                            "category": "code_v3",
                            "reportDate": "2026-12",
                            "tableIndex": 1,
                        },
                    ]
                },
            )
        if path == "/data/benchmark_data.zip":
            return httpx.Response(200, content=_epoch_zip(f"Model,eci\nM,{score}"))
        if path == "/llm_benchmark/data/code_v3/current.csv":
            return httpx.Response(
                200,
                text="\ufeffModel,Debug(O),Layout(P),Scaffold,Think\nMiniMax-M4(max),22/C,Pending,MiniMax Code,1",
            )
        if path.endswith("/models.json"):
            return httpx.Response(200, json=[{"id": "m", "name": "M"}])
        if path.endswith("/scores.json"):
            return httpx.Response(
                200,
                json={
                    "updated": "2026-12-22",
                    "order": ["m"],
                    "scores": {"m": {"total": score}},
                },
            )
        if path == "/api/models":
            return httpx.Response(
                200,
                json={
                    "versions": [{"id": "v3", "count": 1}, {"id": "v2.5", "count": 1}],
                    "models": [
                        {
                            "name": "A",
                            "rank": 1,
                            "board_version": "v2.5",
                            "final_score": 95,
                        },
                        {
                            "name": "B",
                            "rank": 1,
                            "board_version": "v3",
                            "final_score": score - 10,
                        },
                    ],
                },
            )

        routes: dict[str, httpx.Response] = {
            "cognition.com": httpx.Response(200, text=_frontiercode_html()),
            "www.tbench.ai": httpx.Response(200, text=_terminal_bench_html()),
            "bughunt.productcompass.pm": httpx.Response(
                200,
                json=_bughunt_payload(),
            ),
            "aicodingdaily.com": httpx.Response(200, text=_aicodingdaily_html()),
            "modeldial.com": httpx.Response(200, json=_modeldial_payload()),
        }
        response = routes.get(request.url.host)
        if response is None:
            return httpx.Response(404)
        return response

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    fetcher = BenchmarkFetcher(client=client)
    try:
        results = await fetcher.fetch_all()
        score = 88
        refreshed = {b.source_id: b for b in await fetcher.fetch_all()}
    finally:
        await fetcher.aclose()
        await client.aclose()

    by_source = {result.source_id: result for result in results}
    assert len(results) == 13
    assert by_source["epoch_eci"].entries[0].score == 80
    assert refreshed["epoch_eci"].entries[0].score == 88
    nao = by_source["nao_agentic"]
    assert nao.observed_at == "2026-12" and "code_v3%7C2026-12%7C0" in nao.url
    (entry,) = nao.entries
    assert (entry.model_name, entry.effort, entry.harness) == (
        "MiniMax-M4",
        "max",
        "MiniMax Code",
    )
    assert entry.score is None and entry.rank is None
    assert entry.raw["tasks"] == "Debug(O) 22/C；Layout(P) Pending"
    assert refreshed["nao_agentic"].entries[0].raw == entry.raw
    assert by_source["wangyue_top10"].entries[0].score == 80
    assert [
        (e.model_name, e.total, e.score) for e in by_source["quillux_debug"].entries
    ] == [("B", 1, 70)]
    assert refreshed["wangyue_top10"].entries[0].score == 88
    assert refreshed["quillux_debug"].entries[0].score == 78
    assert all(
        by_source[source_id].status == "ok"
        for source_id in (
            "frontiercode",
            "terminal_bench",
            "bughunt",
            "aicodingdaily",
            "modeldial",
            "wangyue_top10",
            "quillux_debug",
            "nao_agentic",
        )
    )
    assert all(
        by_source[source_id].status == "unavailable"
        for source_id in (
            "vals_coding",
            "livebench_coding",
            "arena_agent_coding",
            "arena_webdev",
        )
    )


@pytest.mark.asyncio
async def test_fetch_all_isolates_http_errors() -> None:
    """One failed source produces a diagnostic error without masking others."""

    def handler(request: httpx.Request) -> httpx.Response:
        """Fail Bug Hunt and serve valid fixtures for the other four sources."""

        if request.url.host == "llmpk.shuzhipic.top":
            return httpx.Response(200, json={"versions": []})
        if request.url.host == "bughunt.productcompass.pm":
            return httpx.Response(503, text="service unavailable")
        html_routes = {
            "cognition.com": _frontiercode_html(),
            "www.tbench.ai": _terminal_bench_html(),
            "aicodingdaily.com": _aicodingdaily_html(),
        }
        if request.url.host in html_routes:
            return httpx.Response(200, text=html_routes[request.url.host])
        if request.url.host == "modeldial.com":
            return httpx.Response(200, json=_modeldial_payload())
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    fetcher = BenchmarkFetcher(client=client)
    try:
        results = await fetcher.fetch_all()
    finally:
        await fetcher.aclose()
        await client.aclose()

    failed = next(result for result in results if result.source_id == "bughunt")
    assert failed.status == "error"
    assert failed.entries == []
    assert failed.error is not None
    assert "HTTPStatusError" in failed.error
    assert "503" in failed.error
    assert {b.source_id for b in results if b.status == "error"} == {
        "epoch_eci",
        "bughunt",
        "quillux_debug",
        "wangyue_top10",
        "nao_agentic",
    }
    assert sum(result.status == "ok" for result in results) == 4


def test_parse_terminal_bench_rejects_bad_flight_encoding() -> None:
    """Invalid flight string escaping is reported instead of silently ignored."""

    bad_html = '<script>self.__next_f.push([1,"invalid\\q"])</script>'

    with pytest.raises(BenchmarkParseError, match="无法解码"):
        parse_terminal_bench(bad_html)
