# llm-rank-mosaic

单个排行榜给不出大模型的全貌，把不同口径的分数强行平均也只会制造假象。**llm-rank-mosaic** 不试图算出一个“权威总排名”，而是把散落在各公开榜单和社区个人评测里的碎片证据收集起来，拼出一个可追溯、可核对的**模型综合实力画像**。

## 它做什么，不做什么

- **拼图而非打总分**：按模型聚合多个独立榜单与社区实测归档，保留各自的原始名次、参评规模、配置（Harness / 推理档位）和来源链接，不做跨榜加权平均，也不杜撰统一名次。
- **共识与分歧并列**：由 LLM 把碎片归纳为结构化画像——擅长什么任务、哪些评测结论一致、换榜或换场景后哪里出现反差，以及实际开发中的使用建议与边界。
- **同榜横向对比**：仅在双方共同参评的公开榜上按各自最佳配置对比相对位置，分为「水平接近」「多数榜领先于」「多数榜落后于」「各有胜负」或「仅同榜一次」。
- **证据缺口如实暴露**：抓取失败、未匹配到型号、暂未接入的来源都会在报告里显式标注；LLM 未配置或调用失败时退回纯本地证据视图，不编造结论。

## 技术架构

- **前端**：Vue 3 + TypeScript + Vite
- **后端**：FastAPI + Pydantic Settings + httpx + BeautifulSoup
- **存储**：SQLite（标准库 `sqlite3`，WAL 模式，短连接 + `asyncio.to_thread`）
- **总结模型**：任意 OpenAI 兼容 `/chat/completions` 接口

```text
Vue 前端
   │  /api/models、/api/sources、/api/reports
   ▼
FastAPI
   ├─ 公开榜单并发抓取与解析
   ├─ 社区评测归档定时采集（SQLite 缓存）
   ├─ 模型别名匹配与同榜对手横向对比
   ├─ LLM 证据归纳（失败时退回本地证据汇总）
   └─ SQLite 报告与采集状态持久化
```

### 主要接口

| 方法与路径 | 说明 |
|---|---|
| `GET /api/health` | 健康检查 |
| `GET /api/models` | 仅返回厂商和发布日期已知的模型，按发布日期倒序，同日按名称排序。含今天在内最近 7 天发布的模型显示 NEW，仅精确到月的不标记 |
| `GET /api/sources` | 已配置的数据源清单 |
| `POST /api/reports` | 仅可为可选列表中的模型创建报告，否则返回 `422`。成功返回 `202` 与任务 ID（支持 `llm_enabled` 及自定义 `llm_*` 参数） |
| `GET /api/reports` | 历史报告列表（按创建时间倒序，支持 `limit` / `offset`） |
| `GET /api/reports/{report_id}` | 查询单份报告进度或完整证据与总结 |

## 数据源范围

来源分为三类，全部以可稳定访问的公开数据为准：

### 1. 报告生成时实时抓取（9 个）

| 来源 | 地址 | 获取方式与口径 |
|---|---|---|
| [FrontierCode 2.0](https://cognition.com/frontiercode) | 官方页 | 服务端 HTML 表格 |
| [Terminal-Bench 4.1](https://www.tbench.ai/) | 官方页 | 页面内嵌 Next.js Flight 数据 |
| [Bug Hunt](https://bughunt.productcompass.pm/) | `/data/benchmark.json` | 公开 JSON；按各模型未被替代的最佳配置修复数自行排序，同分并列 |
| [AI Coding Daily](https://aicodingdaily.com/leaderboard) | 排行榜页 | 服务端 HTML 表格 |
| [阿江 ModelDial](https://modeldial.com/) | `/data/overview.json` | 公开 JSON |
| [Epoch AI](https://epoch.ai/benchmarks) | [官方数据包](https://epoch.ai/data/benchmark_data.zip) 中的 `epoch_capabilities_index/eci_scores.csv` | 仅使用综合能力指数 ECI |
| [望月十项](https://octathlon.wendystars.com/) | `/decathlon/` | AI 十项全能模型、官方顺序与总分 |
| [Quillux Debug](https://llmpk.shuzhipic.top/) | 站点数据 | 最新有数据的测试版本，按站方配置排名 |
| [NAO Agentic（致知）](https://llm2014.github.io/llm_benchmark/#category=code_v3) | GitHub Pages 数据 | 最新 Agentic 月榜，按任务评级与扣分点展示；无总排名，不计入同榜胜负 |

每次生成或重新生成报告都会并发拉取上述榜单；抓取失败时直接展示原因，不回退历史快照。

### 2. 定时采集社区评测（1 个）

| 来源 | 采集范围 |
|---|---|
| [圣徒城](https://github.com/leaveWhite9088/xiaonuo-notes/tree/main/02-视频归档) | 索引目录中的多模型横评与单模型实测 `README.md`（跳过教程目录） |

- 后端启动后立即在后台同步，默认完成后间隔 `6` 小时再跑下一轮。多进程部署时只保留一个实例开启采集，其余实例设置 `COMMUNITY_INTERVAL_HOURS=0` 并共享同一份 SQLite。
- 按正文 SHA-256 去重；新增或变更时调用服务端 LLM 提取分模型结论与原文摘录，写入 `community_items` 表，`community_sync` 表记录检查时间与异常。
- 报告匹配每位作者最近一篇涉及目标模型的归档并保留原始链接；采集失败时保留旧结果并给出警告。
- [ ] **TODO** 接入 B 站视频抓取与转写，将视频评测纳入模型报告。当前 `POST /api/reports` 暂不接受 `video_urls` 字段。
- 后端保留了[视频转写接口](backend/app/services/video.py)。如需分析视频文本，请实现 `VideoTranscriptService` 的异步方法 `fetch(url) -> VideoTranscript`，并在调用 [run_report](backend/app/reporting/orchestrator.py) 时传入 `video_urls` 和 `video_service`。

### 3. 暂未接入、显式跳过（4 个）

| 来源 | 原因 |
|---|---|
| [Vals Coding](https://www.vals.ai/benchmarks) | 未配置可稳定验证的公开数据接口 |
| [LiveBench Coding](https://livebench.ai/) | 客户端渲染，未配置稳定解析器 |
| [Arena Agent Coding](https://arena.ai/leaderboard/agent) | 受访问风控保护，不绕过限制 |
| [Arena WebDev](https://arena.ai/leaderboard/code) | 受访问风控保护，不绕过限制 |

这些来源在底层标记为 `unavailable`，在报告 API 中映射为 `skipped`，不会被伪装成成功数据。

## 快速开始

### 环境要求

- Python 3.11+ 与 [uv](https://docs.astral.sh/uv/)
- Node.js 20+ 与 npm

### 1. 配置并启动后端

Windows PowerShell：

```powershell
cd backend
Copy-Item .env.example .env
uv sync --all-groups
uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

macOS / Linux：

```bash
cd backend
cp .env.example .env
uv sync --all-groups
uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

也可以通过启动脚本运行（支持 `--host`、`--port`、`--reload` 及 `HOST` / `PORT` 环境变量）：

```powershell
uv run python -m app.serve
```

### 2. 启动前端

另开终端：

```powershell
cd frontend
npm install
npm run dev
```

打开 <http://127.0.0.1:5173>。Vite 开发服务器默认将 `/api` 代理到 `http://127.0.0.1:8000`。若前后端分离部署，可在 `frontend/.env.local` 设置：

```env
VITE_API_BASE=http://127.0.0.1:8000/api
```

并将前端来源加入后端 `CORS_ORIGINS`。

## 环境变量与 LLM 配置

常用配置项见 `backend/.env.example`（相对路径默认相对于 `backend/` 解析）：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | 允许来源，支持逗号分隔或 JSON 数组 |
| `DB_PATH` | `data/rank_mosaic.db` | SQLite 文件路径；设置后优先于 `REPORT_DATABASE_URL` |
| `REPORT_DATABASE_URL` | — | `sqlite:///...` 或本地文件路径形式的数据库地址 |
| `CATALOG_INTERVAL_HOURS` | `6` | 启动时同步榜单和 [Models.dev](https://models.dev/models.json) 发布日期，每轮结束后等待的小时数。设为 `0` 关闭定时任务。生成报告仍会补充模型，发布日期在下一轮同步时补齐 |
| `COMMUNITY_INTERVAL_HOURS` | `6` | 社区归档同步间隔（小时），设为 `0` 关闭 |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | OpenAI 兼容接口根地址 |
| `LLM_API_KEY` | 空 | 服务端默认 API Key |
| `LLM_MODEL` | `gpt-4.1-mini` | 服务端默认总结模型 |
| `LLM_VIDEO_CHUNK_CHARS` | `12000` | 长文本分块摘要阈值（字符） |
| `LLM_VIDEO_CHUNK_OVERLAP_CHARS` | `800` | 相邻文本块重叠长度（字符） |
| `LLM_VIDEO_CHUNK_WORKERS` | `3` | 分块摘要最大并发数 |

`LLM_VIDEO_CHUNK_*` 参数用于控制长文本分块与摘要。

- 网页端只提交 `model_id` 与 `llm_enabled`，直接使用服务端配置的 LLM。
- 直接调用 `POST /api/reports` 并自定义 `llm_base_url` 时，需自行传递对应服务的 `llm_api_key`，后端不会把默认密钥转发给第三方地址。
- 未配置 API Key 或 LLM 输出无效时，社区文章提取会标记失败，但报告仍会返回已抓到的实时榜单证据。
- 请求中传入的 API Key 不会写入 SQLite，异常信息也会先做密钥脱敏。

## 画像与对比口径

- **排名分母**：取自各榜实际有有效名次的参评项数量；同一模型在部分榜上可能包含多种配置（不同 Harness / 推理档位）。
- **国模视角**：若识别到榜单内存在国产模型参评项，会额外计算目标模型在已识别国产参评项中的名次范围。
- **同榜横向对比**：
  - 仅使用成功且有有效名次的公开榜，每个模型在同一榜只取最佳配置名次；社区文章和无总排名榜单不计入胜负。
  - 只共同入榜 `1` 次的对手单独列为「仅同榜一次」，不推断强弱。
  - 共同入榜至少 `2` 次时：若至少 `2/3` 的共同榜单名次差不超过该榜参评项数的 `10%`（总数未知时仅认并列），归为「水平接近」；否则若至少 `2/3` 领先或落后，分别归为「多数榜领先于」「多数榜落后于」；其余归为「各有胜负」。
  - 分组仅反映相对名次位置，不等价于分数差距或统计显著性。
- **历史快照**：旧报告保留生成当时的原始证据，点击「重新生成」会按当前口径创建一份新报告。

## 构建、部署与测试

### 生产构建与部署

前端构建产物位于 `frontend/dist/`：

```powershell
cd frontend
npm ci
npm run build
```

后端启动：

```powershell
cd backend
uv sync --no-dev
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

部署注意：

- 后台任务集合保存在单进程内存中，多 worker 部署前需引入外部队列；单实例部署保持 `--workers 1`。
- 将 `backend/data/` 持久化并定期备份，切勿通过 Web 服务器暴露 `.env`、SQLite 文件或 Cookie。

### 测试与校验

```powershell
# 后端测试
cd backend
uv run pytest -q

# 前端类型检查与构建（vue-tsc -b && vite build）
cd frontend
npm run build
```

## 限制与合规边界

- 仅抓取公开页面与公开 JSON/API，不绕过登录、付费墙、验证码或风控策略。
- 外部榜单结构变动时会显式报错（可诊断），不会写入空排名或伪造数据。
- 不同榜单的测试集、推理档位、Harness 与口径互不相同，画像与总结只作证据整理工具，下结论前请核对报告附带的原始链接。
