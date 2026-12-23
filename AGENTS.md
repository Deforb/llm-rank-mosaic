# Repository Guidelines

## Project Structure & Module Organization

RankMosaic is a Vue frontend with a FastAPI backend. Frontend code lives in
`frontend/src`, with reusable Vue components under `frontend/src/components`.
Backend modules are organized by responsibility under `backend/app`: HTTP entry
points, persistence, benchmark parsers, community feeds, reporting, and shared
services. Tests mirror these areas in `backend/tests/test_*.py`. Documentation
and design notes belong in `docs`; runtime files and secrets are not committed.

## Build, Test, and Development Commands

Run commands from the relevant package directory:

```powershell
cd backend
Copy-Item .env.example .env
uv sync --all-groups
uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
uv run pytest -q
```

```powershell
cd frontend
npm install
npm run dev
npm run build
```

The backend requires Python 3.11+. `npm run build`
runs `vue-tsc` before Vite and is the current frontend validation command.

## Coding Style & Naming Conventions

Use four-space indentation in Python and consistent two-space indentation in
Vue, TypeScript, and JSON. Prefer type hints, small focused functions, clear
domain names, and early returns for error cases. Keep backend tests and modules
in `snake_case`; Vue components use `PascalCase.vue` and API-facing TypeScript
types use `PascalCase`. Match surrounding patterns; no repository-wide formatter
or linter is currently configured.

## Testing Guidelines

Backend tests use `pytest` and `pytest-asyncio` in automatic async mode. Name
files `test_<area>.py` and functions `test_<behavior>`. Add focused regression
tests for parser, matching, persistence, and reporting changes. Mock external
HTTP and LLM calls so tests remain deterministic and do not require credentials.
No frontend unit-test framework is configured.

## Commit & Pull Request Guidelines

This checkout currently has no commit history. Use Conventional Commits, such as
`feat(reporting): add peer comparison` or `fix(video): handle missing subtitle`.
Keep commits scoped and do not include unrelated local changes. Pull requests
should summarize behavior changes, link relevant issues, list validation
commands, and include UI screenshots when appearance changes.

## Configuration & Safety

Start local configuration from `backend/.env.example`. Never commit `.env`,
API keys, cookies, `backend/data`, transcripts, or generated build output.
Scrape only public resources; failures and unavailable sources must stay
explicit rather than being replaced with fabricated data.
