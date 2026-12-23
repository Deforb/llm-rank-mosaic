"""Application settings loaded from environment variables and ``.env``."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated
from urllib.parse import unquote, urlparse

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_DATABASE_PATH = _BACKEND_ROOT / "data" / "rank_mosaic.db"


class Settings(BaseSettings):
    """Runtime configuration for HTTP, storage, video and LLM services."""

    model_config = SettingsConfigDict(
        env_file=_BACKEND_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    cors_origins: Annotated[list[str], NoDecode] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]
    report_database_url: str | None = None
    db_path: Path | None = None
    community_interval_hours: int = 6
    catalog_interval_hours: int = 6
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4.1-mini"
    llm_video_chunk_chars: int = 12000
    llm_video_chunk_overlap_chars: int = 800
    llm_video_chunk_workers: int = 3

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: object) -> object:
        """Accept JSON arrays and comma-separated CORS origin lists."""

        if not isinstance(value, str):
            return value
        raw = value.strip()
        if not raw:
            return []
        if raw.startswith("["):
            try:
                decoded = json.loads(raw)
            except json.JSONDecodeError:
                pass
            else:
                if isinstance(decoded, list):
                    return decoded
        return [item.strip() for item in raw.split(",") if item.strip()]

    @property
    def database_path(self) -> Path:
        """Resolve the SQLite file path from ``DB_PATH`` or database URL."""

        if self.db_path is not None:
            return self._resolve_path(Path(self.db_path))
        if self.report_database_url:
            return self._resolve_database_url(self.report_database_url)
        return _DEFAULT_DATABASE_PATH

    @staticmethod
    def _resolve_path(path: Path) -> Path:
        """Resolve relative user paths against the backend directory."""

        expanded = path.expanduser()
        return (
            expanded.resolve()
            if expanded.is_absolute()
            else (_BACKEND_ROOT / expanded).resolve()
        )

    def _resolve_database_url(self, value: str) -> Path:
        """Parse a SQLite URL into a local filesystem path."""

        raw = value.strip()
        if not raw:
            return _DEFAULT_DATABASE_PATH
        if raw.startswith("sqlite:///"):
            parsed = urlparse(raw)
            if parsed.netloc not in {"", "localhost"}:
                raise ValueError("REPORT_DATABASE_URL 仅支持本地 SQLite 文件")
            decoded = unquote(parsed.path)
            if decoded.startswith("/") and len(decoded) > 3 and decoded[2] == ":":
                decoded = decoded[1:]
            return self._resolve_path(Path(decoded or _DEFAULT_DATABASE_PATH))
        if "://" in raw:
            raise ValueError("REPORT_DATABASE_URL 仅支持 sqlite:/// 或本地文件路径")
        return self._resolve_path(Path(raw))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide cached application settings."""

    return Settings()
