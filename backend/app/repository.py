"""Atomic JSON report persistence backed by SQLite."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.database import Database
from app.schemas import Report


class ReportAlreadyExistsError(ValueError):
    """Raised when creating a report whose identifier already exists."""


_SECRET_FIELDS = frozenset({"api_key", "llm_api_key", "authorization"})


def _strip_secrets(value: object) -> object:
    """Recursively remove credential fields before report serialization."""

    if isinstance(value, Mapping):
        return {
            str(key): _strip_secrets(item)
            for key, item in value.items()
            if str(key).casefold() not in _SECRET_FIELDS
        }
    if isinstance(value, list):
        return [_strip_secrets(item) for item in value]
    return value


class ReportRepository:
    """Create, fetch, list and atomically update persisted reports."""

    def __init__(self, database: Database | str | Path) -> None:
        """Use an existing database adapter or create one from a path."""

        self.database = (
            database if isinstance(database, Database) else Database(database)
        )
        self._write_lock = asyncio.Lock()

    async def initialize(self) -> None:
        """Initialize the underlying report table and index."""

        await self.database.initialize()

    async def close(self) -> None:
        """Release resources; connections are short-lived so this is a no-op."""

        return

    async def create_report(self, report: Report | Mapping[str, object]) -> Report:
        """Persist a new report after validating and stripping credentials."""

        normalized = self._validate_report(report)
        payload = normalized.model_dump_json()
        created_at = normalized.created_at.isoformat()
        async with self._write_lock:
            exists = await self.database.run(
                lambda connection: connection.execute(
                    "SELECT 1 FROM reports WHERE id = ?",
                    (normalized.id,),
                ).fetchone()
            )
            if exists is not None:
                raise ReportAlreadyExistsError(f"报告 {normalized.id} 已存在")
            await self.database.run(
                lambda connection: connection.execute(
                    """
                    INSERT INTO reports(
                        id, model_id, status, created_at, updated_at, payload
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        normalized.id,
                        normalized.model.id,
                        normalized.status,
                        created_at,
                        created_at,
                        payload,
                    ),
                )
            )
        return normalized

    async def get_report(self, report_id: str) -> Report | None:
        """Return one report by identifier or ``None`` when it is absent."""

        row = await self.database.run(
            lambda connection: connection.execute(
                "SELECT payload FROM reports WHERE id = ?",
                (report_id,),
            ).fetchone()
        )
        if row is None:
            return None
        return self._decode_row(row)

    async def list_reports(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Report]:
        """Return newest-first reports within the requested page."""

        bounded_limit = max(1, min(limit, 200))
        bounded_offset = max(0, offset)
        rows = await self.database.run(
            lambda connection: connection.execute(
                """
                SELECT payload FROM reports
                ORDER BY created_at DESC, rowid DESC
                LIMIT ? OFFSET ?
                """,
                (bounded_limit, bounded_offset),
            ).fetchall()
        )
        return [self._decode_row(row) for row in rows]

    async def update_report(
        self,
        report_id: str,
        patch: Report | Mapping[str, object] | None = None,
        **fields: object,
    ) -> Report | None:
        """Merge fields into an existing report and persist it atomically."""

        async with self._write_lock:
            updated = await self.database.run(
                lambda connection: self._update_sync(
                    connection,
                    report_id,
                    patch,
                    fields,
                )
            )
        return updated

    def _update_sync(
        self,
        connection: Any,
        report_id: str,
        patch: Report | Mapping[str, object] | None,
        fields: Mapping[str, object],
    ) -> Report | None:
        """Read, merge, validate and write a report inside one transaction."""

        row = connection.execute(
            "SELECT payload FROM reports WHERE id = ?",
            (report_id,),
        ).fetchone()
        if row is None:
            return None
        current = Report.model_validate_json(row["payload"])
        merged: dict[str, object] = _strip_secrets(current.model_dump(mode="json"))  # type: ignore[assignment]
        if isinstance(patch, Report):
            merged.update(_strip_secrets(patch.model_dump(mode="json")))  # type: ignore[arg-type]
        elif patch is not None:
            merged.update(_strip_secrets(dict(patch)))  # type: ignore[arg-type]
        merged.update(_strip_secrets(dict(fields)))  # type: ignore[arg-type]
        merged["id"] = report_id
        normalized = Report.model_validate(merged)
        payload = normalized.model_dump_json()
        updated_at = datetime.now(UTC).isoformat()
        connection.execute(
            """
            UPDATE reports
            SET model_id = ?, status = ?, created_at = ?, updated_at = ?, payload = ?
            WHERE id = ?
            """,
            (
                normalized.model.id,
                normalized.status,
                normalized.created_at.isoformat(),
                updated_at,
                payload,
                report_id,
            ),
        )
        return normalized

    @staticmethod
    def _validate_report(report: Report | Mapping[str, object]) -> Report:
        """Validate a report while ensuring credentials never enter SQLite."""

        if isinstance(report, Report):
            raw = report.model_dump(mode="json")
        else:
            raw = _strip_secrets(dict(report))  # type: ignore[assignment]
        return Report.model_validate(_strip_secrets(raw))

    @staticmethod
    def _decode_row(row: Any) -> Report:
        """Decode and validate the JSON document stored in one SQLite row."""

        payload = row["payload"]
        try:
            decoded = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ValueError("数据库中的报告 JSON 已损坏") from exc
        return Report.model_validate(decoded)

    async def create(self, report: Report | Mapping[str, object]) -> Report:
        """Alias for :meth:`create_report`."""

        return await self.create_report(report)

    async def get(self, report_id: str) -> Report | None:
        """Alias for :meth:`get_report`."""

        return await self.get_report(report_id)

    async def list(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Report]:
        """Alias for :meth:`list_reports`."""

        return await self.list_reports(limit=limit, offset=offset)


Repository = ReportRepository
