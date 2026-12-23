"""Shared data models for public benchmark collection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

BenchmarkStatus = Literal["ok", "error", "unavailable"]
PeerRelation = Literal["ahead", "behind", "close", "split", "single"]


@dataclass(frozen=True, slots=True)
class PeerRank:
    """A peer's best rank and the target's position across shared boards."""

    model: str
    rank: int
    relation: PeerRelation


@dataclass(slots=True)
class BenchmarkEntry:
    """One model result collected from a benchmark source."""

    source_id: str
    name: str
    rank: int | None
    total: int | None
    score: float | None
    model_name: str
    vendor: str | None = None
    harness: str | None = None
    effort: str | None = None
    evidence_url: str = ""
    observed_at: str = ""
    raw: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class BenchmarkResult:
    """Collection status and normalized entries for one benchmark source."""

    source_id: str
    name: str
    status: BenchmarkStatus
    entries: list[BenchmarkEntry] = field(default_factory=list)
    error: str | None = None
    url: str = ""
    observed_at: str = ""
    method: str = ""
    previous_versions: list[BenchmarkResult] = field(default_factory=list)
