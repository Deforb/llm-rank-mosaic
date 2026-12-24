"""Searchable model catalog and tolerant benchmark name matching."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.benchmarks.models import BenchmarkResult


@dataclass(frozen=True, slots=True)
class CatalogModel:
    """Known model metadata used for aliases and nationality context."""

    model_id: str
    display_name: str
    vendor: str
    aliases: tuple[str, ...] = ()
    is_chinese: bool = False
    release_date: str | None = None
    release_source: str | None = None


@dataclass(slots=True)
class MatchResult:
    """A ranked catalog match for a user query."""

    model: CatalogModel | None
    score: float
    matched_alias: str


def normalize_model_name(value: str) -> str:
    """Normalize spelling, punctuation and common vendor suffixes."""

    text = unicodedata.normalize("NFKC", value).strip().lower()
    text = re.sub(r"[（(]\s*(?:max|xhigh|high|medium|low|思考|推理)\s*[)）]", " ", text)
    text = text.replace("claude", " ")
    text = re.sub(r"(?<!\d)[._](?!\d)", " ", text)
    text = re.sub(r"[^0-9a-z.\u4e00-\u9fff]+", " ", text)
    tokens = [token for token in text.split() if token not in {"model", "new"}]
    return " ".join(tokens)


def _compact(value: str) -> str:
    """Remove all whitespace for version/punctuation insensitive matching."""

    return normalize_model_name(value).replace(" ", "")


def benchmark_key(value: str) -> str:
    """Identify matching releases across leaderboards without fuzzy search.

    Args:
        value: A model name or a known spelling of it.

    Returns:
        A normalized key that retains release numbers and preview variants.
    """

    compact = _compact(value)
    # 望月的 gemini-helium 条目同时列出 Gemini 4 Helium 和 Gemini Helium。
    if compact == "gemini4helium":
        return "geminihelium"
    if compact.startswith("tencenthy"):
        compact = compact.removeprefix("tencent")
    return compact


def _token_contains(query: str, alias: str) -> bool:
    """Check compact containment without rejecting adjacent version numbers."""

    query_compact = _compact(query)
    alias_compact = _compact(alias)
    return bool(query_compact and alias_compact) and (
        query_compact in alias_compact or alias_compact in query_compact
    )


@dataclass(slots=True)
class ModelCatalog:
    """Searchable catalog that preserves arbitrary user-entered model names."""

    models: tuple[CatalogModel, ...] = ()

    def search(self, query: str, limit: int = 10) -> list[CatalogModel]:
        """Return catalog models ordered by alias-aware match quality."""

        candidate = query.strip()
        if not candidate or limit <= 0:
            return []
        ranked: list[tuple[float, int, CatalogModel]] = []
        for index, model in enumerate(self.models):
            match = self._score(candidate, model)
            if match.score >= 0.52:
                ranked.append((match.score, index, model))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in ranked[:limit]]

    def with_benchmark_models(
        self,
        results: list[BenchmarkResult],
    ) -> ModelCatalog:
        """Return a catalog augmented with every model observed in benchmark rows.

        Args:
            results: Collected benchmark results whose entries contain model names.

        Returns:
            A catalog keyed by normalized release names, including observed aliases.
        """

        models = {benchmark_key(m.display_name): m for m in self.models}
        ids = {m.model_id for m in self.models}
        for result in results:
            if result.status != "ok":
                continue
            for entry in result.entries:
                name = " ".join(entry.model_name.split())
                key = benchmark_key(name)
                if not key:
                    continue
                vendor = (entry.vendor or "").strip()
                if vendor == "未知厂商":
                    vendor = ""
                chinese = self._looks_chinese(f"{vendor} {name}")
                previous = models.get(key)
                if previous:
                    # 保留首次发现的 ID，后续榜单补齐厂商和别名。
                    models[key] = replace(
                        previous,
                        aliases=tuple(dict.fromkeys((*previous.aliases, name))),
                        vendor=previous.vendor if previous.vendor.strip() not in {"", "未知厂商"} else vendor,
                        is_chinese=previous.is_chinese or chinese,
                    )
                    continue
                base = self._slug(name)[:190]
                model_id = base
                suffix = 2
                while model_id in ids:
                    model_id = f"{base}-{suffix}"
                    suffix += 1
                ids.add(model_id)
                models[key] = CatalogModel(model_id, name, vendor, (name,), chinese)
        return ModelCatalog(tuple(models.values()))

    def match(self, query: str) -> MatchResult:
        """Match a query to the closest catalog entry or return no model."""

        matches = self.search(query, limit=1)
        if not matches:
            return MatchResult(model=None, score=0.0, matched_alias="")
        model = matches[0]
        score = self._score(query, model)
        return MatchResult(
            model=model, score=score.score, matched_alias=score.matched_alias
        )

    def resolve(self, query: str) -> CatalogModel:
        """Resolve catalog metadata, synthesizing a free-form entry when unknown."""

        cleaned = " ".join(query.strip().split())
        if not cleaned:
            raise ValueError("模型名称不能为空")
        # 榜单原名直接命中，避免对整个目录做模糊匹配。
        for model in self.models:
            if cleaned in (model.display_name, *model.aliases):
                return model
        match = self.match(cleaned)
        if match.model is not None and match.score == 1.0:
            return match.model
        if match.model is not None and match.score >= 0.78:
            versions = re.findall(r"\d+(?:\.\d+)*", cleaned)
            if versions == re.findall(r"\d+(?:\.\d+)*", match.model.display_name):
                return match.model
        return CatalogModel(
            model_id=self._slug(cleaned),
            display_name=cleaned,
            vendor="",
            aliases=(cleaned,),
            is_chinese=self._looks_chinese(cleaned),
        )

    def is_chinese_model(self, query: str) -> bool:
        """Infer nationality metadata while honoring explicit catalog records."""

        return self._looks_chinese(query) or any(
            model.is_chinese and query in (model.model_id, model.display_name, *model.aliases)
            for model in self.models
        )

    def best_entry(
        self,
        query: str,
        entries: list[object],
    ) -> object | None:
        """Choose the best matching benchmark entry across model variants.

        Args:
            query: User-entered model or catalog display name.
            entries: Benchmark entries exposing a ``model_name`` attribute.

        Returns:
            The best-ranked matching release, or ``None`` when absent.
        """

        return self._best_entry(query, entries)[0]

    def _best_entry(
        self,
        query: str,
        entries: list[object],
    ) -> tuple[object | None, MatchResult]:
        """Return the chosen entry and its match diagnostics."""

        resolved = self.resolve(query)
        target = benchmark_key(resolved.display_name)
        candidates: list[tuple[int, object]] = []
        for entry in entries:
            if benchmark_key(getattr(entry, "model_name", "")) != target:
                continue
            rank = getattr(entry, "rank", None)
            total = getattr(entry, "total", None)
            if rank is not None and (rank < 1 or (total is not None and rank > total)):
                continue
            candidates.append((rank if rank is not None else 10**9, entry))
        if not candidates:
            return None, MatchResult(model=None, score=0.0, matched_alias="")
        best = min(candidates, key=lambda item: item[0])[1]
        return best, MatchResult(resolved, 1.0, resolved.display_name)

    def _score(self, query: str, model: CatalogModel) -> MatchResult:
        """Score a query against all aliases of a known catalog model."""

        return self._match_against_aliases(
            query, (model.model_id, model.display_name, *model.aliases)
        )

    def _match_against_aliases(
        self,
        query: str,
        aliases: tuple[str, ...],
    ) -> MatchResult:
        """Compute exact, containment and fuzzy scores over aliases."""

        query_norm = normalize_model_name(query)
        query_compact = query_norm.replace(" ", "")
        best_score = 0.0
        best_alias = ""
        for alias in aliases:
            alias_norm = normalize_model_name(alias)
            alias_compact = alias_norm.replace(" ", "")
            if not query_compact or not alias_compact:
                continue
            if query_compact == alias_compact:
                score = 1.0
            elif _token_contains(query, alias):
                length_ratio = min(len(query_compact), len(alias_compact)) / max(
                    len(query_compact),
                    len(alias_compact),
                )
                score = 0.86 + 0.1 * length_ratio
            elif query_compact.replace(" ", "") in alias_compact.replace(" ", ""):
                score = 0.88
            else:
                score = SequenceMatcher(None, query_compact, alias_compact).ratio()
            if score > best_score:
                best_score = score
                best_alias = alias
        return MatchResult(model=None, score=best_score, matched_alias=best_alias)

    @staticmethod
    def _slug(value: str) -> str:
        """Create a stable identifier for a user-supplied free-form model."""

        slug = re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", "-", value.strip().lower()).strip(
            "-"
        )
        return slug or "custom-model"

    @staticmethod
    def _looks_chinese(value: str) -> bool:
        """Recognize common Chinese vendors and model families in free input."""

        normalized = normalize_model_name(value)
        keywords = (
            "kimi",
            "moonshot",
            "glm",
            "zhipu",
            "deepseek",
            "qwen",
            "hunyuan",
            "混元",
            "minimax",
            "doubao",
            "ernie",
            "文心",
            "通义",
            "智谱",
            "月之暗面",
        )
        return any(keyword in normalized for keyword in keywords)
