"""Match Models.dev first public release dates to leaderboard models."""

import logging
import re
from dataclasses import replace
from datetime import date

import httpx

from app.reporting.catalog import CatalogModel

URL = "https://models.dev/models.json"
ReleaseIndex = dict[tuple[str, str], set[tuple[str, str]]]
_LABS = {
    "z.ai": "zhipuai",
    "kimi": "moonshotai",
    "mistralai": "mistral",
    "bytedance": "bytedance-seed",
    "thinkingmachineslab": "thinkingmachines",
}


def _key(value: str) -> str:
    """Normalize spelling while retaining version dots and variant suffixes."""
    return re.sub(r"[\s_-]+", "", value.casefold())


def index_releases(data: dict[str, object]) -> ReleaseIndex:
    """Index exact model IDs and display names by lab.

    Args:
        data: Model-only JSON from Models.dev.

    Returns:
        Candidate IDs and dates for each spelling, including ambiguous matches.
    """
    index: ReleaseIndex = {}
    for identifier, item in data.items():
        lab, _, slug = identifier.partition("/")
        if not slug or not isinstance(item, dict):
            continue
        released = item.get("release_date")
        if not isinstance(released, str) or not re.fullmatch(r"\d{4}-\d{2}(-\d{2})?", released):
            continue
        try:
            # 仅用于校验月份，入库保留原始精度。
            date.fromisoformat(released + "-01" if len(released) == 7 else released)
        except ValueError:
            continue
        for name in (slug, item.get("name")):
            if isinstance(name, str) and _key(name):
                index.setdefault((_key(lab), _key(name)), set()).add((identifier, released))
    return index


async def fetch_releases() -> ReleaseIndex:
    """Fetch release metadata without interrupting leaderboard collection on failure."""
    try:
        async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
            response = await client.get(URL)
            response.raise_for_status()
            data = response.json()
        if not isinstance(data, dict) or not (index := index_releases(data)):
            raise ValueError("Models.dev 未返回有效发布日期")
        return index
    except (httpx.HTTPError, ValueError) as exc:
        logging.getLogger(__name__).warning("发布日期同步失败，保留已有日期：%s", exc)
        return {}


def with_release(model: CatalogModel, index: ReleaseIndex) -> CatalogModel:
    """Enrich only unambiguous matches within the same lab.

    Args:
        model: Stored model including observed aliases.
        index: Indexed Models.dev records.

    Returns:
        Updated model or its original metadata when no unique match exists.
    """
    vendor = _key(model.vendor)
    lab = _key(_LABS.get(vendor, vendor))
    candidates = {
        candidate
        for name in (model.display_name, *model.aliases)
        for candidate in index.get((lab, _key(name)), ())
    }
    if len(candidates) != 1:
        return model
    identifier, released = candidates.pop()
    return replace(model, release_date=released, release_source=f"models.dev/{identifier}")
