"""圣徒城 的文章采集适配器。"""

import re
from dataclasses import dataclass
from urllib.parse import quote

import httpx

from app.schemas import BenchmarkSource

ARCHIVE = (
    "https://raw.githubusercontent.com/leaveWhite9088/xiaonuo-notes/main/02-视频归档/"
)


@dataclass(frozen=True)
class Publication:
    """一个可独立追溯的投稿或评测归档。"""

    url: str
    title: str
    published: str
    raw_url: str


async def get(client: httpx.AsyncClient, url: str) -> httpx.Response:
    """读取固定站点，错误页面不得作为评测内容。"""
    response = await client.get(url)
    response.raise_for_status()
    return response


async def publications(
    client: httpx.AsyncClient, source: BenchmarkSource
) -> list[Publication]:
    """发现圣徒城评测归档，跳过教程目录。"""
    if source.id != "saint_city":
        raise ValueError("未知社区来源")
    root = source.url or ""
    index = (await get(client, ARCHIVE + "README.md")).text.split("## 三、")[0]
    folders = set(re.findall(r"\]\(\./(\d{6}-[^/)\n]+)/\)", index))
    return [
        Publication(
            root + "/" + quote(f) + "/",
            f[7:],
            f[:6],
            ARCHIVE + quote(f) + "/README.md",
        )
        for f in sorted(folders, reverse=True)
    ]


async def article(client: httpx.AsyncClient, item: Publication) -> str:
    """读取归档正文。"""
    return (await get(client, item.raw_url)).text.strip()
