"""Compare the best configurations of models appearing on the same boards."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.benchmarks.models import BenchmarkResult, PeerRank, PeerRelation
from app.reporting.catalog import benchmark_key
from app.services.llm import ReportSource


@dataclass(slots=True)
class _Peer:
    """One release and its best rank on each shared leaderboard."""

    name: str
    ranks: dict[str, int] = field(default_factory=dict)

    def classify(self, boards: dict[str, ReportSource]) -> PeerRelation:
        """Classify the target relative to this release on shared boards.

        Args:
            boards: Ranked sources keyed by the public leaderboard identifier.

        Returns:
            A cross-board assessment or a single-board observation.
        """

        count = len(self.ranks)
        if count < 2:
            return "single"
        close = wins = losses = 0
        for source_id, rank in self.ranks.items():
            board = boards[source_id]
            assert board.rank is not None
            gap = rank - board.rank
            close += abs(gap) * 10 <= (board.total or 0)
            wins += gap > 0
            losses += gap < 0
        if close * 3 >= count * 2:
            return "close"
        if wins * 3 >= count * 2:
            return "ahead"
        if losses * 3 >= count * 2:
            return "behind"
        return "split"


def attach_peer_ranks(
    results: list[BenchmarkResult], sources: list[ReportSource]
) -> str:
    """Retain auditable head-to-head ranks for reporting and LLM input.

    Args:
        results: Complete snapshots of the fetched public leaderboards.
        sources: Matched target records to enrich in place.

    Returns:
        A short comparison using the peers with the most shared evidence.
    """

    boards = {
        source.source_id: source
        for source in sources
        if source.status == "success" and source.rank is not None
    }
    peers: dict[str, _Peer] = {}
    for result in results:
        board = boards.get(result.source_id)
        if not board or not board.metadata or result.status != "ok":
            continue
        board.peers = []
        target = benchmark_key(str(board.metadata["matched_model"]))
        for entry in result.entries:
            rank = entry.rank
            if not rank or rank < 1 or (board.total is not None and rank > board.total):
                continue
            key = benchmark_key(entry.model_name)
            if not key or key == target:
                continue
            peer = peers.setdefault(key, _Peer(entry.model_name))
            previous = peer.ranks.get(result.source_id)
            if previous is None or rank < previous:
                peer.ranks[result.source_id] = rank

    def priority(peer: _Peer) -> tuple[int, float]:
        """Prefer broad coverage, then the closest relative rank positions."""

        distance = sum(
            abs(rank - (boards[key].rank or 0)) / (boards[key].total or 1)
            for key, rank in peer.ranks.items()
        )
        return -len(peer.ranks), distance

    examples: dict[PeerRelation, list[str]] = {}
    for peer in sorted(peers.values(), key=priority):
        relation = peer.classify(boards)
        examples.setdefault(relation, []).append(peer.name)
        for source_id, rank in peer.ranks.items():
            board = boards[source_id]
            assert board.peers is not None
            board.peers.append(PeerRank(peer.name, rank, relation))

    parts: list[str] = []
    if near := examples.get("close"):
        parts.append(f"与 {'、'.join(near[:2])} 的名次接近")
    if ahead := examples.get("ahead"):
        parts.append(f"多数榜领先于 {'、'.join(ahead[:2])}")
    if behind := examples.get("behind"):
        parts.append(f"多数榜落后于 {'、'.join(behind[:2])}")
    if not parts and (split := examples.get("split")):
        parts.append(f"与 {'、'.join(split[:2])} 各有胜负")
    if not parts:
        return ""
    return f"按共同参评的公开榜单看，{'，'.join(parts)}。"
