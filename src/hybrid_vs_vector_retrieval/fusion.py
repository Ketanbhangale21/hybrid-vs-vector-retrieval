"""Merging a keyword (BM25) result list with a vector result list."""

from collections.abc import Iterable

from . import Run


def ranked(scores: dict[str, float], depth: int | None = None) -> dict[str, float]:
    """Order by score, highest first; equal scores by document id, so reruns are identical."""
    items = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return dict(items[:depth] if depth else items)


def rrf(runs: Iterable[Run], k: int = 60, depth: int = 100) -> Run:
    """Reciprocal rank fusion: each list adds 1 / (k + rank) for every document it returns (rank starts at 1)."""
    fused: dict[str, dict[str, float]] = {}
    for run in runs:
        for qid, scores in run.items():
            acc = fused.setdefault(qid, {})
            for rank, doc in enumerate(ranked(scores, depth), start=1):
                acc[doc] = acc.get(doc, 0.0) + 1.0 / (k + rank)
    return {qid: ranked(scores) for qid, scores in fused.items()}


def _minmax(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    return {d: (s - lo) / (hi - lo) if hi > lo else 0.0 for d, s in scores.items()}


def weighted(sparse: Run, dense: Run, alpha: float) -> Run:
    """alpha * dense + (1 - alpha) * sparse, each min-max normalised per query; a missing document scores 0."""
    out: Run = {}
    for qid in sparse.keys() | dense.keys():
        s, d = _minmax(sparse.get(qid, {})), _minmax(dense.get(qid, {}))
        out[qid] = ranked({doc: alpha * d.get(doc, 0.0) + (1 - alpha) * s.get(doc, 0.0) for doc in s.keys() | d.keys()})
    return out
