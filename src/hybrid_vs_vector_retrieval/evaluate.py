"""Standard retrieval metrics (via ir-measures) and a paired bootstrap for differences."""

import ir_measures
import numpy as np
from ir_measures import RR, R, nDCG

from . import Run
from .fusion import ranked

MEASURES = [nDCG @ 10, R @ 100, RR @ 10]
METRICS = [str(m) for m in MEASURES]  # "nDCG@10", "R@100", "RR@10" (RR@10 is MRR@10 once averaged)


def per_query(run: Run, qrels: dict[str, dict[str, int]]) -> dict[str, dict[str, float]]:
    """metric -> query id -> value. Every judged query is present; one with no hits scores 0."""
    # Hand the library rank-based scores, so ties are scored in our order, not trec_eval's.
    by_rank = {q: {d: float(len(s) - i) for i, d in enumerate(ranked(s))} for q, s in run.items() if q in qrels and s}
    out = {m: dict.fromkeys(qrels, 0.0) for m in METRICS}
    for row in ir_measures.iter_calc(MEASURES, qrels, by_rank):
        out[str(row.measure)][row.query_id] = float(row.value)
    return out


def means(pq: dict[str, dict[str, float]]) -> dict[str, float]:
    return {m: float(np.mean(list(v.values()))) for m, v in pq.items()}


def paired_bootstrap(a: dict[str, float], b: dict[str, float], n: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of (b - a) over queries, with a 95% percentile interval from resampling queries."""
    qids = sorted(a)
    diffs = np.array([b[q] - a[q] for q in qids])
    if not diffs.any():
        return (0.0, 0.0, 0.0)
    rng = np.random.default_rng(seed)
    samples = diffs[rng.integers(0, len(diffs), size=(n, len(diffs)))].mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return (float(diffs.mean()), float(lo), float(hi))
