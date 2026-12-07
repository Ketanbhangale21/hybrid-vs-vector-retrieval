"""One dataset, three retrieval options, identical inputs: run, score, compare."""

from pathlib import Path

from .analysis import by_type, examples
from .data import Dataset
from .evaluate import means, paired_bootstrap, per_query
from .fusion import rrf, weighted
from .retrieve import Embedder, bm25_search, cache_key, dense_search, embed, texts_digest

MODEL = "BAAI/bge-small-en-v1.5"
MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
# BGE's recommended instruction for retrieval queries; documents are embedded as-is.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEPTH = 100
RRF_K = 60
ALPHAS = [round(a / 10, 1) for a in range(1, 10)]
METHODS = ["bm25", "dense", "hybrid_rrf"]
PRIMARY = "nDCG@10"


def _r(x: float) -> float:
    return round(x, 4)


def run_dataset(ds: Dataset, embedder: Embedder, model_revision: str, cache_dir: Path, device: str = "") -> dict:
    doc_ids, qids = list(ds.corpus), list(ds.queries)
    doc_texts = [ds.corpus[d] for d in doc_ids]
    query_texts = [QUERY_PREFIX + ds.queries[q] for q in qids]

    def cached(texts: list[str], side: str) -> Path:
        return Path(cache_dir) / "embeddings" / f"{ds.name}-{cache_key(texts_digest(texts), model_revision, side + device)}.npy"

    doc_emb = embed(doc_texts, embedder, cached(doc_texts, "docs"))
    query_emb = embed(query_texts, embedder, cached(query_texts, "queries"))

    sparse = bm25_search(ds.corpus, ds.queries, k=DEPTH)
    dense = dense_search(doc_ids, doc_emb, qids, query_emb, k=DEPTH)
    runs = {"bm25": sparse, "dense": dense, "hybrid_rrf": rrf([sparse, dense], k=RRF_K, depth=DEPTH)}
    pq = {m: per_query(runs[m], ds.qrels) for m in METHODS}
    score = {m: pq[m][PRIMARY] for m in METHODS}

    def delta(a: str, b: str) -> dict:
        mean, lo, hi = paired_bootstrap(score[a], score[b])
        return {"mean": _r(mean), "lo": _r(lo), "hi": _r(hi)}

    sweep = {f"{a:.1f}": _r(means({PRIMARY: per_query(weighted(sparse, dense, a), ds.qrels)[PRIMARY]})[PRIMARY]) for a in ALPHAS}
    types = by_type(ds.queries, score["dense"], score["hybrid_rrf"])
    ex = examples(ds.queries, score["dense"], score["hybrid_rrf"], n=5)
    return {
        "n_docs": len(ds.corpus),
        "n_queries": len(ds.queries),
        "dropped_queries": ds.dropped_queries,
        "metrics": {m: {k: _r(v) for k, v in means(pq[m]).items()} for m in METHODS},
        "delta": {
            "hybrid_vs_dense": delta("dense", "hybrid_rrf"),
            "hybrid_vs_bm25": delta("bm25", "hybrid_rrf"),
            "dense_vs_bm25": delta("bm25", "dense"),
        },
        "sweep": sweep,
        "by_type": {t: {k: (_r(v) if isinstance(v, float) else v) for k, v in d.items()} for t, d in types.items()},
        "examples": {side: [{**e, "a": _r(e["a"]), "b": _r(e["b"]), "diff": _r(e["diff"])} for e in rows] for side, rows in ex.items()},
    }
