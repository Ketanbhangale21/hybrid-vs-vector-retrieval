"""BM25 keyword search and dense vector search over the same corpus."""

import hashlib
from collections.abc import Callable
from pathlib import Path

import bm25s
import numpy as np
import Stemmer

from . import Run
from .fusion import ranked

# Lucene-style BM25 with Pyserini's BEIR defaults (k1=0.9, b=0.4).
BM25_PARAMS = {"method": "lucene", "k1": 0.9, "b": 0.4, "stopwords": "en", "stemmer": "english"}

# Takes a batch of texts, returns one L2-normalised row per text.
Embedder = Callable[[list[str]], np.ndarray]


def bm25_search(corpus: dict[str, str], queries: dict[str, str], k: int = 100) -> Run:
    doc_ids = list(corpus)
    stemmer = Stemmer.Stemmer(BM25_PARAMS["stemmer"])
    tokens = bm25s.tokenize([corpus[d] for d in doc_ids], stopwords="en", stemmer=stemmer, show_progress=False)
    index = bm25s.BM25(method=BM25_PARAMS["method"], k1=BM25_PARAMS["k1"], b=BM25_PARAMS["b"])
    index.index(tokens, show_progress=False)

    qids = list(queries)
    q_tokens = bm25s.tokenize([queries[q] for q in qids], stopwords="en", stemmer=stemmer, return_ids=False, show_progress=False)
    idx, scores = index.retrieve(q_tokens, k=min(k, len(doc_ids)), show_progress=False)
    # A score of 0 means no query term matched: that is not a hit.
    return {q: ranked({doc_ids[i]: float(s) for i, s in zip(idx[n], scores[n], strict=True) if s > 0}) for n, q in enumerate(qids)}


def cache_key(texts_digest: str, model_revision: str, side: str) -> str:
    return hashlib.sha256(f"{texts_digest}|{model_revision}|{side}".encode()).hexdigest()[:16]


def texts_digest(texts: list[str]) -> str:
    """Fingerprint of the exact strings embedded (prefix, title join and query selection included)."""
    return hashlib.sha256("\x1e".join(texts).encode()).hexdigest()


def embed(texts: list[str], embedder: Embedder, cache_path: Path) -> np.ndarray:
    if cache_path.exists():
        vectors = np.load(cache_path)
        if vectors.shape[0] != len(texts):
            raise ValueError(f"{cache_path} has {vectors.shape[0]} rows for {len(texts)} texts; delete it and rerun")
        return vectors
    vectors = np.asarray(embedder(texts), dtype=np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(cache_path.stem + ".tmp.npy")
    np.save(tmp, vectors)
    tmp.replace(cache_path)
    return vectors


def dense_search(doc_ids: list[str], doc_emb: np.ndarray, query_ids: list[str], query_emb: np.ndarray, k: int = 100) -> Run:
    k = min(k, len(doc_ids))
    run: Run = {}
    for start in range(0, len(query_ids), 256):
        sims = query_emb[start : start + 256] @ doc_emb.T  # rows are normalised, so this is cosine similarity
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        for row, qid in enumerate(query_ids[start : start + 256]):
            run[qid] = ranked({doc_ids[i]: float(sims[row, i]) for i in top[row]})
    return run
