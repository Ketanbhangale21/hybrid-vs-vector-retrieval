import hashlib
import re
from dataclasses import replace
from pathlib import Path

import numpy as np

from hybrid_vs_vector_retrieval.data import load_local
from hybrid_vs_vector_retrieval.pipeline import METHODS, run_dataset

TINY = Path(__file__).parent / "fixtures" / "tiny"


def fake_embedder(texts: list[str]) -> np.ndarray:
    """Deterministic hashed bag of words: enough to exercise the pipeline without the real model."""
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in re.findall(r"\w+", t.lower()):
            out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def test_pipeline_on_tiny_fixture(tmp_path):
    block = run_dataset(load_local("tiny", TINY, checksum="x"), fake_embedder, "fake-rev", tmp_path)
    assert {"n_docs", "n_queries", "dropped_queries", "metrics", "delta", "sweep", "by_type", "examples"} <= block.keys()
    assert list(block["metrics"]) == METHODS == ["bm25", "dense", "hybrid_rrf"]
    assert set(block["metrics"]["bm25"]) == {"nDCG@10", "R@100", "RR@10"}
    assert len(block["sweep"]) == 9 and list(block["sweep"])[0] == "0.1"
    assert set(block["delta"]) == {"hybrid_vs_dense", "hybrid_vs_bm25", "dense_vs_bm25"}
    assert block["n_queries"] == 3 and block["dropped_queries"] == 1
    # Embeddings are cached for reuse.
    assert len(list(tmp_path.rglob("*.npy"))) == 2


def test_changed_text_gets_a_fresh_cache(tmp_path):
    ds = load_local("tiny", TINY, checksum="x")
    run_dataset(ds, fake_embedder, "fake-rev", tmp_path)
    reworded = replace(ds, queries={q: t + " please" for q, t in ds.queries.items()})
    run_dataset(reworded, fake_embedder, "fake-rev", tmp_path)
    # Same documents reuse their vectors; reworded queries must not.
    assert len(list(tmp_path.rglob("*.npy"))) == 3
