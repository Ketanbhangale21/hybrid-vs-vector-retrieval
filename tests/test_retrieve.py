from pathlib import Path

import numpy as np
import pytest

from hybrid_vs_vector_retrieval.data import load_local
from hybrid_vs_vector_retrieval.retrieve import bm25_search, cache_key, dense_search, embed

TINY = load_local("tiny", Path(__file__).parent / "fixtures" / "tiny")


def test_bm25_exact_term_ranks_first():
    run = bm25_search(TINY.corpus, {"q1": "chmod 755 permissions"}, k=3)
    assert next(iter(run["q1"])) == "d1"
    assert len(run["q1"]) <= 3


def test_bm25_all_stopword_query_returns_empty_not_crash():
    run = bm25_search(TINY.corpus, {"qs": "the of and", "qe": ""}, k=10)
    assert run["qs"] == {} and run["qe"] == {}


def test_bm25_k_larger_than_corpus():
    run = bm25_search(TINY.corpus, {"q": "file folder"}, k=100)
    assert 0 < len(run["q"]) <= len(TINY.corpus)
    assert all(score > 0 for score in run["q"].values())


def test_dense_search_topk_and_order():
    doc_ids = ["a", "b", "c"]
    docs = np.array([[1.0, 0.0], [0.0, 1.0], [0.7071, 0.7071]], dtype=np.float32)
    queries = np.array([[1.0, 0.0]], dtype=np.float32)
    run = dense_search(doc_ids, docs, ["q"], queries, k=2)
    assert list(run["q"]) == ["a", "c"]


def test_cache_key_changes_with_model_or_data_or_side():
    keys = {
        cache_key("data1", "rev1", "docs"),
        cache_key("data2", "rev1", "docs"),
        cache_key("data1", "rev2", "docs"),
        cache_key("data1", "rev1", "queries"),
    }
    assert len(keys) == 4


def test_embed_uses_cache(tmp_path):
    calls = []

    def fake(texts):
        calls.append(len(texts))
        return np.ones((len(texts), 2), dtype=np.float32) / np.sqrt(2)

    first = embed(["x", "y"], fake, tmp_path / "k.npy")
    second = embed(["x", "y"], fake, tmp_path / "k.npy")
    assert calls == [2]
    assert np.array_equal(first, second)


def test_embed_rejects_cache_with_wrong_row_count(tmp_path):
    fake = lambda texts: np.ones((len(texts), 2), dtype=np.float32)  # noqa: E731
    embed(["x", "y"], fake, tmp_path / "k.npy")
    with pytest.raises(ValueError, match="rows"):
        embed(["x", "y", "z"], fake, tmp_path / "k.npy")
