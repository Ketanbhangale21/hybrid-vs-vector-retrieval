import pytest

from hybrid_vs_vector_retrieval.fusion import rrf, weighted


def test_rrf_exact_scores():
    a = {"q": {"d1": 9, "d2": 5}}
    b = {"q": {"d2": 0.9, "d3": 0.1}}
    fused = rrf([a, b], k=60)["q"]
    assert fused == pytest.approx({"d2": 1 / 62 + 1 / 61, "d1": 1 / 61, "d3": 1 / 62}, abs=1e-12)
    assert list(fused) == ["d2", "d1", "d3"]


def test_rrf_doc_in_one_list_only_and_empty_list():
    sparse = {"q": {}}
    dense = {"q": {"d1": 0.8, "d2": 0.3}}
    assert list(rrf([sparse, dense])["q"]) == ["d1", "d2"]
    # A query missing from one run entirely is still fused from the other.
    assert list(rrf([{}, dense])["q"]) == ["d1", "d2"]


def test_rrf_respects_depth():
    a = {"q": {f"d{i}": 100 - i for i in range(10)}}
    assert list(rrf([a], depth=3)["q"]) == ["d0", "d1", "d2"]


def test_weighted_minmax_extremes():
    sparse = {"q": {"d1": 10.0, "d2": 5.0, "d3": 1.0}}
    dense = {"q": {"d3": 0.9, "d2": 0.5, "d1": 0.1}}
    assert list(weighted(sparse, dense, alpha=1.0)["q"])[:3] == ["d3", "d2", "d1"]
    assert list(weighted(sparse, dense, alpha=0.0)["q"])[:3] == ["d1", "d2", "d3"]


def test_weighted_equal_scores_no_divide_by_zero():
    sparse = {"q": {"d1": 3.0, "d2": 3.0}}
    dense = {"q": {"d1": 0.5}}
    out = weighted(sparse, dense, alpha=0.5)["q"]
    assert out["d1"] == pytest.approx(0.0) and out["d2"] == pytest.approx(0.0)


def test_ties_break_by_doc_id():
    a = {"q": {"b": 1.0, "a": 1.0, "c": 1.0}}
    assert list(rrf([a])["q"]) == ["a", "b", "c"]
