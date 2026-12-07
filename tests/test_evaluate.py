import math

import pytest

from hybrid_vs_vector_retrieval.evaluate import METRICS, means, paired_bootstrap, per_query


def test_ndcg_known_value():
    pq = per_query({"q": {"d1": 3, "x": 2, "d2": 1}}, {"q": {"d1": 1, "d2": 1}})
    assert pq["nDCG@10"]["q"] == pytest.approx((1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3)), abs=1e-6)
    assert pq["RR@10"]["q"] == pytest.approx(1.0)
    assert pq["R@100"]["q"] == pytest.approx(1.0)
    assert list(pq) == METRICS


def test_missing_query_scores_zero():
    pq = per_query({"q1": {"d1": 1.0}}, {"q1": {"d1": 1}, "q2": {"d2": 1}})
    assert pq["nDCG@10"]["q2"] == 0.0 and pq["R@100"]["q2"] == 0.0
    assert means(pq)["nDCG@10"] == pytest.approx(0.5)


def test_tied_scores_follow_our_order_not_the_library_default():
    # Our ranking breaks ties by doc id ascending; evaluation must score that same order.
    pq = per_query({"q": {"a": 1.0, "b": 1.0}}, {"q": {"a": 1}})
    assert pq["RR@10"]["q"] == pytest.approx(1.0)


def test_bootstrap_identical_is_zero():
    a = {"q1": 0.3, "q2": 0.7, "q3": 0.1}
    assert paired_bootstrap(a, dict(a)) == (0.0, 0.0, 0.0)


def test_bootstrap_seeded_reproducible():
    a = {f"q{i}": i / 10 for i in range(10)}
    b = {f"q{i}": (i % 3) / 5 for i in range(10)}
    assert paired_bootstrap(a, b) == paired_bootstrap(a, b)


def test_bootstrap_clear_gain():
    a = {f"q{i}": (i % 7) / 10 for i in range(50)}
    b = {q: v + 0.2 for q, v in a.items()}
    mean, lo, hi = paired_bootstrap(a, b)
    assert mean == pytest.approx(0.2) and lo > 0 and hi > 0
