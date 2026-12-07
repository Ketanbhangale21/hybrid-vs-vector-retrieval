import pytest

from hybrid_vs_vector_retrieval.analysis import by_type, examples, query_type


@pytest.mark.parametrize("q", ["chmod 755 on /var/log", "what is EBITDA", "python3.12 venv error", "fix the ssh_config file"])
def test_exact_term_queries(q):
    assert query_type(q) == "exact-term"


@pytest.mark.parametrize("q", ["how do I keep my files private", "Is coffee good for you?", "why does my laptop get slow"])
def test_plain_queries(q):
    assert query_type(q) == "plain"


def test_by_type_groups_and_means():
    queries = {"a": "chmod 755", "b": "keep files private", "c": "what is EBITDA"}
    out = by_type(queries, {"a": 0.0, "b": 0.5, "c": 0.2}, {"a": 1.0, "b": 0.5, "c": 0.4})
    assert out["exact-term"]["n"] == 2 and out["exact-term"]["mean"] == pytest.approx(0.6)
    assert out["plain"]["n"] == 1 and out["plain"]["mean"] == pytest.approx(0.0)


def test_examples_sorted():
    queries = {f"q{i}": f"query {i}" for i in range(6)}
    a = {f"q{i}": 0.5 for i in range(6)}
    b = {"q0": 0.9, "q1": 0.1, "q2": 0.7, "q3": 0.3, "q4": 0.5, "q5": 0.6}
    ex = examples(queries, a, b, n=2)
    assert [e["qid"] for e in ex["gains"]] == ["q0", "q2"]
    assert [e["qid"] for e in ex["losses"]] == ["q1", "q3"]
    assert ex["gains"][0] == {"qid": "q0", "query": "query 0", "a": 0.5, "b": 0.9, "diff": pytest.approx(0.4)}
