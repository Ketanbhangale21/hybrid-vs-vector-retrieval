import json
from pathlib import Path

import pytest

from hybrid_vs_vector_retrieval.report import readme_table, sync_readme, verdict, write_results

ROOT = Path(__file__).parent.parent


def block(lo: float, hi: float) -> dict:
    m = {"nDCG@10": 0.5, "R@100": 0.8, "RR@10": 0.5}
    d = {"mean": (lo + hi) / 2, "lo": lo, "hi": hi}
    return {
        "n_docs": 10,
        "n_queries": 5,
        "dropped_queries": 0,
        "metrics": {"bm25": m, "dense": m, "hybrid_rrf": m},
        "delta": {"hybrid_vs_dense": d, "hybrid_vs_bm25": d, "dense_vs_bm25": d},
        "sweep": {f"{a / 10:.1f}": 0.5 for a in range(1, 10)},
        "by_type": {"exact-term": {"n": 2, **d}, "plain": {"n": 3, **d}},
        "examples": {"gains": [], "losses": []},
    }


def test_verdict_labels():
    assert verdict({"lo": 0.01, "hi": 0.05}) == "hybrid better"
    assert verdict({"lo": -0.05, "hi": -0.01}) == "hybrid worse"
    assert verdict({"lo": -0.01, "hi": 0.02}) == "no clear difference"


def test_delta_label_in_table():
    table = readme_table({"datasets": {"scifact": block(-0.01, 0.02)}, "meta": {}})
    assert "no clear difference" in table and "SciFact" in table


def test_results_have_no_timestamp_and_are_stable(tmp_path):
    blocks = {"scifact": block(0.01, 0.03)}
    write_results(blocks, {"model": "m"}, tmp_path / "a")
    write_results(blocks, {"model": "m"}, tmp_path / "b")
    for name in ("results.json", "summary.md"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_sync_readme_replaces_only_between_markers(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("intro\n<!-- results:start -->\nold\n<!-- results:end -->\noutro\n")
    results = {"datasets": {"scifact": block(0.01, 0.03)}, "meta": {}}
    sync_readme(readme, results)
    text = readme.read_text()
    assert text.startswith("intro\n") and text.endswith("outro\n") and "old" not in text
    assert readme_table(results) in text


def test_readme_table_in_sync():
    results_file = ROOT / "results" / "results.json"
    if not results_file.exists():
        pytest.skip("no results yet")
    text = (ROOT / "README.md").read_text()
    inner = text.split("<!-- results:start -->\n", 1)[1].split("<!-- results:end -->", 1)[0]
    assert inner == readme_table(json.loads(results_file.read_text()))
