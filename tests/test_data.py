import hashlib
from pathlib import Path

import pytest

from hybrid_vs_vector_retrieval import data
from hybrid_vs_vector_retrieval.data import FileSource, Source, load_dataset, load_local

TINY = Path(__file__).parent / "fixtures" / "tiny"
FILES = ["corpus.jsonl", "queries.jsonl", "qrels/test.tsv"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tiny_source(wrong_sha: bool = False) -> Source:
    return Source(files=tuple(FileSource(url=(TINY / f).as_uri(), sha256="0" * 64 if wrong_sha else sha(TINY / f), path=f) for f in FILES))


def test_load_local_parses_beir_layout():
    ds = load_local("tiny", TINY)
    assert sorted(ds.queries) == ["q1", "q2", "q3"]
    assert ds.corpus["d1"] == "Changing file permissions\nUse chmod 755 script.sh to make a script executable for everyone."
    assert ds.corpus["d5"].startswith("tar -czf")  # empty title adds no blank line
    assert ds.qrels["q3"] == {"d3": 1}  # zero-score judgements are not relevant


def test_missing_corpus_doc_in_qrels_is_dropped():
    ds = load_local("tiny", TINY)
    assert "q4" not in ds.queries and "q4" not in ds.qrels
    assert ds.dropped_queries == 1


def test_checksum_mismatch_raises_and_leaves_no_file(tmp_path):
    with pytest.raises(ValueError, match="checksum"):
        load_dataset("tiny", tmp_path, sources={"tiny": tiny_source(wrong_sha=True)})
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []


def test_verified_download_is_reused(tmp_path, monkeypatch):
    calls = []
    real = data._download
    monkeypatch.setattr(data, "_download", lambda url, dest: (calls.append(url), real(url, dest)))
    first = load_dataset("tiny", tmp_path, sources={"tiny": tiny_source()})
    second = load_dataset("tiny", tmp_path, sources={"tiny": tiny_source()})
    assert len(calls) == 3
    assert first == second and len(first.checksum) == 64
