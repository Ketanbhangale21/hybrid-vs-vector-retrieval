"""Download, verify and load the three locked datasets (BEIR layout, test split only)."""

import csv
import hashlib
import json
import os
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FileSource:
    url: str
    sha256: str
    path: str  # where the file lands, relative to the dataset's cache folder


@dataclass(frozen=True)
class Source:
    files: tuple[FileSource, ...]
    zip_root: str | None = None  # set for BEIR zips: the folder inside the zip that holds the dataset


@dataclass(frozen=True)
class Dataset:
    name: str
    corpus: dict[str, str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]
    checksum: str
    dropped_queries: int


BEIR = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"
HF_UNIX = "https://huggingface.co/datasets/mteb/cqadupstack-unix/resolve/3197b09145642430d9db451fcdc1e1987e54d74c"

# Locked before any results were seen (see the README). Checksums pin the exact files.
DATASETS: dict[str, Source] = {
    "scifact": Source(
        files=(FileSource(f"{BEIR}/scifact.zip", "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165", "scifact.zip"),),
        zip_root="scifact",
    ),
    "fiqa": Source(
        files=(FileSource(f"{BEIR}/fiqa.zip", "32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02", "fiqa.zip"),),
        zip_root="fiqa",
    ),
    "cqadupstack-unix": Source(
        files=(
            FileSource(f"{HF_UNIX}/corpus.jsonl", "fd1c0922dc036962440cfc9d440574ca0e22bfcbc5f6059072e7339fdb8d569e", "corpus.jsonl"),
            FileSource(f"{HF_UNIX}/queries.jsonl", "2ed3a6d73a03c06213e5f05f74126d7187528e9d26917d8562d312226947aea9", "queries.jsonl"),
            FileSource(f"{HF_UNIX}/qrels/test.tsv", "a7bd24ce081b0bb892602e9b0067017dc66fd03e7593563ad095cb3cd05e92ed", "qrels/test.tsv"),
        )
    ),
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path) -> None:
    urllib.request.urlretrieve(url, dest)


def _fetch(file: FileSource, folder: Path) -> Path:
    dest = folder / file.path
    if dest.exists() and _sha256(dest) == file.sha256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    try:
        _download(file.url, part)
        got = _sha256(part)
        if got != file.sha256:
            raise ValueError(f"checksum mismatch for {file.url}: expected {file.sha256}, got {got}")
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)
    return dest


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_local(name: str, root: Path, checksum: str = "") -> Dataset:
    """Parse an extracted BEIR folder: corpus.jsonl, queries.jsonl, qrels/test.tsv."""
    corpus = {}
    for row in _read_jsonl(root / "corpus.jsonl"):
        title, text = (row.get("title") or "").strip(), (row.get("text") or "").strip()
        corpus[str(row["_id"])] = f"{title}\n{text}" if title else text

    qrels: dict[str, dict[str, int]] = {}
    with (root / "qrels" / "test.tsv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if int(row["score"]) > 0:
                qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = int(row["score"])

    # Judgements pointing at documents that are not in the corpus can never be retrieved: drop them,
    # and drop any query left with nothing relevant. The count is reported with the results.
    kept = {q: {d: s for d, s in rel.items() if d in corpus} for q, rel in qrels.items()}
    kept = {q: rel for q, rel in kept.items() if rel}
    all_queries = {str(r["_id"]): r["text"] for r in _read_jsonl(root / "queries.jsonl")}
    queries = {q: all_queries[q] for q in sorted(kept) if q in all_queries}
    kept = {q: kept[q] for q in queries}
    return Dataset(name, corpus, queries, kept, checksum, dropped_queries=len(qrels) - len(kept))


def load_dataset(name: str, cache_dir: Path, sources: dict[str, Source] = DATASETS) -> Dataset:
    source = sources[name]
    folder = Path(cache_dir) / name
    paths = [_fetch(f, folder) for f in source.files]
    checksum = hashlib.sha256("".join(f.sha256 for f in source.files).encode()).hexdigest()
    root = folder
    if source.zip_root:
        root = folder / source.zip_root
        if not (root / "corpus.jsonl").exists():
            with zipfile.ZipFile(paths[0]) as z:
                z.extractall(folder)
    return load_local(name, root, checksum)
