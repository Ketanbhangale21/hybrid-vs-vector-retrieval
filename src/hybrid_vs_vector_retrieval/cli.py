"""Hybrid vs vector retrieval experiment."""

import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

from .data import DATASETS, load_dataset
from .evaluate import METRICS
from .pipeline import ALPHAS, DEPTH, MODEL, MODEL_REVISION, QUERY_PREFIX, RRF_K, run_dataset
from .report import chart, sync_readme, write_results
from .retrieve import BM25_PARAMS

CACHE = Path(".cache")
RESULTS = Path("results")


def fetch(_: argparse.Namespace) -> None:
    # Prints sizes only: no metrics before the full run (datasets were locked before any results).
    for name in DATASETS:
        ds = load_dataset(name, CACHE / "datasets")
        print(f"{name:18} docs={len(ds.corpus):>6} queries={len(ds.queries):>5} dropped={ds.dropped_queries}")


def run(args: argparse.Namespace) -> None:
    import torch
    from sentence_transformers import SentenceTransformer

    device = args.device if args.device != "auto" else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = SentenceTransformer(MODEL, revision=MODEL_REVISION, device=device)

    def embedder(texts: list[str]):
        return model.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)

    blocks = {}
    for name in args.datasets:
        started = time.time()
        blocks[name] = run_dataset(load_dataset(name, CACHE / "datasets"), embedder, MODEL_REVISION, CACHE, device=device)
        print(f"{name}: done in {time.time() - started:.0f}s")

    meta = {
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "query_prefix": QUERY_PREFIX,
        "bm25": BM25_PARAMS,
        "rrf_k": RRF_K,
        "depth": DEPTH,
        "weighted_alphas": ALPHAS,
        "metrics": METRICS,
        "bootstrap": {"resamples": 10_000, "seed": 0, "interval": "95% percentile"},
        "device": device,
        "versions": {p: version(p) for p in ("bm25s", "sentence-transformers", "torch", "ir-measures", "numpy")},
    }
    out = Path(args.out)
    write_results(blocks, meta, out)
    results = json.loads((out / "results.json").read_text())
    chart(results, out / "chart.png")
    if out.resolve() == RESULTS.resolve():
        sync_readme(Path("README.md"), results)
    print(f"wrote {out}/results.json, summary.md, chart.png")


def main() -> None:
    parser = argparse.ArgumentParser(prog="hvr", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch", help="download and verify the three datasets").set_defaults(func=fetch)
    p = sub.add_parser("run", help="run the full experiment and write results/")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    p.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    p.add_argument("--out", default=str(RESULTS))
    p.set_defaults(func=run)
    args = parser.parse_args()
    args.func(args)
