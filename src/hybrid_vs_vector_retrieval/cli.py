"""Hybrid vs vector retrieval experiment."""

import argparse
from pathlib import Path

from .data import DATASETS, load_dataset

CACHE = Path(".cache")


def fetch(_: argparse.Namespace) -> None:
    # Prints sizes only: no metrics before the full run (datasets were locked before any results).
    for name in DATASETS:
        ds = load_dataset(name, CACHE / "datasets")
        print(f"{name:18} docs={len(ds.corpus):>6} queries={len(ds.queries):>5} dropped={ds.dropped_queries}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="hvr", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch", help="download and verify the three datasets").set_defaults(func=fetch)
    args = parser.parse_args()
    args.func(args)
