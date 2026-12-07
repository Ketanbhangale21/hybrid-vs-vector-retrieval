"""Committed outputs: results.json, summary.md, chart.png, and the table inside README.md."""

import json
from pathlib import Path

START, END = "<!-- results:start -->\n", "<!-- results:end -->"
LABELS = {
    "scifact": ("SciFact", "science claims"),
    "fiqa": ("FiQA-2018", "financial Q&A"),
    "cqadupstack-unix": ("CQADupStack unix", "Unix commands & errors"),
}


def verdict(d: dict) -> str:
    if d["lo"] > 0:
        return "hybrid better"
    if d["hi"] < 0:
        return "hybrid worse"
    return "no clear difference"


def _signed(x: float) -> str:
    return f"{x:+.3f}"


def _ci(d: dict) -> str:
    return f"{_signed(d['mean'])} [{_signed(d['lo'])}, {_signed(d['hi'])}]"


def readme_table(results: dict) -> str:
    lines = [
        "| Dataset | Text | Queries | BM25 | Dense | Hybrid (RRF) | Hybrid − Dense, 95% CI | Verdict |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for name, b in results["datasets"].items():
        label, kind = LABELS.get(name, (name, ""))
        m = {k: v["nDCG@10"] for k, v in b["metrics"].items()}
        d = b["delta"]["hybrid_vs_dense"]
        scores = f"{m['bm25']:.3f} | {m['dense']:.3f} | {m['hybrid_rrf']:.3f}"
        lines.append(f"| {label} | {kind} | {b['n_queries']} | {scores} | {_ci(d)} | {verdict(d)} |")
    lines += [
        "",
        "nDCG@10, higher is better. The interval is a paired bootstrap over queries (10,000 resamples).",
        "",
        "| Dataset | Exact-term queries: hybrid − dense | Plain queries: hybrid − dense |",
        "|---|---|---|",
    ]
    for name, b in results["datasets"].items():
        cells = []
        for kind in ("exact-term", "plain"):
            t = b["by_type"].get(kind)
            cells.append(f"{_ci(t)} (n={t['n']})" if t else "–")
        lines.append(f"| {LABELS.get(name, (name,))[0]} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines) + "\n"


def write_results(blocks: dict[str, dict], meta: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    results = {"datasets": blocks, "meta": meta}
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    (out / "summary.md").write_text(readme_table(results))


def sync_readme(readme: Path, results: dict) -> None:
    text = readme.read_text()
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    readme.write_text(head + START + readme_table(results) + END + tail)


def chart(results: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(results["datasets"])
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.6), squeeze=False)
    fixed = (("bm25", "#8a8f98", "--", "BM25"), ("dense", "#1f4fd1", "-", "Dense"), ("hybrid_rrf", "#c2410c", "-", "Hybrid (RRF)"))
    for ax, name in zip(axes[0], names, strict=True):
        b = results["datasets"][name]
        alphas = [float(a) for a in b["sweep"]]
        # Muted on purpose: the sweep was read off the test queries, so it shows sensitivity, not a result.
        ax.plot(alphas, list(b["sweep"].values()), marker=".", color="#9aa3b2", linewidth=1, label="weighted fusion (not tuned)")
        for method, colour, style, label in fixed:
            ax.axhline(b["metrics"][method]["nDCG@10"], color=colour, linestyle=style, linewidth=2, label=label)
        ax.set_title(LABELS.get(name, (name,))[0])
        ax.set_xlabel("α (weight on dense)")
        ax.set_ylabel("nDCG@10")
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Fixed options (bold lines) and weighted-fusion sensitivity (grey). Y-axes differ per panel.", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150, metadata={"Software": None})
    plt.close(fig)
