"""Split queries by whether they carry exact terms, to see where hybrid gains or loses."""

import re

from .evaluate import paired_bootstrap

_EDGE = "?!,;:'\"()[]"


def query_type(query: str) -> str:
    """ "exact-term" if any word has a digit, an inner - _ . / : (paths, flags, versions, names) or is an
    acronym of 2+ capitals; otherwise "plain". These are the words keyword search matches exactly."""
    for raw in query.split():
        word = raw.strip(_EDGE).rstrip(".")
        if any(c.isdigit() for c in word) or re.search(r"\w[-_./:]\w|^/\w", word) or (len(word) >= 2 and word.isupper() and word.isalpha()):
            return "exact-term"
    return "plain"


def by_type(queries: dict[str, str], a: dict[str, float], b: dict[str, float]) -> dict[str, dict]:
    """Per query type: how many queries, and the mean difference (b - a) with its 95% interval."""
    groups: dict[str, list[str]] = {}
    for qid in sorted(a):
        groups.setdefault(query_type(queries[qid]), []).append(qid)
    out = {}
    for kind in ("exact-term", "plain"):
        qids = groups.get(kind, [])
        if qids:
            mean, lo, hi = paired_bootstrap({q: a[q] for q in qids}, {q: b[q] for q in qids})
            out[kind] = {"n": len(qids), "mean": mean, "lo": lo, "hi": hi}
    return out


def examples(queries: dict[str, str], a: dict[str, float], b: dict[str, float], n: int = 5) -> dict[str, list[dict]]:
    rows = [{"qid": q, "query": queries[q], "a": a[q], "b": b[q], "diff": b[q] - a[q]} for q in sorted(a)]
    gains = sorted((r for r in rows if r["diff"] > 0), key=lambda r: (-r["diff"], r["qid"]))[:n]
    losses = sorted((r for r in rows if r["diff"] < 0), key=lambda r: (r["diff"], r["qid"]))[:n]
    return {"gains": gains, "losses": losses}
