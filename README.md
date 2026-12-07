# Hybrid vs vector retrieval: when does adding BM25 help?

Every RAG team ends up debating whether to add keyword search (BM25) to vector search. This repo measures it on three public benchmarks with different kinds of text, using the same documents, queries and settings for every option, with paired confidence intervals.

**Answer: in this experiment, hybrid was not a free win.** Fusing BM25 and vector results with equal weight (reciprocal rank fusion) never clearly beat vector search alone:
- **SciFact (science claims):** no clear difference from dense (+0.007, 95% interval [−0.014, +0.028]). Hybrid did find slightly more relevant documents in its top 100 (Recall@100 0.965 vs 0.942; that difference was not significance-tested).
- **FiQA (financial Q&A) and Unix StackExchange questions:** equal-weight hybrid scored clearly below dense alone, by 0.038 and 0.043 nDCG@10.
- **What went with it:** SciFact, the only dataset where hybrid held level, was also the one where BM25 came closest to dense (0.676 vs 0.713). On the other two, BM25 trailed by 0.12–0.17. Queries full of exact terms (numbers, paths, flags, acronyms) did not change the picture: hybrid lost on both kinds of query in FiQA and Unix. With three datasets, this is an observation, not a rule.
- **Leaning the fusion towards the dense side** (60–80% weight) scored slightly above dense on all three. But that weight was read off the test queries themselves, so it is a hint, not a result. Claiming it would need a separate tuning split.

The practical takeaway: **measure BM25 and dense separately on your own golden set before fusing them.** Here, where BM25 was far behind, equal-weight fusion dragged the better system down.

## Results

<!-- results:start -->
| Dataset | Text | Queries | BM25 | Dense | Hybrid (RRF) | Hybrid − Dense, 95% CI | Verdict |
|---|---|---:|---:|---:|---:|---|---|
| SciFact | science claims | 300 | 0.676 | 0.713 | 0.720 | +0.007 [-0.014, +0.028] | no clear difference |
| FiQA-2018 | financial Q&A | 648 | 0.238 | 0.404 | 0.365 | -0.038 [-0.056, -0.020] | hybrid worse |
| CQADupStack unix | Unix commands & errors | 1072 | 0.270 | 0.388 | 0.345 | -0.043 [-0.058, -0.027] | hybrid worse |

nDCG@10, higher is better. The interval is a paired bootstrap over queries (10,000 resamples).

| Dataset | Exact-term queries: hybrid − dense | Plain queries: hybrid − dense |
|---|---|---|
| SciFact | +0.001 [-0.025, +0.026] (n=195) | +0.019 [-0.019, +0.056] (n=105) |
| FiQA-2018 | -0.050 [-0.084, -0.017] (n=247) | -0.031 [-0.052, -0.010] (n=401) |
| CQADupStack unix | -0.048 [-0.077, -0.020] (n=331) | -0.040 [-0.059, -0.021] (n=741) |
<!-- results:end -->

![nDCG@10 for weighted fusion across α, against fixed BM25, dense and RRF lines](results/chart.png)

*Bold lines are the three fixed options. The grey curve is weighted fusion at each α, shown only to illustrate sensitivity; it was never used to pick a winner. Each panel has its own y-axis.*

## Where hybrid helps, and where it hurts

Per query, hybrid trades wins and losses with dense. Below are the largest swings in each direction, with the change in nDCG@10 going from dense to hybrid. The retrieved documents were not inspected, so *why* each query moved is not claimed here. A plausible reading is that the gains are literal matches the dense model missed, and the losses are keyword-heavy but off-topic documents that BM25 pushed into the top 10.

| Dataset | Query | Dense → Hybrid |
|---|---|---|
| FiQA | Regarding Australian CBS takeover of TEN | +1.00 |
| FiQA | How common is “pass-through” health insurance? | −1.00 |
| Unix | Is there a root password on OS X and Ubuntu? | +1.00 |
| Unix | How to display meminfo in megabytes in top? | −1.00 |
| SciFact | CCL19 is absent within dLNs. | +0.70 |
| SciFact | Silencing of Bcl2 is important for the maintenance and progression of tumors. | −0.70 |

`results/results.json` stores the five biggest gains and losses per dataset. A rerun regenerates every number in this README.

## Method

Every option sees the same documents, the same queries and the same relevance judgements. Only the retrieval method changes.

**Datasets.** All three were fixed before any results were seen, and all use the test split. Each comes with known relevant documents per query, which serve as the golden set.

| Dataset | Documents | Test queries | Kind of text | Source |
|---|---:|---:|---|---|
| SciFact | 5,183 | 300 | scientific claims vs paper abstracts | [BEIR](https://github.com/beir-cellar/beir) |
| FiQA-2018 | 57,638 | 648 | financial questions vs forum answers | [BEIR](https://github.com/beir-cellar/beir) |
| CQADupStack `unix` | 47,382 | 1,072 | Unix StackExchange questions: commands, flags, error messages | [`mteb/cqadupstack-unix`](https://huggingface.co/datasets/mteb/cqadupstack-unix) |

The files are downloaded at run time and checked against pinned SHA-256 checksums. None are redistributed in this repo.

**Retrieval options.**
- **BM25:** Lucene-style BM25 (`bm25s`) with k1 = 0.9 and b = 0.4 (Pyserini's BEIR defaults), English stopwords and a Snowball stemmer. As a sanity check, the BM25 scores here land within about 0.01 nDCG@10 of the published BEIR BM25 baselines.
- **Dense:** [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5), with the revision pinned. Queries get BGE's retrieval instruction prefix and documents are embedded as-is. Vectors are L2-normalised and ranked by cosine similarity, with exact search and no approximate index.
- **Hybrid (RRF):** reciprocal rank fusion of the BM25 and dense top 100, `score = Σ 1 / (60 + rank)`. The constant k = 60 is the standard value and was fixed in advance, not tuned. It's about 20 lines in [`fusion.py`](src/hybrid_vs_vector_retrieval/fusion.py).
- **Weighted fusion (sensitivity only):** `α · dense + (1 − α) · BM25` after per-query min-max normalisation, for α = 0.1 … 0.9. It appears in the chart to show how sensitive the result is to the weighting. It is never used to pick a winner, because choosing α on the test queries would be tuning on the test set.

**Metrics.** nDCG@10 is the primary metric, as in BEIR, alongside Recall@100 and MRR@10, all computed with [`ir-measures`](https://github.com/terrierteam/ir_measures). Every judged query counts, and a query with no hits scores 0.

**Statistics.** Differences are paired per query. The 95% interval is a percentile bootstrap over queries (10,000 resamples, seed 0). When the interval includes zero, the verdict is "no clear difference".

**Query types.** A query counts as *exact-term* if any word contains a digit, an inner `-` `_` `.` `/` `:` (paths, flags, versions, file names), or is an acronym of two or more capitals. Otherwise it is *plain*. This is a simple heuristic for "has words a keyword index matches literally", stated here so it can be checked.

## Limitations

- **One small embedding model.** A larger model may close some of the gap that BM25 fills. The question here is what hybrid adds to a typical small, free model.
- **Incomplete judgements.** BEIR's relevance judgements are incomplete, so a relevant document that was never judged counts as a miss for every method alike.
- **English only.** There is also no reranker and no query rewriting, which are deliberately out of scope.
- **The query-type split is a heuristic.** It explains the pattern, but it is not a causal test.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/). No API keys and no paid services.

```bash
uv sync
uv run hvr run            # downloads ≈200 MB once, then writes results/ and updates the table above
uv run pytest             # unit tests on a tiny fixture
```

On an Apple M-series Mac, the first full run took about 12 minutes on the GPU (`--device mps`, the default when available), model download excluded. On CPU (`--device cpu`), SciFact alone took about 3 minutes. Scaling by document count, a full CPU run would take roughly an hour (not measured). CPU and GPU produced identical scores on SciFact. Embeddings are cached in `.cache/`, so reruns take a few minutes.

## Licence

Code: MIT. The datasets keep their own licences; see each source above.
