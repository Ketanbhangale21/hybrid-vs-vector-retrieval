# Hybrid vs vector retrieval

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
