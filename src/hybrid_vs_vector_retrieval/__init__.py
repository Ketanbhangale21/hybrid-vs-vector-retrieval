"""Does adding BM25 keyword search to dense vector retrieval help?"""

# A ranked result list per query: query id -> document id -> score.
Run = dict[str, dict[str, float]]
