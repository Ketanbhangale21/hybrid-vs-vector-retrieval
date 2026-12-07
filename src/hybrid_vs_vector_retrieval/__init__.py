"""Where does hybrid (BM25 + vector) retrieval beat vector search alone?"""

# A ranked result list per query: query id -> document id -> score.
Run = dict[str, dict[str, float]]
