---
name: rag-evaluation
description: Guides reproducible retrieval evaluation, ground-truth labeling, Recall@K, MRR, answer correctness, and citation verification for DocMind AI.
---

# RAG Evaluation Skill

## Purpose

Guide all retrieval and RAG evaluation work for DocMind AI. Ensures metrics are reproducible, ground-truth labels are valid, and result provenance (mocked vs cached vs offline vs live) is clearly distinguished.

## Evaluation Metrics

| Metric | Formula | What It Measures |
|--------|---------|------------------|
| Recall@1 | % of queries where relevant chunk is in top 1 | Top result relevance |
| Recall@3 | % of queries where relevant chunk is in top 3 | Top-3 result relevance |
| MRR | Mean of 1/rank for first relevant result | Ranking quality |

## Ground-Truth Labeling

Ground-truth is defined as `(query, relevant_chunk_ids)` pairs in `src/evaluate_retrieval.py::EVAL_SET`.

Example:
```python
("What technologies were used to develop StockSense?", ["sample.pdf:p1:c2"])
```

Rules for ground truth:
- Each query must map to at least one relevant chunk ID.
- Chunk IDs must match the format `{source}:p{page}:c{index}`.
- Relevant chunks must actually contain the answer to the query.
- Label based on document content, not on retrieval output.

## Retrieval Methods to Evaluate

1. **BM25 (Keyword)** — Works offline, no credentials needed.
2. **Semantic (Dense)** — Requires Gemini embedding API + `semantic_index.json`.
3. **Hybrid RRF** — BM25 + Semantic fused via RRF (k=60).
4. **Hybrid Qdrant** — BM25 + Qdrant vector search fused via RRF.

## Result Provenance Labeling

Clearly distinguish result types in all evaluation output:

| Type | Description |
|------|-------------|
| **Mocked** | API calls replaced with mock objects in unit tests |
| **Cached** | Results from pre-existing `semantic_index.json` or Qdrant |
| **Offline** | BM25 only, no external API calls |
| **Live** | Real API calls to Gemini or Qdrant cloud |

**Never claim live cloud functionality based on mocked/offline results.**

## Files Involved

- `src/evaluate_retrieval.py` — Benchmark script (Recall@1, Recall@3, MRR)
- `src/hybrid_search.py` — Retrieval implementations (BM25, semantic, RRF)
- `src/qdrant_store.py` — Qdrant search (`search_ranked`)
- `tests/test_retrieval.py` — Retrieval unit tests
- `tests/test_rag_accuracy.py` — RAG accuracy matrix tests

## Running Evaluation

```powershell
# BM25 only (offline, no credentials needed)
.\.venv\Scripts\python.exe src/evaluate_retrieval.py

# With GEMINI_API_KEY set: includes Semantic and Hybrid
.\.venv\Scripts\python.exe src/evaluate_retrieval.py
```

## Regression Test Requirements

- All 42 tests in `tests/` must pass.
- Add new eval queries to `EVAL_SET` when new documents are added.
- Update ground-truth labels if chunking strategy changes.
- Distinguish mocked vs live results in test assertions.

## Known Limitations (from previous agent)

- BM25 Recall@1 reported as 0.40 — verify methodology.
- Hybrid Recall@1 reported as 0.80 — requires inspection of evaluation method.
- Fixed-word chunking can mix content from adjacent sections.
- Eval set is small (6 queries) — expand for better coverage.