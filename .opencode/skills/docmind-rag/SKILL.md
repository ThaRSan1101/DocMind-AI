---
name: docmind-rag
description: Guides changes to PDF extraction, chunking, embeddings, BM25, Qdrant, RRF, Gemini answer generation, and citations for the DocMind AI project.
---

# DocMind RAG Skill

## Purpose

Guide all changes to the RAG pipeline components: PDF extraction, chunking, embeddings, BM25, Qdrant vector storage, RRF fusion, Gemini answer generation, and source citations.

## Architecture Preservation Rules

- **Preserve custom BM25** in `src/hybrid_search.py` — do not replace with third-party ranking libraries.
- **Preserve custom RRF fusion** (k=60) in `src/hybrid_search.py`.
- **Preserve raw REST API calls** (urllib) for Gemini and Qdrant — do not switch to official SDKs without approval.
- **No PyMuPDF** — use pypdf only for PDF extraction.
- **Keep 150-word / 30-word overlap** chunking strategy in `src/chunk_pages.py`.

## Safe Change Guidelines

### PDF Extraction (`src/prepare_pages.py`, `app.py::extract_pages_from_bytes`)
- Use pypdf only.
- Handle scanned/empty PDFs gracefully (return no-text pages, skip empty).
- Preserve page numbers and source filenames in metadata.

### Chunking (`src/chunk_pages.py`, `app.py::chunk_pages`)
- Chunk size: 150 words, overlap: 30 words.
- Chunk ID format: `{source}:p{page}:c{index}`.
- Include `word_count` and `chunk_index` in chunk metadata.

### Embeddings (`src/semantic_search.py`)
- Model: `gemini-embedding-001`, 768 dimensions.
- Task types: `RETRIEVAL_DOCUMENT` for indexing, `RETRIEVAL_QUERY` for search.
- Validate vector dimensions before storage.
- Handle API errors (HTTPError, URLError) with clear messages.

### Qdrant (`src/qdrant_store.py`)
- Collection: `docmind_chunks_768_v1`, 768-dim, Cosine distance.
- Point IDs: UUID5 deterministic (`uuid.uuid5(uuid.NAMESPACE_URL, "docmind:" + chunk_id)`).
- Batch uploads: 20 points per batch.
- Payload fields: `chunk_id`, `source`, `page`, `text`.
- Server-side payload filtering by `source` field for document-scoped search.
- Validate embeddings before upload (dimensions, finite values, no stale data).

### BM25 (`src/hybrid_search.py`)
- Tokenizer: `re.findall(r"\w+", text.casefold())`.
- Parameters: k1=1.5, b=0.75.
- Return empty list for empty chunks, empty questions, or no matches.
- Return `(chunk_id, score)` tuples sorted by score descending.

### RRF Fusion (`src/hybrid_search.py::rrf_fuse`)
- Formula: `1 / (k + rank)` with k=60.
- Accept multiple ranked lists.
- Return sorted `(chunk_id, score)` tuples.

### Hybrid Search (`src/hybrid_search.py::hybrid_qdrant_ranked`)
- Combine BM25 + Qdrant semantic via RRF.
- Auto-detect source if all chunks belong to a single document.
- Fall back to BM25 if Qdrant is unavailable.

### Answer Generation (`src/rag_answer.py`)
- Model: `gemini-2.5-flash` (or `GEMINI_GENERATION_MODEL` env var).
- Temperature: 0.1.
- Strict grounding: answer only from provided context.
- NO_ANSWER: `"I couldn't find that information in the uploaded documents."`.
- Context format: `[SOURCE N]` delimiters with file, page, and text.
- Citations: reference number, source filename, page number.

## Regression Tests

Before and after any RAG change, run:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Key test files:
- `tests/test_retrieval.py` — BM25, RRF, Qdrant search unit tests
- `tests/test_multi_pdf_e2e.py` — End-to-end pipeline tests
- `tests/test_rag_accuracy.py` — RAG accuracy matrix tests
- `tests/test_ui.py` — Streamlit UI integration tests

All 69 tests must pass. Do not claim a change is complete if any test fails.