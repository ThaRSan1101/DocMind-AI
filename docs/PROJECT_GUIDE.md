# DocMind AI — Project Guide (Beginner-Friendly)

Welcome! This guide explains what DocMind AI is, how it works, what has been built, and how to understand the codebase.

---

## 1. What Does DocMind AI Do?

DocMind AI lets you upload multiple PDF documents and ask natural-language questions about them. It extracts text from the PDFs, finds the most relevant passages using both keyword and semantic vector search, and generates grounded answers with filename and page citations.

**Example:**
- Upload two PDFs (e.g., `eval_nimbus_cloud.pdf` and `eval_solaris_analytics.pdf`)
- Ask: `"What are the RTO and RPO disaster recovery targets for Nimbus Cloud?"`
- Get a structured answer citing `[SOURCE 1]` with the exact PDF filename and page number.

---

## 2. Current Development Status

| Area | Status |
|------|--------|
| Core RAG pipeline (extract, chunk, embed, Qdrant, BM25, RRF, Gemini) | ✅ Built and live-verified |
| Persistent SQLite storage (`data/docmind.db`) & chat history | ✅ Built and verified |
| Automated unit & UI integration tests | ✅ 90/90 passing |
| Streamlit Dark Mode Only UI | ✅ Built and runtime-verified |
| Retrieval benchmark (`src/evaluate_retrieval.py`) | ✅ Measured on 14 test queries |
| GitHub publication | ⏳ Ready for user review & commit |

---

## 3. How It Works (Step by Step)

1. **PDF Upload**: Upload one or multiple PDFs on the **Documents** page or directly via the `+` button in the chat input.
2. **Text Extraction (`pypdf`)**: Extracts text page-by-page while preserving source filename and page number.
3. **Section & Sentence-Aware Chunking (`src/chunk_pages.py`)**: Splits text into chunks up to 150 words (with 30-word overlap on long sections), avoiding splitting across section headings or mid-sentence where possible.
4. **Gemini Embeddings (`src/semantic_search.py`)**: Generates 768-dimensional vectors using `gemini-embedding-001` via raw REST (`urllib`) with bounded retries on `429`/`503`.
5. **Qdrant Cloud Vector Store (`src/qdrant_store.py`)**: Stores vectors with metadata (`chunk_id`, `source`, `page`, `text`) in `docmind_chunks_768_v1` with a `keyword` payload index on `source` for server-side document filtering.
6. **SQLite Persistence (`src/db.py`)**: Saves document records (with stable `document_id`, SHA-256 hash, status `Ready`/`BM25 only`/`Processing`/`Failed`), conversations, messages, citations, and active scope in `data/docmind.db`.
7. **Hybrid Search + RRF (`src/hybrid_search.py`)**: Combines custom BM25 (`k1=1.5, b=0.75`) and Qdrant cosine similarity using Reciprocal Rank Fusion (`k=60`), scoped strictly to the selected document or across all ready documents.
8. **Grounded Gemini Generation (`src/rag_answer.py`)**: Sends top-ranked `[SOURCE X]` excerpts to `gemini-3.5-flash-lite` (with automatic fallback on `404`/`429`/`503` and strict `NO_ANSWER` refusal when evidence is missing).
9. **Citations & Persistence**: Displays `[SOURCE X]` filename/page badges, a **Copy answer** popover, and preserves chats across browser refreshes and app restarts.

---

## 4. Important Files and What They Do

| File | Purpose |
|------|---------|
| `app.py` | Main Streamlit Dark Mode application, UI pages, PDF upload pipeline, RAG orchestration |
| `src/db.py` | Local SQLite persistence for documents, conversations, messages, and app state |
| `src/env_config.py` | Shared `.env` loader used by `app.py` and all CLI scripts |
| `src/http_retry.py` | Bounded retry helper (`429`/`503` exponential backoff + `Retry-After`; no auth retries) |
| `src/chunk_pages.py` | Heading/sentence-aware sliding-window chunker (150w / 30w overlap) |
| `src/semantic_search.py` | Gemini `gemini-embedding-001` REST client + local `semantic_index.json` sync |
| `src/qdrant_store.py` | Qdrant Cloud REST client, payload index setup, upsert, delete, and filtered query |
| `src/hybrid_search.py` | Custom BM25, RRF fusion, deduplication, and broad summary/comparison coverage |
| `src/rag_answer.py` | `[SOURCE X]` context builder, grounded prompt, and Gemini generation with fallback |
| `src/evaluate_retrieval.py` | Benchmark computing Recall@1, Recall@3, MRR, and latency |
| `src/generate_test_pdfs.py` | Generates non-sensitive synthetic PDFs in `data/test_pdfs/` |
| `tests/` | 90 automated unit, resilience, persistence, and Streamlit `AppTest` integration tests |

---

## 5. How to Run the App and Tests

```powershell
cd "F:\Git Projects\DocMind-AI"
.\.venv\Scripts\Activate.ps1

# Run the Streamlit app
streamlit run app.py

# Run all automated tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Run retrieval evaluation on non-sensitive test PDFs
.\.venv\Scripts\python.exe src/evaluate_retrieval.py --dataset test_pdfs
```
