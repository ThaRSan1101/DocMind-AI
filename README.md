# DocMind AI — Multi-PDF Hybrid RAG Assistant

## 1. Project Overview

**DocMind AI** is a Multi-PDF Document Question-Answering (RAG) web application built with **Python**, **Streamlit**, **Google Gemini**, **Qdrant Cloud**, custom **BM25 + Reciprocal Rank Fusion (RRF)**, and **SQLite**. Users can upload one or multiple PDFs, ask natural-language questions scoped to a single PDF or across all uploaded documents, receive grounded answers with exact filename and page citations, and resume saved conversations across browser refreshes and application restarts.

---

## 2. Main Features

- **Multi-PDF Upload & Deduplication**: Upload single or multiple PDFs from the **Documents** page or directly via the `+` attachment button in the chat input. SHA-256 file hashing skips identical re-uploads and safely replaces modified PDFs that reuse a filename.
- **Heading & Sentence-Aware Chunking**: Extracts text page-by-page using `pypdf` and splits into overlapping windows (150 words, 30-word overlap) while respecting section headings and sentence boundaries.
- **Hybrid Retrieval (BM25 + Qdrant Cloud + RRF)**: Combines a custom pure-Python BM25 lexical ranker with 768-dimensional Gemini dense vector search on Qdrant Cloud using Reciprocal Rank Fusion (`k=60`).
- **Single-PDF Focus & All-Documents Comparison**: Focus retrieval strictly on one document (enforced on both BM25 and Qdrant via server-side `keyword` payload filtering) or query across all ready documents, with expanded multi-document coverage for summaries and comparisons.
- **Strictly Grounded Gemini Generation**: Uses `gemini-3.5-flash-lite` (with bounded `429`/`503` retries and model fallback) at temperature `0.1`, returning `[SOURCE X]` citations or an explicit no-answer message (`I couldn't find that information in the uploaded documents.`) when evidence is missing.
- **Persistent SQLite History & State**: Stores document indexing status (`Ready`, `BM25 only`, `Processing`, `Failed`), conversations, messages, citations, active document scope, and `Top-K` depth in local SQLite (`data/docmind.db`), surviving browser refreshes and server restarts.
- **Permanent Dark Mode UI**: High-contrast Dark Mode Only Streamlit interface with a **Copy answer** popover, visible BM25-only fallback notices, and on-demand live connection verification in **Settings**.

---

## 3. Technology Stack

| Layer | Technology |
|-------|------------|
| Language | Python 3.10+ (verified on Python 3.14) |
| Frontend | Streamlit `>=1.67.0` (Dark Mode Only) |
| PDF Extraction | `pypdf >=7.1.1` |
| Chunking | Custom heading/sentence-aware sliding window (`150` words / `30`-word overlap) |
| Embeddings | Google Gemini `gemini-embedding-001` (`768`-dim, raw REST via `urllib`) |
| Vector Database | Qdrant Cloud (`768`-dim Cosine, `source` keyword payload index, raw REST via `urllib`) |
| Lexical Search | Custom pure-Python BM25 (`k1=1.5`, `b=0.75`) |
| Fusion | Custom Reciprocal Rank Fusion (`k=60`) + near-duplicate suppression |
| Answer Generation | Google Gemini `gemini-3.5-flash-lite` (`temperature=0.1`, bounded retries & fallback) |
| Persistence | Local SQLite (`data/docmind.db`) + synced local JSON (`chunks.json`, `semantic_index.json`) |
| Testing | Python `unittest` + Streamlit `AppTest` (`90` automated tests) |

---

## 4. Architecture Diagram

```
                        ┌────────────────────────────┐
                        │     Uploaded PDF(s)        │
                        └─────────────┬──────────────┘
                                      │ pypdf (page-by-page)
                        ┌─────────────▼──────────────┐
                        │ Heading & Sentence-Aware   │
                        │ Chunking (150w / 30w)      │
                        └──────┬──────────────┬──────┘
                               │              │
               ┌───────────────▼──┐        ┌──▼───────────────────────┐
               │ SQLite Metadata  │        │ Gemini gemini-embedding- │
               │ & Chunks Store   │        │ 001 (768-dim REST API)   │
               └───────┬──────────┘        └──────────┬───────────────┘
                       │                              │
                       │                   ┌──────────▼───────────────┐
                       │                   │ Qdrant Cloud Collection  │
                       │                   │ (source keyword index)   │
                       │                   └──────────┬───────────────┘
                       │                              │
            User Query ┴──────────────────────────────┴──► Scoped Retrieval
                       │                              │
               ┌───────▼──────────┐        ┌──────────▼───────────────┐
               │ Custom BM25      │        │ Qdrant Cosine Similarity │
               │ (k1=1.5, b=0.75) │        │ (768-dim filtered search)│
               └───────┬──────────┘        └──────────┬───────────────┘
                       └──────────────┬───────────────┘
                                      ▼
                       ┌──────────────────────────────┐
                       │ Reciprocal Rank Fusion (k=60)│
                       │ + Multi-Doc Broad Coverage   │
                       └──────────────┬───────────────┘
                                      ▼
                       ┌──────────────────────────────┐
                       │ Grounded Prompt [SOURCE X]   │
                       │ Gemini Generation (temp=0.1) │
                       └──────────────┬───────────────┘
                                      ▼
                       ┌──────────────────────────────┐
                       │ Answer + Page Citations +    │
                       │ SQLite Chat History Save     │
                       └──────────────────────────────┘
```

---

## 5. PDF Upload and Indexing Workflow

1. **Duplicate / Replacement Check**: Computes SHA-256 of uploaded PDF bytes. Identical re-uploads are skipped; modified content under an existing filename replaces old chunks, embeddings, and Qdrant points (`prune_source_except`).
2. **State Tracking**: Records `processing` in SQLite `documents` (`src/db.py`).
3. **Extraction & Chunking**: Extracts non-empty pages via `pypdf` and builds chunks with `{chunk_id, source, page, chunk_index, text, word_count, file_hash, document_id}`.
4. **Vector Embedding & Upsert**: Generates 768-dim vectors (`RETRIEVAL_DOCUMENT`), ensures the Qdrant collection and `source` `keyword` payload index exist, upserts deterministic UUID5 points in batches of 20, and updates `semantic_index.json` and `chunks.json`.
5. **Final Status**: Marks the document `ready` only after all steps succeed (or `bm25_only` if credentials are missing; `failed` with `error_reason` on error, leaving existing ready documents intact).

---

## 6. Hybrid Retrieval Explanation

- **BM25 (`src/hybrid_search.py::bm25_ranked`)**: Tokenizes with `re.findall(r"\w+", text.casefold())` and ranks exact term matches with IDF weighting (`k1=1.5`, `b=0.75`). Works completely offline as a fallback if Qdrant is unavailable.
- **Dense Semantic Search (`src/qdrant_store.py::search_ranked`)**: Embeds the query with `taskType="RETRIEVAL_QUERY"` and queries Qdrant Cloud with a server-side `source` filter (single document or active local document list).
- **Reciprocal Rank Fusion (`rrf_fuse`)**: Scores each candidate as $\sum \frac{1}{60 + \text{rank}}$ across BM25 and Qdrant rank lists, deduplicates near-identical chunks, and expands coverage across every document in scope for summary or cross-document comparison queries.

---

## 7. Gemini Answer-Generation Workflow

`src/rag_answer.py` formats retrieved chunks inside `[SOURCE N] ... [/SOURCE N]` blocks containing the PDF filename and page number, and sends them to Gemini (`temperature=0.1`, `maxOutputTokens=2048`).

- **Resilience (`src/http_retry.py`)**: Bounded retries with exponential backoff and `Retry-After` handling on `429`/`503`; fast-fail (no retry) on `401`/`403`; automatic fallback across configured generation models on `404` or exhausted `429`/`503` (`gemini-3.5-flash-lite` → `gemini-3.1-flash-lite` → `gemini-flash-lite-latest` → `gemini-3.5-flash` → `gemini-3.8-flash`).
- **Hallucination Guardrail**: Instructs the model to rely strictly on provided context and respond exactly `"I couldn't find that information in the uploaded documents."` when evidence is absent (suppressing source pills on no-answer responses).

---

## 8. SQLite Persistence

`src/db.py` manages local persistence in `data/docmind.db` (ignored by Git):

- **`documents`**: `document_id` (UUID5), `original_filename`, `file_hash`, `storage_ref`, `page_count`, `chunk_count`, `indexing_status`, `error_reason`, timestamps.
- **`conversations`**: `conversation_id`, `title`, `scope_type` (`single_document` or `all_documents`), `document_id`, `document_name`, timestamps.
- **`messages`**: `message_id`, `conversation_id` (FK), `seq`, `role`, `content`, `sources_json`, `note`, timestamp.
- **`app_state`**: `active_conversation_id`, `active_doc`, `top_k`.

Active conversations and document scopes sync with `?chat=<conversation_id>` and SQLite so chats survive both browser refresh and Streamlit restarts.

---

## 9. Installation Instructions

```powershell
git clone https://github.com/your-username/DocMind-AI.git
cd DocMind-AI

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

---

## 10. Secure Environment Configuration

Create a `.env` file in the project root (never commit `.env` or `.streamlit/secrets.toml`; both are listed in `.gitignore`):

```env
GEMINI_API_KEY="your-gemini-api-key"
QDRANT_URL="https://your-cluster-endpoint.cloud.qdrant.io"
QDRANT_API_KEY="your-qdrant-api-key"
QDRANT_COLLECTION="docmind_chunks_768_v1"
GEMINI_GENERATION_MODEL="gemini-3.5-flash-lite"
```

---

## 11. Running the Application

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 12. Testing and Evaluation Results

### Automated Test Suite (Offline / Mocked + `AppTest`)

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

- **Result:** **90/90 tests passing** across retrieval math, `.env` loading, three-store sync, HTTP `403`/`404`/`429`/`503` resilience, Qdrant payload indexing & source filtering, chunking, SQLite persistence, chat refresh/restart restoration, and Streamlit `AppTest` UI integration.

### Retrieval Evaluation (`src/evaluate_retrieval.py`)

Evaluated on **14 ground-truth factual and paraphrased queries** across **4 non-sensitive synthetic PDFs** (`14` chunks, `--dataset test_pdfs`, live `gemini-embedding-001` vectors):

| Retriever | Queries | Recall@1 | Recall@3 | MRR | Avg Retrieval Latency |
|-----------|---------|----------|----------|-----|-----------------------|
| BM25 (Keyword, offline) | 14 | 0.8571 | 0.8571 | 0.8571 | 0.89 ms |
| Semantic (Dense, pre-embedded vectors) | 14 | 0.9286 | 1.0000 | 0.9524 | 2.69 ms |
| Hybrid RRF (BM25 + Dense, `k=60`) | 14 | 0.8571 | 0.9286 | 0.9071 | 3.45 ms |

Evaluated on the **3-PDF multi-document local corpus** (`78` chunks, `--dataset sample`, 5 `sample.pdf` queries, cached `semantic_index.json` + live Gemini query embeddings):

| Retriever | Queries | Recall@1 | Recall@3 | MRR | Avg Latency (incl. live query embed) |
|-----------|---------|----------|----------|-----|--------------------------------------|
| BM25 (Keyword) | 5 | 0.2000 | 0.2000 | 0.2800 | 9.58 ms |
| Semantic (Dense) | 5 | 0.2000 | 0.6000 | 0.4067 | 755.90 ms |
| Hybrid RRF (BM25 + Dense) | 5 | 0.6000 | 0.6000 | 0.6000 | 782.69 ms |

### Live Cloud Verification

- **Gemini Embeddings (`gemini-embedding-001`)**: Verified live `200 OK` returning `768`-dim vectors.
- **Gemini Generation (`gemini-3.5-flash-lite`)**: Verified live `200 OK` grounded responses with `[SOURCE X]` citations and exact `NO_ANSWER` refusal on ungrounded questions.
- **Qdrant Cloud (`docmind_chunks_768_v1`)**: Verified live `200 OK`, `768`-dim Cosine, `source` `keyword` payload index active, and scoped Hybrid Qdrant + BM25 + RRF queries succeeding.

---

## 13. Known Limitations

- **Text-Based PDFs Only**: Uses `pypdf`; scanned image-only PDFs without an OCR text layer return a polite empty-text error.
- **Local Single-User Persistence**: SQLite (`data/docmind.db`) is designed for local single-user portfolio/MVP usage without multi-user authentication.
- **Top-K Window Budget**: Very large multi-document summaries retrieve up to `max(6, doc_count * 3)` representative chunks rather than feeding entire 100-page books into one prompt.

---

## 14. Screenshots

Captured in Dark Mode using non-sensitive synthetic test documents (`eval_nimbus_cloud.pdf` and `eval_solaris_analytics.pdf`):

| Chat Home | Multi-PDF Comparison & Citations |
|-----------|----------------------------------|
| ![Chat Home](docs/screenshots/01_chat_home.png) | ![Chat Answer & Citations](docs/screenshots/02_chat_qa_citations.png) |

| Documents Manager | Settings & Service Status |
|-------------------|---------------------------|
| ![Documents](docs/screenshots/03_documents.png) | ![Settings](docs/screenshots/04_settings.png) |

---

## Project Structure

```
DocMind-AI/
├── .streamlit/
│   ├── config.toml                       # Dark Mode theme & viewer toolbar config
│   └── secrets.toml.example              # Safe template for Streamlit secrets
├── data/
│   └── test_pdfs/                        # Non-sensitive synthetic test PDFs
├── docs/
│   ├── screenshots/                      # Dark Mode UI screenshots
│   ├── DEMO_AND_PORTFOLIO.md             # 60–90s demo script & CV description
│   ├── PROJECT_GUIDE.md                  # Beginner-friendly architecture guide
│   └── ROADMAP.md                        # Verified development roadmap
├── src/
│   ├── env_config.py                     # Shared .env credential loader
│   ├── http_retry.py                     # Bounded 429/503 HTTP retry helper
│   ├── db.py                             # SQLite persistence (docs, chats, messages)
│   ├── inspect_pdf.py                    # PDF diagnostics utility
│   ├── prepare_pages.py                  # Batch PDF page text extractor
│   ├── chunk_pages.py                    # Heading/sentence-aware 150w/30w chunker
│   ├── vector_math.py                    # Cosine similarity helper
│   ├── semantic_search.py                # Gemini embeddings client & local index sync
│   ├── qdrant_store.py                   # Qdrant REST client, payload index & search
│   ├── hybrid_search.py                  # Custom BM25, RRF fusion & broad coverage
│   ├── evaluate_retrieval.py             # Recall@1, Recall@3, MRR & latency benchmark
│   ├── generate_test_pdfs.py             # Synthetic test PDF generator
│   └── rag_answer.py                     # Grounded prompt & Gemini generation
├── tests/                                # 90 automated unit, persistence & AppTest tests
├── app.py                                # Streamlit Dark Mode application
├── requirements.txt                      # Python dependencies
├── AGENTS.md                             # Development conventions & rules
└── README.md                             # Project documentation
```
