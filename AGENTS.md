# AGENTS.md — DocMind AI

## Project Overview

DocMind AI is a production-grade Multi-PDF Document Question-Answering (RAG) system built with Python, Streamlit, Gemini API, and Qdrant Cloud Vector Database. Users upload PDF documents, ask natural-language questions, and receive grounded answers with page-level source citations.

**Goal:** Complete this as a high-quality internship portfolio project.

## Technology Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.10+ |
| Frontend | Streamlit (Dark Mode Only, custom CSS) |
| PDF Extraction | pypdf |
| Chunking | Custom sliding window (150 words / 30-word overlap) |
| Embeddings | Google Gemini `gemini-embedding-001` (768-dim, raw REST via urllib) |
| Vector Store | Qdrant Cloud (raw REST via urllib) |
| Lexical Search | Custom Pure-Python BM25 (k1=1.5, b=0.75) |
| Fusion | Custom Reciprocal Rank Fusion (RRF, k=60) |
| Generation | Gemini `gemini-3.5-flash-lite` (temperature 0.1, fallback chain, raw REST via urllib) |
| Storage | Local SQLite (`data/docmind.db`) + JSON (`chunks.json`, `pages.json`, `semantic_index.json`) + Qdrant Cloud |
| Testing | Python `unittest` + Streamlit `AppTest` |

## Source File Responsibilities

| File | Responsibility |
|------|---------------|
| `app.py` | Streamlit chat UI, PDF upload pipeline, RAG orchestration, credential checks |
| `src/chunk_pages.py` | Heading/sentence-aware sliding-window chunking (150w/30w overlap), chunk metadata |
| `src/hybrid_search.py` | BM25 ranking, semantic ranking, RRF fusion, hybrid-qdrant ranked search |
| `src/prepare_pages.py` | PDF page extraction via pypdf (batch script) |
| `src/qdrant_store.py` | Qdrant REST client: collection create, point upload, vector search with payload filtering |
| `src/rag_answer.py` | Context building with `[SOURCE X]` delimiters, Gemini answer generation, NO_ANSWER handling |
| `src/semantic_search.py` | Gemini embedding generation via raw REST API, local semantic index build/search, index maintenance (`replace_source_embeddings`, `remove_source_from_index`, `index_problems`) |
| `src/env_config.py` | Shared `.env` loader used by the app and every CLI script |
| `src/db.py` | Local SQLite persistence for documents, conversations, messages, and app state (`data/docmind.db`) |
| `src/http_retry.py` | Shared bounded HTTP retry helper (429/503 exponential backoff + `Retry-After`, no auth retries) |
| `src/vector_math.py` | Pure-Python cosine similarity |
| `src/inspect_pdf.py` | PDF diagnostics script |
| `src/evaluate_retrieval.py` | Retrieval benchmark (`--dataset sample` or `--dataset test_pdfs`): Recall@1, Recall@3, MRR, latency |
| `src/generate_test_pdfs.py` | Generates non-sensitive synthetic test PDFs (`doc_a_aurora`, `doc_b_beacon`, `eval_nimbus_cloud`, `eval_solaris_analytics`) |

## UI Structure (single-page router in `app.py`)

| Area | Contents |
|------|----------|
| Sidebar | Brand, **New Chat** (primary), Documents, Chat History, "Your documents" list (click = focus that PDF), Settings |
| Chat (default page) | Hero heading, 2×2 suggestion cards, chat input with a PDF attach (+) button, source expanders |
| Documents | PDF uploader, indexed document list with **Focus** and **Delete** (delete asks for confirmation) |
| Chat History | Saved conversations for the session with Open / Delete |
| Settings | Retrieval Top-K slider, Gemini / Qdrant status badges |

- Page routing uses `st.session_state.current_page` with `PAGE_RENDERERS`.
- `st.session_state.active_doc` scopes retrieval to one PDF; `Focus` sets it and opens a chat.
- The chat input uses `accept_file=True` (`file_type=["pdf"]`) and runs the same indexing pipeline as the Documents uploader.
- The native sidebar collapse («) / expand (») controls are restyled violet and kept visible by CSS in `app.py`.
- Deleting a document removes its chunks from `chunks.json` and its points from Qdrant (never the collection).
- Theme tokens live in `.streamlit/config.toml`; small layout touches use `.st-key-*` classes in `st.html`.

## Development Conventions

- **Dark Mode Only** — The UI must remain dark mode at all times. Never introduce Light Mode.
- **Preserve custom BM25 + RRF** — Do not replace the backend with LangChain, LlamaIndex, or any third-party RAG framework.
- **No PyMuPDF** — Windows Smart App Control previously blocked its native DLL. Use pypdf only.
- **Do not disable Windows security.**
- **Never expose or commit API keys** — `.env` and `.streamlit/secrets.toml` are gitignored.
- **Do not delete indexed data or Qdrant collections without approval.**
- **Do not deploy or push to GitHub without approval.**
- **Do not create fake UI functionality.**
- **Make small, understandable changes.**
- **Explain important concepts in simple English before major changes.**

## Python Virtual Environment Commands

```powershell
# Create venv
python -m venv .venv

# Activate (PowerShell)
.\.venv\Scripts\Activate.ps1

# Activate (CMD)
.venv\Scripts\activate.bat

# Install dependencies
pip install -r requirements.txt

# Deactivate
deactivate
```

## Test Commands

```powershell
# Run all tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Run specific test file
.\.venv\Scripts\python.exe -m unittest tests.test_retrieval -v
.\.venv\Scripts\python.exe -m unittest tests.test_ui -v
.\.venv\Scripts\python.exe -m unittest tests.test_multi_pdf -v
.\.venv\Scripts\python.exe -m unittest tests.test_multi_pdf_e2e -v
.\.venv\Scripts\python.exe -m unittest tests.test_rag_accuracy -v
```

## Security Rules

- `.env` contains real API keys — **never commit it**. It is listed in `.gitignore`.
- `.streamlit/secrets.toml` — **never commit it**. Listed in `.gitignore`.
- `data/pdfs/*.pdf` may contain personal data — **do not commit PDFs**. Listed in `.gitignore`.
- `data/processed/chunks.json` and `pages.json` may contain extracted PII — review before committing.
- Rotate any exposed credentials immediately.

## Git Safety Rules

- Do not delete `data/processed/` files or Qdrant collections without approval.
- Do not push to GitHub or deploy without approval.
- Do not modify existing Git history.
- Always run the full test suite before committing.

## Architecture Preservation

- Keep the custom BM25 implementation in `src/hybrid_search.py`.
- Keep the custom RRF fusion in `src/hybrid_search.py`.
- Keep the raw REST API calls (urllib) for Gemini and Qdrant — do not switch to official SDKs without approval.
- Keep the 150-word / 30-word overlap chunking strategy.
- Keep the three stores in sync: every upload/delete must update `chunks.json`, `semantic_index.json` and Qdrant together. Chunks store a `file_hash` so a same-name upload with new content replaces the old records.
- Retrieval degradation must stay visible: never fall back to BM25 without showing the user why (`process_question` returns a note that the UI renders).
- CLI scripts must load `.env` through `src/env_config.py` (never read credentials from shell exports only).

## Testing Expectations

- All tests in `tests/` must pass before considering a change complete.
- Add regression tests for any new feature or bug fix.
- Distinguish mocked, cached, offline, and live API results in tests.
- Do not claim live cloud functionality based on offline/mocked tests alone.

## How to Report Code Modifications

When making changes:
1. Update `AGENTS.md` if architecture or conventions change.
2. Update `docs/ROADMAP.md` with task status (DONE / IN PROGRESS / BLOCKED / TODO).
3. Add or update tests in `tests/` for changed behavior.
4. Run the full test suite and confirm all tests pass.
5. Document any new environment variables or dependencies.