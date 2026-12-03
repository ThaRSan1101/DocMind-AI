# docs/ROADMAP.md — DocMind AI Development Roadmap

Status values: **DONE** | **IN PROGRESS** | **BLOCKED** | **TODO**

---

## Phase A — Baseline Audit

**Objective:** Inspect code, reproduce existing tests, create project governance files.

| Task | Status | Files Involved | Acceptance Criteria | Risks |
|------|--------|----------------|---------------------|-------|
| Read and understand all source files | DONE | `app.py`, `src/*.py`, `tests/*.py` | Full understanding of data flow | None |
| Run test suite and verify results | DONE | `tests/*.py` | 69/69 pass after audit fixes | None |
| Create `AGENTS.md` | DONE | `AGENTS.md` | File exists with project conventions | None |
| Create `docs/ROADMAP.md` | DONE | `docs/ROADMAP.md` | File exists with phased plan | None |
| Create OpenCode skills (4 files) | DONE | `.opencode/skills/*/SKILL.md` | All 4 skill files created and discoverable | None |
| Fix 2 failing credential tests | DONE | `app.py` | All 42 tests pass | `.env` re-adding keys during test import — fixed |
| Secure .gitignore — exclude processed data with PII | DONE | `.gitignore` | pages.json, chunks.json, semantic_index.json, *.json excluded | None |
| Rotate exposed Gemini and Qdrant credentials | DONE | External (Google AI Studio, Qdrant Cloud) | User rotated keys in `.env`; live `embedContent` (200 OK) and Qdrant `GET /collections` (200 OK) verified | Treat any previously shared keys as revoked |
| Verify no hardcoded API keys in source | DONE | `app.py`, `src/*.py`, `tests/*.py` | All keys use os.getenv(); no hardcoded values | None |
| Verify no sensitive files tracked by Git | DONE | Repository | Not yet a git repo — nothing tracked | Initialize git with care |

---

## Phase B — Functional Verification

**Objective:** Verify end-to-end functionality: upload, indexing, retrieval, Q&A, citations, duplicates, persistence.

| Task | Status | Files Involved | Acceptance Criteria | Risks |
|------|--------|----------------|---------------------|-------|
| Verify PDF upload → extraction → chunking → indexing pipeline | TODO | `app.py`, `src/chunk_pages.py`, `src/prepare_pages.py` | PDFs upload and index correctly | Large/scaned PDFs may fail |
| Verify document-specific filtering across BM25 and Qdrant | TODO | `app.py`, `src/hybrid_search.py`, `src/qdrant_store.py` | Filtering restricts retrieval to selected doc | Cross-doc leakage |
| Verify RAG question → answer with citations | TODO | `app.py`, `src/rag_answer.py` | Grounded answers with `[SOURCE X]` citations | Hallucination risk |
| Verify duplicate upload prevention (SHA-256) | DONE | `app.py` | Re-uploading the same PDF is skipped; a different PDF with the same name replaces the old records | Verified by `tests/test_index_consistency.py` |
| Verify persistence across sessions | TODO | `app.py`, `data/processed/` | chunks.json persists between runs | Chat history is still session-only |
| Verify offline BM25 fallback when credentials missing | DONE | `app.py` | Without Qdrant credentials the app answers with BM25 and shows a keyword-only warning; without a Gemini key it explains which key is missing | Verified by `tests/test_fallback.py`, `tests/test_ui.py` |

---

## Phase C — Dark Mode UI Review

**Objective:** Inspect rendered UI, fix layout/usability problems, ensure accessibility.

| Task | Status | Files Involved | Acceptance Criteria | Risks |
|------|--------|----------------|---------------------|-------|
| Redesign UI to match the approved Dark Mode mockup | DONE | `app.py`, `.streamlit/config.toml` | Sidebar (brand, New Chat, Documents, Chat History, Your documents, Settings) + header bar, hero, 2x2 suggestion cards, chat input | None |
| Verify dark mode is consistent across all components | DONE | `app.py` (CSS), `.streamlit/config.toml` | No light-mode elements anywhere | None |
| Remove floating orb, animations, decorative elements | DONE | `app.py` | Only essential UI remains | None |
| Remove the old "AI Chat" nav item and sidebar upload dropzone | DONE | `app.py` | Chat is the default page; uploads live on the Documents page | None |
| Add per-document Focus + Delete actions | DONE | `app.py` | Focus opens a scoped chat; Delete removes chunks and vectors | Qdrant delete needs credentials |
| Add Chat History page | DONE | `app.py` | Conversations listed with Open/Delete | Session-only (not persisted to disk) |
| Check WCAG contrast compliance | DONE | `app.py` (CSS) | Text/background contrast meets WCAG AA | None |
| Verify responsive layout (sidebar + main content) | DONE | `app.py` | Layout works on different screen sizes | None |
| Verify suggested question cards function | DONE | `app.py` | 4 generic suggestion cards trigger questions | None |
| Verify source citation expanders render correctly | DONE | `app.py` | Sources show filename + page number | None |
| Real-browser visual check of all pages | DONE | `app.py` | Chat, Documents, Chat History, Settings render correctly | Verified at 1000x700 viewport |
| Sidebar collapse / expand button always visible | DONE | `app.py` (CSS) | Violet « / » toggle works in both sidebar states | Depends on Streamlit header testids |
| Tighten sidebar top spacing (brand starts at top) | DONE | `app.py` (CSS) | Brand sits ~40px from the top instead of ~95px | None |
| Remove duplicate "Add PDF" sidebar item | DONE | `app.py` | Only Documents opens the uploader | None |
| Remove chat page header bar | DONE | `app.py` | Chat page starts with the hero | None |
| Attach a PDF directly from the chat input | DONE | `app.py`, `tests/test_ui.py` | "+" button opens the picker and runs the indexing pipeline | Live embedding needs credentials |

---

## Phase D — Retrieval Accuracy

**Objective:** Review benchmark methodology, verify metrics, investigate chunk-boundary problems.

| Task | Status | Files Involved | Acceptance Criteria | Risks |
|------|--------|----------------|---------------------|-------|
| Inspect `evaluate_retrieval.py` methodology | DONE | `src/evaluate_retrieval.py` | Ground-truth labels verified on `sample` (5 queries) and `test_pdfs` (14 queries) | None |
| Verify Recall@1 / Recall@3 / MRR metrics | DONE | `src/evaluate_retrieval.py`, `tests/test_retrieval.py` | Reproducible benchmark across BM25, Semantic, Hybrid RRF + latency | None |
| Investigate fixed-word chunking boundary issues | DONE | `src/chunk_pages.py` | Heading/sentence-aware boundary splitting added within 150w/30w contract | None |
| Distinguish mocked vs live API results in evaluation | DONE | `tests/`, `src/evaluate_retrieval.py`, `README.md` | Mocked, offline, cached, and live results separated in reports | None |

---

## Phase E — Security and Reliability

**Objective:** Verify credential handling, indexing consistency, error recovery, secret safety.

| Task | Status | Files Involved | Acceptance Criteria | Risks |
|------|--------|----------------|---------------------|-------|
| Review `.gitignore` for secret/PII protection | DONE | `.gitignore` | .env, secrets.toml, PDFs, processed JSON all excluded | Accidental commit |
| Verify credential error handling is user-friendly | DONE | `app.py` | Clear error messages, no raw API errors | Poor UX |
| Rotate exposed Gemini and Qdrant credentials | DONE | External (Google AI Studio, Qdrant Cloud) | Old keys rotated; live read-only probes return HTTP 200 | Keep `.env` untracked |
| Verify indexing consistency (chunks.json vs Qdrant) | DONE | `app.py`, `src/semantic_search.py`, `src/qdrant_store.py` | Local and cloud indexes stay in sync on upload/delete; drift is detectable | Verified by `tests/test_index_consistency.py` |
| Verify error recovery (network failures, invalid keys) | DONE | `app.py`, `src/qdrant_store.py`, `src/rag_answer.py` | Graceful degradation, and a visible warning instead of a silent BM25-only answer | Verified by `tests/test_fallback.py` |

---

## Phase F — Portfolio Finalization

**Objective:** Review README, setup docs, screenshots, demo flow, Git repository cleanliness.

| Task | Status | Files Involved | Acceptance Criteria | Risks |
|------|--------|----------------|---------------------|-------|
| Review and update `README.md` | DONE | `README.md` | 14-section portfolio README with architecture, setup, evaluation & screenshots | None |
| Add small PDF upload icon to sidebar (ChatGPT style) | DONE | `app.py` | Small upload icon in sidebar + main upload on My Documents page | None |
| Verify `.gitignore` completeness | DONE | `.gitignore` | `.env`, `secrets.toml`, PDFs, processed JSON, and `data/*.db` all excluded | Verified via secret scan |
| Browser UI verification of redesigned interface | DONE | `app.py` | Chat, Documents, Chat History and Settings checked in a real browser | None |
| Prepare demo flow (upload → ask → cite) | DONE | `docs/DEMO_AND_PORTFOLIO.md` | 60–90s live demo script and CV project description ready | None |
| Clean up test data and temporary files | DONE | `__pycache__/` directories removed | Repository clean, unused imports & duplicate query-param blocks removed | None |
| Final test suite run (all 90 tests pass) | DONE | `tests/` | 90/90 passing across unit, resilience, persistence & UI AppTest | None |
| Create beginner project guide | DONE | `docs/PROJECT_GUIDE.md` | Updated to reflect SQLite persistence, live verification & 90 tests | None |
| Create VS Code settings for file exclusions | DONE | `.vscode/settings.json` | Noisy folders hidden in VS Code | None |

---

## Phase G — Audit Fixes (December 2026)

**Objective:** Fix the four reliability problems found in the project audit without changing the RAG architecture or the Dark Mode UI.

| Task | Status | Files Involved | Acceptance Criteria | Tests |
|------|--------|----------------|---------------------|-------|
| Keep `semantic_index.json` in sync with `chunks.json` and Qdrant | DONE | `app.py`, `src/semantic_search.py`, `src/qdrant_store.py` | Uploads replace the source's embeddings; deletes remove them; drift can be detected | `tests/test_index_consistency.py` |
| Make semantic-search failures visible | DONE | `app.py` | A failed Qdrant search shows a warning and states that keyword search was used | `tests/test_fallback.py`, `tests/test_ui.py` |
| Replace a same-name PDF with different content | DONE | `app.py`, `src/semantic_search.py`, `src/qdrant_store.py` | Old chunks, embeddings and leftover Qdrant points are replaced, not silently kept | `tests/test_index_consistency.py` |
| Load `.env` consistently in CLI scripts | DONE | `src/env_config.py`, `src/evaluate_retrieval.py`, `src/semantic_search.py`, `src/hybrid_search.py`, `src/qdrant_store.py`, `src/rag_answer.py` | CLI tools behave like the app without shell exports | `tests/test_env_config.py` |
| Add an index consistency check command | DONE | `src/semantic_search.py` | `python src/semantic_search.py verify` reports missing/extra/stale embeddings | Manual run: 5 chunks, 5 records, no problems |

**Notes**

- No cloud collection was dropped and no existing PDF/JSON data was deleted during these fixes.
- Existing chunks created before this change have no `file_hash`; they are re-indexed once when the same filename is uploaded again.

---

## Phase H — Live Backend Diagnosis & Resilience Fixes

**Objective:** Independently verify Gemini/Qdrant connectivity, fix confirmed backend/UI bugs, and validate end-to-end RAG.

| Task | Status | Files Involved | Acceptance Criteria | Tests |
|------|--------|----------------|---------------------|-------|
| Diagnose Gemini Embedding 403 & Generation 404/503 | DONE | `src/rag_answer.py`, `.env` | Live `gemini-embedding-001` (200, 768-dim) and `gemini-3.5-flash-lite` (200 OK) verified; 404/503 fallback & bounded retries implemented | `tests/test_api_resilience_and_rag.py` |
| Add `source` keyword payload index on Qdrant (`docmind_chunks_768_v1`) | DONE | `src/qdrant_store.py` | `payload_schema.source.data_type == "keyword"` verified live; source-filtered Qdrant & Hybrid search succeed | `tests/test_api_resilience_and_rag.py` |
| Fix new-PDF scoped retrieval across BM25 + Qdrant & strict status tracking | DONE | `src/hybrid_search.py`, `app.py` | `hybrid_qdrant_ranked` scopes both BM25 & Qdrant; failed uploads marked Failed, never fallback to `sample.pdf` | `tests/test_persistence_and_multi_pdf.py` |
| Add SQLite persistence (`data/docmind.db`) & chat refresh/restart restoration | DONE | `src/db.py`, `app.py`, `.gitignore` | Documents, conversations, messages, scope, and `top_k` persist across refresh and restart; safe JSON migration | `tests/test_persistence_and_multi_pdf.py` |
| Default `top_k=3`, Copy Answer popover & Settings live verification | DONE | `app.py` | `top_k` defaults to 3; Copy Answer popover on replies; Settings tests live Gemini/Qdrant health | `tests/test_ui.py`, `tests/test_api_resilience_and_rag.py` |
| Dark Mode screenshots & portfolio demo kit | DONE | `docs/screenshots/*.png`, `docs/DEMO_AND_PORTFOLIO.md` | 4 clean Dark Mode screenshots captured with non-sensitive test PDFs + demo script + CV summary | None |

---

## Prioritized Next Task

**User review and GitHub repository initialization (`git init` / first commit)** — all code, SQLite persistence, live Gemini/Qdrant integration, retrieval evaluation, documentation, screenshots, and 90/90 automated tests are complete.

**Remaining items**

- Review staged files before your first Git commit (verify `.env`, `data/pdfs/*.pdf`, `data/processed/*.json`, and `data/docmind.db*` remain untracked).
- Optional future enhancement: OCR support for scanned image-only PDFs (`pypdf` requires an embedded text layer).