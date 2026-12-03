# DocMind AI — Project Guide

This guide explains how DocMind AI works, how the codebase is organised, and how to run, test and evaluate it. It is the detailed companion to the shorter [`README.md`](../README.md).

---

## 1. What DocMind AI Does

DocMind AI lets you upload multiple PDF documents and ask natural-language questions about them. It extracts text page by page, splits it into overlapping chunks, stores both keyword-searchable text and semantic vectors, and generates answers that are grounded in the retrieved passages.

Every answer includes inline `[SOURCE N]` markers. Each marker maps to a real filename and page number shown in the Sources panel, so the answer can be checked against the original document.

Example flow:

1. Upload `eval_nimbus_cloud.pdf` and `eval_solaris_analytics.pdf`.
2. Ask: *"What are the RTO and RPO disaster recovery targets?"*
3. Receive a short answer citing the exact page of the relevant PDF.

---

## 2. Current Status

| Area | Status |
|---|---|
| Core RAG pipeline (extract → chunk → embed → retrieve → generate) | Built and live-verified |
| Custom BM25 + Reciprocal Rank Fusion | Built and unit-tested |
| Qdrant Cloud vector storage with payload filtering | Built and live-verified |
| Gemini embeddings and answer generation | Built and live-verified |
| SQLite persistence and chat restoration | Built and tested |
| Streamlit Dark Mode UI | Built and runtime-verified |
| Automated test suite | 90/90 passing |
| Retrieval benchmark | Measured on synthetic test PDFs |

---

## 3. Pipeline Overview

```
PDF upload
   │
   ▼
pypdf page-by-page text extraction
   │
   ▼
Heading/sentence-aware chunking (150 words, 30-word overlap)
   │
   ├──► Gemini embeddings (768-dim) ──► Qdrant Cloud
   │                                     (vector + metadata + source index)
   │
   └──► chunks.json / semantic_index.json (local indexes)
   │
   ▼
SQLite: documents, conversations, messages, app state

Question
   │
   ├──► BM25 keyword ranking ──────┐
   │                                ├──► RRF fusion (k=60) ──► Gemini answer
   └──► Qdrant semantic search ─────┘                          + citations
```

---

## 4. Upload and Indexing Workflow

1. **Duplicate check** — the uploaded bytes are hashed with SHA-256. An identical re-upload is skipped. If the filename matches an existing document but the hash differs, the old chunks, embeddings and Qdrant points are replaced.
2. **State tracking** — a document row is written to SQLite with status `processing`.
3. **Extraction** — `pypdf` reads every page and keeps the page number attached to the text. Empty or image-only pages produce no text.
4. **Chunking** — `src/chunk_pages.py` builds overlapping windows of up to 150 words with a 30-word overlap. It prefers section headings and sentence boundaries so chunks do not start or end mid-sentence.
5. **Embedding** — each chunk is embedded with `gemini-embedding-001` using `taskType="RETRIEVAL_DOCUMENT"` and 768 output dimensions.
6. **Vector upsert** — deterministic UUID5 point IDs are written to Qdrant in small batches. The collection and the `source` keyword payload index are created if missing.
7. **Local index sync** — `chunks.json` and `semantic_index.json` are updated so BM25 and offline semantic search stay consistent with Qdrant.
8. **Final status** — the document becomes `ready` only after every step succeeds. Missing credentials produce `bm25_only`; errors produce `failed` with a reason while other documents remain usable.

Deleting a document removes its chunks, its local embeddings and its Qdrant points. The collection itself is never deleted.

---

## 5. Hybrid Retrieval

### BM25 (lexical)

`src/hybrid_search.py` implements BM25 in pure Python:

- Tokenisation: `re.findall(r"\w+", text.casefold())`
- Parameters: `k1 = 1.5`, `b = 0.75`
- Works offline and is the fallback when Qdrant or embeddings are unavailable.

BM25 is strong for exact identifiers, names and technical terms. It is weak when the question uses different wording from the document.

### Dense semantic search

The question is embedded with `taskType="RETRIEVAL_QUERY"` and compared against stored chunk vectors with cosine similarity. Qdrant applies an optional server-side `source` filter so a focused chat only searches the selected PDF.

Semantic search handles paraphrasing and synonyms but can miss exact codes or rare tokens.

### Reciprocal Rank Fusion

The two ranked lists are merged with:

```
score(d) = Σ 1 / (k + rank(d))     with k = 60
```

RRF uses ranks rather than raw scores, so BM25 and cosine values do not need to be normalised against each other. Near-duplicate chunks are suppressed, and summary or comparison questions request broader coverage across every document in scope.

### Scoping

- **Focused document** — filters both BM25 candidates and the Qdrant query to one source.
- **All documents** — searches every ready document and expands coverage for cross-document summaries.

If semantic retrieval fails, the app falls back to BM25 and shows the user a visible note explaining why, rather than silently pretending hybrid search ran.

---

## 6. Answer Generation

`src/rag_answer.py` builds a context block from the top-ranked chunks:

```
[SOURCE 1] filename.pdf — page 4
...chunk text...

[SOURCE 2] filename.pdf — page 7
...chunk text...
```

Generation settings:

- Model: `gemini-3.5-flash-lite` (configurable through `GEMINI_GENERATION_MODEL`)
- Temperature: `0.1`
- Max output tokens: `2048`
- Prompt rule: answer only from the supplied context and cite `[SOURCE N]`
- No-answer rule: reply exactly `I couldn't find that information in the uploaded documents.`

### Retry and fallback

`src/http_retry.py` provides the shared HTTP policy:

- Retry `429` and `503` with exponential backoff and `Retry-After` support.
- Do not retry `401` or `403`, because retrying an auth failure only wastes time.
- If a model is unavailable (`404`) or rate limits persist, try the next model in the fallback chain.

---

## 7. SQLite Persistence

`src/db.py` stores application state in `data/docmind.db` (ignored by Git).

| Table | Purpose |
|---|---|
| `documents` | `document_id`, filename, hash, storage reference, page/chunk counts, indexing status and error reason |
| `conversations` | Conversation title, scope type (`single_document` or `all_documents`), linked document and timestamps |
| `messages` | Conversation ID, sequence number, role, content, citations JSON, fallback note and timestamp |
| `app_state` | Active conversation, active document focus and Top-K setting |
| `schema_migrations` | Applied schema versions |

The UI restores the active conversation, message history, citations and document scope after a browser refresh or a Streamlit restart. Because SQLite is local, the app is intended for single-user use.

---

## 8. Project Structure

```
DocMind-AI/
├── app.py                     # Streamlit UI, upload pipeline, RAG orchestration
├── src/
│   ├── chunk_pages.py         # Heading/sentence-aware chunking
│   ├── db.py                  # SQLite persistence
│   ├── env_config.py          # Shared .env loader
│   ├── evaluate_retrieval.py  # Recall@1, Recall@3, MRR benchmark
│   ├── generate_test_pdfs.py  # Synthetic test PDF generator
│   ├── http_retry.py          # Bounded 429/503 retry helper
│   ├── hybrid_search.py       # BM25, semantic ranking, RRF fusion
│   ├── inspect_pdf.py         # PDF diagnostics
│   ├── prepare_pages.py       # Batch page extractor
│   ├── qdrant_store.py        # Qdrant REST client
│   ├── rag_answer.py          # Context builder and Gemini generation
│   ├── semantic_search.py     # Gemini embeddings and local index sync
│   └── vector_math.py         # Cosine similarity
├── tests/                     # Automated unit, resilience and AppTest tests
├── data/test_pdfs/            # Non-sensitive synthetic PDFs
├── docs/screenshots/          # README screenshots
├── .streamlit/                # Dark Mode theme and secrets template
├── requirements.txt
└── README.md
```

---

## 9. Setup, Run and Test

```powershell
cd DocMind-AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create `.env` in the project root:

```env
GEMINI_API_KEY="..."
QDRANT_URL="https://your-cluster.cloud.qdrant.io"
QDRANT_API_KEY="..."
QDRANT_COLLECTION="docmind_chunks_768_v1"
GEMINI_GENERATION_MODEL="gemini-3.5-flash-lite"
```

Run and test:

```powershell
streamlit run app.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe src/evaluate_retrieval.py --dataset test_pdfs
```

The benchmark script uses only the synthetic PDFs in `data/test_pdfs/` and does not modify production indexes.

---

## 10. Evaluation Notes

`src/evaluate_retrieval.py` reports Recall@1, Recall@3, MRR and average latency for BM25, semantic retrieval and hybrid RRF.

- The 14-query synthetic benchmark favours dense semantic retrieval.
- The 5-query multi-document check favours hybrid RRF.
- These sets are small, so results indicate behaviour rather than general retrieval quality.

Live Gemini and Qdrant checks are separate from the offline test suite. The Settings page runs real embedding, generation and collection requests when **Verify live connections** is clicked; its result is never cached as "Connected" just because credentials exist.

---

## 11. Security and Data Handling

- `.env` and `.streamlit/secrets.toml` are ignored by Git.
- Real PDFs in `data/pdfs/` are ignored.
- `data/processed/*.json` and `data/docmind.db` are ignored because they can contain extracted text and chat history.
- API keys are never logged or printed.
- Only synthetic test PDFs are committed.
- The app talks to Gemini and Qdrant through raw REST calls so request and error handling remain explicit.

---

## 12. Troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| `403 PERMISSION_DENIED` from Gemini | API key or project lacks access to the model | Enable the Generative Language API and the embedding model for the project |
| `404` from Gemini generation | Model retired or unavailable to the account | Set `GEMINI_GENERATION_MODEL` to an available model; the app also falls back automatically |
| `429` or `503` from Gemini | Rate limit or transient outage | The app retries with backoff, then falls back to another model |
| `403 forbidden` from Qdrant | API key lacks access to the collection | Check the key's permissions and cluster URL |
| Empty extraction from a PDF | Scanned image-only PDF | Use a text-based PDF; OCR is not built in |
| "BM25 only" notice in the UI | Semantic retrieval unavailable | Check Gemini/Qdrant credentials; keyword search still works |
