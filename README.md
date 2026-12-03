# DocMind AI — Multi-PDF Hybrid RAG Assistant

**Ask questions across multiple PDFs and get grounded answers with exact filename and page citations.**

DocMind AI is a local-first Retrieval-Augmented Generation (RAG) application built with Python, Streamlit, Google Gemini, Qdrant Cloud, custom BM25 + Reciprocal Rank Fusion, and SQLite. It turns a folder of PDFs into a searchable knowledge base and keeps the conversation history between sessions.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dark%20Mode-FF4B4B?logo=streamlit&logoColor=white)
![Gemini](https://img.shields.io/badge/Google-Gemini-4285F4?logo=google&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-Cloud-DC244C)
![Tests](https://img.shields.io/badge/tests-90%2F90%20passing-2ea44f)

---

## 1. Project Overview

Most people search PDFs by opening files and skimming pages. DocMind AI solves that: upload one or many documents, ask a normal question, and receive a short answer written only from the retrieved passages — with the source filename and page number attached.

The app supports two modes:

- **Document focus** — ask questions about one specific PDF.
- **All documents** — ask across the whole library, compare documents, or request a summary.

Unlike a simple keyword search, DocMind AI combines exact word matching with semantic vector search, then merges both result lists so relevant passages are not missed when the wording of the question differs from the document.

---

## 2. Key Features

- **Multi-PDF upload** — add several PDFs at once from the Documents page or the `+` button in the chat input. Duplicate uploads are skipped using SHA-256 hashing, and a changed file with the same name safely replaces the old index.
- **Document-specific questions** — focus on a single PDF and keep retrieval strictly inside that document.
- **All-document comparison** — clear the focus to search every ready document, with extra coverage for summaries and cross-document questions.
- **Hybrid retrieval** — custom pure-Python BM25 keyword search plus 768-dimensional Gemini embeddings stored in Qdrant Cloud, merged with Reciprocal Rank Fusion (`k=60`).
- **Grounded Gemini answers** — responses are generated from retrieved context only and include `[SOURCE X]` citations. When the answer is not in the documents, the app says so instead of guessing.
- **Persistent chat history** — SQLite stores documents, conversations, messages, citations, and the active scope, so chats survive page refreshes and app restarts.
- **Dark Mode interface** — a single-page Streamlit UI with Focus, Documents, Chat History, Settings, a Copy answer action, and on-demand live service verification.

---

## 3. Technology Stack & Architecture

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| Frontend | Streamlit (Dark Mode only) |
| PDF extraction | `pypdf` |
| Chunking | Custom heading/sentence-aware sliding window (150 words, 30-word overlap) |
| Embeddings | Google Gemini `gemini-embedding-001` (768-dim, raw REST) |
| Vector store | Qdrant Cloud (Cosine distance, `source` payload filter) |
| Keyword search | Custom pure-Python BM25 (`k1=1.5`, `b=0.75`) |
| Fusion | Custom Reciprocal Rank Fusion (`k=60`) |
| Answer generation | Google Gemini `gemini-3.5-flash-lite` (temperature `0.1`, fallback chain) |
| Persistence | Local SQLite (`data/docmind.db`) + synced local JSON indexes |

### How a question is answered

```
Uploaded PDF(s)
      │
      ▼
pypdf text extraction  →  chunking (150 words / 30-word overlap)
      │
      ├──► Gemini embeddings (768-dim) ──► Qdrant Cloud (vectors + metadata)
      │
      ▼
SQLite (documents, conversations, messages, app state)
      │
User question
      │
      ├──► BM25 keyword ranking ────────┐
      │                                 ├──► RRF fusion (k=60) ──► Gemini answer
      └──► Qdrant semantic search ──────┘                          + page citations
```

Each answer is built from the top-ranked chunks only. The prompt labels every passage as `[SOURCE N]` with its filename and page number, and the model is instructed to cite those labels or refuse to answer.

For a deeper walkthrough of the pipeline, see [`docs/PROJECT_GUIDE.md`](docs/PROJECT_GUIDE.md).

### Repository layout

```
DocMind-AI/
├── app.py                     # Streamlit UI and RAG orchestration
├── src/                       # chunking, BM25/RRF, Gemini, Qdrant, SQLite
├── tests/                     # 90 unit, resilience, persistence and AppTest tests
├── data/test_pdfs/            # non-sensitive synthetic sample PDFs
├── docs/screenshots/          # README screenshots
├── docs/PROJECT_GUIDE.md      # detailed architecture and implementation guide
├── .streamlit/config.toml     # Dark Mode theme
├── .streamlit/secrets.toml.example
├── requirements.txt
└── README.md
```

---

## 4. Installation & Setup

### Prerequisites

- Python 3.10 or newer
- A Google Gemini API key with embedding and generation access
- A Qdrant Cloud cluster and API key (the collection is created automatically on first upload)

### Steps

```powershell
git clone https://github.com/ThaRSan1101/DocMind-AI.git
cd DocMind-AI

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
GEMINI_API_KEY="your-gemini-api-key"
QDRANT_URL="https://your-cluster.cloud.qdrant.io"
QDRANT_API_KEY="your-qdrant-api-key"
QDRANT_COLLECTION="docmind_chunks_768_v1"
GEMINI_GENERATION_MODEL="gemini-3.5-flash-lite"
```

`.env` and `.streamlit/secrets.toml` are ignored by Git. A safe template is provided at `.streamlit/secrets.toml.example` if you prefer Streamlit secrets.

Run the app:

```powershell
streamlit run app.py
```

Open `http://localhost:8501`, upload a text-based PDF from **Documents**, then ask a question from the chat screen. Use **Settings → Verify live connections** to confirm Gemini and Qdrant access.

Run the test suite:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## 5. Application Screenshots

| Chat home | Grounded answer with citations |
|---|---|
| ![Chat Home](docs/screenshots/01_chat_home.png) | ![Chat Answer & Citations](docs/screenshots/02_chat_qa_citations.png) |

| Documents manager | Settings and service status |
|---|---|
| ![Documents](docs/screenshots/03_documents.png) | ![Settings](docs/screenshots/04_settings.png) |

---

## 6. Testing & Evaluation

### Automated tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**Result: 90/90 tests passing.** The suite covers chunking, BM25 and RRF ranking, three-store index consistency, `.env` loading, HTTP `403`/`404`/`429`/`503` handling, Qdrant payload filtering, SQLite persistence, and Streamlit `AppTest` UI flows. Most tests are offline or mocked; live Gemini and Qdrant access is verified separately through the app's **Verify live connections** action.

### Retrieval evaluation

Measured with the included benchmark script (`src/evaluate_retrieval.py`) on synthetic, non-sensitive PDFs:

| Benchmark | Retriever | Recall@3 | MRR |
|---|---|---|---|
| 14 queries | BM25 (keyword) | 0.8571 | 0.8571 |
| 14 queries | Semantic (Gemini embeddings) | **1.0000** | **0.9524** |
| 14 queries | Hybrid RRF | 0.9286 | 0.9071 |
| 5 queries, multi-document | BM25 (keyword) | 0.2000 | 0.2800 |
| 5 queries, multi-document | Semantic (Gemini embeddings) | 0.6000 | 0.4067 |
| 5 queries, multi-document | Hybrid RRF | **0.6000** | **0.6000** |

These are small benchmarks, so the results should not be read as a general claim. On the 14-query synthetic set, dense semantic retrieval ranked highest; on the multi-document set, hybrid RRF produced the best overall ranking. The project keeps both retrievers because their strengths differ — BM25 handles exact terms and works offline, while semantic search handles paraphrased questions.

---

## 7. Limitations

- **Text-based PDFs only** — extraction uses `pypdf`. Scanned image-only PDFs without an OCR text layer are not supported.
- **Local single-user persistence** — SQLite is designed for local portfolio and single-user use; there is no authentication or multi-user isolation.
- **Bounded retrieval context** — summaries and comparisons use a limited number of representative chunks instead of sending entire books to the model.
- **Cloud dependency** — embeddings, vector storage, and answer generation require working Gemini and Qdrant Cloud credentials, and are subject to provider rate limits.
- **Local only** — the project is not deployed to a public cloud host, and Study Mode is not implemented.

---

Detailed design notes, SQLite schema, indexing workflow, and retrieval internals live in [`docs/PROJECT_GUIDE.md`](docs/PROJECT_GUIDE.md).
