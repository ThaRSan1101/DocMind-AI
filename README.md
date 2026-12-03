# DocMind AI — Multi-PDF Hybrid RAG Assistant

An intelligent document question-answering application that allows users to upload multiple PDFs, ask questions, and receive AI-generated answers with source citations.

Built using **Python, Streamlit, Google Gemini, Qdrant Cloud, and Hybrid RAG**.

## Features

- **Multi-PDF Support** — Upload and manage multiple PDF documents.
- **AI Question Answering** — Ask questions about individual PDFs or across multiple documents.
- **Hybrid Search** — Combines BM25 keyword search and Qdrant semantic search using Reciprocal Rank Fusion (RRF).
- **Source Citations** — Displays supporting PDF filenames and page numbers.
- **Persistent Chat History** — Saves conversations using SQLite.
- **Dark Mode Interface** — Simple, interactive Streamlit application.

## Tech Stack

| Component | Technology |
|---|---|
| Language & UI | Python, Streamlit |
| PDF Processing | pypdf |
| Embeddings & AI | Google Gemini |
| Vector Database | Qdrant Cloud |
| Retrieval | Custom BM25 + RRF |
| Database | SQLite |
| Testing | unittest, Streamlit AppTest |

**How it works:**

PDF Upload → Text Extraction → Chunking → Gemini Embeddings → Qdrant Storage

User Question → Hybrid Retrieval (BM25 + Qdrant) → Gemini Answer → Source Citations

## Getting Started

**1. Clone the repository**

```bash
git clone https://github.com/ThaRSan1101/DocMind-AI.git
cd DocMind-AI
```

**2. Install dependencies**

```bash
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

**3. Configure environment variables**

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your-gemini-api-key
QDRANT_URL=your-qdrant-cluster-url
QDRANT_API_KEY=your-qdrant-api-key
QDRANT_COLLECTION=docmind_chunks_768_v1
GEMINI_GENERATION_MODEL=gemini-3.5-flash-lite
```

**4. Run the application**

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## Screenshots

| AI Chat | Answers & Citations |
|---|---|
| ![AI Chat](docs/screenshots/01_chat_home.png) | ![Answers](docs/screenshots/02_chat_qa_citations.png) |

| Documents | Settings |
|---|---|
| ![Documents](docs/screenshots/03_documents.png) | ![Settings](docs/screenshots/04_settings.png) |

## Testing & Limitations

**90 automated tests passed**, covering retrieval, PDF processing, API handling, database persistence, and UI functionality.

Run tests:

```bash
python -m unittest discover -s tests -v
```

**Current limitations:** Supports text-based PDFs only, uses local single-user SQLite storage, and requires Gemini and Qdrant Cloud access. The application has not yet been publicly deployed.

For detailed architecture and retrieval evaluation, see [Project Guide](docs/PROJECT_GUIDE.md).
