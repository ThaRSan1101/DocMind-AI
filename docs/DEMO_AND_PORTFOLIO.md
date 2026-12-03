# DocMind AI — Demo Script & Portfolio Summary

## 60–90 Second Live Demonstration Script

1. **Hook & Overview (0:00–0:15)**
   - Open DocMind AI (`streamlit run app.py`) on the Dark Mode Chat home screen.
   - *"DocMind AI is a Multi-PDF Question-Answering system built with Python, Streamlit, Gemini, Qdrant Cloud, custom BM25 + Reciprocal Rank Fusion, and SQLite persistence."*

2. **Multi-PDF Upload & Indexing (0:15–0:30)**
   - Navigate to **Documents** in the sidebar.
   - Upload two non-sensitive PDFs (`eval_nimbus_cloud.pdf` and `eval_solaris_analytics.pdf`) and click **Process 2 PDFs**.
   - Highlight the live pipeline: `pypdf` extraction → heading/sentence-aware 150-word chunking → 768-dim Gemini embeddings → Qdrant Cloud vector upsert with `source` payload indexing → SQLite metadata tracking (`Ready`).

3. **Scoped Single-PDF Question (0:30–0:45)**
   - Click **Focus** on `eval_nimbus_cloud.pdf`.
   - Ask: *"What are the RTO and RPO disaster recovery targets?"*
   - Show the grounded answer (`12 minutes` RTO, `30 seconds` RPO), inline `[SOURCE 1]` citation, and the **Sources** expander with filename + page number.

4. **Cross-Document Comparison & No-Answer Guardrail (0:45–1:05)**
   - Click **Clear focus** to return to **All documents**.
   - Ask: *"Compare the monthly uptime SLAs and primary programming languages of Nimbus Cloud and Solaris Analytics."*
   - Show the structured multi-document response citing both PDFs, plus **Copy answer**.
   - Ask an ungrounded question (*"What is the annual cloud hosting budget?"*) to demonstrate the strict `I couldn't find that information in the uploaded documents.` guardrail with zero fabricated citations.

5. **Persistence Across Refresh & Settings Check (1:05–1:25)**
   - Refresh the browser (`F5`) — show the conversation, messages, citations, and scope automatically restored from SQLite (`data/docmind.db`), and open **Chat History** to show saved sessions.
   - Open **Settings**, show the Top-K retrieval slider (`3`), and click **Verify live connections** to show live-verified Gemini & Qdrant status.

---

## Concise CV / Resume Project Description

**DocMind AI — Multi-PDF Hybrid RAG Assistant** *(Python, Streamlit, Gemini API, Qdrant Cloud, SQLite)*
- Built an end-to-end Multi-PDF Retrieval-Augmented Generation (RAG) application supporting single-document scoping and cross-document comparison with page-level citations.
- Implemented a custom pure-Python BM25 lexical ranker (`k1=1.5, b=0.75`), 768-dimensional Gemini semantic retrieval on Qdrant Cloud (with `keyword` payload filtering), and Reciprocal Rank Fusion (`k=60`), achieving **0.9286 Recall@3 / 0.9071 MRR** across a 14-query synthetic benchmark (`1.00` Recall@3 on dense semantic retrieval).
- Added SQLite persistence (`data/docmind.db`) for document indexing state, conversations, and scope restoration across browser refreshes and server restarts, plus bounded HTTP retries (`429`/`503`) and `90` automated unit and Streamlit `AppTest` integration tests.
