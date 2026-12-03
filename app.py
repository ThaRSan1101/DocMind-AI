"""
DocMind AI — Multi-PDF Document Question Answering
Clean, minimal, professional Dark Mode Streamlit application.

Preserves all backend RAG logic: PDF extraction, chunking, Gemini embeddings,
Qdrant vector search, BM25, RRF fusion, and grounded answer generation.
"""

import hashlib
import html
import io
import json
import logging
import os
import sys
import uuid
from pathlib import Path

import streamlit as st

# -----------------------------------------------------------------------------
# 1. PROJECT PATHS AND IMPORTS
# -----------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
CHUNKS_FILE = Path(os.getenv("DOCMIND_CHUNKS_FILE") or (ROOT / "data" / "processed" / "chunks.json"))
PAGES_FILE = ROOT / "data" / "processed" / "pages.json"
PDF_DIR = ROOT / "data" / "pdfs"

sys.path.insert(0, str(SRC_DIR))


def load_local_env():
    """Load credentials from .env (shared loader) plus Streamlit secrets.

    Skips loading during testing (unittest/pytest loaded) so tests can simulate
    missing credentials by clearing os.environ with patch.dict(clear=True).
    The .env parsing lives in ``src/env_config.py`` so the CLI scripts use the
    exact same rules as the app.
    """
    import sys as _sys

    if "unittest" in _sys.modules or "pytest" in _sys.modules:
        return

    from env_config import load_local_env as load_env_file

    load_env_file()

    try:
        for k, v in st.secrets.items():
            if k and not os.getenv(k):
                os.environ[k] = str(v)
    except (AttributeError, KeyError, FileNotFoundError, RuntimeError):
        pass


load_local_env()

from rag_answer import (
    build_context,
    generate_answer,
    NO_ANSWER,
)
from hybrid_search import (
    hybrid_qdrant_ranked,
    bm25_ranked,
    is_broad_query,
    ensure_multi_doc_coverage,
)
from db import (
    init_db,
    sync_documents_from_chunks,
    upsert_document,
    list_documents_db,
    get_document_by_filename,
    get_document_by_id,
    delete_document_db,
    save_conversation_message,
    update_conversation_scope,
    get_conversation,
    list_conversations_db,
    delete_conversation_db,
    get_app_state,
    set_app_state,
    stable_document_id,
)


# -----------------------------------------------------------------------------
# 2. PAGE CONFIGURATION
# -----------------------------------------------------------------------------

st.set_page_config(
    page_title="DocMind",
    page_icon=":material/description:",
    layout="wide",
    initial_sidebar_state="expanded",
)


DEFAULT_TOP_K = 3
SIDEBAR_DOC_LIMIT = 3

# Shared by the welcome cards and the compact "Ideas" panel near the chat input.
CHAT_SUGGESTIONS = (
    (
        "Summarize document",
        "Get the main points",
        "Give me a summary of the key points in the uploaded documents.",
        ":material/summarize:",
    ),
    (
        "Compare PDFs",
        "Find similarities",
        "Compare information across the uploaded documents.",
        ":material/compare_arrows:",
    ),
    (
        "Find information",
        "Search for a specific detail",
        "Find specific information mentioned in the documents.",
        ":material/search:",
    ),
    (
        "Key takeaways",
        "The most important points",
        "What are the most important takeaways from these documents?",
        ":material/lightbulb:",
    ),
)

# -----------------------------------------------------------------------------
# 3. SESSION STATE & SQLITE HYDRATION
# -----------------------------------------------------------------------------

# Strict Dark Mode Only (no Light Mode support)
st.session_state.theme = "dark"

if "current_page" not in st.session_state:
    try:
        req_page = st.query_params.get("page")
    except (AttributeError, KeyError, RuntimeError):
        req_page = None
    st.session_state.current_page = (
        req_page if req_page in ("Chat", "Documents", "Chat History", "Settings") else "Chat"
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

if "quick_prompt" not in st.session_state:
    st.session_state.quick_prompt = None

# Multi-PDF: maps filename -> metadata dict
if "uploaded_docs" not in st.session_state:
    st.session_state.uploaded_docs = {}

# Document processing status: filename -> status string
if "doc_status" not in st.session_state:
    st.session_state.doc_status = {}

# Active document filter (None = search across all documents)
if "active_doc" not in st.session_state:
    st.session_state.active_doc = None

# Top-K retrieval setting
if "top_k" not in st.session_state:
    st.session_state.top_k = DEFAULT_TOP_K

# Delete confirmation target (filename or None)
if "pending_delete" not in st.session_state:
    st.session_state.pending_delete = None

# Saved conversations for the "Chat History" page
if "conversations" not in st.session_state:
    st.session_state.conversations = []

if "current_chat_id" not in st.session_state:
    st.session_state.current_chat_id = str(uuid.uuid4())

# Live service verification cache: None = unverified, {"ok": bool, "detail": str}
if "service_health" not in st.session_state:
    st.session_state.service_health = {"gemini": None, "qdrant": None}

if "scope_notice" not in st.session_state:
    st.session_state.scope_notice = None

# Upload UX: one compact progress slot, plus retryable failures keyed by filename.
if "upload_in_progress" not in st.session_state:
    st.session_state.upload_in_progress = False
if "upload_failures" not in st.session_state:
    st.session_state.upload_failures = {}

# Sidebar document list expansion.
if "sidebar_show_all_docs" not in st.session_state:
    st.session_state.sidebar_show_all_docs = False


# -----------------------------------------------------------------------------
# 4. HELPER FUNCTIONS
# -----------------------------------------------------------------------------

def load_chunks():
    """Load processed chunks from disk."""
    if not CHUNKS_FILE.exists():
        return None, "chunks.json not found. Run chunk_pages.py first."

    try:
        chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        return None, f"Could not read chunks.json: {exc}"

    if not chunks or not isinstance(chunks, list):
        return None, "chunks.json is empty or invalid."

    return chunks, None


def save_chunks(chunks):
    """Write updated chunks list to disk."""
    CHUNKS_FILE.parent.mkdir(parents=True, exist_ok=True)
    CHUNKS_FILE.write_text(
        json.dumps(chunks, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )


def list_documents():
    """Return (sorted document names, chunks list) from ready local chunks."""
    chunks, _ = load_chunks()
    chunks = chunks or []
    return sorted({c["source"] for c in chunks}), chunks


def format_status_label(status_value):
    """Map internal indexing_status codes to user-friendly labels."""
    mapping = {
        "ready": "Ready",
        "bm25_only": "BM25 only",
        "processing": "Processing",
        "failed": "Failed",
    }
    if not status_value:
        return "Ready"
    return mapping.get(str(status_value).lower(), str(status_value))


def refresh_conversations_cache():
    """Reload saved conversations from SQLite into session state."""
    rows = list_conversations_db()
    st.session_state.conversations = [
        {
            "id": r["conversation_id"],
            "title": r["title"],
            "message_count": r.get("message_count", 0),
            "scope_type": r.get("scope_type", "all_documents"),
            "document_id": r.get("document_id"),
            "doc": r.get("document_name"),
            "updated_at": r.get("updated_at"),
        }
        for r in rows
    ]


def restore_conversation_by_id(conversation_id):
    """Load a conversation and its scope safely from SQLite into session state."""
    conv = get_conversation(conversation_id)
    if conv is None:
        return False

    st.session_state.current_chat_id = conv["conversation_id"]
    st.session_state.messages = [
        {
            "role": m["role"],
            "content": m["content"],
            "sources": m.get("sources"),
            "note": m.get("note"),
        }
        for m in conv.get("messages", [])
    ]

    scope_type = conv.get("scope_type", "all_documents")
    st.session_state.scope_notice = None
    if scope_type == "single_document":
        doc_row = None
        if conv.get("document_id"):
            doc_row = get_document_by_id(conv["document_id"])
        if doc_row is None and conv.get("document_name"):
            doc_row = get_document_by_filename(conv["document_name"])
        if doc_row is not None:
            st.session_state.active_doc = doc_row["original_filename"]
        else:
            st.session_state.active_doc = None
            deleted_name = conv.get("document_name") or "the original PDF"
            st.session_state.scope_notice = (
                f"Document scope notice: **{deleted_name}** is no longer indexed, "
                "so this chat is now scoped to All documents."
            )
    else:
        st.session_state.active_doc = None

    return True


def _set_chat_query_param(chat_id=None):
    """Best-effort sync of the active conversation ID to URL query params."""
    try:
        if chat_id:
            st.query_params["chat"] = chat_id
        elif "chat" in st.query_params:
            del st.query_params["chat"]
    except (AttributeError, KeyError, RuntimeError):
        pass


def _get_chat_query_param():
    """Read the active conversation ID from URL query params if available."""
    try:
        return st.query_params.get("chat")
    except (AttributeError, KeyError, RuntimeError):
        return None


def hydrate_from_db():
    """Initialize SQLite, sync existing JSON chunks, and restore session state on load/refresh."""
    if st.session_state.get("db_hydrated"):
        return

    init_db()
    chunks, _ = load_chunks()
    from semantic_search import load_index
    sync_documents_from_chunks(chunks or [], semantic_index=load_index(), pdf_dir=PDF_DIR)

    for doc_row in list_documents_db():
        st.session_state.doc_status[doc_row["original_filename"]] = format_status_label(
            doc_row.get("indexing_status")
        )

    saved_top_k = get_app_state("top_k")
    if saved_top_k is not None:
        try:
            st.session_state.top_k = max(1, min(5, int(saved_top_k)))
        except ValueError:
            st.session_state.top_k = DEFAULT_TOP_K

    refresh_conversations_cache()

    query_chat_id = _get_chat_query_param()
    target_chat_id = query_chat_id or get_app_state("active_conversation_id")
    restored = False
    if target_chat_id:
        restored = restore_conversation_by_id(target_chat_id)
        if restored:
            set_app_state("active_conversation_id", target_chat_id)
            _set_chat_query_param(target_chat_id)

    if not restored:
        saved_doc = get_app_state("active_doc")
        if saved_doc and get_document_by_filename(saved_doc) is not None:
            st.session_state.active_doc = saved_doc

    st.session_state.db_hydrated = True


def check_credentials():
    """Return a list of missing credential names."""
    missing = []
    if not os.getenv("GEMINI_API_KEY"):
        missing.append("GEMINI_API_KEY")
    if not os.getenv("QDRANT_URL"):
        missing.append("QDRANT_URL")
    if not os.getenv("QDRANT_API_KEY"):
        missing.append("QDRANT_API_KEY")
    return missing


def credential_status():
    """Return a dict with presence status for each required credential."""
    return {
        "GEMINI_API_KEY": bool(os.getenv("GEMINI_API_KEY")),
        "QDRANT_URL": bool(os.getenv("QDRANT_URL")),
        "QDRANT_API_KEY": bool(os.getenv("QDRANT_API_KEY")),
    }


def verify_gemini_live():
    """Verify live Gemini embedding and generation access (never caches env presence as Connected)."""
    if not os.getenv("GEMINI_API_KEY"):
        return {"ok": False, "detail": "GEMINI_API_KEY is not configured."}
    try:
        from semantic_search import get_embedding
        vec = get_embedding("health check", "RETRIEVAL_QUERY")
        if len(vec) != 768:
            return {"ok": False, "detail": f"Unexpected embedding dimensions: {len(vec)}"}
        ans = generate_answer("Reply with OK only.", "[SOURCE 1]\nFile: check.txt\nPage: 1\nText:\nStatus is OK.\n[/SOURCE 1]")
        if not ans:
            return {"ok": False, "detail": "Gemini generation returned empty text."}
        model_name = os.getenv("GEMINI_GENERATION_MODEL") or "gemini-3.5-flash-lite"
        return {"ok": True, "detail": f"Embeddings (768-dim) & generation ({model_name}) verified"}
    except Exception as exc:
        return {"ok": False, "detail": str(exc)[:180]}


def verify_qdrant_live():
    """Verify live Qdrant Cloud read access and collection/index readiness."""
    if not (os.getenv("QDRANT_URL") and os.getenv("QDRANT_API_KEY")):
        return {"ok": False, "detail": "QDRANT_URL or QDRANT_API_KEY is not configured."}
    try:
        from qdrant_store import qdrant_request, get_collection
        col = get_collection()
        info = qdrant_request("GET", f"/collections/{col}", allow_404=True)
        if info is None:
            return {"ok": True, "detail": f"Connected to Qdrant (collection '{col}' will be created on upload)"}
        result = info.get("result", {})
        points = result.get("points_count", 0)
        schema = result.get("payload_schema") or {}
        if "source" not in schema:
            return {
                "ok": False,
                "detail": f"Collection '{col}' is missing the 'source' keyword payload index for filtering.",
            }
        return {"ok": True, "detail": f"Connected to '{col}' ({points} points, source index ready)"}
    except Exception as exc:
        return {"ok": False, "detail": str(exc)[:180]}


def verify_live_services():
    """Run live checks for Gemini and Qdrant and return updated health state."""
    return {
        "gemini": verify_gemini_live(),
        "qdrant": verify_qdrant_live(),
    }


def is_no_answer(answer_text):
    """Check if the answer matches or contains the standard no-answer response."""
    if not answer_text:
        return True
    clean = answer_text.strip().strip('"\'').rstrip(".").strip().lower()
    clean_target = NO_ANSWER.strip().strip('"\'').rstrip(".").strip().lower()
    return clean == clean_target or clean_target in clean


def file_sha256(data: bytes) -> str:
    """Return hex SHA-256 of file bytes."""
    return hashlib.sha256(data).hexdigest()


_UPLOAD_LOGGER = None


def get_upload_logger():
    """Return the upload logger that keeps full technical details out of the chat UI.

    Production runs write to ``data/logs/upload.log`` (ignored by Git). Tests use
    a null handler so they never touch user data.
    """
    global _UPLOAD_LOGGER
    if _UPLOAD_LOGGER is not None:
        return _UPLOAD_LOGGER

    logger = logging.getLogger("docmind.upload")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    try:
        from env_config import running_under_test

        under_test = running_under_test()
    except Exception:
        under_test = False

    if under_test:
        logger.addHandler(logging.NullHandler())
    else:
        try:
            log_dir = Path(os.getenv("DOCMIND_LOG_DIR") or (ROOT / "data" / "logs"))
            log_dir.mkdir(parents=True, exist_ok=True)
            handler = logging.FileHandler(log_dir / "upload.log", encoding="utf-8")
            handler.setFormatter(
                logging.Formatter("%(asctime)s %(levelname)s %(message)s")
            )
            logger.addHandler(handler)
        except OSError:
            logger.addHandler(logging.NullHandler())

    _UPLOAD_LOGGER = logger
    return logger


def friendly_upload_error(error_text):
    """Turn a technical pipeline error into one short, user-facing sentence."""
    text = str(error_text or "")
    lowered = text.lower()
    if "no extractable text" in lowered or "empty or scanned" in lowered:
        return "This PDF has no selectable text. Scanned image PDFs are not supported."
    if "429" in text or "503" in text:
        return "The AI service is temporarily busy. Please try again."
    if "403" in text or "401" in text:
        return "The AI service denied access. Check your API credentials."
    if "qdrant" in lowered:
        return "The vector database could not store this document."
    return "The document could not be processed. See the upload log for details."


# ---- Navigation helpers ------------------------------------------------------

def start_new_chat():
    """Begin a fresh conversation (optionally keeping the current doc scope)."""
    st.session_state.messages = []
    st.session_state.quick_prompt = None
    st.session_state.scope_notice = None
    st.session_state.current_chat_id = str(uuid.uuid4())
    st.session_state.current_page = "Chat"
    set_app_state("active_conversation_id", None)
    set_app_state("active_doc", st.session_state.active_doc)
    _set_chat_query_param(None)


def focus_document(doc):
    """Open a chat scoped to a single document."""
    st.session_state.active_doc = doc
    st.session_state.messages = []
    st.session_state.quick_prompt = None
    st.session_state.scope_notice = None
    st.session_state.current_chat_id = str(uuid.uuid4())
    st.session_state.current_page = "Chat"
    set_app_state("active_doc", doc)
    set_app_state("active_conversation_id", None)
    _set_chat_query_param(None)
    st.rerun()


def persist_message(role, content, sources=None, note=None):
    """Save a single message to SQLite and update active conversation state."""
    chat_id = st.session_state.current_chat_id
    active_doc = st.session_state.active_doc
    scope_type = "single_document" if active_doc else "all_documents"
    doc_row = get_document_by_filename(active_doc) if active_doc else None
    doc_id = (
        doc_row["document_id"]
        if doc_row is not None
        else (stable_document_id(active_doc) if active_doc else None)
    )
    first_user = next(
        (m["content"] for m in st.session_state.messages if m["role"] == "user"),
        content,
    )
    title = (first_user or "New chat").strip().splitlines()[0][:64]
    save_conversation_message(
        chat_id,
        role,
        content,
        title=title,
        scope_type=scope_type,
        document_id=doc_id,
        document_name=active_doc,
        sources=sources,
        note=note,
    )
    set_app_state("active_conversation_id", chat_id)
    set_app_state("active_doc", active_doc)
    _set_chat_query_param(chat_id)
    refresh_conversations_cache()


def save_conversation():
    """Persist any unsaved session messages into SQLite and refresh cache."""
    messages = st.session_state.messages
    if not messages:
        return

    chat_id = st.session_state.current_chat_id
    existing = get_conversation(chat_id)
    existing_count = len(existing.get("messages", [])) if existing else 0
    for msg in messages[existing_count:]:
        persist_message(
            msg["role"],
            msg["content"],
            sources=msg.get("sources"),
            note=msg.get("note"),
        )
    refresh_conversations_cache()


def remove_document_records(doc):
    """Remove a document from chunks.json, semantic_index.json, SQLite and Qdrant.

    Local records are always removed. Returns a warning string when the cloud
    vectors could not be deleted, instead of silently leaving orphans.
    """
    all_chunks, _ = load_chunks()
    all_chunks = all_chunks or []
    save_chunks([c for c in all_chunks if c["source"] != doc])

    from semantic_search import remove_source_from_index
    remove_source_from_index(doc)

    delete_document_db(doc)

    if check_credentials():
        return None

    try:
        from qdrant_store import delete_source
        delete_source(doc)
    except Exception as exc:
        return (
            f"{doc} was removed from the local index, but its Qdrant vectors "
            f"could not be deleted: {type(exc).__name__}: {str(exc)[:180]}"
        )

    return None


def delete_document(doc):
    """Remove a document and clear its active focus from the session."""
    warning = remove_document_records(doc)

    st.session_state.uploaded_docs.pop(doc, None)
    st.session_state.doc_status.pop(doc, None)
    if st.session_state.active_doc == doc:
        st.session_state.active_doc = None
        set_app_state("active_doc", None)
    st.session_state.messages = []
    st.session_state.current_chat_id = str(uuid.uuid4())
    set_app_state("active_conversation_id", None)
    _set_chat_query_param(None)
    refresh_conversations_cache()
    st.session_state.pending_delete = None

    if warning:
        st.session_state.index_warning = warning


# ---- PDF pipeline helpers (pypdf + stdlib) -----------------------------------

def extract_pages_from_bytes(pdf_bytes: bytes, filename: str):
    """Extract text pages from a PDF given as raw bytes. Returns list of page dicts."""
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({
                "source": filename,
                "page": page_num,
                "text": text,
            })
    return pages


def chunk_pages(pages, file_hash=None, document_id=None):
    """Chunk extracted pages using sliding window (150w / 30w overlap).

    ``file_hash`` and ``document_id`` are stored on every chunk so uploads can
    detect content changes and preserve stable document identity.
    """
    from chunk_pages import chunk_text
    all_chunks = []
    for page_data in pages:
        for idx, chunk_text_val in enumerate(chunk_text(page_data["text"]), start=1):
            chunk_item = {
                "chunk_id": f"{page_data['source']}:p{page_data['page']}:c{idx}",
                "source": page_data["source"],
                "page": page_data["page"],
                "chunk_index": idx,
                "text": chunk_text_val,
                "word_count": len(chunk_text_val.split()),
                "file_hash": file_hash,
            }
            if document_id:
                chunk_item["document_id"] = document_id
            all_chunks.append(chunk_item)
    return all_chunks


def indexed_file_hash(filename, chunks):
    """Return the SHA-256 stored for an indexed document, or None if unknown.

    Chunks indexed before this field existed have no hash, so they are treated
    as unknown and re-indexed once when the same filename is uploaded again.
    """
    for chunk in chunks or []:
        if chunk.get("source") == filename and chunk.get("file_hash"):
            return chunk["file_hash"]
    return None


def embed_chunks(new_chunks, progress_cb=None):
    """Call Gemini embedding API for each chunk. Returns list of (chunk, vector) pairs."""
    from semantic_search import get_embedding
    embedded = []
    total = len(new_chunks)
    for i, chunk in enumerate(new_chunks):
        vector = get_embedding(chunk["text"], "RETRIEVAL_DOCUMENT")
        embedded.append((chunk, vector))
        if progress_cb:
            progress_cb((i + 1) / total)
    return embedded


def upload_to_qdrant(embedded_pairs):
    """Upload embedded chunks to Qdrant using deterministic UUID5 point IDs."""
    from qdrant_store import qdrant_request, ensure_collection, get_collection
    ensure_collection()
    target_collection = get_collection()
    points = []
    for chunk, vector in embedded_pairs:
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, "docmind:" + chunk["chunk_id"]))
        points.append({
            "id": point_id,
            "vector": vector,
            "payload": {
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "page": chunk["page"],
                "text": chunk["text"],
            },
        })
    batch_size = 20
    for start in range(0, len(points), batch_size):
        qdrant_request(
            "PUT",
            f"/collections/{target_collection}/points?wait=true",
            {"points": points[start: start + batch_size]},
        )
    return len(points)


def run_pdf_pipeline(pdf_bytes: bytes, filename: str, on_stage=None):
    """
    Full pipeline: extract -> chunk -> embed -> upload to Qdrant -> update local
    indexes (chunks.json, semantic_index.json) and SQLite metadata.

    A document is marked Ready only after all required indexing steps succeed.
    If a step fails, the failure is recorded in SQLite and existing ready
    documents remain intact.

    ``on_stage`` is an optional callback that receives a short user-facing
    stage label ("Reading PDF", "Preparing document", ...). Technical details
    go to the upload log instead of the chat UI.

    Returns (new_chunks, error_string_or_None).
    """
    logger = get_upload_logger()
    page_count = 0
    chunk_count = 0
    file_hash = file_sha256(pdf_bytes)

    def stage(label):
        logger.info("%s | %s", filename, label)
        if on_stage is not None:
            try:
                on_stage(label)
            except Exception:
                logger.exception("Upload stage callback failed for %s", filename)

    try:
        doc_row = upsert_document(
            filename,
            file_hash=file_hash,
            storage_ref=f"uploaded:{filename}",
            indexing_status="processing",
            error_reason=None,
        )
        doc_id = doc_row["document_id"]

        stage("Reading PDF")
        pages = extract_pages_from_bytes(pdf_bytes, filename)
        if not pages:
            err_msg = f"No extractable text found in {filename} (empty or scanned)."
            logger.warning("%s | %s", filename, err_msg)
            upsert_document(
                filename,
                file_hash=file_hash,
                page_count=0,
                chunk_count=0,
                indexing_status="failed",
                error_reason=err_msg,
            )
            return None, err_msg
        page_count = len(pages)
        logger.info("%s | extracted %d page(s)", filename, page_count)

        stage("Preparing document")
        new_chunks = chunk_pages(pages, file_hash=file_hash, document_id=doc_id)
        chunk_count = len(new_chunks)
        logger.info("%s | created %d chunk(s)", filename, chunk_count)

        missing = check_credentials()
        if missing:
            stage("Saving document")
            existing, _ = load_chunks()
            existing = existing or []
            merged = [c for c in existing if c["source"] != filename] + new_chunks
            save_chunks(merged)
            upsert_document(
                filename,
                file_hash=file_hash,
                page_count=page_count,
                chunk_count=chunk_count,
                indexing_status="bm25_only",
                error_reason=f"Missing credentials: {', '.join(missing)}",
            )
            logger.warning(
                "%s | saved %d chunks in BM25-only mode (missing: %s)",
                filename,
                chunk_count,
                ", ".join(missing),
            )
            return new_chunks, None

        stage("Generating embeddings")
        embedded = embed_chunks(new_chunks)
        logger.info("%s | embedded %d chunk(s)", filename, len(embedded))

        stage("Saving document")
        uploaded = upload_to_qdrant(embedded)
        logger.info("%s | stored %d point(s) in Qdrant", filename, uploaded)

        # A same-name upload may have left extra points from the older version.
        from qdrant_store import prune_source_except
        prune_source_except(filename, [c["chunk_id"] for c in new_chunks])

        # Keep semantic_index.json in step with chunks.json (same source set).
        from semantic_search import replace_source_embeddings
        replace_source_embeddings(filename, embedded)

        existing, _ = load_chunks()
        existing = existing or []
        merged = [c for c in existing if c["source"] != filename] + new_chunks
        save_chunks(merged)
        logger.info("%s | chunks.json now has %d chunk(s)", filename, len(merged))

        upsert_document(
            filename,
            file_hash=file_hash,
            page_count=page_count,
            chunk_count=chunk_count,
            indexing_status="ready",
            error_reason=None,
        )
        logger.info(
            "%s | ready (pages=%d chunks=%d)", filename, page_count, chunk_count
        )
        return new_chunks, None

    except Exception as exc:
        err_str = f"{type(exc).__name__}: {exc}"
        logger.exception("%s | pipeline failed", filename)
        try:
            upsert_document(
                filename,
                file_hash=file_hash,
                page_count=page_count,
                chunk_count=chunk_count,
                indexing_status="failed",
                error_reason=err_str[:300],
            )
        except Exception:
            logger.exception("%s | could not record failure in SQLite", filename)
        return None, err_str


def _upload_key(filename):
    """Stable short key for upload-related widgets."""
    return hashlib.sha1(filename.encode("utf-8")).hexdigest()[:10]


def process_upload_batch(uploads, status_slot):
    """Process PDFs one at a time with a single compact, indeterminate status.

    ``uploads`` is a list of ``(filename, pdf_bytes, file_hash)``. Technical
    details are written to the upload log; the UI only shows the filename and
    the current stage. Returns ``(successes, failures)`` filename lists.
    """
    successes = []
    failures = []
    total = len(uploads)

    for index, (filename, pdf_bytes, file_hash) in enumerate(uploads, start=1):
        st.session_state.doc_status[filename] = "Processing"
        prefix = (
            f"{filename} · "
            if total == 1
            else f"{index} of {total} · {filename} · "
        )

        with status_slot.container():
            status = st.status(
                f"{prefix}Reading PDF",
                type="compact",
                expanded=False,
            )

        def on_stage(label, _status=status, _prefix=prefix):
            _status.update(label=f"{_prefix}{label}", state="running")

        new_chunks, err = run_pdf_pipeline(
            pdf_bytes, filename, on_stage=on_stage
        )

        if err:
            short_error = friendly_upload_error(err)
            st.session_state.doc_status[filename] = "Failed"
            st.session_state.upload_failures[filename] = {
                "data": pdf_bytes,
                "hash": file_hash,
                "error": short_error,
            }
            failures.append(filename)
            status.update(label=f"{prefix}Could not process", state="error")
            get_upload_logger().error("%s | %s", filename, err)
        else:
            doc_row = get_document_by_filename(filename)
            status_label = format_status_label(
                doc_row.get("indexing_status") if doc_row else "ready"
            )
            st.session_state.doc_status[filename] = status_label
            st.session_state.uploaded_docs[filename] = {
                "hash": file_hash,
                "chunk_count": len(new_chunks),
            }
            st.session_state.upload_failures.pop(filename, None)
            successes.append(filename)
            done_label = (
                "Document ready"
                if status_label == "Ready"
                else "Saved · keyword search only"
            )
            status.update(label=f"{prefix}{done_label}", state="complete")
            st.toast(
                f"{filename} · {done_label}",
                icon=":material/check_circle:",
            )

    status_slot.empty()
    return successes, failures


def render_upload_failures():
    """Show compact retryable errors for PDFs that failed to index."""
    failures = st.session_state.get("upload_failures") or {}
    if not failures:
        return

    for filename, entry in list(failures.items()):
        key = _upload_key(filename)
        with st.container(border=True, key=f"upload_failure_{key}"):
            st.error(
                f"**{html.escape(filename)}** — {html.escape(entry['error'])}",
                icon=":material/error:",
            )
            retry_col, dismiss_col = st.columns(2)
            if retry_col.button(
                "Retry",
                key=f"retry_upload_{key}",
                type="secondary",
                icon=":material/refresh:",
                width="stretch",
            ):
                retry_slot = st.empty()
                process_upload_batch(
                    [(filename, entry["data"], entry["hash"])],
                    retry_slot,
                )
                st.rerun()
            if dismiss_col.button(
                "Dismiss",
                key=f"dismiss_upload_{key}",
                type="tertiary",
                width="stretch",
            ):
                st.session_state.upload_failures.pop(filename, None)
                st.rerun()


def process_question(question, chunks, top_k, active_doc=None):
    """
    Run RAG pipeline with strictly filtered chunks (both BM25 and Qdrant).

    The third return value is a user-facing note explaining a degraded
    retrieval mode (missing credentials or a failed semantic search). It is
    None when hybrid retrieval succeeded.
    """
    if active_doc:
        chunks = [c for c in (chunks or []) if c.get("source") == active_doc]
        if not chunks:
            return (
                f"⚠️ Selected document **{active_doc}** has no indexed chunks. "
                "Please re-index it on the Documents page or clear focus to search all documents.",
                None,
                None,
            )

    if not chunks:
        return NO_ANSWER, None, None

    missing = check_credentials()
    retrieval_note = None
    broad = is_broad_query(question)
    doc_count = len({c.get("source") for c in chunks if c.get("source")})
    effective_k = (
        max(top_k, min(len(chunks), max(6, doc_count * 3)))
        if broad else top_k
    )

    if missing:
        ranked = bm25_ranked(question, chunks, limit=effective_k)
        if broad:
            ranked = ensure_multi_doc_coverage(
                ranked,
                chunks,
                effective_k,
                ranked_fn=bm25_ranked,
                question=question,
            )
        retrieval_note = (
            "Keyword-only search is active because these credentials are "
            "missing: " + ", ".join(missing) + "."
        )
    else:
        try:
            ranked = hybrid_qdrant_ranked(
                question,
                chunks,
                limit=effective_k,
                candidate_k=max(10, effective_k * 2),
                source=active_doc,
            )
            if broad and (doc_count > 1 or len(ranked) < effective_k):
                ranked = ensure_multi_doc_coverage(
                    ranked,
                    chunks,
                    effective_k,
                    ranked_fn=bm25_ranked,
                    question=question,
                )
        except Exception as exc:
            ranked = bm25_ranked(question, chunks, limit=effective_k)
            if broad:
                ranked = ensure_multi_doc_coverage(
                    ranked,
                    chunks,
                    effective_k,
                    ranked_fn=bm25_ranked,
                    question=question,
                )
            retrieval_note = (
                "Semantic search failed, so this answer used keyword (BM25) "
                "search only. Details: "
                f"{type(exc).__name__}: {str(exc)[:180]}"
            )

    if not ranked:
        return NO_ANSWER, None, retrieval_note

    context, sources = build_context(chunks, ranked)
    answer = generate_answer(question, context)

    if is_no_answer(answer):
        return answer, None, retrieval_note

    return answer, sources, retrieval_note


hydrate_from_db()


# -----------------------------------------------------------------------------
# 5. DARK MODE ONLY STYLES
# -----------------------------------------------------------------------------

STYLES = """
<style>
/* ---- Streamlit chrome ---------------------------------------------------- */
#MainMenu, footer,
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
[data-testid="stAppDeployButton"] {
    display: none !important;
}

/* ---- Sidebar collapse / expand controls ---------------------------------- */
/* Streamlit hides these until hover and puts the expand button inside the
   toolbar actions; keep both visible so the sidebar can always be toggled. */
[data-testid="stToolbarActions"] {
    display: flex !important;
    align-items: center !important;
}

[data-testid="stSidebarCollapseButton"] {
    display: block !important;
    visibility: visible !important;
    opacity: 1 !important;
    /* Line the toggle up with the DocMind brand row instead of the very top. */
    position: relative !important;
    top: 40px !important;
}

[data-testid="stSidebarCollapseButton"] button,
[data-testid="stExpandSidebarButton"] {
    background: linear-gradient(135deg, #7C3AED 0%, #A78BFA 100%) !important;
    border: none !important;
    border-radius: 10px !important;
    color: #FFFFFF !important;
    width: 34px !important;
    height: 34px !important;
    min-width: 34px !important;
    min-height: 34px !important;
    padding: 0 !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    box-shadow: 0 4px 12px rgba(124, 58, 237, 0.35) !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease !important;
    cursor: pointer !important;
}

[data-testid="stSidebarCollapseButton"] button:hover,
[data-testid="stExpandSidebarButton"] button:hover,
button[data-testid="stSidebarCollapseButton"]:hover,
button[data-testid="stExpandSidebarButton"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 16px rgba(124, 58, 237, 0.5) !important;
}

[data-testid="stSidebarCollapseButton"] button span,
[data-testid="stExpandSidebarButton"] button span,
[data-testid="stSidebarCollapseButton"] button svg,
[data-testid="stExpandSidebarButton"] button svg,
button[data-testid="stSidebarCollapseButton"] span,
button[data-testid="stExpandSidebarButton"] span,
button[data-testid="stSidebarCollapseButton"] svg,
button[data-testid="stExpandSidebarButton"] svg {
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
}

/* Give the header room for the expand control when the sidebar is collapsed. */
[data-testid="stHeader"] {
    background: transparent !important;
}

/* ---- Sidebar ------------------------------------------------------------- */
/* Pull the brand up close to the top: Streamlit reserves a 60px header plus a
   22px margin above the sidebar content by default. */
[data-testid="stSidebarHeader"] {
    height: 34px !important;
    min-height: 34px !important;
    margin: 0 0 4px 0 !important;
    padding: 0 !important;
}

[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    padding: 0.1rem 0.85rem 1rem 0.85rem;
}

/* Keep the Settings row anchored near the bottom of the sidebar. */
.st-key-sidebar_footer {
    margin-top: 18px;
}

[data-testid="stSidebar"] .stButton > button {
    justify-content: flex-start;
    text-align: left;
    border-radius: 9px;
    min-height: 34px;
    padding: 4px 10px;
    font-size: 13px;
}

/* Keep every sidebar row left-aligned, except the primary New Chat button. */
[data-testid="stSidebar"] .stButton > button:not([kind="primary"]) > div {
    justify-content: flex-start !important;
    width: 100% !important;
}

[data-testid="stSidebar"] .stButton > button [data-testid="stMarkdownContainer"] {
    width: 100% !important;
    text-align: left !important;
}

[data-testid="stSidebar"] .stButton > button p {
    font-size: 13px;
    font-weight: 600;
}

/* Brand block */
.dm-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 0 2px 14px 2px;
}

.dm-brand-logo {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    background: linear-gradient(135deg, #7C3AED 0%, #A78BFA 100%);
    color: #FFFFFF;
    font-size: 17px;
    line-height: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 6px 16px rgba(124, 58, 237, 0.35);
}

.dm-brand-name {
    font-size: 17px;
    font-weight: 800;
    color: #F8FAFC;
    letter-spacing: -0.3px;
}

/* Small uppercase section label */
.dm-label {
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #64748B;
    margin: 14px 2px 6px 2px;
}

/* New Chat button */
.st-key-new_chat_btn button {
    background: linear-gradient(135deg, #7C3AED 0%, #A78BFA 100%) !important;
    border: none !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    justify-content: center !important;
    padding: 8px 14px !important;
    box-shadow: 0 6px 16px rgba(124, 58, 237, 0.3) !important;
}

.st-key-new_chat_btn button p {
    font-weight: 700 !important;
    color: #FFFFFF !important;
}

/* Active document highlight in the sidebar */
.st-key-side_doc_active button {
    background: rgba(139, 92, 246, 0.16) !important;
    border: 1px solid rgba(139, 92, 246, 0.45) !important;
    color: #F8FAFC !important;
}

.st-key-side_doc_active button p {
    color: #F8FAFC !important;
}

/* Long filenames wrap inside sidebar buttons instead of overflowing. */
[data-testid="stSidebar"] .st-key-sidebar_docs button p {
    white-space: normal !important;
    overflow-wrap: anywhere !important;
    line-height: 1.35 !important;
}

/* ---- Page header bar ----------------------------------------------------- */
.dm-header {
    background: #131B2E;
    border: 1px solid #1E283F;
    border-radius: 12px;
    padding: 13px 18px;
    font-size: 15px;
    font-weight: 700;
    color: #F8FAFC;
    margin-bottom: 26px;
}

/* ---- Hero ---------------------------------------------------------------- */
.dm-hero {
    text-align: center;
    margin: 8px 0 28px 0;
}

.dm-hero h1 {
    font-size: 30px;
    font-weight: 800;
    color: #F8FAFC;
    letter-spacing: -0.6px;
    margin: 0 0 8px 0;
}

.dm-hero p {
    font-size: 14px;
    color: #94A3B8;
    margin: 0;
}

.dm-footnote {
    text-align: center;
    font-size: 11.5px;
    color: #64748B;
    margin: 10px 0 2px 0;
}

/* ---- Suggestion cards ---------------------------------------------------- */
.st-key-suggestions_grid button {
    align-items: flex-start !important;
    justify-content: flex-start !important;
    text-align: left !important;
    white-space: normal !important;
    min-height: 88px;
    padding: 16px 18px !important;
    border-radius: 14px !important;
    background: #1A233A !important;
    border: 1px solid #26324D !important;
    box-shadow: none !important;
}

.st-key-suggestions_grid button:hover {
    border-color: #8B5CF6 !important;
    background: #1E2842 !important;
}

.st-key-suggestions_grid button > div {
    width: 100% !important;
    display: block !important;
}

.st-key-suggestions_grid button [data-testid="stMarkdownContainer"] {
    width: 100% !important;
    display: block !important;
    text-align: left !important;
    white-space: normal !important;
}

.st-key-suggestions_grid button p {
    display: block !important;
    margin: 0 !important;
    font-size: 12.5px !important;
    font-weight: 500 !important;
    color: #94A3B8 !important;
    line-height: 1.4 !important;
    white-space: normal !important;
}

.st-key-suggestions_grid button p:first-child {
    font-size: 14.5px !important;
    font-weight: 700 !important;
    color: #F8FAFC !important;
    margin-bottom: 5px !important;
}

/* ---- Compact prompt-ideas popover ---------------------------------------- */
.st-key-prompt_ideas_row {
    margin: 2px 0 -8px 0;
}

.st-key-prompt_ideas_row button {
    min-height: 30px !important;
    padding: 2px 10px !important;
    font-size: 12px !important;
    border-radius: 999px !important;
}

/* Buttons inside the popover body: full width, left aligned with icons. */
div[data-testid="stPopoverBody"] button,
div[data-testid="stPopoverBody"] [data-testid="stBaseButton-tertiary"] {
    justify-content: flex-start !important;
    text-align: left !important;
    min-height: 34px !important;
    padding: 4px 10px !important;
}

div[data-testid="stPopoverBody"] button > div,
div[data-testid="stPopoverBody"] [data-testid="stBaseButton-tertiary"] > div,
div[data-testid="stPopoverBody"] [data-testid="stMarkdownContainer"] {
    justify-content: flex-start !important;
    text-align: left !important;
    width: 100% !important;
}

div[data-testid="stPopoverBody"] button p,
div[data-testid="stPopoverBody"] [data-testid="stBaseButton-tertiary"] p {
    font-size: 12.5px !important;
    font-weight: 600 !important;
    color: #E2E8F0 !important;
}

/* ---- Focused document pill ----------------------------------------------- */
.dm-scope {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(139, 92, 246, 0.12);
    border: 1px solid rgba(139, 92, 246, 0.35);
    color: #C4B5FD;
    border-radius: 999px;
    padding: 5px 12px;
    font-size: 12px;
    font-weight: 600;
}

.dm-scope b {
    color: #F8FAFC;
}

/* ---- Empty state --------------------------------------------------------- */
.dm-empty {
    text-align: center;
    padding: 40px 20px;
    color: #94A3B8;
}

.dm-empty .ico {
    font-size: 38px;
    display: block;
    margin-bottom: 12px;
}

.dm-empty .ttl {
    font-size: 15px;
    font-weight: 700;
    color: #F8FAFC;
    margin-bottom: 6px;
}

.dm-empty p {
    font-size: 13px;
    color: #94A3B8;
    margin: 0;
}

/* ---- Chat input ---------------------------------------------------------- */
[data-testid="stChatInputFileUploadButton"] button {
    background: rgba(139, 92, 246, 0.16) !important;
    border: 1px solid rgba(139, 92, 246, 0.35) !important;
    border-radius: 999px !important;
    width: 30px !important;
    height: 30px !important;
    min-height: 30px !important;
    padding: 0 !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    color: #C4B5FD !important;
}

[data-testid="stChatInputFileUploadButton"] button:hover {
    background: rgba(139, 92, 246, 0.28) !important;
    border-color: #8B5CF6 !important;
}

[data-testid="stChatInputFileUploadButton"] button svg {
    width: 18px !important;
    height: 18px !important;
    fill: #C4B5FD !important;
}

/* ---- Chat bubbles -------------------------------------------------------- */
[data-testid="stChatMessage"] {
    background: transparent !important;
    padding: 6px 0 !important;
}

[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) [data-testid="stMarkdownContainer"] {
    background: linear-gradient(135deg, #7C3AED 0%, #8B5CF6 100%) !important;
    color: #FFFFFF !important;
    padding: 10px 16px !important;
    border-radius: 16px 16px 4px 16px !important;
    display: inline-block !important;
}

[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) [data-testid="stMarkdownContainer"] {
    background: #131B2E !important;
    border: 1px solid #26324D !important;
    color: #F8FAFC !important;
    padding: 14px 18px !important;
    border-radius: 16px 16px 16px 4px !important;
    line-height: 1.6 !important;
}

/* ---- Source pill --------------------------------------------------------- */
.src-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #1A233A;
    border: 1px solid #8B5CF6;
    color: #F8FAFC;
    padding: 4px 10px;
    border-radius: 9999px;
    font-size: 11px;
    font-weight: 600;
    margin: 3px 6px 3px 0;
}

/* ---- Status badge -------------------------------------------------------- */
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 11px;
    font-weight: 600;
    padding: 4px 9px;
    border-radius: 6px;
}

.status-connected {
    background: rgba(34, 197, 94, 0.1);
    color: #4ADE80;
    border: 1px solid rgba(34, 197, 94, 0.2);
}

.status-disconnected {
    background: rgba(239, 68, 68, 0.1);
    color: #F87171;
    border: 1px solid rgba(239, 68, 68, 0.2);
}

.status-pending {
    background: rgba(245, 158, 11, 0.1);
    color: #FBBF24;
    border: 1px solid rgba(245, 158, 11, 0.25);
}

/* ---- Document row -------------------------------------------------------- */
.dm-doc-name {
    font-size: 13.5px;
    font-weight: 700;
    color: #F8FAFC;
}

.dm-doc-meta {
    font-size: 11.5px;
    color: #94A3B8;
    margin-top: 2px;
}
</style>
"""

st.html(STYLES)


# -----------------------------------------------------------------------------
# 6. SIDEBAR
# -----------------------------------------------------------------------------

def order_documents_by_recent(docs):
    """Order document names by SQLite updated_at (newest first), then name."""
    rows = list_documents_db()
    updated = {
        row["original_filename"]: (row.get("updated_at") or "")
        for row in rows
    }
    ordered = sorted(docs, key=str.casefold)
    ordered.sort(key=lambda name: updated.get(name, ""), reverse=True)
    return ordered


def render_sidebar():
    """Branding, new chat, navigation, document list, settings."""
    with st.sidebar:
        st.html(
            """
            <div class="dm-brand">
                <div class="dm-brand-logo">&#10022;</div>
                <div class="dm-brand-name">DocMind</div>
            </div>
            """
        )

        if st.button(
            "New Chat",
            key="new_chat_btn",
            type="primary",
            icon=":material/add:",
            width="stretch",
        ):
            start_new_chat()
            st.rerun()

        # --- Primary navigation ---
        if st.button(
            "Documents",
            key="nav_documents",
            type="tertiary",
            icon=":material/folder_open:",
            width="stretch",
        ):
            st.session_state.current_page = "Documents"
            st.rerun()

        if st.button(
            "Chat History",
            key="nav_chat_history",
            type="tertiary",
            icon=":material/history:",
            width="stretch",
        ):
            st.session_state.current_page = "Chat History"
            st.rerun()

        # --- Document list (three most recent, with See all) ---
        unique_docs, chunks = list_documents()
        st.html('<div class="dm-label">Your documents</div>')

        if unique_docs:
            ordered_docs = order_documents_by_recent(unique_docs)
            expanded = st.session_state.sidebar_show_all_docs
            visible_docs = (
                ordered_docs
                if expanded
                else ordered_docs[:SIDEBAR_DOC_LIMIT]
            )

            active_doc = st.session_state.active_doc
            if active_doc in ordered_docs and active_doc not in visible_docs:
                visible_docs = visible_docs + [active_doc]

            with st.container(key="sidebar_docs"):
                for doc in visible_docs:
                    is_active = active_doc == doc
                    key = (
                        "side_doc_active"
                        if is_active
                        else f"side_doc_{_upload_key(doc)}"
                    )
                    if st.button(
                        doc,
                        key=key,
                        type="tertiary",
                        icon=":material/picture_as_pdf:",
                        width="stretch",
                    ):
                        focus_document(doc)

            hidden_count = len(ordered_docs) - len(visible_docs)
            if hidden_count > 0:
                if st.button(
                    "See all",
                    key="sidebar_see_all",
                    type="tertiary",
                    icon=":material/expand_more:",
                    width="stretch",
                ):
                    st.session_state.sidebar_show_all_docs = True
                    st.rerun()
            elif expanded and len(ordered_docs) > SIDEBAR_DOC_LIMIT:
                if st.button(
                    "Show less",
                    key="sidebar_show_less",
                    type="tertiary",
                    icon=":material/expand_less:",
                    width="stretch",
                ):
                    st.session_state.sidebar_show_all_docs = False
                    st.rerun()
        else:
            st.caption("No PDFs yet.")

        # --- Settings pinned at the bottom of the sidebar ---
        with st.container(key="sidebar_footer"):
            st.html('<div class="dm-label">Preferences</div>')
            if st.button(
                "Settings",
                key="nav_settings",
                type="tertiary",
                icon=":material/settings:",
                width="stretch",
            ):
                st.session_state.current_page = "Settings"
                st.rerun()

        # Surface index problems (only when chunks.json is missing/corrupt).
        _, chunk_error = load_chunks()
        if chunk_error:
            st.warning(chunk_error)


render_sidebar()


# -----------------------------------------------------------------------------
# 7. SHARED RENDER HELPERS
# -----------------------------------------------------------------------------

def render_page_header(title: str):
    st.html(f'<div class="dm-header">{title}</div>')


def render_sources(sources):
    with st.expander("Sources", icon=":material/menu_book:"):
        for src in sources:
            safe_source = html.escape(str(src["source"]))
            st.html(
                f"<div class='src-pill'>"
                f"[SOURCE {src['reference']}] &bull; {safe_source} &bull; Page {src['page']}"
                f"</div>"
            )


def render_assistant_actions(content, sources=None, note=None):
    if note:
        st.warning(note, icon=":material/info:")
    if sources:
        render_sources(sources)
    with st.popover("Copy answer", icon=":material/content_copy:"):
        st.code(content, language=None, wrap_lines=True)


def render_messages():
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_assistant_actions(
                    msg["content"],
                    sources=msg.get("sources"),
                    note=msg.get("note"),
                )


def render_prompt_ideas():
    """Compact lightbulb popover with the four suggested prompts."""
    with st.container(
        horizontal=True,
        horizontal_alignment="right",
        key="prompt_ideas_row",
    ):
        with st.popover(
            "Ideas",
            icon=":material/lightbulb:",
            type="tertiary",
            help="Show suggested prompts",
            width="content",
        ):
            st.caption("Try one of these")
            for title, desc, suggestion_prompt, icon in CHAT_SUGGESTIONS:
                if st.button(
                    title,
                    key=f"idea_{_upload_key(title)}",
                    type="tertiary",
                    icon=icon,
                    help=desc,
                    width="stretch",
                ):
                    st.session_state.quick_prompt = suggestion_prompt
                    st.rerun()


# -----------------------------------------------------------------------------
# 8. CHAT PAGE
# -----------------------------------------------------------------------------

def render_chat_page():
    all_chunks, _ = load_chunks()
    all_chunks = all_chunks or []

    active_doc = st.session_state.active_doc
    if active_doc:
        has_chunks = any(c["source"] == active_doc for c in all_chunks)
        doc_row = get_document_by_filename(active_doc)
        if not has_chunks and doc_row is None:
            # The focused document was removed — drop the stale filter.
            active_doc = None
            st.session_state.active_doc = None
            set_app_state("active_doc", None)

    if st.session_state.get("scope_notice"):
        st.info(st.session_state.scope_notice, icon=":material/info:")

    if active_doc or st.session_state.messages or all_chunks:
        col_scope, col_clear_doc, col_clear_chat = st.columns([4, 1, 1], vertical_alignment="center")
        with col_scope:
            if active_doc:
                st.html(f"<div class='dm-scope'>Focused on <b>{html.escape(active_doc)}</b></div>")
            elif all_chunks:
                st.html("<div class='dm-scope'>Scope: <b>All documents</b></div>")
        with col_clear_doc:
            if active_doc and st.button(
                "Clear focus",
                key="clear_focus",
                type="tertiary",
                icon=":material/close:",
            ):
                st.session_state.active_doc = None
                st.session_state.scope_notice = None
                set_app_state("active_doc", None)
                if st.session_state.messages:
                    update_conversation_scope(
                        st.session_state.current_chat_id,
                        scope_type="all_documents",
                        document_id=None,
                        document_name=None,
                    )
                    refresh_conversations_cache()
                st.rerun()
        with col_clear_chat:
            if st.session_state.messages and st.button(
                "Clear chat",
                key="clear_chat_btn",
                type="tertiary",
                icon=":material/delete_sweep:",
            ):
                start_new_chat()
                st.rerun()

    qdrant_health = st.session_state.get("service_health", {}).get("qdrant")
    if qdrant_health and not qdrant_health.get("ok"):
        st.warning(
            "BM25-only mode active: Qdrant vector search is currently unavailable.",
            icon=":material/info:",
        )

    retrieval_chunks = (
        [c for c in all_chunks if c["source"] == active_doc]
        if active_doc else all_chunks
    )

    # ---- Welcome: only for a genuinely empty, idle chat ----
    hero_slot = st.empty()
    welcome_slot = st.empty()
    pending_prompt = bool(st.session_state.get("quick_prompt"))
    show_welcome = (
        not st.session_state.messages
        and not st.session_state.upload_in_progress
        and not pending_prompt
        and not st.session_state.get("upload_failures")
    )

    if show_welcome:
        with hero_slot:
            st.html(
                """
                <div class="dm-hero">
                    <h1>Ask anything about your PDFs</h1>
                    <p>Upload documents and get grounded AI answers.</p>
                </div>
                """
            )

        with welcome_slot:
            if not retrieval_chunks:
                st.html(
                    """
                    <div class="dm-empty">
                        <span class="ico">&#128196;</span>
                        <div class="ttl">No documents indexed yet</div>
                        <p>Add a PDF from the Documents page to start asking questions.</p>
                    </div>
                    """
                )
            else:
                with st.container(key="suggestions_grid"):
                    for row_start in range(0, len(CHAT_SUGGESTIONS), 2):
                        cols = st.columns(2)
                        for col, (title, desc, suggestion_prompt, _icon) in zip(
                            cols, CHAT_SUGGESTIONS[row_start:row_start + 2]
                        ):
                            with col:
                                if st.button(
                                    f"**{title}**\n\n{desc}",
                                    key=f"sugg_{title.lower().replace(' ', '_')}",
                                    type="tertiary",
                                    width="stretch",
                                ):
                                    st.session_state.quick_prompt = suggestion_prompt
                                    st.rerun()

    # ---- Conversation ----
    render_messages()

    if not st.session_state.messages:
        st.html('<div class="dm-footnote">Answers grounded in your documents</div>')

    render_upload_failures()
    render_prompt_ideas()

    chat_value = st.chat_input(
        "Ask your question...",
        key="chat_input_box",
        accept_file="multiple",
        file_type=["pdf"],
        max_upload_size=50,
    )

    prompt = st.session_state.quick_prompt or ""
    uploaded_pdfs = []

    if chat_value:
        if not prompt:
            prompt = (chat_value.text or "").strip()
        uploaded_pdfs = list(chat_value.files)

    st.session_state.quick_prompt = None

    if not prompt and not uploaded_pdfs:
        return

    # A deliberate submission hides the welcome content right away, before any
    # slow PDF work starts, so it never flashes during processing.
    hero_slot.empty()
    welcome_slot.empty()

    if prompt:
        user_content = prompt
        if uploaded_pdfs:
            user_content += "\n\n📎 " + ", ".join(f.name for f in uploaded_pdfs)
        st.session_state.messages.append({"role": "user", "content": user_content})
        with st.chat_message("user"):
            st.markdown(user_content)

    # ---- Index any PDFs attached directly in the chat input ----
    successfully_added = []
    if uploaded_pdfs:
        st.session_state.upload_in_progress = True
        progress_slot = st.empty()
        try:
            uploads = []
            existing_docs, existing_chunks = list_documents()
            for pdf in uploaded_pdfs:
                fname = pdf.name
                pdf_bytes = pdf.getvalue()
                file_hash = file_sha256(pdf_bytes)
                stored_hash = indexed_file_hash(fname, existing_chunks)

                if fname in existing_docs and stored_hash == file_hash:
                    successfully_added.append(fname)
                    st.toast(
                        f"{fname} is already indexed",
                        icon=":material/info:",
                    )
                    continue

                uploads.append((fname, pdf_bytes, file_hash))

            if uploads:
                added, _failed = process_upload_batch(uploads, progress_slot)
                successfully_added.extend(added)
            else:
                progress_slot.empty()

            # Keep the chat scope aligned with what was just added.
            if len(successfully_added) == 1 and st.session_state.active_doc != successfully_added[0]:
                st.session_state.active_doc = successfully_added[0]
                set_app_state("active_doc", successfully_added[0])
            elif len(successfully_added) > 1 and st.session_state.active_doc not in successfully_added:
                st.session_state.active_doc = None
                set_app_state("active_doc", None)
        finally:
            st.session_state.upload_in_progress = False

    # A PDF can be sent on its own. On success the chat stays empty, so the
    # welcome screen can return; failures remain as a compact retry panel.
    if not prompt:
        st.rerun()

    chunks_for_query, chunk_error = load_chunks()
    if chunk_error:
        answer = f"⚠️ {chunk_error}"
        st.session_state.messages.append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            st.markdown(answer)
        save_conversation()
        st.rerun()

    if st.session_state.active_doc:
        chunks_for_query = [
            c for c in chunks_for_query
            if c["source"] == st.session_state.active_doc
        ]

    # Gemini is required to write an answer. Qdrant is optional: without it the
    # answer is built from keyword (BM25) search and process_question reports
    # that degraded mode so the warning below can be shown.
    if not os.getenv("GEMINI_API_KEY"):
        answer = (
            "⚠️ Cannot process your question. "
            "The following environment variables are not set: "
            "`GEMINI_API_KEY`"
            ".\n\nSet it in your `.env` file before launching the app."
        )
        st.session_state.messages.append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            st.markdown(answer)
        save_conversation()
        st.rerun()

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            try:
                answer, sources, retrieval_note = process_question(
                    prompt,
                    chunks_for_query,
                    st.session_state.top_k,
                    active_doc=st.session_state.active_doc,
                )
                st.session_state.service_health["gemini"] = {
                    "ok": True,
                    "detail": "Answer generation active",
                }
                if retrieval_note is None and not check_credentials():
                    st.session_state.service_health["qdrant"] = {
                        "ok": True,
                        "detail": "Hybrid Qdrant search active",
                    }
                elif retrieval_note and "Semantic search failed" in retrieval_note:
                    st.session_state.service_health["qdrant"] = {
                        "ok": False,
                        "detail": retrieval_note,
                    }
            except FileNotFoundError as exc:
                answer, sources, retrieval_note = f"⚠️ Missing data: {exc}", None, None
            except ValueError as exc:
                answer, sources, retrieval_note = f"⚠️ Data error: {exc}", None, None
            except RuntimeError as exc:
                st.session_state.service_health["gemini"] = {
                    "ok": False,
                    "detail": str(exc)[:180],
                }
                answer, sources, retrieval_note = f"⚠️ Service error: {exc}", None, None
            except Exception as exc:
                answer, sources, retrieval_note = (
                    f"⚠️ Unexpected error: {type(exc).__name__}: {exc}", None, None
                )

        st.markdown(answer)
        render_assistant_actions(answer, sources=sources, note=retrieval_note)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "note": retrieval_note,
    })
    save_conversation()
    st.rerun()


# -----------------------------------------------------------------------------
# 9. DOCUMENTS PAGE
# -----------------------------------------------------------------------------

def render_documents_page():
    render_page_header("Documents")

    st.html(
        "<p style='color:#94A3B8; font-size:13px; margin:-14px 0 20px 2px;'>"
        "Upload PDFs and manage the documents that power your answers.</p>"
    )

    index_warning = st.session_state.pop("index_warning", None)
    if index_warning:
        st.warning(index_warning, icon=":material/warning:")

    uploaded_files = st.file_uploader(
        "Add PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        key="pdf_uploader_main",
    )

    if uploaded_files:
        if not isinstance(uploaded_files, list):
            uploaded_files = [uploaded_files]

        existing_docs, existing_chunks = list_documents()
        pending_uploads = []

        for uploaded_file in uploaded_files:
            fname = uploaded_file.name
            pdf_bytes = uploaded_file.getvalue()
            file_hash = file_sha256(pdf_bytes)
            stored_hash = indexed_file_hash(fname, existing_chunks)
            already_uploaded = fname in existing_docs and stored_hash == file_hash
            is_replacement = fname in existing_docs and not already_uploaded

            if already_uploaded:
                st.caption(f"**{fname}** is already indexed.")
            elif is_replacement:
                st.caption(
                    f"{fname} · {len(pdf_bytes) // 1024} KB · "
                    "different content detected — the existing file will be replaced."
                )
                pending_uploads.append((fname, pdf_bytes, file_hash, True))
            else:
                st.caption(f"{fname} · {len(pdf_bytes) // 1024} KB")
                pending_uploads.append((fname, pdf_bytes, file_hash, False))

        if pending_uploads:
            btn_label = "Process PDF" if len(pending_uploads) == 1 else f"Process {len(pending_uploads)} PDFs"
            if st.button(
                btn_label,
                key="process_pdf_btn",
                type="primary",
                icon=":material/play_arrow:",
            ):
                status_slot = st.empty()
                successes, _failures = process_upload_batch(
                    [
                        (fname, pdf_bytes, file_hash)
                        for fname, pdf_bytes, file_hash, _is_replacement in pending_uploads
                    ],
                    status_slot,
                )
                if successes and not check_credentials():
                    st.session_state.service_health["gemini"] = {
                        "ok": True,
                        "detail": "Embeddings verified during upload",
                    }
                    st.session_state.service_health["qdrant"] = {
                        "ok": True,
                        "detail": "Vectors stored in Qdrant Cloud",
                    }
                st.rerun()

    render_upload_failures()

    unique_docs, chunks = list_documents()
    db_docs = {d["original_filename"]: d for d in list_documents_db()}
    all_doc_names = sorted(set(unique_docs) | set(db_docs))

    st.html('<div class="dm-label">Indexed documents</div>')

    if not all_doc_names:
        st.html(
            """
            <div class="dm-empty">
                <span class="ico">&#128229;</span>
                <div class="ttl">No documents yet</div>
                <p>Upload a PDF above to get started.</p>
            </div>
            """
        )
        return

    for doc in all_doc_names:
        db_row = db_docs.get(doc)
        doc_chunks = sum(1 for c in chunks if c["source"] == doc)
        if not doc_chunks and db_row:
            doc_chunks = int(db_row.get("chunk_count") or 0)
        is_active = st.session_state.active_doc == doc
        raw_status = db_row.get("indexing_status") if db_row else None
        status = (
            format_status_label(raw_status)
            if raw_status
            else st.session_state.doc_status.get(doc, "Ready")
        )
        error_reason = (db_row or {}).get("error_reason")
        can_focus = status in ("Ready", "BM25 only") and doc_chunks > 0

        with st.container(border=True):
            col_info, col_focus, col_delete = st.columns(
                [4, 1, 1], vertical_alignment="center"
            )

            with col_info:
                meta_text = f"{doc_chunks} chunks · {status}"
                if status == "Failed" and error_reason:
                    meta_text += f" · {error_reason[:90]}"
                st.html(
                    f"<div class='dm-doc-name'>{html.escape(doc)}</div>"
                    f"<div class='dm-doc-meta'>{html.escape(meta_text)}</div>"
                )

            with col_focus:
                if st.button(
                    "Focused" if is_active else "Focus",
                    key=f"doc_focus_{doc}",
                    type="secondary" if is_active else "tertiary",
                    icon=":material/center_focus_strong:",
                    disabled=not can_focus and not is_active,
                    width="stretch",
                ):
                    if is_active:
                        st.session_state.active_doc = None
                        set_app_state("active_doc", None)
                        st.rerun()
                    else:
                        focus_document(doc)

            with col_delete:
                if st.button(
                    "Delete",
                    key=f"doc_delete_{doc}",
                    type="tertiary",
                    icon=":material/delete:",
                    width="stretch",
                ):
                    st.session_state.pending_delete = doc
                    st.rerun()

            if st.session_state.get("pending_delete") == doc:
                st.warning(
                    f"Delete **{doc}**? Its chunks and vectors will be removed.",
                    icon=":material/warning:",
                )
                col_yes, col_no = st.columns(2)
                with col_yes:
                    if st.button(
                        "Yes, delete",
                        key=f"doc_delete_confirm_{doc}",
                        type="primary",
                        width="stretch",
                    ):
                        delete_document(doc)
                        st.rerun()
                with col_no:
                    if st.button(
                        "Cancel",
                        key=f"doc_delete_cancel_{doc}",
                        type="secondary",
                        width="stretch",
                    ):
                        st.session_state.pending_delete = None
                        st.rerun()


# -----------------------------------------------------------------------------
# 10. CHAT HISTORY PAGE
# -----------------------------------------------------------------------------

def render_chat_history_page():
    render_page_header("Chat history")

    refresh_conversations_cache()
    conversations = st.session_state.conversations

    if not conversations:
        st.html(
            """
            <div class="dm-empty">
                <span class="ico">&#128172;</span>
                <div class="ttl">No conversations yet</div>
                <p>Ask a question on the chat page and it will appear here.</p>
            </div>
            """
        )
        return

    for conv in conversations:
        with st.container(border=True):
            col_info, col_open, col_delete = st.columns(
                [4, 1, 1], vertical_alignment="center"
            )
            with col_info:
                scope = conv.get("doc") or "All documents"
                msg_count = conv.get("message_count", len(conv.get("messages", [])))
                st.html(
                    f"<div class='dm-doc-name'>{html.escape(str(conv['title']))}</div>"
                    f"<div class='dm-doc-meta'>{msg_count} messages · {html.escape(str(scope))}</div>"
                )
            with col_open:
                if st.button(
                    "Open",
                    key=f"conv_open_{conv['id']}",
                    type="tertiary",
                    icon=":material/arrow_forward:",
                    width="stretch",
                ):
                    restore_conversation_by_id(conv["id"])
                    set_app_state("active_conversation_id", conv["id"])
                    set_app_state("active_doc", st.session_state.active_doc)
                    _set_chat_query_param(conv["id"])
                    st.session_state.current_page = "Chat"
                    st.rerun()
            with col_delete:
                if st.button(
                    "Delete",
                    key=f"conv_delete_{conv['id']}",
                    type="tertiary",
                    icon=":material/delete:",
                    width="stretch",
                ):
                    delete_conversation_db(conv["id"])
                    if st.session_state.current_chat_id == conv["id"]:
                        start_new_chat()
                    refresh_conversations_cache()
                    st.rerun()


# -----------------------------------------------------------------------------
# 11. SETTINGS PAGE
# -----------------------------------------------------------------------------

def render_settings_page():
    render_page_header("Settings")

    st.html(
        "<p style='color:#94A3B8; font-size:13px; margin:-14px 0 20px 2px;'>"
        "Tune retrieval and check the status of your AI services.</p>"
    )

    with st.container(border=True):
        st.markdown("**Retrieval depth**")
        top_k = st.slider(
            "Text passages used per answer",
            min_value=1,
            max_value=5,
            value=st.session_state.top_k,
            key="settings_top_k_slider",
        )
        st.session_state.top_k = top_k
        set_app_state("top_k", str(top_k))
        st.caption(
            "Choose how many relevant text passages the AI uses to answer your "
            "question. Recommended: 3."
        )

    creds = credential_status()
    health = st.session_state.get("service_health") or {"gemini": None, "qdrant": None}

    st.html('<div class="dm-label">Service status</div>')

    if st.button(
        "Verify live connections",
        key="verify_connections_btn",
        type="secondary",
        icon=":material/network_check:",
    ):
        with st.spinner("Testing Gemini and Qdrant connectivity..."):
            health = verify_live_services()
            st.session_state.service_health = health

    status_items = [
        ("Gemini AI", "gemini", creds["GEMINI_API_KEY"], "Embeddings and answer generation"),
        (
            "Qdrant Database",
            "qdrant",
            creds["QDRANT_URL"] and creds["QDRANT_API_KEY"],
            "Vector storage and search",
        ),
    ]

    detail_rows = []
    for name, service_key, configured, desc in status_items:
        svc_state = health.get(service_key)
        if not configured:
            badge_cls = "status-badge status-disconnected"
            badge_text = "Unavailable"
            detail = "Not configured. Add the required credentials to your .env file."
        elif svc_state is None:
            badge_cls = "status-badge status-pending"
            badge_text = "Not checked"
            detail = f"{desc} — click Verify live connections to test."
        elif svc_state.get("ok"):
            badge_cls = "status-badge status-connected"
            badge_text = "Connected"
            detail = svc_state.get("detail") or desc
        else:
            badge_cls = "status-badge status-disconnected"
            badge_text = "Unavailable"
            detail = svc_state.get("detail") or desc

        detail_rows.append((name, detail))
        st.html(
            f"""
            <div style="display:flex; justify-content:space-between; align-items:center;
                        padding:12px 4px; border-bottom:1px solid #1E283F;">
                <div style="font-weight:600; color:#F8FAFC; font-size:13px;">{name}</div>
                <span class="{badge_cls}">{badge_text}</span>
            </div>
            """
        )

    with st.expander("Connection details", icon=":material/info:"):
        for name, detail in detail_rows:
            st.markdown(f"**{name}**")
            st.caption(detail)
        model_name = os.getenv("GEMINI_GENERATION_MODEL") or "gemini-3.5-flash-lite"
        collection = os.getenv("QDRANT_COLLECTION", "docmind_chunks_768_v1")
        st.caption(f"Gemini model: {model_name} · Embeddings: 768-dimensional")
        st.caption(f"Qdrant collection: {collection}")

    if not all(creds.values()):
        st.caption(
            "Some services are not configured. Set GEMINI_API_KEY, QDRANT_URL and "
            "QDRANT_API_KEY in your .env file for the full pipeline."
        )


# -----------------------------------------------------------------------------
# 12. ROUTER
# -----------------------------------------------------------------------------

PAGE_RENDERERS = {
    "Chat": render_chat_page,
    "Documents": render_documents_page,
    "Chat History": render_chat_history_page,
    "Settings": render_settings_page,
}

current_page = st.session_state.current_page
renderer = PAGE_RENDERERS.get(current_page, render_chat_page)
renderer()
