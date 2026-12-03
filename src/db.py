"""DocMind AI — Local SQLite persistence for documents, conversations, and messages.

Stores application metadata and chat history locally using Python's stdlib sqlite3.
Never stores API keys or Qdrant vectors (vectors live in Qdrant Cloud).
"""

import json
import os
import sqlite3
import tempfile
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from env_config import running_under_test

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = ROOT / "data" / "docmind.db"
TEST_FALLBACK_DB_PATH = Path(tempfile.gettempdir()) / f"docmind_test_{os.getpid()}.db"

SCHEMA_VERSION = 1


def utc_now_iso():
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def stable_document_id(filename):
    """Return a deterministic UUID5 document_id for a filename."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"docmind:doc:{filename}"))


def get_db_path():
    """Resolve the active SQLite database path.

    Honors ``DOCMIND_DB_PATH`` when set; isolates unit tests into a temp DB
    when running under unittest/pytest without an explicit override.
    """
    override = os.getenv("DOCMIND_DB_PATH")
    if override:
        return Path(override)
    if running_under_test():
        return TEST_FALLBACK_DB_PATH
    return DEFAULT_DB_PATH


@contextmanager
def _connect(db_path=None):
    path = Path(db_path) if db_path is not None else get_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        with conn:
            yield conn
    finally:
        conn.close()


def init_db(db_path=None):
    """Create tables and schema version tracking if missing (idempotent)."""
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS documents (
                document_id TEXT PRIMARY KEY,
                original_filename TEXT NOT NULL UNIQUE,
                file_hash TEXT,
                storage_ref TEXT,
                page_count INTEGER NOT NULL DEFAULT 0,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                indexing_status TEXT NOT NULL DEFAULT 'processing',
                error_reason TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                scope_type TEXT NOT NULL DEFAULT 'all_documents',
                document_id TEXT,
                document_name TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                message_id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sources_json TEXT,
                note TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations (conversation_id)
                    ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_messages_conv_seq
                ON messages (conversation_id, seq);

            CREATE TABLE IF NOT EXISTS app_state (
                key TEXT PRIMARY KEY,
                value TEXT
            );
            """
        )
        existing = conn.execute(
            "SELECT version FROM schema_migrations WHERE version = ?",
            (SCHEMA_VERSION,),
        ).fetchone()
        if existing is None:
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                (SCHEMA_VERSION, utc_now_iso()),
            )


# ---------------------------------------------------------------------------
# App state key-value helpers
# ---------------------------------------------------------------------------

def get_app_state(key, default=None, db_path=None):
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT value FROM app_state WHERE key = ?",
            (key,),
        ).fetchone()
    return row["value"] if row is not None else default


def set_app_state(key, value, db_path=None):
    init_db(db_path)
    with _connect(db_path) as conn:
        if value is None:
            conn.execute("DELETE FROM app_state WHERE key = ?", (key,))
        else:
            conn.execute(
                "INSERT INTO app_state (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, str(value)),
            )


# ---------------------------------------------------------------------------
# Document CRUD & JSON migration
# ---------------------------------------------------------------------------

def upsert_document(
    original_filename,
    *,
    document_id=None,
    file_hash=None,
    storage_ref=None,
    page_count=0,
    chunk_count=0,
    indexing_status="processing",
    error_reason=None,
    db_path=None,
):
    """Insert or update a document metadata record and return its dict."""
    init_db(db_path)
    now = utc_now_iso()
    with _connect(db_path) as conn:
        existing = conn.execute(
            "SELECT * FROM documents WHERE original_filename = ?",
            (original_filename,),
        ).fetchone()
        doc_id = (
            existing["document_id"]
            if existing is not None
            else (document_id or stable_document_id(original_filename))
        )
        created_at = existing["created_at"] if existing is not None else now
        resolved_storage = (
            storage_ref
            if storage_ref is not None
            else (existing["storage_ref"] if existing is not None else f"uploaded:{original_filename}")
        )
        conn.execute(
            """
            INSERT INTO documents (
                document_id, original_filename, file_hash, storage_ref,
                page_count, chunk_count, indexing_status, error_reason,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(original_filename) DO UPDATE SET
                file_hash = excluded.file_hash,
                storage_ref = excluded.storage_ref,
                page_count = excluded.page_count,
                chunk_count = excluded.chunk_count,
                indexing_status = excluded.indexing_status,
                error_reason = excluded.error_reason,
                updated_at = excluded.updated_at
            """,
            (
                doc_id,
                original_filename,
                file_hash,
                resolved_storage,
                int(page_count),
                int(chunk_count),
                indexing_status,
                error_reason,
                created_at,
                now,
            ),
        )
        row = conn.execute(
            "SELECT * FROM documents WHERE document_id = ?",
            (doc_id,),
        ).fetchone()
    return dict(row)


def get_document_by_filename(original_filename, db_path=None):
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE original_filename = ?",
            (original_filename,),
        ).fetchone()
    return dict(row) if row is not None else None


def get_document_by_id(document_id, db_path=None):
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE document_id = ?",
            (document_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def list_documents_db(db_path=None):
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM documents ORDER BY original_filename COLLATE NOCASE ASC"
        ).fetchall()
    return [dict(r) for r in rows]


def delete_document_db(original_filename, db_path=None):
    """Remove a document row and clear document_id references on any scoped conversations."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT document_id FROM documents WHERE original_filename = ?",
            (original_filename,),
        ).fetchone()
        if row is not None:
            doc_id = row["document_id"]
            conn.execute(
                "UPDATE conversations SET document_id = NULL WHERE document_id = ?",
                (doc_id,),
            )
            conn.execute(
                "DELETE FROM documents WHERE document_id = ?",
                (doc_id,),
            )
            return True
    return False


def sync_documents_from_chunks(chunks, semantic_index=None, pdf_dir=None, db_path=None):
    """Migrate/reconcile local JSON chunks into SQLite documents without deleting JSONs.

    Existing ``failed`` or ``processing`` rows for documents NOT in ``chunks`` are preserved
    so failure states remain visible across refreshes.
    """
    init_db(db_path)
    chunks = chunks or []
    grouped = {}
    for c in chunks:
        src = c.get("source")
        if not src:
            continue
        entry = grouped.setdefault(
            src,
            {"pages": set(), "count": 0, "file_hash": None, "chunk_ids": set()},
        )
        entry["pages"].add(c.get("page"))
        entry["count"] += 1
        entry["chunk_ids"].add(c.get("chunk_id"))
        if c.get("file_hash"):
            entry["file_hash"] = c["file_hash"]

    embedded_ids = set()
    if isinstance(semantic_index, dict):
        embedded_ids = {
            r.get("chunk_id")
            for r in semantic_index.get("chunks", [])
            if r.get("chunk_id") and r.get("embedding")
        }

    existing_docs = {d["original_filename"]: d for d in list_documents_db(db_path=db_path)}

    for src, info in sorted(grouped.items()):
        existing = existing_docs.get(src)
        # Preserve an explicit failed status if same hash failed cloud indexing,
        # unless embeddings exist and existing status wasn't failed.
        if existing and existing.get("indexing_status") in ("failed", "bm25_only") and existing.get("chunk_count") == info["count"]:
            continue

        all_embedded = bool(info["chunk_ids"]) and info["chunk_ids"].issubset(embedded_ids)
        status = "ready" if (all_embedded or not semantic_index) else "bm25_only"
        if existing and existing.get("indexing_status") == "ready":
            status = "ready"

        storage_ref = None
        if pdf_dir is not None and (Path(pdf_dir) / src).exists():
            storage_ref = str(Path("data") / "pdfs" / src)
        elif existing:
            storage_ref = existing.get("storage_ref")
        else:
            storage_ref = f"migrated:{src}"

        upsert_document(
            src,
            file_hash=info["file_hash"] or (existing.get("file_hash") if existing else None),
            storage_ref=storage_ref,
            page_count=len(info["pages"]),
            chunk_count=info["count"],
            indexing_status=status,
            error_reason=None,
            db_path=db_path,
        )

    return list_documents_db(db_path=db_path)


# ---------------------------------------------------------------------------
# Conversations & messages CRUD
# ---------------------------------------------------------------------------

def save_conversation_message(
    conversation_id,
    role,
    content,
    *,
    title=None,
    scope_type="all_documents",
    document_id=None,
    document_name=None,
    sources=None,
    note=None,
    db_path=None,
):
    """Ensure conversation exists, append a message, and return message_id."""
    init_db(db_path)
    now = utc_now_iso()
    with _connect(db_path) as conn:
        conv = conn.execute(
            "SELECT * FROM conversations WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()
        if conv is None:
            resolved_title = (title or content or "New chat").strip().splitlines()[0][:64] or "New chat"
            conn.execute(
                """
                INSERT INTO conversations (
                    conversation_id, title, scope_type, document_id, document_name,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    resolved_title,
                    scope_type,
                    document_id,
                    document_name,
                    now,
                    now,
                ),
            )
        else:
            conn.execute(
                """
                UPDATE conversations
                SET scope_type = ?, document_id = ?, document_name = ?, updated_at = ?
                WHERE conversation_id = ?
                """,
                (scope_type, document_id, document_name, now, conversation_id),
            )

        max_seq_row = conn.execute(
            "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM messages WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()
        next_seq = int(max_seq_row["max_seq"]) + 1
        message_id = str(uuid.uuid4())
        sources_json = json.dumps(sources, ensure_ascii=False) if sources else None
        conn.execute(
            """
            INSERT INTO messages (
                message_id, conversation_id, seq, role, content,
                sources_json, note, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                message_id,
                conversation_id,
                next_seq,
                role,
                content,
                sources_json,
                note,
                now,
            ),
        )
    return message_id


def update_conversation_scope(
    conversation_id,
    *,
    scope_type,
    document_id=None,
    document_name=None,
    db_path=None,
):
    """Update an existing conversation's document scope if it exists."""
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            """
            UPDATE conversations
            SET scope_type = ?, document_id = ?, document_name = ?, updated_at = ?
            WHERE conversation_id = ?
            """,
            (scope_type, document_id, document_name, utc_now_iso(), conversation_id),
        )


def get_conversation(conversation_id, db_path=None):
    """Return a conversation dict with ordered ``messages`` list, or None."""
    init_db(db_path)
    with _connect(db_path) as conn:
        conv = conn.execute(
            "SELECT * FROM conversations WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()
        if conv is None:
            return None
        msg_rows = conn.execute(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY seq ASC, created_at ASC",
            (conversation_id,),
        ).fetchall()

    messages = []
    for row in msg_rows:
        sources = None
        if row["sources_json"]:
            try:
                sources = json.loads(row["sources_json"])
            except json.JSONDecodeError:
                sources = None
        messages.append({
            "message_id": row["message_id"],
            "role": row["role"],
            "content": row["content"],
            "sources": sources,
            "note": row["note"],
            "created_at": row["created_at"],
        })

    result = dict(conv)
    result["messages"] = messages
    return result


def list_conversations_db(db_path=None):
    """Return all saved conversations ordered newest first, with message counts."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT c.*, COUNT(m.message_id) AS message_count
            FROM conversations c
            LEFT JOIN messages m ON m.conversation_id = c.conversation_id
            GROUP BY c.conversation_id
            ORDER BY c.updated_at DESC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def delete_conversation_db(conversation_id, db_path=None):
    """Delete a conversation and its messages."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM conversations WHERE conversation_id = ?",
            (conversation_id,),
        )
        active = conn.execute(
            "SELECT value FROM app_state WHERE key = 'active_conversation_id'"
        ).fetchone()
        if active is not None and active["value"] == conversation_id:
            conn.execute("DELETE FROM app_state WHERE key = 'active_conversation_id'")
    return cur.rowcount > 0
