
import json
import math
import os
import sys
import uuid

from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

from semantic_search import get_embedding, MODEL, DIMENSIONS

from env_config import load_local_env, running_under_test
from http_retry import urlopen_with_retry

# CLI entry points read .env just like the Streamlit app. Imported by the app
# (after it has already loaded .env) and by tests (where this is skipped so a
# test can simulate missing credentials).
if not running_under_test():
    load_local_env()


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

INDEX_FILE = Path(os.getenv("DOCMIND_INDEX_FILE") or (ROOT / "data" / "processed" / "semantic_index.json"))
CHUNKS_FILE = Path(os.getenv("DOCMIND_CHUNKS_FILE") or (ROOT / "data" / "processed" / "chunks.json"))

COLLECTION = os.getenv(
    "QDRANT_COLLECTION",
    "docmind_chunks_768_v1"
)


def get_collection():
    """Return the active Qdrant collection name, honoring dynamic env overrides."""
    return (os.getenv("QDRANT_COLLECTION") or COLLECTION).strip()


# ==========================================
# 2. QDRANT REST API REQUEST
# ==========================================

def qdrant_request(method, path, body=None, allow_404=False):

    base_url = os.getenv("QDRANT_URL", "").rstrip("/")
    api_key = os.getenv("QDRANT_API_KEY")

    if not base_url or not api_key:
        raise RuntimeError(
            "Set QDRANT_URL and QDRANT_API_KEY first"
        )

    if not base_url.startswith("https://"):
        raise ValueError(
            "Use an HTTPS Qdrant Cloud endpoint"
        )

    headers = {
        "Content-Type": "application/json",
        "api-key": api_key
    }

    data = None

    if body is not None:
        data = json.dumps(
            body,
            allow_nan=False
        ).encode("utf-8")

    request = Request(
        base_url + path,
        data=data,
        headers=headers,
        method=method
    )

    try:
        with urlopen_with_retry(
            request,
            timeout=60,
            max_retries=2,
            retry_url_errors=1,
            open_fn=urlopen,
        ) as response:
            return json.load(response)

    except HTTPError as error:

        if error.code == 404 and allow_404:
            return None

        details = error.read().decode("utf-8", errors="replace").strip()
        suffix = f": {details[:250]}" if details else ""
        raise RuntimeError(
            f"Qdrant HTTP error: {error.code}{suffix}"
        ) from error

    except URLError as error:
        raise RuntimeError(
            f"Qdrant connection failed: {error.reason}"
        ) from error


# ==========================================
# 3. CREATE OR VERIFY COLLECTION
# ==========================================

def ensure_source_payload_index(collection=None, existing_info=None):
    """Ensure the ``source`` keyword payload index exists for server-side filtering."""
    target_collection = collection or get_collection()
    if existing_info is None:
        existing_info = qdrant_request(
            "GET",
            f"/collections/{target_collection}",
            allow_404=True,
        )

    payload_schema = (existing_info or {}).get("result", {}).get("payload_schema") or {}
    if "source" in payload_schema:
        return False

    qdrant_request(
        "PUT",
        f"/collections/{target_collection}/index?wait=true",
        {
            "field_name": "source",
            "field_schema": "keyword",
        },
    )
    return True


def ensure_collection():
    target_collection = get_collection()
    path = f"/collections/{target_collection}"

    existing = qdrant_request(
        "GET",
        path,
        allow_404=True
    )

    if existing is None:

        qdrant_request(
            "PUT",
            path,
            {
                "vectors": {
                    "size": DIMENSIONS,
                    "distance": "Cosine"
                }
            }
        )

        ensure_source_payload_index(target_collection, existing_info={})
        print("Collection created:", target_collection)
        return

    vectors = existing["result"]["config"]["params"]["vectors"]

    if (
        vectors.get("size") != DIMENSIONS
        or vectors.get("distance", "").lower() != "cosine"
    ):
        raise ValueError(
            "Existing collection has incompatible vector settings"
        )

    ensure_source_payload_index(target_collection, existing_info=existing)
    print("Collection already exists:", target_collection)


# ==========================================
# 3b. DELETE POINTS FOR ONE DOCUMENT
# ==========================================

def _source_filter(source):
    return {"must": [{"key": "source", "match": {"value": source}}]}


def delete_source(source):
    """Delete every point whose payload source equals ``source``.

    Only the given document's points are removed — the collection is never
    dropped. Callers must confirm the document was removed locally first.
    """
    if not source:
        raise ValueError("source is required")

    target_collection = get_collection()
    return qdrant_request(
        "POST",
        f"/collections/{target_collection}/points/delete?wait=true",
        {"filter": _source_filter(source)},
    )


def prune_source_except(source, keep_chunk_ids):
    """Delete stale points for ``source`` that are not in ``keep_chunk_ids``.

    Used when a different PDF reuses an existing filename: new points are
    uploaded first, then any leftover points from the older version are
    removed. Point IDs are deterministic UUID5 values.
    """
    if not source:
        raise ValueError("source is required")

    body = {"filter": _source_filter(source)}

    keep = [
        str(uuid.uuid5(uuid.NAMESPACE_URL, "docmind:" + chunk_id))
        for chunk_id in keep_chunk_ids
    ]

    if keep:
        body["filter"]["must_not"] = [{"has_id": keep}]

    target_collection = get_collection()
    return qdrant_request(
        "POST",
        f"/collections/{target_collection}/points/delete?wait=true",
        body,
    )


# ==========================================
# 4. LOAD AND VALIDATE EMBEDDINGS
# ==========================================

def load_embeddings():

    if not INDEX_FILE.exists() or not CHUNKS_FILE.exists():
        raise FileNotFoundError(
            "Build chunks.json and semantic_index.json first"
        )

    index = json.loads(
        INDEX_FILE.read_text(encoding="utf-8")
    )

    chunks = json.loads(
        CHUNKS_FILE.read_text(encoding="utf-8")
    )

    if (
        index["model"] != MODEL
        or index["dimensions"] != DIMENSIONS
    ):
        raise ValueError(
            "Embedding model mismatch"
        )

    records = index["chunks"]

    current = {
        item["chunk_id"]: item
        for item in chunks
    }

    if (
        not records
        or len(current) != len(chunks)
        or len(records) != len(chunks)
    ):
        raise ValueError(
            "Invalid or duplicate chunk data"
        )

    seen = set()

    for item in records:

        chunk_id = item["chunk_id"]

        if chunk_id in seen or chunk_id not in current:
            raise ValueError(
                "Duplicate or missing chunk ID"
            )

        seen.add(chunk_id)

        original = current[chunk_id]

        for field in ("text", "source", "page"):

            if item[field] != original[field]:
                raise ValueError(
                    "Stale embeddings. Rebuild semantic index."
                )

        vector = item["embedding"]

        if (
            len(vector) != DIMENSIONS
            or not all(
                isinstance(v, (int, float))
                and math.isfinite(v)
                for v in vector
            )
        ):
            raise ValueError(
                "Invalid embedding vector"
            )

    return records


# ==========================================
# 5. UPLOAD EMBEDDINGS TO QDRANT
# ==========================================

def upload_embeddings():

    records = load_embeddings()

    ensure_collection()

    points = []

    for item in records:

        point_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                "docmind:" + item["chunk_id"]
            )
        )

        points.append({
            "id": point_id,
            "vector": item["embedding"],
            "payload": {
                "chunk_id": item["chunk_id"],
                "source": item["source"],
                "page": item["page"],
                "text": item["text"]
            }
        })

    batch_size = 20
    target_collection = get_collection()

    for start in range(0, len(points), batch_size):

        batch = points[start:start + batch_size]

        qdrant_request(
            "PUT",
            f"/collections/{target_collection}/points?wait=true",
            {"points": batch}
        )

        print(
            f"Uploaded {min(start + batch_size, len(points))}"
            f"/{len(points)} points"
        )

    print("Upload completed.")


# ==========================================
# 6. VECTOR SIMILARITY SEARCH
# ==========================================

def search_ranked(question, chunks, limit=10, source=None):

    if limit < 1:
        raise ValueError(
            "limit must be positive"
        )

    # Convert question to embedding
    question_vector = get_embedding(
        question,
        "RETRIEVAL_QUERY"
    )

    query_body = {
        "query": question_vector,
        "limit": limit,
        "with_payload": True
    }

    # Restrict Qdrant search to the selected document, or to the active local sources
    # so unrelated points in the same collection never cause false stale-chunk errors.
    if source:
        query_body["filter"] = _source_filter(source)
    else:
        sources_in_chunks = sorted({c["source"] for c in chunks if c.get("source")})
        if len(sources_in_chunks) == 1:
            query_body["filter"] = _source_filter(sources_in_chunks[0])
        elif len(sources_in_chunks) > 1:
            query_body["filter"] = {
                "must": [
                    {
                        "key": "source",
                        "match": {"any": sources_in_chunks},
                    }
                ]
            }

    # Search stored vectors in Qdrant
    target_collection = get_collection()
    response = qdrant_request(
        "POST",
        f"/collections/{target_collection}/points/query",
        query_body
    )

    # Handle possible empty response
    if response is None:
        raise RuntimeError(
            "Qdrant returned no response"
        )

    points = response.get("result", {}).get("points")

    if points is None:
        raise RuntimeError(
            "Qdrant response does not contain search points"
        )

    current = {
        item["chunk_id"]: item
        for item in chunks
    }

    results = []

    for point in points:

        payload = point.get("payload") or {}

        chunk_id = payload.get("chunk_id")

        original = current.get(chunk_id)

        if original is None or any(
            payload.get(field) != original.get(field)
            for field in ("text", "source", "page")
        ):
            raise ValueError(
                "Qdrant contains stale or unrelated chunks. "
                "Use a fresh collection and re-upload."
            )

        results.append(
            (chunk_id, point["score"])
        )

    return results


# ==========================================
# 7. COMMAND-LINE INTERFACE
# ==========================================

def main():

    if len(sys.argv) < 2:

        print(
            "Usage: python src/qdrant_store.py upload"
        )

        print(
            'Or: python src/qdrant_store.py search "question"'
        )

        return

    command = sys.argv[1]

    # Upload embeddings
    if command == "upload":

        upload_embeddings()

    # Perform similarity search
    elif command == "search":

        question = " ".join(
            sys.argv[2:]
        ).strip()

        if not question:
            print("Provide a search question")
            return

        chunks = json.loads(
            CHUNKS_FILE.read_text(
                encoding="utf-8"
            )
        )

        results = search_ranked(
            question,
            chunks,
            limit=3
        )

        by_id = {
            c["chunk_id"]: c
            for c in chunks
        }

        for rank, (chunk_id, score) in enumerate(
            results,
            start=1
        ):

            chunk = by_id[chunk_id]

            print(
                f"\n#{rank} | Score: {score:.4f}"
            )

            print(
                f"Source: {chunk['source']}"
            )

            print(
                f"Page: {chunk['page']}"
            )

            # Show full chunk for debugging
            print(chunk["text"])

    else:
        print(
            "Unknown command:",
            command
        )


if __name__ == "__main__":
    main()
