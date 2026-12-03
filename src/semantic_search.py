
import json
import os
import sys
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

from vector_math import cosine_similarity
from env_config import load_local_env, running_under_test
from http_retry import urlopen_with_retry

if not running_under_test():
    load_local_env()


ROOT = Path(__file__).resolve().parent.parent

CHUNKS_FILE = Path(os.getenv("DOCMIND_CHUNKS_FILE") or (ROOT / "data" / "processed" / "chunks.json"))
INDEX_FILE = Path(os.getenv("DOCMIND_INDEX_FILE") or (ROOT / "data" / "processed" / "semantic_index.json"))

MODEL = "gemini-embedding-001"
DIMENSIONS = 768

API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/"
    f"models/{MODEL}:embedContent"
)


def get_embedding(text, task_type):
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing")

    payload = {
        "model": f"models/{MODEL}",
        "content": {
            "parts": [{"text": text}]
        },
        "taskType": task_type,
        "outputDimensionality": DIMENSIONS
    }

    request = Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key
        },
        method="POST"
    )

    try:
        with urlopen_with_retry(request, timeout=60, max_retries=2, open_fn=urlopen) as response:
            result = json.load(response)

    except HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"API error {error.code}: {details[:300]}"
        ) from error

    except URLError as error:
        raise RuntimeError(
            f"Network error: {error.reason}"
        ) from error

    vector = result["embedding"]["values"]

    if len(vector) != DIMENSIONS:
        raise ValueError("Unexpected embedding dimensions")

    return vector


# ---------------------------------------------------------------------------
# 2. LOCAL INDEX MAINTENANCE
# ---------------------------------------------------------------------------
# The app keeps three stores: chunks.json, semantic_index.json and Qdrant.
# These helpers keep the local JSON index in step with chunks.json whenever a
# document is added, replaced or deleted.

def load_index():
    """Return the parsed semantic index, or None when missing/invalid."""
    if not INDEX_FILE.exists():
        return None

    try:
        index = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None

    if not isinstance(index, dict) or not isinstance(index.get("chunks"), list):
        return None

    return index


def save_index(index):
    """Write the semantic index back to disk."""
    INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
    INDEX_FILE.write_text(
        json.dumps(index, ensure_ascii=False),
        encoding="utf-8",
    )


def _empty_index():
    return {"model": MODEL, "dimensions": DIMENSIONS, "chunks": []}


def replace_source_embeddings(source, embedded_pairs):
    """Replace every stored embedding for ``source`` with the new pairs.

    Other documents in the index are preserved. A missing index is created;
    an index built with a different model/dimensions raises instead of being
    silently overwritten (that would drop the other documents' embeddings).
    """
    index = load_index()

    if index is None:
        index = _empty_index()
    elif (
        index.get("model") != MODEL
        or index.get("dimensions") != DIMENSIONS
    ):
        raise ValueError(
            "semantic_index.json uses a different model/dimensions. "
            "Rebuild it with: python src/semantic_search.py build"
        )

    records = [
        record for record in index["chunks"]
        if record.get("source") != source
    ]

    for chunk, vector in embedded_pairs:
        if len(vector) != DIMENSIONS:
            raise ValueError("Embedding vector has the wrong dimensions")
        records.append({**chunk, "embedding": vector})

    records.sort(key=lambda record: record["chunk_id"])
    index["chunks"] = records
    save_index(index)

    return len(embedded_pairs)


def remove_source_from_index(source):
    """Drop every stored embedding for ``source``. Returns how many were removed."""
    index = load_index()

    if index is None:
        return 0

    before = len(index["chunks"])
    index["chunks"] = [
        record for record in index["chunks"]
        if record.get("source") != source
    ]
    removed = before - len(index["chunks"])

    if removed:
        save_index(index)

    return removed


def index_problems(chunks):
    """Compare chunks.json with semantic_index.json and list real problems.

    Returns an empty list when the two stores agree.
    """
    problems = []
    chunks = chunks or []
    index = load_index()

    if index is None:
        if chunks:
            problems.append("semantic_index.json is missing or invalid")
        return problems

    if (
        index.get("model") != MODEL
        or index.get("dimensions") != DIMENSIONS
    ):
        problems.append(
            "semantic_index.json was built with a different model/dimensions"
        )
        return problems

    stored = {record.get("chunk_id"): record for record in index["chunks"]}
    current = {chunk["chunk_id"]: chunk for chunk in chunks}

    missing = sorted(set(current) - set(stored))
    extra = sorted(set(stored) - set(current))
    stale = sorted(
        chunk_id
        for chunk_id in set(current) & set(stored)
        if any(
            stored[chunk_id].get(field) != current[chunk_id].get(field)
            for field in ("text", "source", "page")
        )
    )

    if missing:
        problems.append(f"{len(missing)} chunk(s) have no embedding")
    if extra:
        problems.append(f"{len(extra)} embedding(s) have no chunk")
    if stale:
        problems.append(f"{len(stale)} embedding(s) are stale")

    return problems


def build_index():
    if not CHUNKS_FILE.exists():
        print("Run chunk_pages.py first")
        return

    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))

    if not chunks:
        print("No chunks available")
        return

    records = []

    for i, chunk in enumerate(chunks, start=1):
        vector = get_embedding(
            chunk["text"],
            task_type="RETRIEVAL_DOCUMENT"
        )

        records.append({
            **chunk,
            "embedding": vector
        })

        print(f"Embedded {i}/{len(chunks)}")

    INDEX_FILE.write_text(
        json.dumps({
            "model": MODEL,
            "dimensions": DIMENSIONS,
            "chunks": records
        }, ensure_ascii=False),
        encoding="utf-8"
    )

    print("Semantic index created:", INDEX_FILE)


def search(question):
    if not INDEX_FILE.exists():
        print("Build the semantic index first")
        return

    index = json.loads(INDEX_FILE.read_text(encoding="utf-8"))

    if index["model"] != MODEL or index["dimensions"] != DIMENSIONS:
        raise ValueError("Index model or dimensions mismatch")

    question_vector = get_embedding(
        question,
        task_type="RETRIEVAL_QUERY"
    )

    results = []

    for chunk in index["chunks"]:
        score = cosine_similarity(
            question_vector,
            chunk["embedding"]
        )

        results.append((score, chunk))

    results.sort(key=lambda item: item[0], reverse=True)

    for score, chunk in results[:3]:
        print(f"\nScore: {score:.4f}")
        print(f"Source: {chunk['source']} | Page: {chunk['page']}")
        print(chunk["text"][:400])


def main():
    # CLI entry point: load .env so build/search work without shell exports.
    load_local_env()

    if len(sys.argv) < 2:
        print("Usage: python src/semantic_search.py build")
        print('Or: python src/semantic_search.py search "question"')
        print("Or: python src/semantic_search.py verify")
        return

    command = sys.argv[1]

    if command == "build":
        build_index()

    elif command == "verify":
        if not CHUNKS_FILE.exists():
            print("chunks.json not found. Run chunk_pages.py first.")
            return
        chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
        problems = index_problems(chunks)
        print(json.dumps(
            {
                "chunks": len(chunks),
                "index_records": len((load_index() or {}).get("chunks", [])),
                "problems": problems,
            },
            indent=2,
        ))

    elif command == "search":
        question = " ".join(sys.argv[2:]).strip()

        if not question:
            print("Please provide a question")
            return

        search(question)

    else:
        print("Unknown command:", command)


if __name__ == "__main__":
    main()
