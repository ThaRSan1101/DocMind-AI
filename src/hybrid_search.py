
import argparse
import json
import math
import re

from collections import Counter, defaultdict
from pathlib import Path

from env_config import load_local_env, running_under_test

if not running_under_test():
    load_local_env()


ROOT = Path(__file__).resolve().parent.parent

CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.json"
INDEX_PATH = ROOT / "data" / "processed" / "semantic_index.json"


# 1. Simple keyword tokenizer
def tokenize(text):
    return re.findall(r"\w+", text.casefold())


# 2. Custom BM25 ranking
def bm25_ranked(question, chunks, limit=10, k1=1.5, b=0.75):
    if not chunks:
        return []

    counts = [
        Counter(tokenize(chunk["text"]))
        for chunk in chunks
    ]

    lengths = [sum(c.values()) for c in counts]
    avg_length = sum(lengths) / len(lengths)

    if avg_length == 0:
        return []

    document_frequency = Counter()

    for count in counts:
        document_frequency.update(count.keys())

    scores = []

    for index, chunk in enumerate(chunks):
        score = 0.0

        for term in set(tokenize(question)):
            frequency = counts[index][term]

            if frequency == 0:
                continue

            df = document_frequency[term]

            idf = math.log1p(
                (len(chunks) - df + 0.5) / (df + 0.5)
            )

            length_factor = (
                1 - b + b * lengths[index] / avg_length
            )

            score += (
                idf * frequency * (k1 + 1)
                / (frequency + k1 * length_factor)
            )

        if score > 0:
            scores.append((chunk["chunk_id"], score))

    return sorted(
        scores,
        key=lambda item: item[1],
        reverse=True
    )[:limit]


# 3. Reuse our existing semantic search logic
def semantic_ranked(question, chunks, limit=10):
    from semantic_search import get_embedding, MODEL, DIMENSIONS
    from vector_math import cosine_similarity

    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            "Missing semantic_index.json. "
            "Run semantic_search.py build first."
        )

    index = json.loads(INDEX_PATH.read_text(encoding="utf-8"))

    if index["model"] != MODEL or index["dimensions"] != DIMENSIONS:
        raise ValueError(
            "Embedding model/dimensions mismatch. Rebuild index."
        )

    stored = index["chunks"]
    by_id = {item["chunk_id"]: item for item in stored}

    # Prevent searches against outdated document embeddings
    if (
        len(by_id) != len(stored)
        or len(by_id) != len(chunks)
        or any(
            item["chunk_id"] not in by_id
            or item["text"] != by_id[item["chunk_id"]]["text"]
            or item["source"] != by_id[item["chunk_id"]]["source"]
            or item["page"] != by_id[item["chunk_id"]]["page"]
            for item in chunks
        )
    ):
        raise ValueError(
            "Chunks and embeddings differ. Rebuild semantic index."
        )

    question_vector = get_embedding(
        question, "RETRIEVAL_QUERY"
    )

    results = []

    for chunk in chunks:
        stored_chunk = by_id[chunk["chunk_id"]]

        score = cosine_similarity(
            question_vector,
            stored_chunk["embedding"]
        )

        results.append((chunk["chunk_id"], score))

    return sorted(
        results,
        key=lambda item: item[1],
        reverse=True
    )[:limit]


# 4. Custom Reciprocal Rank Fusion
def rrf_fuse(*ranked_lists, k=60):
    scores = defaultdict(float)

    for ranked in ranked_lists:
        for rank, (chunk_id, _) in enumerate(ranked, start=1):
            scores[chunk_id] += 1 / (k + rank)

    return sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )


def hybrid_ranked(question, chunks, limit=10, candidate_k=10, rrf_k=60):
    candidate_k = max(limit, candidate_k)
    keyword = bm25_ranked(question, chunks, limit=candidate_k)
    semantic = semantic_ranked(question, chunks, limit=candidate_k)
    fused = rrf_fuse(keyword, semantic, k=rrf_k)
    return fused[:limit]


def hybrid_qdrant_ranked(question, chunks, limit=10, candidate_k=10, rrf_k=60, source=None):
    from qdrant_store import search_ranked

    # Auto-detect source if all chunks in the scope belong to a single document
    if source is None and chunks:
        sources_in_chunks = set(c.get("source") for c in chunks if "source" in c)
        if len(sources_in_chunks) == 1:
            source = next(iter(sources_in_chunks))

    scoped_chunks = (
        [c for c in chunks if c.get("source") == source]
        if source else chunks
    )

    candidate_k = max(limit, candidate_k)
    keyword = bm25_ranked(question, scoped_chunks, limit=candidate_k)
    qdrant = search_ranked(question, scoped_chunks, limit=candidate_k, source=source)
    fused = rrf_fuse(keyword, qdrant, k=rrf_k)
    return deduplicate_ranked(fused, scoped_chunks)[:limit]


def deduplicate_ranked(ranked_results, chunks, similarity_threshold=0.9):
    """Remove duplicate or near-duplicate chunks while preserving rank order."""
    if not ranked_results:
        return []

    by_id = {c["chunk_id"]: c for c in chunks if "chunk_id" in c}
    kept = []
    seen_texts = []
    seen_token_sets = []

    for chunk_id, score in ranked_results:
        chunk = by_id.get(chunk_id)
        if chunk is None:
            kept.append((chunk_id, score))
            continue

        norm_text = " ".join(tokenize(chunk.get("text", "")))
        if norm_text in seen_texts:
            continue

        tokens = set(norm_text.split())
        is_near_dup = False
        if tokens:
            for prev_tokens in seen_token_sets:
                union = tokens | prev_tokens
                if union and (len(tokens & prev_tokens) / len(union)) >= similarity_threshold:
                    is_near_dup = True
                    break

        if is_near_dup:
            continue

        seen_texts.append(norm_text)
        seen_token_sets.append(tokens)
        kept.append((chunk_id, score))

    return kept


_BROAD_QUERY_RE = re.compile(
    r"\b(summar(?:y|ize|ise)|overview|takeaways?|main\s+points?|key\s+points?|"
    r"compare|comparison|similarit(?:y|ies)|differences?|both\s+documents?|"
    r"all\s+documents?|across\s+(?:the\s+)?documents?|whole\s+document)\b",
    re.IGNORECASE,
)


def is_broad_query(question):
    """Return True when the query asks for a summary or cross-document comparison."""
    return bool(question and _BROAD_QUERY_RE.search(question))


def ensure_multi_doc_coverage(ranked_results, chunks, target_k, ranked_fn=None, question=""):
    """Ensure broad summary/comparison queries gather evidence across all documents in scope."""
    if not chunks or target_k < 1:
        return ranked_results or []

    by_source = defaultdict(list)
    for chunk in chunks:
        src = chunk.get("source")
        if src:
            by_source[src].append(chunk)

    if not by_source:
        return (ranked_results or [])[:target_k]

    by_id = {c["chunk_id"]: c for c in chunks if "chunk_id" in c}
    selected = []
    seen_ids = set()

    for cid, score in (ranked_results or []):
        if cid in by_id and cid not in seen_ids:
            selected.append((cid, score))
            seen_ids.add(cid)

    # Guarantee at least one chunk from every source in scope when broad query is asked.
    missing_sources = [
        src for src in sorted(by_source)
        if not any(by_id[cid].get("source") == src for cid, _ in selected if cid in by_id)
    ]

    for src in missing_sources:
        src_chunks = by_source[src]
        picked = None
        if ranked_fn and question:
            for cid, score in ranked_fn(question, src_chunks, limit=1):
                if cid not in seen_ids:
                    picked = (cid, score)
                    break
        if picked is None and src_chunks:
            picked = (src_chunks[0]["chunk_id"], 0.0)
        if picked is not None:
            selected.append(picked)
            seen_ids.add(picked[0])

    # If still fewer than target_k (e.g., BM25 returned nothing for "summarize"),
    # round-robin sample evenly across documents/pages so summaries have real evidence.
    if len(selected) < min(target_k, len(chunks)):
        ordered_sources = sorted(by_source)
        indices = {src: 0 for src in ordered_sources}
        while len(selected) < min(target_k, len(chunks)):
            added = False
            for src in ordered_sources:
                src_chunks = by_source[src]
                while indices[src] < len(src_chunks):
                    cand = src_chunks[indices[src]]
                    indices[src] += 1
                    cid = cand["chunk_id"]
                    if cid not in seen_ids:
                        selected.append((cid, 0.0))
                        seen_ids.add(cid)
                        added = True
                        break
                if len(selected) >= min(target_k, len(chunks)):
                    break
            if not added:
                break

    return deduplicate_ranked(selected, chunks)[:target_k]


# 5. Command-line application
def main():
    # CLI entry point: load .env so --mode hybrid-qdrant works without exports.
    load_local_env()

    parser = argparse.ArgumentParser(
        description="DocMind BM25 / Hybrid Retrieval"
    )

    parser.add_argument("question")
    parser.add_argument(
        "--mode",
        choices=["keyword", "hybrid", "hybrid-qdrant"],
        default="keyword"
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--candidate-k", type=int, default=10)

    args = parser.parse_args()

    if args.top_k < 1 or args.candidate_k < 1:
        parser.error("K values must be positive")

    if not CHUNKS_PATH.exists():
        parser.error("Missing chunks.json. Run chunk_pages.py.")

    chunks = json.loads(
        CHUNKS_PATH.read_text(encoding="utf-8")
    )

    by_id = {item["chunk_id"]: item for item in chunks}

    if len(by_id) != len(chunks):
        parser.error("Duplicate chunk IDs. Recreate chunks.")

    candidate_k = max(args.top_k, args.candidate_k)

    keyword = bm25_ranked(
        args.question, chunks, limit=candidate_k
    )

    if args.mode == "hybrid":
        semantic = semantic_ranked(
            args.question, chunks, limit=candidate_k
        )

        ranked = rrf_fuse(
            keyword, semantic
        )[:args.top_k]

        print(
            f"BM25 candidates: {len(keyword)} | "
            f"Semantic candidates: {len(semantic)}"
        )
    elif args.mode == "hybrid-qdrant":
        from qdrant_store import search_ranked

        semantic = search_ranked(
            args.question, chunks, limit=candidate_k
        )

        ranked = rrf_fuse(
            keyword, semantic
        )[:args.top_k]

        print(
            f"BM25 candidates: {len(keyword)} | "
            f"Qdrant candidates: {len(semantic)}"
        )
    else:
        ranked = keyword[:args.top_k]

    if not ranked:
        print("No matching chunks found")
        return

    for rank, (chunk_id, score) in enumerate(ranked, start=1):
        chunk = by_id[chunk_id]

        print(f"\n#{rank} | {args.mode.upper()} score: {score:.4f}")
        print(
            f"Source: {chunk['source']} | "
            f"Page: {chunk['page']} | "
            f"Chunk: {chunk_id}"
        )
        # Display full chunk text for inspection and debugging
        print(chunk["text"])


if __name__ == "__main__":
    main()
