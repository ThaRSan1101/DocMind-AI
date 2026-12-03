"""
DocMind AI — Benchmark Retrieval Evaluation Script
Computes Recall@1, Recall@3, and MRR (Mean Reciprocal Rank) across BM25, Semantic, and Hybrid RRF.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from pypdf import PdfReader

from chunk_pages import chunk_text
from env_config import load_local_env
from hybrid_search import bm25_ranked, rrf_fuse, semantic_ranked, hybrid_ranked
from semantic_search import get_embedding
from vector_math import cosine_similarity

CHUNKS_FILE = ROOT / "data" / "processed" / "chunks.json"
TEST_PDFS_DIR = ROOT / "data" / "test_pdfs"

# Ground-truth evaluation set: (query, relevant_chunk_ids)
EVAL_SET = [
    ("What technologies were used to develop StockSense?", ["sample.pdf:p1:c2"]),
    ("What technologies were used to develop ServiceHub?", ["sample.pdf:p1:c3"]),
    ("Which frameworks and databases power StockSense?", ["sample.pdf:p1:c2"]),
    ("What is the AI-Based Tamil Language Learning System about?", ["sample.pdf:p2:c1"]),
    ("Which machine learning models were explored for demand forecasting?", ["sample.pdf:p1:c2"]),
]

TEST_PDFS_EVAL_SET = [
    ("What container orchestration and networking stack does Nimbus Cloud use?", ["eval_nimbus_cloud.pdf:p1:c1"]),
    ("How often are metrics scraped and where are distributed traces stored in Nimbus?", ["eval_nimbus_cloud.pdf:p1:c2"]),
    ("How does Nimbus handle workload identity and secret sealing?", ["eval_nimbus_cloud.pdf:p2:c1"]),
    ("What are the RTO and RPO disaster recovery targets for Nimbus Cloud?", ["eval_nimbus_cloud.pdf:p2:c2"]),
    ("What monthly uptime SLA does Nimbus enterprise tier guarantee?", ["eval_nimbus_cloud.pdf:p3:c1"]),
    ("Who responds to critical outages in Nimbus and how quickly are postmortems shared?", ["eval_nimbus_cloud.pdf:p3:c2"]),
    ("Which streaming broker and schema registry does Solaris use?", ["eval_solaris_analytics.pdf:p1:c1"]),
    ("Which columnar database and file format store Solaris analytical data?", ["eval_solaris_analytics.pdf:p1:c2"]),
    ("Which ML models were used for Solaris demand prediction vs experimental prototypes?", ["eval_solaris_analytics.pdf:p2:c1"]),
    ("How does Solaris detect feature drift and retrain underperforming models?", ["eval_solaris_analytics.pdf:p2:c2"]),
    ("How are user identities anonymized and expired in Solaris storage?", ["eval_solaris_analytics.pdf:p3:c1"]),
    ("What dashboard response time target and backpressure protection does Solaris provide?", ["eval_solaris_analytics.pdf:p3:c2"]),
    ("What web framework and caching auth stack power Project Aurora?", ["doc_a_aurora.pdf:p1:c1"]),
    ("Which message queue and database are used by Project Beacon?", ["doc_b_beacon.pdf:p1:c1"]),
]


def load_test_pdf_chunks():
    """Extract and chunk non-sensitive test PDFs in memory without touching production data."""
    chunks = []
    for pdf_path in sorted(TEST_PDFS_DIR.glob("*.pdf")):
        reader = PdfReader(pdf_path)
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            for idx, text_chunk in enumerate(chunk_text(text), start=1):
                chunks.append({
                    "chunk_id": f"{pdf_path.name}:p{page_num}:c{idx}",
                    "source": pdf_path.name,
                    "page": page_num,
                    "chunk_index": idx,
                    "text": text_chunk,
                    "word_count": len(text_chunk.split()),
                })
    return chunks


def evaluate_retriever(name, retriever_fn, chunks, eval_set):
    recall_1 = 0
    recall_3 = 0
    mrr_sum = 0.0
    total = len(eval_set)
    t0 = time.perf_counter()

    for query, relevant_ids in eval_set:
        ranked = retriever_fn(query, chunks, limit=5)
        ranked_ids = [item[0] for item in ranked]

        # Recall@1
        if any(rid in ranked_ids[:1] for rid in relevant_ids):
            recall_1 += 1

        # Recall@3
        if any(rid in ranked_ids[:3] for rid in relevant_ids):
            recall_3 += 1

        # MRR
        rr = 0.0
        for rank, rid in enumerate(ranked_ids, start=1):
            if rid in relevant_ids:
                rr = 1.0 / rank
                break
        mrr_sum += rr

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "retriever": name,
        "queries": total,
        "recall@1": round(recall_1 / total, 4),
        "recall@3": round(recall_3 / total, 4),
        "mrr": round(mrr_sum / total, 4),
        "avg_latency_ms": round(elapsed_ms / total, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="DocMind AI Retrieval Evaluation")
    parser.add_argument(
        "--dataset",
        choices=["sample", "test_pdfs"],
        default="sample",
        help="Evaluate on sample.pdf (default) or non-sensitive data/test_pdfs.",
    )
    args = parser.parse_args()

    # Load .env so `python src/evaluate_retrieval.py` can reach Gemini/Qdrant
    # without the caller exporting variables in the shell first.
    load_local_env()

    if args.dataset == "test_pdfs":
        chunks = load_test_pdf_chunks()
        eval_set = TEST_PDFS_EVAL_SET
        metrics = [
            evaluate_retriever(
                "BM25 (Keyword)",
                lambda q, c, limit: bm25_ranked(q, c, limit=limit),
                chunks,
                eval_set,
            )
        ]
        if os.getenv("GEMINI_API_KEY"):
            doc_vectors = {
                c["chunk_id"]: get_embedding(c["text"], "RETRIEVAL_DOCUMENT")
                for c in chunks
            }
            query_vectors = {
                q: get_embedding(q, "RETRIEVAL_QUERY")
                for q, _ in eval_set
            }

            def mem_semantic(q, c, limit):
                qv = query_vectors[q]
                scored = [
                    (item["chunk_id"], cosine_similarity(qv, doc_vectors[item["chunk_id"]]))
                    for item in c
                ]
                return sorted(scored, key=lambda x: x[1], reverse=True)[:limit]

            def mem_hybrid(q, c, limit):
                kw = bm25_ranked(q, c, limit=10)
                sem = mem_semantic(q, c, limit=10)
                return rrf_fuse(kw, sem, k=60)[:limit]

            metrics.append(evaluate_retriever("Semantic (Dense, Live Embed)", mem_semantic, chunks, eval_set))
            metrics.append(evaluate_retriever("Hybrid RRF (BM25+Dense)", mem_hybrid, chunks, eval_set))
        else:
            metrics.append({"retriever": "Semantic / Hybrid", "note": "GEMINI_API_KEY not configured."})

        print(json.dumps({"dataset": "test_pdfs", "chunks": len(chunks), "metrics": metrics}, indent=2))
        return

    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))

    # 1. BM25 (Keyword - works offline without credentials)
    bm25_metrics = evaluate_retriever("BM25 (Keyword)", lambda q, c, limit: bm25_ranked(q, c, limit=limit), chunks, EVAL_SET)

    metrics = [bm25_metrics]

    # 2 & 3. Semantic & Hybrid RRF (Requires active GEMINI_API_KEY)
    if os.getenv("GEMINI_API_KEY"):
        try:
            semantic_metrics = evaluate_retriever("Semantic (Dense)", lambda q, c, limit: semantic_ranked(q, c, limit=limit), chunks, EVAL_SET)
            hybrid_metrics = evaluate_retriever("Hybrid RRF (BM25+Dense)", lambda q, c, limit: hybrid_ranked(q, c, limit=limit), chunks, EVAL_SET)
            metrics.extend([semantic_metrics, hybrid_metrics])
        except Exception as e:
            metrics.append({"retriever": "Semantic / Hybrid", "note": f"Offline mode: {e}"})
    else:
        metrics.append({"retriever": "Semantic / Hybrid", "note": "GEMINI_API_KEY not configured in shell. Evaluated BM25 benchmark."})

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
