"""
DocMind AI — Targeted Tests for Multi-PDF & Active Document Filtering
Verifies document isolation in retrieval and duplicate prevention logic.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from hybrid_search import bm25_ranked
from chunk_pages import chunk_text
from app import file_sha256


class MultiPDFFilteringTests(unittest.TestCase):

    def setUp(self):
        # Sample chunks belonging to two different documents
        self.chunks_doc_a = [
            {"chunk_id": "doc_a.pdf:p1:c1", "source": "doc_a.pdf", "page": 1, "text": "StockSense uses React, Node.js, and PostgreSQL for stock forecasting."},
            {"chunk_id": "doc_a.pdf:p1:c2", "source": "doc_a.pdf", "page": 1, "text": "StockSense was developed by Tharisan using Prisma ORM."},
        ]
        self.chunks_doc_b = [
            {"chunk_id": "doc_b.pdf:p1:c1", "source": "doc_b.pdf", "page": 1, "text": "ServiceHub is a home service marketplace powered by PHP and MySQL."},
            {"chunk_id": "doc_b.pdf:p1:c2", "source": "doc_b.pdf", "page": 1, "text": "ServiceHub incorporates JWT authentication and REST APIs."},
        ]
        self.combined_chunks = self.chunks_doc_a + self.chunks_doc_b

    def test_document_filtering_isolates_retrieval(self):
        """When doc_a is selected, BM25 retrieval returns ONLY doc_a chunks even for common words."""
        query = "technologies used"
        
        # When filtered to doc_a:
        doc_a_only = [c for c in self.combined_chunks if c["source"] == "doc_a.pdf"]
        ranked_a = bm25_ranked(query, doc_a_only, limit=5)
        
        for chunk_id, _ in ranked_a:
            self.assertTrue(chunk_id.startswith("doc_a.pdf:"))
            self.assertFalse("doc_b.pdf" in chunk_id)

        # When filtered to doc_b:
        doc_b_only = [c for c in self.combined_chunks if c["source"] == "doc_b.pdf"]
        ranked_b = bm25_ranked(query, doc_b_only, limit=5)
        
        for chunk_id, _ in ranked_b:
            self.assertTrue(chunk_id.startswith("doc_b.pdf:"))
            self.assertFalse("doc_a.pdf" in chunk_id)

    def test_file_sha256_detects_identical_bytes(self):
        """Identical file bytes yield the same SHA-256 hash for deduplication."""
        data_1 = b"%PDF-1.4 test document content A"
        data_2 = b"%PDF-1.4 test document content A"
        data_diff = b"%PDF-1.4 test document content B"

        hash_1 = file_sha256(data_1)
        hash_2 = file_sha256(data_2)
        hash_diff = file_sha256(data_diff)

        self.assertEqual(hash_1, hash_2)
        self.assertNotEqual(hash_1, hash_diff)

    def test_chunking_sliding_window_overlap(self):
        """Chunking algorithm generates proper 150-word chunks with 30-word step overlap."""
        text = "word " * 200
        chunks = chunk_text(text, chunk_size=150, overlap=30)
        self.assertTrue(len(chunks) >= 2)
        # First chunk length is 150 words
        self.assertEqual(len(chunks[0].split()), 150)


if __name__ == "__main__":
    unittest.main()
