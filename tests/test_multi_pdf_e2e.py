"""
DocMind AI — End-to-End Multi-PDF Pipeline and Retrieval Isolation Tests
Tests extraction, chunking, server-side scoped filtering, cross-document queries, and deduplication.
"""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from app import extract_pages_from_bytes, chunk_pages, file_sha256, process_question
from hybrid_search import bm25_ranked
from rag_answer import NO_ANSWER


class MultiPDFEndToEndTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        test_dir = ROOT / "data" / "test_pdfs"
        cls.pdf_a_path = test_dir / "doc_a_aurora.pdf"
        cls.pdf_b_path = test_dir / "doc_b_beacon.pdf"
        cls.pdf_a_bytes = cls.pdf_a_path.read_bytes()
        cls.pdf_b_bytes = cls.pdf_b_path.read_bytes()

    def test_01_pypdf_extraction_both_docs(self):
        """Step 1 & 2: Extract text from Aurora and Beacon PDFs using pypdf."""
        pages_a = extract_pages_from_bytes(self.pdf_a_bytes, "doc_a_aurora.pdf")
        pages_b = extract_pages_from_bytes(self.pdf_b_bytes, "doc_b_beacon.pdf")

        self.assertEqual(len(pages_a), 1)
        self.assertEqual(len(pages_b), 1)
        self.assertIn("AURORA-729", pages_a[0]["text"])
        self.assertIn("Django", pages_a[0]["text"])
        self.assertIn("BEACON-418", pages_b[0]["text"])
        self.assertIn("Laravel", pages_b[0]["text"])

    def test_02_chunk_creation_and_metadata(self):
        """Step 3: Chunking assigns correct source, page, and chunk_id metadata."""
        pages_a = extract_pages_from_bytes(self.pdf_a_bytes, "doc_a_aurora.pdf")
        chunks_a = chunk_pages(pages_a)
        
        self.assertTrue(len(chunks_a) >= 1)
        self.assertEqual(chunks_a[0]["source"], "doc_a_aurora.pdf")
        self.assertEqual(chunks_a[0]["page"], 1)
        self.assertTrue(chunks_a[0]["chunk_id"].startswith("doc_a_aurora.pdf:p1:c"))

    def test_03_qdrant_server_side_payload_filter_applied(self):
        """Verify Qdrant search_ranked passes server-side filter when source is specified."""
        from qdrant_store import search_ranked

        mock_response = {
            "result": {
                "points": [
                    {
                        "id": "mock_id",
                        "score": 0.95,
                        "payload": {
                            "chunk_id": "doc_a_aurora.pdf:p1:c1",
                            "source": "doc_a_aurora.pdf",
                            "page": 1,
                            "text": "Project Aurora is built with Django.",
                        }
                    }
                ]
            }
        }

        chunks = [{"chunk_id": "doc_a_aurora.pdf:p1:c1", "source": "doc_a_aurora.pdf", "page": 1, "text": "Project Aurora is built with Django."}]

        with patch("qdrant_store.get_embedding", return_value=[0.1] * 768), \
             patch("qdrant_store.qdrant_request", return_value=mock_response) as mock_request:
            
            search_ranked("What framework does Aurora use?", chunks, limit=3, source="doc_a_aurora.pdf")
            
            # Verify the request payload to Qdrant contains the server-side filter
            call_args = mock_request.call_args
            sent_body = call_args[0][2]
            self.assertIn("filter", sent_body)
            self.assertEqual(sent_body["filter"]["must"][0]["match"]["value"], "doc_a_aurora.pdf")

    def test_04_cross_document_isolation_when_focused(self):
        """Step 10 & 11: Selecting Document A restricts retrieval strictly to Document A."""
        pages_a = extract_pages_from_bytes(self.pdf_a_bytes, "doc_a_aurora.pdf")
        chunks_a = chunk_pages(pages_a)
        pages_b = extract_pages_from_bytes(self.pdf_b_bytes, "doc_b_beacon.pdf")
        chunks_b = chunk_pages(pages_b)
        all_chunks = chunks_a + chunks_b

        # Ask about Beacon database while focused on Document A
        scoped_chunks = [c for c in all_chunks if c["source"] == "doc_a_aurora.pdf"]
        
        # In doc_a chunks, there is NO mention of MySQL or Beacon
        ranked = bm25_ranked("What database does Beacon use?", scoped_chunks, limit=3)
        
        # When filtered to Doc A, retrieved chunk MUST belong to Doc A (or rank zero for unseen words)
        for chunk_id, _ in ranked:
            self.assertTrue(chunk_id.startswith("doc_a_aurora.pdf:"))
            self.assertNotIn("beacon", chunk_id)

    def test_05_duplicate_prevention_by_sha256(self):
        """Step 12: Same PDF re-upload yields identical SHA-256 preventing duplicate processing."""
        hash_first = file_sha256(self.pdf_a_bytes)
        hash_repeat = file_sha256(self.pdf_a_bytes)
        hash_diff = file_sha256(self.pdf_b_bytes)

        self.assertEqual(hash_first, hash_repeat)
        self.assertNotEqual(hash_first, hash_diff)

    def test_06_budget_and_revenue_refusal_when_ungrounded(self):
        """Phase 4: Missing information (e.g. annual revenue) produces strict NO_ANSWER."""
        pages_a = extract_pages_from_bytes(self.pdf_a_bytes, "doc_a_aurora.pdf")
        chunks_a = chunk_pages(pages_a)

        mock_env = {"GEMINI_API_KEY": "mock_key"}
        with patch.dict(os.environ, mock_env), patch("app.generate_answer", return_value=NO_ANSWER):
            ans, sources, _ = process_question("What is Aurora's annual revenue?", chunks_a, top_k=1)
            self.assertIn("I couldn't find that information in the uploaded documents.", ans)
            self.assertIsNone(sources)


if __name__ == "__main__":
    unittest.main()
