"""Regression tests: retrieval degradation must be visible, never silent."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import app
from app import process_question


CHUNKS = [{
    "chunk_id": "doc.pdf:p1:c1",
    "source": "doc.pdf",
    "page": 1,
    "text": "StockSense uses React, Node.js and PostgreSQL for forecasting.",
}]


class RetrievalFallbackTests(unittest.TestCase):

    def test_successful_hybrid_has_no_note(self):
        with patch.object(app, "check_credentials", return_value=[]), \
             patch.object(app, "hybrid_qdrant_ranked", return_value=[("doc.pdf:p1:c1", 0.9)]), \
             patch.object(app, "generate_answer", return_value="Grounded answer."):
            answer, sources, note = process_question("React", CHUNKS, top_k=1)

        self.assertEqual(answer, "Grounded answer.")
        self.assertIsNotNone(sources)
        self.assertIsNone(note)

    def test_semantic_failure_falls_back_and_reports_keyword_mode(self):
        with patch.object(app, "check_credentials", return_value=[]), \
             patch.object(app, "hybrid_qdrant_ranked", side_effect=RuntimeError("qdrant down")), \
             patch.object(app, "generate_answer", return_value="Grounded answer."):
            answer, sources, note = process_question("React", CHUNKS, top_k=1)

        self.assertEqual(answer, "Grounded answer.")
        self.assertIsNotNone(sources)
        self.assertIn("keyword (BM25)", note)
        self.assertIn("RuntimeError", note)
        self.assertIn("qdrant down", note)

    def test_missing_credentials_report_keyword_only_mode(self):
        with patch.object(app, "check_credentials", return_value=["GEMINI_API_KEY"]), \
             patch.object(app, "hybrid_qdrant_ranked") as hybrid, \
             patch.object(app, "generate_answer", return_value="Grounded answer."):
            answer, sources, note = process_question("React", CHUNKS, top_k=1)

        hybrid.assert_not_called()
        self.assertIsNotNone(sources)
        self.assertIn("Keyword-only", note)
        self.assertIn("GEMINI_API_KEY", note)

    def test_no_chunks_returns_no_note(self):
        answer, sources, note = process_question("React", [], top_k=1)

        self.assertIsNone(sources)
        self.assertIsNone(note)
        self.assertIn("couldn't find", answer.lower())


if __name__ == "__main__":
    unittest.main()
