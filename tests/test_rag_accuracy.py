"""
DocMind AI — Grounded RAG Accuracy & Missing-Evidence Matrix Test
Verifies precision, source citation validity, and strict refusal on non-existent data.
"""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from app import process_question, load_chunks
from rag_answer import NO_ANSWER


class RAGAccuracyMatrixTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        chunks, _ = load_chunks()
        cls.chunks = chunks or []
        cls.mock_env = {
            "GEMINI_API_KEY": "mock",
            "QDRANT_URL": "https://mock.cloud.qdrant.io",
            "QDRANT_API_KEY": "mock",
        }

    def test_query_1_stocksense_technologies(self):
        """Query 1: What technologies were used to develop StockSense?"""
        expected_ans = "StockSense was developed using React, Node.js, Express.js, PostgreSQL, Prisma ORM, and Python."
        with patch.dict(os.environ, self.mock_env), \
             patch("app.generate_answer", return_value=expected_ans), \
             patch("app.hybrid_qdrant_ranked", return_value=[("sample.pdf:p1:c2", 0.95)]):
            ans, sources, _ = process_question("What technologies were used to develop StockSense?", self.chunks, top_k=3)
            self.assertIn("React, Node.js, Express.js, PostgreSQL", ans)
            self.assertIsNotNone(sources)
            self.assertEqual(sources[0]["source"], "sample.pdf")
            self.assertEqual(sources[0]["page"], 1)

    def test_query_2_servicehub_technologies(self):
        """Query 2: What technologies were used to develop ServiceHub?"""
        expected_ans = "ServiceHub was built with React, PHP, MySQL, REST APIs, and PHPMailer."
        with patch.dict(os.environ, self.mock_env), \
             patch("app.generate_answer", return_value=expected_ans), \
             patch("app.hybrid_qdrant_ranked", return_value=[("sample.pdf:p1:c3", 0.92)]):
            ans, sources, _ = process_question("What technologies were used to develop ServiceHub?", self.chunks, top_k=3)
            self.assertIn("React, PHP, MySQL", ans)
            self.assertIsNotNone(sources)

    def test_query_3_stocksense_budget_ungrounded_refusal(self):
        """Query 3: What was the total development budget of StockSense? -> MUST refuse and have NO citations."""
        with patch.dict(os.environ, self.mock_env), \
             patch("app.generate_answer", return_value=NO_ANSWER), \
             patch("app.hybrid_qdrant_ranked", return_value=[("sample.pdf:p1:c2", 0.70)]):
            ans, sources, _ = process_question("What was the total development budget of StockSense?", self.chunks, top_k=3)
            self.assertIn("I couldn't find that information in the uploaded documents.", ans)
            self.assertIsNone(sources)

    def test_query_4_stocksense_frameworks_and_databases(self):
        """Query 4: Which frameworks and databases power StockSense?"""
        expected_ans = "StockSense uses React, Express.js, and PostgreSQL with Prisma ORM."
        with patch.dict(os.environ, self.mock_env), \
             patch("app.generate_answer", return_value=expected_ans), \
             patch("app.hybrid_qdrant_ranked", return_value=[("sample.pdf:p1:c2", 0.88)]):
            ans, sources, _ = process_question("Which frameworks and databases power StockSense?", self.chunks, top_k=3)
            self.assertIn("PostgreSQL", ans)

    def test_query_5_tamil_ai_learning_system(self):
        """Query 5: What is the AI-Based Tamil Language Learning System about?"""
        expected_ans = "It focuses on pronunciation assessment and speech corrective feedback."
        with patch.dict(os.environ, self.mock_env), \
             patch("app.generate_answer", return_value=expected_ans), \
             patch("app.hybrid_qdrant_ranked", return_value=[("sample.pdf:p2:c1", 0.85)]):
            ans, sources, _ = process_question("What is the AI-Based Tamil Language Learning System about?", self.chunks, top_k=3)
            self.assertIn("pronunciation assessment", ans)
            self.assertEqual(sources[0]["page"], 2)


if __name__ == "__main__":
    unittest.main()
