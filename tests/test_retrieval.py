
import json
import sys
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

# Find the project root directory
ROOT = Path(__file__).resolve().parent.parent

# Add src folder to Python import path
sys.path.insert(0, str(ROOT / "src"))

from hybrid_search import bm25_ranked, rrf_fuse, hybrid_qdrant_ranked
from qdrant_store import load_embeddings, search_ranked


class RetrievalTests(unittest.TestCase):

    def setUp(self):
        self.sample_chunks = [
            {
                "chunk_id": "doc:p1:c1",
                "source": "doc.pdf",
                "page": 1,
                "text": "Java inheritance allows code reuse and object polymorphism"
            },
            {
                "chunk_id": "doc:p1:c2",
                "source": "doc.pdf",
                "page": 1,
                "text": "SQL manages relational databases and relational queries"
            },
            {
                "chunk_id": "doc:p1:c3",
                "source": "doc.pdf",
                "page": 1,
                "text": "Python machine learning with PyTorch and neural networks"
            }
        ]

    def test_bm25_ranking(self):
        chunks = [
            {
                "chunk_id": "a",
                "text": "Java inheritance allows code reuse"
            },
            {
                "chunk_id": "b",
                "text": "SQL manages relational databases"
            }
        ]

        results = bm25_ranked("inheritance", chunks)

        self.assertEqual(results[0][0], "a")

    def test_no_keyword_match(self):
        chunks = [
            {
                "chunk_id": "a",
                "text": "Python basics"
            }
        ]

        results = bm25_ranked("quantum", chunks)

        self.assertEqual(results, [])

    def test_bm25_invalid_and_empty_inputs(self):
        # Empty chunk list
        self.assertEqual(bm25_ranked("python", []), [])
        # Empty question
        self.assertEqual(bm25_ranked("", self.sample_chunks), [])
        # Question with only punctuation
        self.assertEqual(bm25_ranked("??? ...", self.sample_chunks), [])

    def test_bm25_top_k_behavior(self):
        results_all = bm25_ranked("relational", self.sample_chunks, limit=10)
        self.assertEqual(len(results_all), 1)

        results_limit_1 = bm25_ranked("and", self.sample_chunks, limit=1)
        self.assertEqual(len(results_limit_1), 1)

    def test_bm25_ranking_format(self):
        results = bm25_ranked("relational databases", self.sample_chunks)
        self.assertTrue(len(results) > 0)
        for chunk_id, score in results:
            self.assertIsInstance(chunk_id, str)
            self.assertIsInstance(score, float)
            self.assertGreater(score, 0.0)

    def test_rrf_fusion(self):
        bm25 = [("a", 5.0), ("b", 3.0)]
        semantic = [("a", 0.9), ("b", 0.8)]

        results = rrf_fuse(bm25, semantic)

        self.assertEqual(results[0][0], "a")

    def test_rrf_fusion_calculations(self):
        # Calculation check: rank 1 (1/(60+1)) + rank 2 (1/(60+2))
        list1 = [("chunk_1", 10.0), ("chunk_2", 5.0)]
        list2 = [("chunk_2", 0.99), ("chunk_1", 0.50)]

        results = dict(rrf_fuse(list1, list2, k=60))

        expected_score_1 = (1.0 / 61) + (1.0 / 62)
        expected_score_2 = (1.0 / 62) + (1.0 / 61)
        self.assertAlmostEqual(results["chunk_1"], expected_score_1, places=6)
        self.assertAlmostEqual(results["chunk_2"], expected_score_2, places=6)

    def test_rrf_empty_and_disjoint_lists(self):
        list1 = [("chunk_a", 1.0)]
        list2 = []
        results = rrf_fuse(list1, list2, k=60)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0], "chunk_a")

    def test_qdrant_uuid_determinism(self):
        chunk_id = "sample.pdf:p1:c2"
        id1 = str(uuid.uuid5(uuid.NAMESPACE_URL, "docmind:" + chunk_id))
        id2 = str(uuid.uuid5(uuid.NAMESPACE_URL, "docmind:" + chunk_id))
        self.assertEqual(id1, id2)
        id_diff = str(uuid.uuid5(uuid.NAMESPACE_URL, "docmind:other_chunk"))
        self.assertNotEqual(id1, id_diff)

    def test_qdrant_load_embeddings_validates_data(self):
        # Validates real local index against real chunks
        real_chunks = json.loads((ROOT / "data" / "processed" / "chunks.json").read_text(encoding="utf-8"))
        records = load_embeddings()
        self.assertGreater(len(records), 0)
        self.assertEqual(len(records), len(real_chunks))
        for rec in records:
            self.assertIn("chunk_id", rec)
            self.assertIn("embedding", rec)
            self.assertEqual(len(rec["embedding"]), 768)

    @patch("qdrant_store.get_embedding")
    @patch("qdrant_store.qdrant_request")
    def test_qdrant_search_ranked_success(self, mock_qdrant, mock_embed):
        mock_embed.return_value = [0.1] * 768
        mock_qdrant.return_value = {
            "result": {
                "points": [
                    {
                        "id": "mock-uuid-1",
                        "score": 0.88,
                        "payload": {
                            "chunk_id": "doc:p1:c1",
                            "source": "doc.pdf",
                            "page": 1,
                            "text": "Java inheritance allows code reuse and object polymorphism"
                        }
                    }
                ]
            }
        }

        results = search_ranked("inheritance", self.sample_chunks, limit=3)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0], ("doc:p1:c1", 0.88))

    @patch("qdrant_store.get_embedding")
    @patch("qdrant_store.qdrant_request")
    def test_qdrant_search_ranked_error_handling(self, mock_qdrant, mock_embed):
        mock_embed.return_value = [0.1] * 768

        # 1. Invalid limit
        with self.assertRaises(ValueError):
            search_ranked("test", self.sample_chunks, limit=0)

        # 2. Response is None
        mock_qdrant.return_value = None
        with self.assertRaises(RuntimeError) as ctx:
            search_ranked("test", self.sample_chunks, limit=3)
        self.assertIn("Qdrant returned no response", str(ctx.exception))

        # 3. Missing points in response
        mock_qdrant.return_value = {"result": {}}
        with self.assertRaises(RuntimeError) as ctx:
            search_ranked("test", self.sample_chunks, limit=3)
        self.assertIn("contain search points", str(ctx.exception))

        # 4. Stale/mismatched payload in point
        mock_qdrant.return_value = {
            "result": {
                "points": [
                    {
                        "id": "uuid-x",
                        "score": 0.9,
                        "payload": {
                            "chunk_id": "doc:p1:c1",
                            "source": "doc.pdf",
                            "page": 1,
                            "text": "TAMPERED TEXT"
                        }
                    }
                ]
            }
        }
        with self.assertRaises(ValueError) as ctx:
            search_ranked("test", self.sample_chunks, limit=3)
        self.assertIn("stale or unrelated", str(ctx.exception))

    @patch("qdrant_store.search_ranked")
    def test_hybrid_qdrant_ranked_fusion(self, mock_search_ranked):
        mock_search_ranked.return_value = [
            ("doc:p1:c2", 0.95),
            ("doc:p1:c1", 0.70)
        ]

        # BM25 will rank doc:p1:c1 first for 'Java'
        fused = hybrid_qdrant_ranked("Java", self.sample_chunks, limit=2)
        self.assertEqual(len(fused), 2)
        # Verify chunk IDs and descending fusion scores
        self.assertGreater(fused[0][1], fused[1][1])
        chunk_ids = [cid for cid, _ in fused]
        self.assertIn("doc:p1:c1", chunk_ids)
        self.assertIn("doc:p1:c2", chunk_ids)


if __name__ == "__main__":
    unittest.main()
