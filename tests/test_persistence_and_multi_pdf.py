"""Regression tests for SQLite persistence, chat refresh/restart, multi-PDF isolation, and failure recovery."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
APP_PATH = str(ROOT / "app.py")
PDF_DIR = ROOT / "data" / "test_pdfs"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from streamlit.testing.v1 import AppTest

import app
import db
import hybrid_search
import semantic_search


class _StatusStub:
    def info(self, *args, **kwargs):
        return None

    def progress(self, *args, **kwargs):
        return self

    def empty(self):
        return None


class SQLitePersistenceTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = Path(self.tmp.name) / "docmind.db"
        db.init_db(db_path=self.db_path)

    def test_document_crud_and_stable_document_id(self):
        doc1 = db.upsert_document(
            "ProjectA.pdf",
            file_hash="hash-v1",
            page_count=2,
            chunk_count=4,
            indexing_status="ready",
            db_path=self.db_path,
        )
        doc2 = db.upsert_document(
            "ProjectA.pdf",
            file_hash="hash-v2",
            page_count=3,
            chunk_count=6,
            indexing_status="ready",
            db_path=self.db_path,
        )
        self.assertEqual(doc1["document_id"], doc2["document_id"])
        self.assertEqual(doc2["file_hash"], "hash-v2")
        self.assertEqual(doc2["chunk_count"], 6)

    def test_sync_documents_from_chunks_migrates_without_deleting_json(self):
        chunks = [
            {"chunk_id": "sample.pdf:p1:c1", "source": "sample.pdf", "page": 1, "text": "hello"},
            {"chunk_id": "sample.pdf:p2:c1", "source": "sample.pdf", "page": 2, "text": "world"},
        ]
        index = {
            "model": "gemini-embedding-001",
            "dimensions": 768,
            "chunks": [
                {"chunk_id": "sample.pdf:p1:c1", "embedding": [0.1] * 768},
                {"chunk_id": "sample.pdf:p2:c1", "embedding": [0.1] * 768},
            ],
        }
        docs = db.sync_documents_from_chunks(chunks, semantic_index=index, db_path=self.db_path)
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0]["original_filename"], "sample.pdf")
        self.assertEqual(docs[0]["page_count"], 2)
        self.assertEqual(docs[0]["chunk_count"], 2)
        self.assertEqual(docs[0]["indexing_status"], "ready")

    def test_conversations_and_messages_persist_and_delete_safely(self):
        doc = db.upsert_document("ProjectA.pdf", indexing_status="ready", db_path=self.db_path)
        db.save_conversation_message(
            "conv-1",
            "user",
            "What framework does ProjectA use?",
            scope_type="single_document",
            document_id=doc["document_id"],
            document_name="ProjectA.pdf",
            db_path=self.db_path,
        )
        db.save_conversation_message(
            "conv-1",
            "assistant",
            "ProjectA uses Django [SOURCE 1].",
            scope_type="single_document",
            document_id=doc["document_id"],
            document_name="ProjectA.pdf",
            sources=[{"reference": 1, "source": "ProjectA.pdf", "page": 1, "chunk_id": "ProjectA.pdf:p1:c1"}],
            db_path=self.db_path,
        )

        loaded = db.get_conversation("conv-1", db_path=self.db_path)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["scope_type"], "single_document")
        self.assertEqual(loaded["document_id"], doc["document_id"])
        self.assertEqual(len(loaded["messages"]), 2)
        self.assertEqual(loaded["messages"][1]["sources"][0]["source"], "ProjectA.pdf")

        # Deleting the document clears document_id without crashing the conversation.
        db.delete_document_db("ProjectA.pdf", db_path=self.db_path)
        after_del = db.get_conversation("conv-1", db_path=self.db_path)
        self.assertIsNotNone(after_del)
        self.assertIsNone(after_del["document_id"])


class MultiPDFIsolationAndFailureRecoveryTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.chunks_file = Path(self.tmp.name) / "chunks.json"
        self.index_file = Path(self.tmp.name) / "semantic_index.json"
        self.db_path = Path(self.tmp.name) / "docmind.db"

        for patcher in (
            patch.dict(os.environ, {"DOCMIND_DB_PATH": str(self.db_path)}),
            patch.object(app, "CHUNKS_FILE", self.chunks_file),
            patch.object(semantic_search, "INDEX_FILE", self.index_file),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

        db.init_db(db_path=self.db_path)

    def test_hybrid_qdrant_ranked_restricts_bm25_and_qdrant_to_source(self):
        chunks = [
            {"chunk_id": "sample.pdf:p1:c1", "source": "sample.pdf", "page": 1, "text": "StockSense uses React and PostgreSQL."},
            {"chunk_id": "aurora.pdf:p1:c1", "source": "aurora.pdf", "page": 1, "text": "Aurora uses Django and PostgreSQL."},
        ]
        mock_qdrant_resp = {
            "result": {
                "points": [
                    {
                        "id": "u1",
                        "score": 0.91,
                        "payload": {"chunk_id": "aurora.pdf:p1:c1", "source": "aurora.pdf", "page": 1, "text": "Aurora uses Django and PostgreSQL."},
                    }
                ]
            }
        }
        with patch("qdrant_store.get_embedding", return_value=[0.1] * 768), \
             patch("qdrant_store.qdrant_request", return_value=mock_qdrant_resp):
            ranked = hybrid_search.hybrid_qdrant_ranked("PostgreSQL", chunks, limit=5, source="aurora.pdf")

        self.assertEqual([cid for cid, _ in ranked], ["aurora.pdf:p1:c1"])

    def test_process_question_never_falls_back_to_sample_when_active_doc_missing(self):
        chunks = [
            {"chunk_id": "sample.pdf:p1:c1", "source": "sample.pdf", "page": 1, "text": "StockSense uses React."},
        ]
        ans, sources, _ = app.process_question("What stack is used?", chunks, top_k=3, active_doc="new_doc.pdf")
        self.assertIn("new_doc.pdf", ans)
        self.assertNotIn("React", ans)
        self.assertIsNone(sources)

    def test_failed_embedding_and_qdrant_upsert_mark_failed_and_keep_existing_docs(self):
        aurora = (PDF_DIR / "doc_a_aurora.pdf").read_bytes()
        beacon = (PDF_DIR / "doc_b_beacon.pdf").read_bytes()

        # First upload succeeds.
        with patch.object(app, "check_credentials", return_value=[]), \
             patch.object(app, "embed_chunks", side_effect=lambda c, cb=None: [(x, [0.1] * 768) for x in c]), \
             patch.object(app, "upload_to_qdrant", return_value=1), \
             patch("qdrant_store.prune_source_except"):
            _, err1 = app.run_pdf_pipeline(aurora, "aurora.pdf", _StatusStub())
        self.assertIsNone(err1)
        self.assertEqual(db.get_document_by_filename("aurora.pdf")["indexing_status"], "ready")

        # Second upload fails at embedding -> marked failed, aurora remains ready.
        with patch.object(app, "check_credentials", return_value=[]), \
             patch.object(app, "embed_chunks", side_effect=RuntimeError("Gemini 429")):
            _, err2 = app.run_pdf_pipeline(beacon, "beacon_embed_fail.pdf", _StatusStub())
        self.assertIn("Gemini 429", err2)
        self.assertEqual(db.get_document_by_filename("beacon_embed_fail.pdf")["indexing_status"], "failed")
        self.assertEqual(db.get_document_by_filename("aurora.pdf")["indexing_status"], "ready")

        # Third upload fails at Qdrant upsert -> marked failed, chunks.json still only has aurora.
        with patch.object(app, "check_credentials", return_value=[]), \
             patch.object(app, "embed_chunks", side_effect=lambda c, cb=None: [(x, [0.1] * 768) for x in c]), \
             patch.object(app, "upload_to_qdrant", side_effect=RuntimeError("Qdrant 503")):
            _, err3 = app.run_pdf_pipeline(beacon, "beacon_qdrant_fail.pdf", _StatusStub())
        self.assertIn("Qdrant 503", err3)
        self.assertEqual(db.get_document_by_filename("beacon_qdrant_fail.pdf")["indexing_status"], "failed")
        saved = json.loads(self.chunks_file.read_text(encoding="utf-8"))
        self.assertEqual({c["source"] for c in saved}, {"aurora.pdf"})


class UIChatRefreshAndRestartTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = str(Path(self.tmp.name) / "refresh_test.db")
        self.mock_env = {
            "GEMINI_API_KEY": "fake_gemini_key",
            "QDRANT_URL": "https://fake.cloud.qdrant.io",
            "QDRANT_API_KEY": "fake_qdrant_key",
            "DOCMIND_DB_PATH": self.db_path,
        }

    def test_chat_history_and_doc_scope_survive_refresh_and_restart(self):
        # Session 1: Focus on sample.pdf, ask two questions.
        with patch.dict(os.environ, self.mock_env), \
             patch("rag_answer.generate_answer", side_effect=[
                 "StockSense uses React [SOURCE 1].",
                 "ServiceHub uses PHP [SOURCE 1].",
             ]), \
             patch("hybrid_search.hybrid_qdrant_ranked", return_value=[("sample.pdf:p1:c2", 0.95)]):
            at1 = AppTest.from_file(APP_PATH)
            at1.run()

            # Focus sample.pdf from sidebar button
            doc_btns = [b for b in at1.sidebar.button if b.label == "sample.pdf"]
            self.assertTrue(doc_btns)
            doc_btns[0].click().run()

            at1.chat_input[0].set_value("Question 1 about StockSense?").run()
            at1.chat_input[0].set_value("Question 2 about ServiceHub?").run()
            self.assertEqual(len(at1.chat_message), 4)

        # Session 2 (brand-new AppTest = browser refresh / Streamlit restart)
        with patch.dict(os.environ, self.mock_env):
            at2 = AppTest.from_file(APP_PATH)
            at2.run()

            self.assertFalse(at2.exception)
            self.assertEqual(len(at2.chat_message), 4)
            self.assertIn("StockSense uses React", at2.chat_message[1].markdown[0].value)
            self.assertIn("ServiceHub uses PHP", at2.chat_message[3].markdown[0].value)
            html_blob = "\n".join(h.value for h in at2.html)
            self.assertIn("Focused on <b>sample.pdf</b>", html_blob)

            # Check Chat History page has the saved conversation and can open it
            for b in at2.sidebar.button:
                if "Chat History" in b.label:
                    b.click().run()
                    break
            history_html = "\n".join(h.value for h in at2.html)
            self.assertIn("Question 1 about StockSense?", history_html)
            self.assertIn("4 messages · sample.pdf", history_html)


if __name__ == "__main__":
    unittest.main()
