"""Regression tests for Gemini/Qdrant error handling, retries, chunking, and UI health."""

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parent.parent
APP_PATH = str(ROOT / "app.py")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from streamlit.testing.v1 import AppTest

import app
import chunk_pages
import hybrid_search
import qdrant_store
import rag_answer
import semantic_search


def make_http_error(url, code, body_dict, headers=None):
    raw = json.dumps(body_dict).encode("utf-8")
    return HTTPError(url, code, "HTTP Error", headers or {}, io.BytesIO(raw))


def make_json_response(payload):
    resp = MagicMock()
    resp.__enter__ = MagicMock(return_value=resp)
    resp.__exit__ = MagicMock(return_value=False)
    resp.read.return_value = json.dumps(payload).encode("utf-8")
    return resp


class GeminiResilienceTests(unittest.TestCase):

    def test_generate_answer_403_does_not_retry_or_fallback(self):
        err = make_http_error(
            "https://example.test",
            403,
            {"error": {"code": 403, "message": "Permission denied", "status": "PERMISSION_DENIED"}},
        )
        with patch.dict(os.environ, {"GEMINI_API_KEY": "k", "GEMINI_GENERATION_MODEL": "gemini-3.5-flash-lite"}), \
             patch("rag_answer.urlopen", side_effect=err) as mock_open:
            with self.assertRaises(RuntimeError) as ctx:
                rag_answer.generate_answer("Hi?", "ctx")

        self.assertEqual(mock_open.call_count, 1)
        self.assertIn("403", str(ctx.exception))

    def test_generate_answer_404_falls_back_to_working_model(self):
        err_404 = make_http_error(
            "https://example.test",
            404,
            {"error": {"code": 404, "message": "Model not found"}},
        )
        ok_resp = make_json_response({
            "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "Verified answer."}]}}]
        })
        with patch.dict(os.environ, {"GEMINI_API_KEY": "k", "GEMINI_GENERATION_MODEL": "gemini-1.5-flash"}), \
             patch("rag_answer.urlopen", side_effect=[err_404, ok_resp]) as mock_open:
            ans = rag_answer.generate_answer("Hi?", "ctx")

        self.assertEqual(ans, "Verified answer.")
        self.assertEqual(mock_open.call_count, 2)
        second_url = mock_open.call_args_list[1][0][0].full_url
        self.assertIn("gemini-3.5-flash-lite", second_url)

    def test_generate_answer_503_retries_with_retry_after_then_falls_back(self):
        # 3 attempts (1 initial + 2 retries) on primary model, then succeeds on fallback.
        errors = [
            make_http_error("https://example.test", 503, {"error": {"code": 503}}, {"Retry-After": "2"}),
            make_http_error("https://example.test", 503, {"error": {"code": 503}}),
            make_http_error("https://example.test", 503, {"error": {"code": 503}}),
        ]
        ok_resp = make_json_response({
            "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "Fallback OK"}]}}]
        })
        sleep_calls = []
        with patch.dict(os.environ, {"GEMINI_API_KEY": "k", "GEMINI_GENERATION_MODEL": "gemini-3.5-flash"}), \
             patch("http_retry.time.sleep", side_effect=lambda s: sleep_calls.append(s)), \
             patch("rag_answer.urlopen", side_effect=[*errors, ok_resp]) as mock_open:
            ans = rag_answer.generate_answer("Hi?", "ctx")

        self.assertEqual(ans, "Fallback OK")
        self.assertEqual(mock_open.call_count, 4)
        self.assertEqual(sleep_calls, [2.0, 2.0])

    def test_generate_answer_429_recovers_within_bounded_retries(self):
        err_429 = make_http_error("https://example.test", 429, {"error": {"code": 429}}, {"Retry-After": "1"})
        ok_resp = make_json_response({
            "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "Recovered"}]}}]
        })
        sleep_calls = []
        with patch.dict(os.environ, {"GEMINI_API_KEY": "k", "GEMINI_GENERATION_MODEL": "gemini-3.5-flash-lite"}), \
             patch("http_retry.time.sleep", side_effect=lambda s: sleep_calls.append(s)), \
             patch("rag_answer.urlopen", side_effect=[err_429, ok_resp]) as mock_open:
            ans = rag_answer.generate_answer("Hi?", "ctx")

        self.assertEqual(ans, "Recovered")
        self.assertEqual(mock_open.call_count, 2)
        self.assertEqual(sleep_calls, [1.0])

    def test_get_embedding_rejects_wrong_dimensions_and_retries_503(self):
        err_503 = make_http_error("https://example.test", 503, {"error": {"code": 503}})
        ok_resp = make_json_response({"embedding": {"values": [0.1] * 768}})
        with patch.dict(os.environ, {"GEMINI_API_KEY": "k"}), \
             patch("http_retry.time.sleep"), \
             patch("semantic_search.urlopen", side_effect=[err_503, ok_resp]):
            vec = semantic_search.get_embedding("hello", "RETRIEVAL_QUERY")
        self.assertEqual(len(vec), 768)

        bad_resp = make_json_response({"embedding": {"values": [0.1] * 512}})
        with patch.dict(os.environ, {"GEMINI_API_KEY": "k"}), \
             patch("semantic_search.urlopen", return_value=bad_resp):
            with self.assertRaises(ValueError):
                semantic_search.get_embedding("hello", "RETRIEVAL_QUERY")


class QdrantResilienceTests(unittest.TestCase):

    def test_qdrant_request_sends_api_key_and_exposes_error_body(self):
        err_403 = make_http_error("https://q.test/collections", 403, {"error": "forbidden"})
        with patch.dict(os.environ, {"QDRANT_URL": "https://example.cloud.qdrant.io", "QDRANT_API_KEY": "qkey"}), \
             patch("qdrant_store.urlopen", side_effect=err_403) as mock_open:
            with self.assertRaises(RuntimeError) as ctx:
                qdrant_store.qdrant_request("GET", "/collections")

        self.assertEqual(mock_open.call_count, 1)
        req = mock_open.call_args[0][0]
        self.assertEqual(req.get_header("Api-key"), "qkey")
        self.assertIn("403", str(ctx.exception))
        self.assertIn("forbidden", str(ctx.exception))

    def test_ensure_collection_creates_source_payload_index_when_missing(self):
        existing = {
            "result": {
                "config": {"params": {"vectors": {"size": 768, "distance": "Cosine"}}},
                "payload_schema": {},
            }
        }
        with patch("qdrant_store.qdrant_request", side_effect=[existing, {"status": "ok"}]) as mock_req:
            qdrant_store.ensure_collection()

        self.assertEqual(mock_req.call_count, 2)
        method, path, body = mock_req.call_args_list[1][0]
        self.assertEqual(method, "PUT")
        self.assertIn("/index", path)
        self.assertEqual(body, {"field_name": "source", "field_schema": "keyword"})

    def test_search_ranked_filters_to_active_sources_when_source_none(self):
        chunks = [
            {"chunk_id": "a.pdf:p1:c1", "source": "a.pdf", "page": 1, "text": "Aurora Django"},
            {"chunk_id": "b.pdf:p1:c1", "source": "b.pdf", "page": 1, "text": "Beacon Laravel"},
        ]
        mock_resp = {
            "result": {
                "points": [
                    {
                        "id": "1",
                        "score": 0.9,
                        "payload": {"chunk_id": "a.pdf:p1:c1", "source": "a.pdf", "page": 1, "text": "Aurora Django"},
                    }
                ]
            }
        }
        with patch("qdrant_store.get_embedding", return_value=[0.1] * 768), \
             patch("qdrant_store.qdrant_request", return_value=mock_resp) as mock_req:
            res = qdrant_store.search_ranked("Aurora", chunks, limit=3, source=None)

        self.assertEqual(res, [("a.pdf:p1:c1", 0.9)])
        sent_body = mock_req.call_args[0][2]
        self.assertEqual(
            sent_body["filter"],
            {"must": [{"key": "source", "match": {"any": ["a.pdf", "b.pdf"]}}]},
        )


class ChunkingAndBroadRetrievalTests(unittest.TestCase):

    def test_chunk_text_separates_heading_sections(self):
        sec_a = "Project Alpha Overview\n" + ("Alpha uses FastAPI and PostgreSQL. " * 14)
        sec_b = "Project Beta Overview\n" + ("Beta uses Laravel and MySQL. " * 14)
        chunks = chunk_pages.chunk_text(sec_a + "\n" + sec_b, chunk_size=150, overlap=30)

        self.assertEqual(len(chunks), 2)
        self.assertIn("Project Alpha Overview", chunks[0])
        self.assertNotIn("Project Beta Overview", chunks[0])
        self.assertIn("Project Beta Overview", chunks[1])

    def test_deduplicate_ranked_removes_near_duplicates(self):
        chunks = [
            {"chunk_id": "a:1", "source": "a.pdf", "page": 1, "text": "Aurora uses Django and PostgreSQL for analytics."},
            {"chunk_id": "a:2", "source": "a.pdf", "page": 1, "text": "Aurora uses Django and PostgreSQL for analytics."},
            {"chunk_id": "b:1", "source": "b.pdf", "page": 1, "text": "Beacon uses Laravel and MySQL for telemetry."},
        ]
        deduped = hybrid_search.deduplicate_ranked([("a:1", 0.9), ("a:2", 0.85), ("b:1", 0.8)], chunks)
        self.assertEqual([cid for cid, _ in deduped], ["a:1", "b:1"])

    def test_summary_query_gathers_both_pdfs_even_with_top_k_1_in_offline_mode(self):
        chunks = [
            {"chunk_id": "a.pdf:p1:c1", "source": "a.pdf", "page": 1, "text": "Aurora is an enterprise analytics platform built with Django."},
            {"chunk_id": "b.pdf:p1:c1", "source": "b.pdf", "page": 1, "text": "Beacon is an IoT telemetry system built with Laravel."},
        ]
        with patch.object(app, "check_credentials", return_value=["QDRANT_URL", "QDRANT_API_KEY"]), \
             patch.object(app, "generate_answer", return_value="Summary of Aurora and Beacon."):
            ans, sources, note = app.process_question(
                "Give me a summary of the key points in the uploaded documents.",
                chunks,
                top_k=1,
            )

        self.assertEqual(ans, "Summary of Aurora and Beacon.")
        self.assertIn("Keyword-only", note)
        self.assertEqual({s["source"] for s in sources}, {"a.pdf", "b.pdf"})


class UIServiceHealthAndClearChatTests(unittest.TestCase):

    def setUp(self):
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_dir.cleanup)
        self.db_path = str(Path(self._tmp_dir.name) / "test_ui_health.db")
        self._db_patch = patch.dict(os.environ, {"DOCMIND_DB_PATH": self.db_path})
        self._db_patch.start()
        self.addCleanup(self._db_patch.stop)

    def test_settings_shows_unverified_not_connected_until_live_check(self):
        mock_env = {
            "GEMINI_API_KEY": "fake_key",
            "QDRANT_URL": "https://fake.cloud.qdrant.io",
            "QDRANT_API_KEY": "fake_qkey",
        }
        with patch.dict(os.environ, mock_env):
            at = AppTest.from_file(APP_PATH)
            at.run()

            for b in at.sidebar.button:
                if "Settings" in b.label:
                    b.click().run()
                    break

            html_blob = "\n".join(h.value for h in at.html)
            # Credentials alone never look healthy: unverified services read
            # "Not checked" until a live probe succeeds.
            self.assertIn("Not checked", html_blob)
            self.assertNotIn(">Connected<", html_blob)

            with patch("semantic_search.get_embedding", return_value=[0.1] * 768), \
                 patch("rag_answer.generate_answer", return_value="OK"), \
                 patch("qdrant_store.qdrant_request", side_effect=RuntimeError("HTTP 403 forbidden")):
                at.button(key="verify_connections_btn").click().run()

            html_after = "\n".join(h.value for h in at.html)
            details_after = "\n".join(c.value for c in at.caption)
            self.assertIn("Connected", html_after)
            self.assertIn("Unavailable", html_after)
            # Technical reason lives in the optional details area, not the row.
            self.assertIn("HTTP 403 forbidden", details_after)

    def test_clear_chat_button_clears_messages(self):
        mock_env = {
            "GEMINI_API_KEY": "fake_key",
            "QDRANT_URL": "https://fake.cloud.qdrant.io",
            "QDRANT_API_KEY": "fake_qkey",
        }
        with patch.dict(os.environ, mock_env), \
             patch("rag_answer.generate_answer", return_value="Test answer."), \
             patch("hybrid_search.hybrid_qdrant_ranked", return_value=[("sample.pdf:p1:c2", 0.95)]):
            at = AppTest.from_file(APP_PATH)
            at.run()
            at.chat_input[0].set_value("Test question").run()
            self.assertEqual(len(at.chat_message), 2)

            at.button(key="clear_chat_btn").click().run()
            self.assertEqual(len(at.chat_message), 0)
            self.assertFalse(at.exception)

    def test_gemini_generation_failure_does_not_show_fake_answer(self):
        mock_env = {
            "GEMINI_API_KEY": "fake_key",
            "QDRANT_URL": "https://fake.cloud.qdrant.io",
            "QDRANT_API_KEY": "fake_qkey",
        }
        with patch.dict(os.environ, mock_env), \
             patch("hybrid_search.hybrid_qdrant_ranked", return_value=[("sample.pdf:p1:c2", 0.95)]), \
             patch("rag_answer.generate_answer", side_effect=RuntimeError("Gemini generation API error 403")):
            at = AppTest.from_file(APP_PATH)
            at.run()
            at.chat_input[0].set_value("What is StockSense?").run()

            self.assertFalse(at.exception)
            assistant = at.chat_message[1]
            self.assertIn("Service error", assistant.markdown[0].value)
            self.assertIn("403", assistant.markdown[0].value)
            self.assertEqual(len(assistant.expander), 0)


if __name__ == "__main__":
    unittest.main()
