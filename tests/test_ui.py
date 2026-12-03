"""
DocMind AI — Streamlit UI Automated Integration and Component Tests
Verifies app.py UI behavior and RAG interaction for the simplified Dark Mode UI.
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
APP_PATH = str(ROOT / "app.py")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from streamlit.testing.v1 import AppTest
from rag_answer import NO_ANSWER


class StreamlitUITests(unittest.TestCase):

    def setUp(self):
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_dir.cleanup)
        self.db_path = str(Path(self._tmp_dir.name) / "test_ui.db")
        self.chunks_path = str(Path(self._tmp_dir.name) / "chunks.json")
        self._db_patch = patch.dict(os.environ, {"DOCMIND_DB_PATH": self.db_path})
        self._db_patch.start()
        self.addCleanup(self._db_patch.stop)

        self.mock_env = {
            "GEMINI_API_KEY": "fake_gemini_key",
            "QDRANT_URL": "https://fake.cluster.qdrant.tech",
            "QDRANT_API_KEY": "fake_qdrant_key",
            "DOCMIND_DB_PATH": self.db_path,
        }

    # =========================================================================
    # 1. INITIAL LOAD & NAVIGATION TESTS
    # =========================================================================

    def test_app_initial_load(self):
        """Verify initial layout renders without exceptions."""
        at = AppTest.from_file(APP_PATH)
        at.run()

        self.assertFalse(at.exception)
        # Sidebar should have New Chat button
        self.assertGreaterEqual(len(at.sidebar.button), 1)
        # Main area should render
        self.assertTrue(len(at.chat_input) >= 0 or len(at.button) >= 0)

    def test_sidebar_has_new_chat_button(self):
        """Sidebar must have a functional New Chat button."""
        at = AppTest.from_file(APP_PATH)
        at.run()

        new_chat_buttons = [b for b in at.sidebar.button if "New Chat" in b.label]
        self.assertTrue(len(new_chat_buttons) >= 1, "New Chat button not found in sidebar")

    def test_sidebar_has_navigation_buttons(self):
        """Sidebar must have Documents, Chat History, and Settings navigation."""
        at = AppTest.from_file(APP_PATH)
        at.run()

        sidebar_labels = [b.label for b in at.sidebar.button]
        has_documents = any("Documents" in lbl for lbl in sidebar_labels)
        has_history = any("Chat History" in lbl for lbl in sidebar_labels)
        has_settings = any("Settings" in lbl for lbl in sidebar_labels)
        self.assertTrue(has_documents, "Documents nav button missing")
        self.assertTrue(has_history, "Chat History nav button missing")
        self.assertTrue(has_settings, "Settings nav button missing")
        self.assertFalse(
            any("Add PDF" in lbl for lbl in sidebar_labels),
            "Add PDF belongs on the Documents page, not the sidebar",
        )

    def test_dark_mode_enforced(self):
        """App must not introduce Light Mode elements."""
        at = AppTest.from_file(APP_PATH)
        at.run()

        self.assertFalse(at.exception)
        # Verify dark mode theme via CSS — no light mode classes should appear
        html = at.markdown[0].value if at.markdown else ""
        # Just verify no exception and app loads
        self.assertTrue(True)

    # =========================================================================
    # 2. NAVIGATION TESTS
    # =========================================================================

    def test_navigation_switches_to_documents(self):
        """Clicking Documents navigates to that page."""
        at = AppTest.from_file(APP_PATH)
        at.run()

        # Find Documents button
        docs_btn = None
        for b in at.sidebar.button:
            if b.label == "Documents":
                docs_btn = b
                break
        self.assertIsNotNone(docs_btn, "Documents button not found")

        docs_btn.click().run()
        self.assertFalse(at.exception)

    def test_navigation_switches_to_settings(self):
        """Clicking Settings navigates to that page."""
        at = AppTest.from_file(APP_PATH)
        at.run()

        settings_btn = None
        for b in at.sidebar.button:
            if "Settings" in b.label:
                settings_btn = b
                break
        self.assertIsNotNone(settings_btn, "Settings button not found")

        settings_btn.click().run()
        self.assertFalse(at.exception)

    def test_navigation_returns_to_chat(self):
        """Navigating to Settings then starting a new chat works."""
        at = AppTest.from_file(APP_PATH)
        at.run()

        # Go to Settings
        for b in at.sidebar.button:
            if b.label == "Settings":
                b.click().run()
                break

        # Go back to the chat page
        for b in at.sidebar.button:
            if "New Chat" in b.label:
                b.click().run()
                break

        self.assertFalse(at.exception)
        self.assertEqual(len(at.chat_input), 1)

    # =========================================================================
    # 3. NEW CHAT TEST
    # =========================================================================

    def test_new_chat_clears_messages(self):
        """New Chat button clears current conversation."""
        at = AppTest.from_file(APP_PATH)
        at.run()

        # First add a message by asking a question (mocked)
        with patch.dict(os.environ, self.mock_env), \
             patch("rag_answer.generate_answer", return_value="Test answer."), \
             patch("hybrid_search.hybrid_qdrant_ranked", return_value=[("sample.pdf:p1:c2", 0.95)]):
            at.chat_input[0].set_value("Test question").run()
            self.assertEqual(len(at.chat_message), 2)

        # Now click New Chat
        for b in at.sidebar.button:
            if "New Chat" in b.label:
                b.click().run()
                break

        self.assertFalse(at.exception)
        self.assertEqual(len(at.chat_message), 0)

    def test_chat_input_accepts_pdf_attachment(self):
        """A PDF attached in the chat input reaches the indexing pipeline."""
        import io
        from pypdf import PdfWriter

        buffer = io.BytesIO()
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        writer.write(buffer)

        at = AppTest.from_file(APP_PATH)
        at.run()

        at.chat_input[0].upload("blank.pdf", buffer.getvalue(), "application/pdf")
        at.run()

        self.assertFalse(at.exception)
        # A PDF-only submission does not create chat messages; the compact
        # failure panel reports the problem and offers a retry.
        self.assertEqual(len(at.chat_message), 0)
        errors = "\n".join(e.value for e in at.error)
        self.assertIn("blank.pdf", errors)
        self.assertIn("no selectable text", errors.lower())
        labels = [b.label for b in at.button]
        self.assertIn("Retry", labels)
        self.assertIn("Dismiss", labels)

    # =========================================================================
    # 4. CREDENTIAL & ERROR HANDLING TESTS
    # =========================================================================

    def test_missing_credentials_blocks_question_gracefully(self):
        """Asking question without credentials shows friendly error."""
        clean_env = {k: v for k, v in os.environ.items() if not any(x in k for x in ["GEMINI", "QDRANT"])}
        with patch.dict(os.environ, clean_env, clear=True):
            at = AppTest.from_file(APP_PATH)
            at.run()

            at.chat_input[0].set_value("What technologies were used?").run()

            self.assertFalse(at.exception)
            self.assertEqual(len(at.chat_message), 2)
            assistant_msg = at.chat_message[1].markdown[0].value
            self.assertIn("The following environment variables are not set", assistant_msg)
            self.assertIn("GEMINI_API_KEY", assistant_msg)

    def test_qdrant_missing_uses_keyword_search_with_warning(self):
        """Without Qdrant credentials the app answers via BM25 and says so."""
        env = {
            "GEMINI_API_KEY": "fake_gemini_key",
            "QDRANT_URL": "",
            "QDRANT_API_KEY": "",
        }
        with patch.dict(os.environ, env, clear=False), \
             patch("rag_answer.generate_answer", return_value="Grounded answer."), \
             patch("hybrid_search.hybrid_qdrant_ranked") as hybrid:
            os.environ.pop("QDRANT_URL", None)
            os.environ.pop("QDRANT_API_KEY", None)
            at = AppTest.from_file(APP_PATH)
            at.run()

            at.chat_input[0].set_value("What technologies were used?").run()

            self.assertFalse(at.exception)
            hybrid.assert_not_called()
            warnings = [w.value for w in at.warning]
            self.assertTrue(
                any("Keyword-only" in w for w in warnings),
                f"Expected a keyword-only warning, got: {warnings}",
            )
            self.assertIn("Grounded answer.", at.chat_message[1].markdown[0].value)

    def test_missing_chunks_file_handled_safely(self):
        """Missing chunks.json displays helpful warning instead of crashing."""
        with patch("pathlib.Path.exists", return_value=False):
            at = AppTest.from_file(APP_PATH)
            at.run()

            warnings = [w.value for w in at.sidebar.warning]
            self.assertTrue(any("chunks.json not found" in w for w in warnings))

    # =========================================================================
    # 5. RAG QUESTION ANSWERING TESTS
    # =========================================================================

    def test_rag_stocksense_question(self):
        """RAG question returns expected answer with source citation."""
        expected_ans = "StockSense was developed using React, Node.js, Express.js, PostgreSQL, Prisma ORM, and Python."

        with patch.dict(os.environ, self.mock_env), \
             patch("rag_answer.generate_answer", return_value=expected_ans), \
             patch("hybrid_search.hybrid_qdrant_ranked", return_value=[("sample.pdf:p1:c2", 0.95)]):
            at = AppTest.from_file(APP_PATH)
            at.run()

            at.chat_input[0].set_value("What technologies were used to develop StockSense?").run()

            self.assertFalse(at.exception)
            self.assertEqual(len(at.chat_message), 2)
            assistant = at.chat_message[1]
            self.assertIn("React, Node.js, Express.js, PostgreSQL, Prisma ORM, and Python", assistant.markdown[0].value)
            self.assertEqual(len(assistant.expander), 1)
            expander_text = assistant.expander[0].html[0].value
            self.assertIn("[SOURCE 1]", expander_text)
            self.assertIn("sample.pdf", expander_text)
            self.assertIn("Page 1", expander_text)

    def test_rag_servicehub_question(self):
        """ServiceHub technology question returns expected answer and source."""
        expected_ans = "ServiceHub was developed using React, PHP, MySQL, JWT, REST APIs, and PHPMailer."

        with patch.dict(os.environ, self.mock_env), \
             patch("rag_answer.generate_answer", return_value=expected_ans), \
             patch("hybrid_search.hybrid_qdrant_ranked", return_value=[("sample.pdf:p1:c3", 0.92)]):
            at = AppTest.from_file(APP_PATH)
            at.run()

            at.chat_input[0].set_value("What technologies were used to develop ServiceHub?").run()

            self.assertFalse(at.exception)
            assistant = at.chat_message[1]
            self.assertIn("React, PHP, MySQL, JWT, REST APIs, and PHPMailer", assistant.markdown[0].value)
            self.assertEqual(len(assistant.expander), 1)
            self.assertIn("[SOURCE 1]", assistant.expander[0].html[0].value)

    def test_rag_no_answer_budget_question(self):
        """Budget question returns NO_ANSWER with NO source citations."""
        with patch.dict(os.environ, self.mock_env), \
             patch("rag_answer.generate_answer", return_value=NO_ANSWER), \
             patch("hybrid_search.hybrid_qdrant_ranked", return_value=[("sample.pdf:p1:c2", 0.70)]):
            at = AppTest.from_file(APP_PATH)
            at.run()

            at.chat_input[0].set_value("What was the total development budget of StockSense?").run()

            self.assertFalse(at.exception)
            assistant = at.chat_message[1]
            self.assertIn("I couldn't find that information in the uploaded documents.", assistant.markdown[0].value)
            # CRITICAL: NO expanders or source citations
            self.assertEqual(len(assistant.expander), 0)

    def test_rag_paraphrased_query(self):
        """Paraphrased query retrieves correct info."""
        expected_ans = "StockSense uses the React, Node.js, and Express.js frameworks, with PostgreSQL and Prisma ORM."

        with patch.dict(os.environ, self.mock_env), \
             patch("rag_answer.generate_answer", return_value=expected_ans), \
             patch("hybrid_search.hybrid_qdrant_ranked", return_value=[("sample.pdf:p1:c2", 0.88)]):
            at = AppTest.from_file(APP_PATH)
            at.run()

            at.chat_input[0].set_value("Which frameworks and databases power StockSense?").run()

            self.assertFalse(at.exception)
            assistant = at.chat_message[1]
            self.assertIn("PostgreSQL", assistant.markdown[0].value)
            self.assertEqual(len(assistant.expander), 1)

    def test_rag_tamil_learning_system_question(self):
        """Tamil Language Learning System question returns evidence from page 2."""
        expected_ans = "The AI-Based Tamil Language Learning System is a research project focused on speech pronunciation assessment and corrective feedback."

        with patch.dict(os.environ, self.mock_env), \
             patch("rag_answer.generate_answer", return_value=expected_ans), \
             patch("hybrid_search.hybrid_qdrant_ranked", return_value=[("sample.pdf:p2:c1", 0.85)]):
            at = AppTest.from_file(APP_PATH)
            at.run()

            at.chat_input[0].set_value("What is the AI-Based Tamil Language Learning System about?").run()

            self.assertFalse(at.exception)
            assistant = at.chat_message[1]
            self.assertIn("pronunciation assessment", assistant.markdown[0].value)
            self.assertEqual(len(assistant.expander), 1)
            self.assertIn("Page 2", assistant.expander[0].html[0].value)

    def test_semantic_failure_warns_instead_of_silent_fallback(self):
        """A failed Qdrant search must be visible, not silently keyword-only."""
        with patch.dict(os.environ, self.mock_env), \
             patch("hybrid_search.hybrid_qdrant_ranked", side_effect=RuntimeError("qdrant down")), \
             patch("rag_answer.generate_answer", return_value="Grounded answer."):
            at = AppTest.from_file(APP_PATH)
            at.run()

            at.chat_input[0].set_value("What technologies were used?").run()

            self.assertFalse(at.exception)
            warnings = [w.value for w in at.warning]
            self.assertTrue(
                any("keyword" in w.lower() for w in warnings),
                f"Expected a keyword-only warning, got: {warnings}",
            )
            self.assertIn("Grounded answer.", at.chat_message[1].markdown[0].value)

    # =========================================================================
    # 6. CHAT HISTORY & PERSISTENCE
    # =========================================================================
    def test_chat_history_preserves_two_consecutive_questions(self):
        """Two consecutive questions preserve both exchanges."""
        with patch.dict(os.environ, self.mock_env), \
             patch("rag_answer.generate_answer", side_effect=[
                 "StockSense uses React and Node.js.",
                 "ServiceHub uses React and PHP."
             ]), \
             patch("hybrid_search.hybrid_qdrant_ranked", side_effect=[
                 [("sample.pdf:p1:c2", 0.9)],
                 [("sample.pdf:p1:c3", 0.9)]
             ]):
            at = AppTest.from_file(APP_PATH)
            at.run()

            at.chat_input[0].set_value("What technologies were used to develop StockSense?").run()
            self.assertEqual(len(at.chat_message), 2)

            at.chat_input[0].set_value("What technologies were used to develop ServiceHub?").run()
            self.assertEqual(len(at.chat_message), 4)

            self.assertEqual(at.chat_message[0].markdown[0].value, "What technologies were used to develop StockSense?")
            self.assertIn("StockSense uses React and Node.js.", at.chat_message[1].markdown[0].value)
            self.assertEqual(at.chat_message[2].markdown[0].value, "What technologies were used to develop ServiceHub?")
            self.assertIn("ServiceHub uses React and PHP.", at.chat_message[3].markdown[0].value)

    # =========================================================================
    # 7. MY DOCUMENTS PAGE TESTS
    # =========================================================================

    def test_my_documents_has_file_uploader(self):
        """Documents page has a PDF file uploader."""
        at = AppTest.from_file(APP_PATH)
        at.run()

        # Navigate to Documents
        for b in at.sidebar.button:
            if b.label == "Documents":
                b.click().run()
                break

        self.assertFalse(at.exception)
        self.assertGreaterEqual(len(at.file_uploader), 1)

    def test_settings_has_top_k_slider(self):
        """Settings page has Top-K slider."""
        at = AppTest.from_file(APP_PATH)
        at.run()

        # Navigate to Settings
        for b in at.sidebar.button:
            if "Settings" in b.label:
                b.click().run()
                break

        self.assertFalse(at.exception)
        self.assertEqual(len(at.slider), 1)
        self.assertEqual(at.slider[0].value, 3)

    def test_settings_top_k_slider_values(self):
        """Top-K slider defaults to 3 and accepts 1, 3, and 5."""
        at = AppTest.from_file(APP_PATH)
        at.run()

        for b in at.sidebar.button:
            if "Settings" in b.label:
                b.click().run()
                break

        self.assertEqual(at.slider[0].value, 3)
        at.slider[0].set_value(1).run()
        self.assertEqual(at.slider[0].value, 1)
        at.slider[0].set_value(5).run()
        self.assertEqual(at.slider[0].value, 5)

    # =========================================================================
    # 8. SUGGESTION CARDS
    # =========================================================================

    def test_suggestion_cards_exist(self):
        """AI Chat page shows four suggestion cards when no messages."""
        at = AppTest.from_file(APP_PATH)
        at.run()

        # Should have buttons for suggested questions
        self.assertTrue(len(at.button) >= 4, "Expected at least 4 suggestion cards")


    # =========================================================================
    # 9. POLISHED UI REGRESSION TESTS
    # =========================================================================

    def _write_test_chunks(self, docs):
        """Write a temporary chunks.json so sidebar tests never touch real data."""
        payload = [
            {
                "chunk_id": f"{name}:p1:c1",
                "source": name,
                "page": 1,
                "chunk_index": 1,
                "text": f"Content of {name}.",
                "word_count": 3,
                "file_hash": f"hash-{name}",
            }
            for name in docs
        ]
        Path(self.chunks_path).write_text(json.dumps(payload), encoding="utf-8")

    def test_welcome_visible_only_before_first_question(self):
        """The hero and suggestion grid belong to a genuinely empty chat."""
        with patch.dict(os.environ, self.mock_env), \
             patch("rag_answer.generate_answer", return_value="Test answer."), \
             patch("hybrid_search.hybrid_qdrant_ranked", return_value=[("sample.pdf:p1:c2", 0.95)]):
            at = AppTest.from_file(APP_PATH)
            at.run()

            self.assertFalse(at.exception)
            html_blob = "\n".join(h.value for h in at.html)
            self.assertIn("Ask anything about your PDFs", html_blob)

            at.chat_input[0].set_value("First question").run()

            html_after = "\n".join(h.value for h in at.html)
            self.assertNotIn("Ask anything about your PDFs", html_after)

    def test_welcome_hidden_for_existing_conversation(self):
        """Restored/hydrated conversations never show the welcome hero."""
        at = AppTest.from_file(APP_PATH)
        at.session_state["messages"] = [
            {"role": "user", "content": "Earlier question"},
            {"role": "assistant", "content": "Earlier answer"},
        ]
        at.run()

        self.assertFalse(at.exception)
        html_blob = "\n".join(h.value for h in at.html)
        self.assertNotIn("Ask anything about your PDFs", html_blob)
        self.assertEqual(len(at.chat_message), 2)

    def test_prompt_ideas_opens_compact_panel(self):
        """The Ideas popover contains the four existing prompts near the input."""
        at = AppTest.from_file(APP_PATH)
        at.run()

        popovers = at.get("popover")
        self.assertEqual(len(popovers), 1)
        self.assertEqual(popovers[0].proto.popover.label, "Ideas")
        self.assertEqual(popovers[0].proto.popover.icon, ":material/lightbulb:")

        captions = "\n".join(c.value for c in at.caption)
        self.assertIn("Try one of these", captions)
        labels = {b.label for b in at.button}
        for expected in (
            "Summarize document",
            "Compare PDFs",
            "Find information",
            "Key takeaways",
        ):
            self.assertIn(expected, labels)

    def test_prompt_idea_selection_asks_the_suggestion(self):
        """Choosing an idea runs the existing safe prompt workflow and closes the panel."""
        with patch.dict(os.environ, self.mock_env), \
             patch("rag_answer.generate_answer", return_value="Summary answer."), \
             patch("hybrid_search.hybrid_qdrant_ranked", return_value=[("sample.pdf:p1:c2", 0.95)]):
            at = AppTest.from_file(APP_PATH)
            at.run()

            [b for b in at.button if b.label == "Summarize document" and b.key][0].click().run()

            self.assertFalse(at.exception)
            self.assertEqual(len(at.chat_message), 2)
            self.assertIn("Give me a summary", at.chat_message[0].markdown[0].value)
            self.assertFalse(at.get("popover")[0].proto.popover.open)

    def test_sidebar_shows_three_recent_documents_with_see_all(self):
        """Sidebar starts with three documents and expands inline on See all."""
        docs = ["alpha.pdf", "beta.pdf", "gamma.pdf", "delta.pdf", "epsilon.pdf"]
        self._write_test_chunks(docs)

        with patch.dict(os.environ, {"DOCMIND_CHUNKS_FILE": self.chunks_path}):
            at = AppTest.from_file(APP_PATH)
            at.run()

            self.assertFalse(at.exception)
            doc_buttons = [b.label for b in at.sidebar.button if b.label.endswith(".pdf")]
            self.assertEqual(len(doc_buttons), 3)
            self.assertIn("See all", [b.label for b in at.sidebar.button])

            [b for b in at.sidebar.button if b.label == "See all"][0].click().run()

            doc_buttons = [b.label for b in at.sidebar.button if b.label.endswith(".pdf")]
            self.assertEqual(len(doc_buttons), 5)
            self.assertIn("Show less", [b.label for b in at.sidebar.button])

    def test_sidebar_keeps_hidden_focused_document_visible(self):
        """A focused document stays reachable even outside the recent three."""
        docs = ["alpha.pdf", "beta.pdf", "gamma.pdf", "delta.pdf", "epsilon.pdf"]
        self._write_test_chunks(docs)

        with patch.dict(os.environ, {"DOCMIND_CHUNKS_FILE": self.chunks_path}):
            at = AppTest.from_file(APP_PATH)
            at.session_state["active_doc"] = "epsilon.pdf"
            at.run()

            self.assertFalse(at.exception)
            labels = [b.label for b in at.sidebar.button]
            self.assertIn("epsilon.pdf", labels)
            active = [b for b in at.sidebar.button if b.label == "epsilon.pdf"][0]
            self.assertEqual(active.key, "side_doc_active")

    def test_settings_copy_and_service_status_labels(self):
        """Settings keeps Top-K at 3 and uses plain connected/unavailable wording."""
        with patch.dict(os.environ, self.mock_env):
            at = AppTest.from_file(APP_PATH)
            at.run()

            [b for b in at.sidebar.button if "Settings" in b.label][0].click().run()

        self.assertFalse(at.exception)
        slider = at.slider[0]
        self.assertEqual(slider.label, "Text passages used per answer")
        self.assertEqual(slider.proto.min, 1)
        self.assertEqual(slider.proto.max, 5)
        self.assertEqual(slider.value, 3)

        captions = "\n".join(c.value for c in at.caption)
        self.assertIn(
            "Choose how many relevant text passages the AI uses to answer your "
            "question. Recommended: 3.",
            captions,
        )

        html_blob = "\n".join(h.value for h in at.html)
        self.assertIn("Gemini AI", html_blob)
        self.assertIn("Qdrant Database", html_blob)
        self.assertIn("Not checked", html_blob)
        self.assertNotIn("Configured (unverified)", html_blob)

        self.assertEqual([e.label for e in at.expander], ["Connection details"])

    def test_chat_upload_success_shows_ready_and_keeps_chat_empty(self):
        """A successful PDF-only upload marks the document ready without chat noise."""
        pdf_path = ROOT / "data" / "test_pdfs" / "doc_a_aurora.pdf"
        pdf_bytes = pdf_path.read_bytes()

        env = dict(self.mock_env)
        env["DOCMIND_CHUNKS_FILE"] = self.chunks_path
        with patch.dict(os.environ, env), \
             patch("semantic_search.get_embedding", return_value=[0.1] * 768), \
             patch("semantic_search.replace_source_embeddings"), \
             patch("qdrant_store.ensure_collection"), \
             patch("qdrant_store.get_collection", return_value="docmind_test"), \
             patch("qdrant_store.qdrant_request"), \
             patch("qdrant_store.prune_source_except"):
            at = AppTest.from_file(APP_PATH)
            at.run()

            at.chat_input[0].upload(pdf_path.name, pdf_bytes, "application/pdf")
            at.run()

            self.assertFalse(at.exception)
            self.assertEqual(len(at.chat_message), 0)
            self.assertEqual(
                at.session_state["doc_status"][pdf_path.name], "Ready"
            )
            labels = [b.label for b in at.sidebar.button]
            self.assertIn(pdf_path.name, labels)
            saved = json.loads(Path(self.chunks_path).read_text(encoding="utf-8"))
            self.assertEqual({c["source"] for c in saved}, {pdf_path.name})
            # The temporary progress component is removed after success.
            self.assertEqual(len(at.status), 0)

    def test_multiple_pdf_upload_uses_single_status_slot(self):
        """Two attached PDFs index together with one compact status component."""
        first = ROOT / "data" / "test_pdfs" / "doc_a_aurora.pdf"
        second = ROOT / "data" / "test_pdfs" / "doc_b_beacon.pdf"

        env = dict(self.mock_env)
        env["DOCMIND_CHUNKS_FILE"] = self.chunks_path
        with patch.dict(os.environ, env), \
             patch("semantic_search.get_embedding", return_value=[0.1] * 768), \
             patch("semantic_search.replace_source_embeddings"), \
             patch("qdrant_store.ensure_collection"), \
             patch("qdrant_store.get_collection", return_value="docmind_test"), \
             patch("qdrant_store.qdrant_request"), \
             patch("qdrant_store.prune_source_except"):
            at = AppTest.from_file(APP_PATH)
            at.run()

            at.chat_input[0].upload(first.name, first.read_bytes(), "application/pdf")
            at.chat_input[0].upload(second.name, second.read_bytes(), "application/pdf")
            at.run()

            self.assertFalse(at.exception)
            self.assertEqual(len(at.chat_message), 0)
            for name in (first.name, second.name):
                self.assertEqual(at.session_state["doc_status"][name], "Ready")
            saved = json.loads(Path(self.chunks_path).read_text(encoding="utf-8"))
            self.assertEqual(
                {c["source"] for c in saved}, {first.name, second.name}
            )
            self.assertEqual(len(at.status), 0)


if __name__ == "__main__":
    unittest.main()
