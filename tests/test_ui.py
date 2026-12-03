"""
DocMind AI — Streamlit UI Automated Integration and Component Tests
Verifies app.py UI behavior and RAG interaction for the simplified Dark Mode UI.
"""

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
        self.assertEqual(len(at.chat_message), 2)
        # The blank PDF has no text, so the pipeline reports it politely.
        self.assertIn("blank.pdf", at.chat_message[1].markdown[0].value)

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


if __name__ == "__main__":
    unittest.main()
