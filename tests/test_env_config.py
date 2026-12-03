"""Regression tests for the shared .env loader used by the CLI scripts."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from env_config import load_local_env, parse_env_file


class EnvFileParsingTests(unittest.TestCase):

    def test_parses_quotes_comments_exports_and_blank_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "# comment\n"
                "\n"
                'GEMINI_API_KEY="abc123"\n'
                "export QDRANT_URL=https://example.qdrant.tech\n"
                "QDRANT_API_KEY='secret-key'\n"
                "NOT_A_PAIR\n",
                encoding="utf-8",
            )

            pairs = parse_env_file(env_file)

            self.assertEqual(pairs["GEMINI_API_KEY"], "abc123")
            self.assertEqual(pairs["QDRANT_URL"], "https://example.qdrant.tech")
            self.assertEqual(pairs["QDRANT_API_KEY"], "secret-key")
            self.assertNotIn("NOT_A_PAIR", pairs)

    def test_missing_file_returns_empty_dict(self):
        self.assertEqual(parse_env_file(Path("does-not-exist.env")), {})

    def test_load_does_not_override_existing_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("DOCMIND_TEST_KEY=from-file\n", encoding="utf-8")

            with patch.dict(os.environ, {"DOCMIND_TEST_KEY": "from-shell"}, clear=False):
                loaded = load_local_env(env_file)
                self.assertNotIn("DOCMIND_TEST_KEY", loaded)
                self.assertEqual(os.environ["DOCMIND_TEST_KEY"], "from-shell")

    def test_load_sets_missing_values_and_override_replaces(self):
        key = "DOCMIND_ENV_TEST_KEY"
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(f"{key}=file-value\n", encoding="utf-8")

            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop(key, None)
                loaded = load_local_env(env_file)
                self.assertIn(key, loaded)
                self.assertEqual(os.environ[key], "file-value")

                os.environ[key] = "shell-value"
                load_local_env(env_file, override=True)
                self.assertEqual(os.environ[key], "file-value")


class CliEntryPointTests(unittest.TestCase):
    """Every CLI entry point must use the shared loader."""

    CLI_FILES = [
        "evaluate_retrieval.py",
        "semantic_search.py",
        "hybrid_search.py",
        "qdrant_store.py",
        "rag_answer.py",
    ]

    def test_cli_scripts_load_local_env(self):
        for name in self.CLI_FILES:
            source = (ROOT / "src" / name).read_text(encoding="utf-8")
            self.assertIn(
                "load_local_env",
                source,
                f"{name} must call the shared .env loader",
            )

    def test_app_uses_shared_loader(self):
        source = (ROOT / "app.py").read_text(encoding="utf-8")
        self.assertIn("from env_config import load_local_env", source)


if __name__ == "__main__":
    unittest.main()
