"""Regression tests for local index / Qdrant consistency and same-name replacement."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import app
import semantic_search
from semantic_search import (
    index_problems,
    load_index,
    remove_source_from_index,
    replace_source_embeddings,
)

DIMENSIONS = semantic_search.DIMENSIONS
PDF_DIR = ROOT / "data" / "test_pdfs"


def make_chunk(chunk_id, source, text):
    return {
        "chunk_id": chunk_id,
        "source": source,
        "page": 1,
        "text": text,
        "chunk_index": 1,
        "word_count": len(text.split()),
        "file_hash": "hash-" + source,
    }


class _StatusStub:
    """Minimal stand-in for the Streamlit status placeholder."""

    def info(self, *args, **kwargs):
        return None

    def progress(self, *args, **kwargs):
        return self

    def empty(self):
        return None


class IndexConsistencyTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.chunks_file = Path(self.tmp.name) / "chunks.json"
        self.index_file = Path(self.tmp.name) / "semantic_index.json"

        for patcher in (
            patch.object(app, "CHUNKS_FILE", self.chunks_file),
            patch.object(semantic_search, "INDEX_FILE", self.index_file),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def write_index(self, records):
        self.index_file.write_text(
            json.dumps({
                "model": semantic_search.MODEL,
                "dimensions": DIMENSIONS,
                "chunks": records,
            }),
            encoding="utf-8",
        )

    # ------------------------------------------------------------------
    # Local index maintenance
    # ------------------------------------------------------------------

    def test_replace_source_embeddings_replaces_only_that_document(self):
        self.write_index([
            {**make_chunk("a.pdf:p1:c1", "a.pdf", "old a text"), "embedding": [0.1] * DIMENSIONS},
            {**make_chunk("b.pdf:p1:c1", "b.pdf", "b text"), "embedding": [0.2] * DIMENSIONS},
        ])

        new_chunk = make_chunk("a.pdf:p1:c1", "a.pdf", "new a text")
        replace_source_embeddings("a.pdf", [(new_chunk, [0.3] * DIMENSIONS)])

        records = load_index()["chunks"]
        by_source = {record["source"]: record for record in records}

        self.assertEqual(set(by_source), {"a.pdf", "b.pdf"})
        self.assertEqual(by_source["a.pdf"]["text"], "new a text")
        self.assertEqual(by_source["b.pdf"]["text"], "b text")
        self.assertEqual(len(by_source["a.pdf"]["embedding"]), DIMENSIONS)

    def test_remove_source_from_index_keeps_other_documents(self):
        self.write_index([
            {**make_chunk("a.pdf:p1:c1", "a.pdf", "a text"), "embedding": [0.1] * DIMENSIONS},
            {**make_chunk("b.pdf:p1:c1", "b.pdf", "b text"), "embedding": [0.2] * DIMENSIONS},
        ])

        removed = remove_source_from_index("a.pdf")

        self.assertEqual(removed, 1)
        records = load_index()["chunks"]
        self.assertEqual([record["source"] for record in records], ["b.pdf"])

    def test_index_problems_detects_missing_extra_and_stale(self):
        self.write_index([
            {**make_chunk("a.pdf:p1:c1", "a.pdf", "same text"), "embedding": [0.1] * DIMENSIONS},
            {**make_chunk("a.pdf:p1:c2", "a.pdf", "stale text"), "embedding": [0.1] * DIMENSIONS},
            {**make_chunk("z.pdf:p1:c1", "z.pdf", "orphan"), "embedding": [0.1] * DIMENSIONS},
        ])

        chunks = [
            make_chunk("a.pdf:p1:c1", "a.pdf", "same text"),
            make_chunk("a.pdf:p1:c2", "a.pdf", "fresh text"),
            make_chunk("a.pdf:p1:c3", "a.pdf", "not embedded"),
        ]

        problems = index_problems(chunks)

        self.assertTrue(any("no embedding" in problem for problem in problems))
        self.assertTrue(any("no chunk" in problem for problem in problems))
        self.assertTrue(any("stale" in problem for problem in problems))

    def test_index_problems_empty_when_stores_agree(self):
        chunks = [make_chunk("a.pdf:p1:c1", "a.pdf", "text")]
        self.write_index([
            {**chunks[0], "embedding": [0.1] * DIMENSIONS},
        ])

        self.assertEqual(index_problems(chunks), [])

    # ------------------------------------------------------------------
    # Same-name uploads
    # ------------------------------------------------------------------

    def test_chunk_pages_stores_file_hash(self):
        pages = [{"source": "doc.pdf", "page": 1, "text": "hello world"}]
        chunks = app.chunk_pages(pages, file_hash="abc123")

        self.assertTrue(chunks)
        self.assertTrue(all(chunk["file_hash"] == "abc123" for chunk in chunks))

    def test_indexed_file_hash_reads_persisted_hash_and_ignores_legacy(self):
        chunks = [
            {"chunk_id": "a.pdf:p1:c1", "source": "a.pdf", "page": 1, "text": "x"},
            {"chunk_id": "b.pdf:p1:c1", "source": "b.pdf", "page": 1, "text": "y", "file_hash": "h1"},
        ]

        self.assertIsNone(app.indexed_file_hash("a.pdf", chunks))
        self.assertEqual(app.indexed_file_hash("b.pdf", chunks), "h1")
        self.assertIsNone(app.indexed_file_hash("missing.pdf", chunks))

    def test_same_name_new_content_replaces_chunks_index_and_vectors(self):
        aurora = (PDF_DIR / "doc_a_aurora.pdf").read_bytes()
        beacon = (PDF_DIR / "doc_b_beacon.pdf").read_bytes()

        def fake_embed(chunks, progress_cb=None):
            return [(chunk, [0.5] * DIMENSIONS) for chunk in chunks]

        with patch.object(app, "check_credentials", return_value=[]), \
             patch.object(app, "embed_chunks", side_effect=fake_embed), \
             patch.object(app, "upload_to_qdrant", return_value=1), \
             patch("qdrant_store.prune_source_except") as prune:
            first_chunks, first_err = app.run_pdf_pipeline(aurora, "same.pdf", _StatusStub())
            second_chunks, second_err = app.run_pdf_pipeline(beacon, "same.pdf", _StatusStub())

        self.assertIsNone(first_err)
        self.assertIsNone(second_err)

        saved = json.loads(self.chunks_file.read_text(encoding="utf-8"))
        self.assertEqual({chunk["source"] for chunk in saved}, {"same.pdf"})
        self.assertTrue(all("BEACON-418" in chunk["text"] for chunk in saved))
        self.assertTrue(all("AURORA-729" not in chunk["text"] for chunk in saved))
        self.assertTrue(all(chunk["file_hash"] for chunk in saved))

        records = load_index()["chunks"]
        self.assertEqual({record["source"] for record in records}, {"same.pdf"})
        self.assertTrue(all("BEACON-418" in record["text"] for record in records))
        self.assertTrue(all(len(record["embedding"]) == DIMENSIONS for record in records))

        # The stale points from the first version are pruned using the new ids.
        self.assertEqual(prune.call_count, 2)
        pruned_source, keep_ids = prune.call_args[0]
        self.assertEqual(pruned_source, "same.pdf")
        self.assertEqual(
            set(keep_ids),
            {chunk["chunk_id"] for chunk in second_chunks},
        )

    def test_remove_document_records_clears_chunks_index_and_cloud(self):
        app.save_chunks([
            make_chunk("a.pdf:p1:c1", "a.pdf", "a text"),
            make_chunk("b.pdf:p1:c1", "b.pdf", "b text"),
        ])
        self.write_index([
            {**make_chunk("a.pdf:p1:c1", "a.pdf", "a text"), "embedding": [0.1] * DIMENSIONS},
            {**make_chunk("b.pdf:p1:c1", "b.pdf", "b text"), "embedding": [0.1] * DIMENSIONS},
        ])

        with patch.object(app, "check_credentials", return_value=[]), \
             patch("qdrant_store.delete_source") as delete_source:
            warning = app.remove_document_records("a.pdf")

        self.assertIsNone(warning)
        delete_source.assert_called_once_with("a.pdf")

        saved = json.loads(self.chunks_file.read_text(encoding="utf-8"))
        self.assertEqual([chunk["source"] for chunk in saved], ["b.pdf"])
        self.assertEqual(
            [record["source"] for record in load_index()["chunks"]],
            ["b.pdf"],
        )

    def test_remove_document_records_reports_cloud_failure(self):
        app.save_chunks([make_chunk("a.pdf:p1:c1", "a.pdf", "a text")])
        self.write_index([
            {**make_chunk("a.pdf:p1:c1", "a.pdf", "a text"), "embedding": [0.1] * DIMENSIONS},
        ])

        with patch.object(app, "check_credentials", return_value=[]), \
             patch("qdrant_store.delete_source", side_effect=RuntimeError("network down")):
            warning = app.remove_document_records("a.pdf")

        self.assertIn("Qdrant", warning)
        self.assertIn("RuntimeError", warning)
        self.assertEqual(json.loads(self.chunks_file.read_text(encoding="utf-8")), [])


if __name__ == "__main__":
    unittest.main()
