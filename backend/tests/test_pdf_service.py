"""
test_pdf_service.py
--------------------
Unit tests for text cleaning, sentence splitting, and chunking logic.
No real PDF files needed — we exercise the logic directly.
"""

import pytest
from app.services.pdf_service import (
    _clean,
    _split_sentences,
    chunk_pages,
)
from app.config import settings


class TestClean:
    def test_collapses_whitespace(self):
        assert _clean("hello   world\n\nfoo") == "hello world foo"

    def test_normalizes_curly_quotes(self):
        result = _clean("\u201chello\u201d and \u2019world")
        assert '"' in result
        assert "'" in result

    def test_strips_leading_trailing(self):
        assert _clean("  hi  ") == "hi"

    def test_empty_string(self):
        assert _clean("") == ""

    def test_removes_zero_width_chars(self):
        result = _clean("hel\u200blo")
        assert "\u200b" not in result

    def test_repairs_hyphenated_line_breaks(self):
        result = _clean("trans-\nformer")
        assert "transformer" in result

    def test_drops_lone_page_numbers(self):
        # _clean drops lines that are purely short digit strings (PDF page artifacts).
        # The digit sits on its own line, so it should be excluded from the joined output.
        raw = "Some text.\n42\nMore text."
        result = _clean(raw)
        # "42" must not appear as a standalone token after cleaning
        assert "42" not in result.split()


class TestSplitSentences:
    def test_splits_on_period(self):
        parts = _split_sentences("First sentence. Second sentence.")
        assert len(parts) == 2

    def test_splits_on_exclamation(self):
        parts = _split_sentences("Hello! World.")
        assert len(parts) == 2

    def test_splits_on_question_mark(self):
        parts = _split_sentences("What is RAG? It retrieves context.")
        assert len(parts) == 2

    def test_single_sentence(self):
        assert _split_sentences("Just one.") == ["Just one."]

    def test_empty_returns_empty(self):
        assert _split_sentences("") == []

    def test_no_blank_parts(self):
        parts = _split_sentences("Hello. . World.")
        assert all(p.strip() for p in parts)


class TestChunkPages:
    def test_produces_chunks(self, sample_pages):
        chunks = chunk_pages("doc1", sample_pages)
        assert len(chunks) > 0

    def test_unique_chunk_ids(self, sample_pages):
        chunks = chunk_pages("doc1", sample_pages)
        ids = [c["chunk_id"] for c in chunks]
        assert len(ids) == len(set(ids))

    def test_chunk_id_contains_doc_id(self, sample_pages):
        chunks = chunk_pages("my_doc", sample_pages)
        assert all("my_doc" in c["chunk_id"] for c in chunks)

    def test_page_number_carried(self):
        pages = [{"page": 7, "text": "Some text on page seven. More text here."}]
        chunks = chunk_pages("d", pages)
        assert all(c["page"] == 7 for c in chunks)

    def test_no_empty_chunks(self, sample_pages):
        chunks = chunk_pages("d", sample_pages)
        assert all(c["text"].strip() for c in chunks)

    def test_large_page_splits_into_multiple(self):
        long = ". ".join([f"Sentence {i} with some words in it" for i in range(80)]) + "."
        pages = [{"page": 1, "text": long}]
        chunks = chunk_pages("d", pages)
        assert len(chunks) > 1

    def test_empty_pages_returns_empty(self):
        assert chunk_pages("d", []) == []

    def test_chunks_have_required_keys(self, sample_pages):
        chunks = chunk_pages("d", sample_pages)
        for c in chunks:
            assert "chunk_id" in c
            assert "doc_id" in c
            assert "page" in c
            assert "text" in c
