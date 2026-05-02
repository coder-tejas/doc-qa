"""
test_models.py
--------------
Tests for Pydantic request/response schemas.
Validates field constraints, validators, and serialization.
"""

import pytest
from pydantic import ValidationError
from app.models.schemas import AskRequest, UploadResponse, AskResponse, SourceSnippet


class TestAskRequest:
    def test_valid_request(self):
        req = AskRequest(doc_id="abc123", question="What is RAG?")
        assert req.doc_id == "abc123"
        assert req.question == "What is RAG?"

    def test_default_top_k(self):
        req = AskRequest(doc_id="abc", question="hello")
        assert req.top_k == 5

    def test_custom_top_k(self):
        req = AskRequest(doc_id="abc", question="hello", top_k=3)
        assert req.top_k == 3

    def test_top_k_minimum_enforced(self):
        with pytest.raises(ValidationError):
            AskRequest(doc_id="abc", question="hello", top_k=0)

    def test_top_k_maximum_enforced(self):
        with pytest.raises(ValidationError):
            AskRequest(doc_id="abc", question="hello", top_k=11)

    def test_blank_doc_id_rejected(self):
        with pytest.raises(ValidationError):
            AskRequest(doc_id="   ", question="hello")

    def test_blank_question_rejected(self):
        with pytest.raises(ValidationError):
            AskRequest(doc_id="abc", question="   ")

    def test_empty_doc_id_rejected(self):
        with pytest.raises(ValidationError):
            AskRequest(doc_id="", question="hello")

    def test_empty_question_rejected(self):
        with pytest.raises(ValidationError):
            AskRequest(doc_id="abc", question="")

    def test_whitespace_stripped_from_doc_id(self):
        req = AskRequest(doc_id="  abc  ", question="hello")
        assert req.doc_id == "abc"

    def test_whitespace_stripped_from_question(self):
        req = AskRequest(doc_id="abc", question="  what is this?  ")
        assert req.question == "what is this?"


class TestSourceSnippet:
    def test_valid_with_page(self):
        s = SourceSnippet(chunk_id="d_0", page=3, score=0.87, excerpt="Some text...")
        assert s.page == 3

    def test_valid_without_page(self):
        s = SourceSnippet(chunk_id="d_0", page=None, score=0.5, excerpt="text")
        assert s.page is None

    def test_score_is_float(self):
        s = SourceSnippet(chunk_id="d_0", page=1, score=0.75, excerpt="text")
        assert isinstance(s.score, float)


class TestUploadResponse:
    def test_valid(self):
        r = UploadResponse(doc_id="abc", filename="doc.pdf", chunk_count=42, page_count=10)
        assert r.status == "ready"
        assert r.chunk_count == 42

    def test_page_count_can_be_string(self):
        r = UploadResponse(doc_id="abc", filename="doc.pdf", chunk_count=1, page_count="?")
        assert r.page_count == "?"


class TestAskResponse:
    def test_valid(self):
        sources = [SourceSnippet(chunk_id="d_0", page=1, score=0.9, excerpt="text")]
        r = AskResponse(answer="Paris.", sources=sources, latency_ms=123.4)
        assert r.answer == "Paris."
        assert len(r.sources) == 1
        assert r.latency_ms == 123.4

    def test_empty_sources(self):
        r = AskResponse(answer="Not found.", sources=[], latency_ms=50.0)
        assert r.sources == []
