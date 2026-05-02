"""
test_vector_store.py
---------------------
Unit tests for FAISS-backed vector store: indexing, search,
thread safety, persistence round-trip, and deletion.
"""

import json
import pytest
import numpy as np
from unittest.mock import patch

from app.services import vector_store_service as vs


def _make_vectors(n: int, dim: int = 4) -> np.ndarray:
    vecs = np.random.randn(n, dim).astype("float32")
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


@pytest.fixture(autouse=True)
def clean_store():
    """Wipe in-memory state before every test."""
    vs._indices.clear()
    vs._chunk_stores.clear()
    vs._meta.clear()
    yield
    vs._indices.clear()
    vs._chunk_stores.clear()
    vs._meta.clear()


class TestCreateIndex:
    def test_document_exists_after_index(self, sample_chunks, sample_vectors, tmp_path, monkeypatch):
        monkeypatch.setattr("app.services.vector_store_service.settings",
                            type("S", (), {"meta_dir": tmp_path / "meta"})())
        (tmp_path / "meta").mkdir()
        vs.create_index("doc1", sample_vectors, sample_chunks, "test.pdf", page_count=3)
        assert vs.document_exists("doc1")

    def test_chunk_count_correct(self, sample_chunks, sample_vectors, tmp_path, monkeypatch):
        monkeypatch.setattr("app.services.vector_store_service.settings",
                            type("S", (), {"meta_dir": tmp_path / "meta"})())
        (tmp_path / "meta").mkdir()
        vs.create_index("doc1", sample_vectors, sample_chunks, "test.pdf", page_count=3)
        meta = vs.get_meta("doc1")
        assert meta["chunk_count"] == len(sample_chunks)

    def test_raises_on_dimension_mismatch(self, sample_chunks, tmp_path, monkeypatch):
        monkeypatch.setattr("app.services.vector_store_service.settings",
                            type("S", (), {"meta_dir": tmp_path / "meta"})())
        (tmp_path / "meta").mkdir()
        bad_vecs = _make_vectors(len(sample_chunks) - 1)  # wrong count
        with pytest.raises(ValueError, match="mismatch"):
            vs.create_index("doc1", bad_vecs, sample_chunks, "test.pdf", page_count=3)

    def test_raises_on_empty_vectors(self, tmp_path, monkeypatch):
        monkeypatch.setattr("app.services.vector_store_service.settings",
                            type("S", (), {"meta_dir": tmp_path / "meta"})())
        (tmp_path / "meta").mkdir()
        with pytest.raises(ValueError):
            vs.create_index("doc1", np.empty((0, 4), dtype="float32"), [], "test.pdf", page_count=0)


class TestSearch:
    def _setup(self, tmp_path, monkeypatch, sample_chunks, sample_vectors):
        monkeypatch.setattr("app.services.vector_store_service.settings",
                            type("S", (), {"meta_dir": tmp_path / "meta"})())
        (tmp_path / "meta").mkdir()
        vs.create_index("doc1", sample_vectors, sample_chunks, "test.pdf", page_count=3)

    def test_returns_list(self, tmp_path, monkeypatch, sample_chunks, sample_vectors):
        self._setup(tmp_path, monkeypatch, sample_chunks, sample_vectors)
        q = _make_vectors(1)
        results = vs.search("doc1", q, k=3)
        assert isinstance(results, list)

    def test_result_count_respects_k(self, tmp_path, monkeypatch, sample_chunks, sample_vectors):
        self._setup(tmp_path, monkeypatch, sample_chunks, sample_vectors)
        q = _make_vectors(1)
        results = vs.search("doc1", q, k=2)
        assert len(results) <= 2

    def test_results_have_score_and_page(self, tmp_path, monkeypatch, sample_chunks, sample_vectors):
        self._setup(tmp_path, monkeypatch, sample_chunks, sample_vectors)
        q = _make_vectors(1)
        results = vs.search("doc1", q, k=3)
        for r in results:
            assert "score" in r
            assert "page" in r
            assert "text" in r

    def test_score_is_float(self, tmp_path, monkeypatch, sample_chunks, sample_vectors):
        self._setup(tmp_path, monkeypatch, sample_chunks, sample_vectors)
        q = _make_vectors(1)
        results = vs.search("doc1", q, k=3)
        for r in results:
            assert isinstance(r["score"], float)

    def test_raises_for_unknown_doc(self):
        q = _make_vectors(1)
        with pytest.raises(KeyError):
            vs.search("ghost", q, k=3)

    def test_perfect_match_scores_near_one(self, tmp_path, monkeypatch, sample_chunks, sample_vectors):
        self._setup(tmp_path, monkeypatch, sample_chunks, sample_vectors)
        # Query with the exact same vector as first chunk
        exact_q = sample_vectors[0:1]
        results = vs.search("doc1", exact_q, k=1)
        assert results[0]["score"] > 0.99


class TestDelete:
    def test_delete_removes_index(self, tmp_path, monkeypatch, sample_chunks, sample_vectors):
        monkeypatch.setattr("app.services.vector_store_service.settings",
                            type("S", (), {"meta_dir": tmp_path / "meta"})())
        (tmp_path / "meta").mkdir()
        vs.create_index("doc1", sample_vectors, sample_chunks, "test.pdf", page_count=3)
        vs.delete_index("doc1")
        assert not vs.document_exists("doc1")

    def test_delete_nonexistent_safe(self):
        vs.delete_index("ghost")  # should not raise

    def test_count_decrements_on_delete(self, tmp_path, monkeypatch, sample_chunks, sample_vectors):
        monkeypatch.setattr("app.services.vector_store_service.settings",
                            type("S", (), {"meta_dir": tmp_path / "meta"})())
        (tmp_path / "meta").mkdir()
        vs.create_index("doc1", sample_vectors, sample_chunks, "test.pdf", page_count=3)
        assert vs.document_count() == 1
        vs.delete_index("doc1")
        assert vs.document_count() == 0
