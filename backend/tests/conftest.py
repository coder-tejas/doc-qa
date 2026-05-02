"""
conftest.py — shared fixtures for the DocQA test suite.
"""

import sys
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

# Ensure `app` package is importable whether pytest runs from backend/ or root
_backend = Path(__file__).resolve().parents[1]
if str(_backend) not in sys.path:
    sys.path.insert(0, str(_backend))


# ---------------------------------------------------------------------------
# Sample data
# ---------------------------------------------------------------------------

SAMPLE_CHUNKS = [
    {"chunk_id": "d_0", "doc_id": "doc123", "page": 1,
     "text": "The transformer architecture was introduced in Attention Is All You Need."},
    {"chunk_id": "d_1", "doc_id": "doc123", "page": 1,
     "text": "It uses self-attention mechanisms, discarding recurrence entirely."},
    {"chunk_id": "d_2", "doc_id": "doc123", "page": 2,
     "text": "BERT is a pre-trained transformer model developed by Google."},
    {"chunk_id": "d_3", "doc_id": "doc123", "page": 2,
     "text": "GPT models generate tokens autoregressively from left to right."},
    {"chunk_id": "d_4", "doc_id": "doc123", "page": 3,
     "text": "The capital of France is Paris. The Eiffel Tower stands 330m tall."},
]

SAMPLE_PAGES = [
    {"page": 1, "text": "The transformer architecture was introduced in Attention Is All You Need. It uses self-attention, discarding recurrence."},
    {"page": 2, "text": "BERT is a pre-trained transformer model by Google. GPT models generate tokens autoregressively."},
    {"page": 3, "text": "The capital of France is Paris. The Eiffel Tower stands 330 metres tall."},
]

_raw = np.random.randn(len(SAMPLE_CHUNKS), 4).astype("float32")
SAMPLE_VECTORS = _raw / np.linalg.norm(_raw, axis=1, keepdims=True)


@pytest.fixture
def sample_chunks():
    return [c.copy() for c in SAMPLE_CHUNKS]


@pytest.fixture
def sample_pages():
    return [p.copy() for p in SAMPLE_PAGES]


@pytest.fixture
def sample_vectors():
    return SAMPLE_VECTORS.copy()


# ---------------------------------------------------------------------------
# Fake settings helper
# ---------------------------------------------------------------------------

def _make_test_settings(tmp_path):
    from app.config import Settings
    s = Settings.__new__(Settings)
    object.__setattr__(s, "upload_dir",          tmp_path / "uploads")
    object.__setattr__(s, "meta_dir",            tmp_path / "meta")
    object.__setattr__(s, "embedding_model",     "mock-model")
    object.__setattr__(s, "ollama_url",          "http://localhost:11434")
    object.__setattr__(s, "ollama_model",        "llama3")
    object.__setattr__(s, "ollama_timeout",      30.0)
    object.__setattr__(s, "chunk_size",          400)
    object.__setattr__(s, "chunk_overlap",       80)
    object.__setattr__(s, "default_top_k",       5)
    object.__setattr__(s, "max_top_k",           10)
    object.__setattr__(s, "min_similarity_score", 0.0)
    object.__setattr__(s, "max_file_size_mb",    50)
    return s


# ---------------------------------------------------------------------------
# API client
# ---------------------------------------------------------------------------

@pytest.fixture
def api_client(tmp_path, monkeypatch):
    import importlib
    import app.config as cfg_module

    ts = _make_test_settings(tmp_path)
    monkeypatch.setattr(cfg_module, "settings", ts)

    for mod_name in [
        "app.services.pdf_service",
        "app.services.embedding_service",
        "app.services.vector_store_service",
        "app.services.llm_service",
        "app.routers.upload",
        "app.routers.ask",
        "app.main",
    ]:
        try:
            mod = importlib.import_module(mod_name)
            if hasattr(mod, "settings"):
                monkeypatch.setattr(mod, "settings", ts)
        except ImportError:
            pass

    def fake_encode_batch(texts):
        vecs = np.random.randn(len(texts), 4).astype("float32")
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    def fake_encode_single(text):
        vec = np.random.randn(1, 4).astype("float32")
        return vec / np.linalg.norm(vec)

    # Also clear the in-memory vector store state between tests
    from app.services import vector_store_service as vs
    vs._indices.clear()
    vs._chunk_stores.clear()
    vs._meta.clear()

    with patch("app.services.embedding_service.load_model", return_value=MagicMock()), \
         patch("app.services.embedding_service.encode_batch", side_effect=fake_encode_batch), \
         patch("app.services.embedding_service.encode_single", side_effect=fake_encode_single), \
         patch("app.services.llm_service.is_ollama_available", return_value=False):

        from fastapi.testclient import TestClient
        from app.main import app
        ts.ensure_directories()

        with TestClient(app) as client:
            yield client

        # Cleanup
        vs._indices.clear()
        vs._chunk_stores.clear()
        vs._meta.clear()
