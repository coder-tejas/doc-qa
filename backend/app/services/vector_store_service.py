"""
services/vector_store_service.py
---------------------------------
FAISS-backed vector store.

Key advantage over a plain FAISS index: we keep the full chunk dict
(including page number) alongside the vectors. So when we return
search results, each result carries its source page — enabling the
"p.3" citations in the UI.

Thread safety: RLock guards all reads and writes.
Persistence: index + metadata saved to disk so documents survive restarts.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import RLock

import faiss
import numpy as np

from app.config import settings

logger = logging.getLogger(__name__)
_lock = RLock()

# In-memory state
_indices: dict[str, faiss.Index] = {}
_chunk_stores: dict[str, list[dict]] = {}  # chunk dicts with page info
_meta: dict[str, dict] = {}


@dataclass(frozen=True)
class DocumentMeta:
    doc_id: str
    filename: str
    page_count: int
    chunk_count: int


# -----------------------------------------------------------------------
# Index lifecycle
# -----------------------------------------------------------------------

def create_index(
    doc_id: str,
    vectors: np.ndarray,
    chunks: list[dict],
    filename: str,
    page_count: int,
) -> None:
    if vectors.ndim != 2:
        raise ValueError("vectors must be 2-D.")
    if vectors.shape[0] != len(chunks):
        raise ValueError("vectors and chunks length mismatch.")
    if vectors.shape[0] == 0:
        raise ValueError("Cannot index an empty document.")

    logger.debug(f"[vector_store] Creating index for doc_id={doc_id[:8]}, {len(chunks)} chunks, dim={vectors.shape[1]}")
    prepared = np.asarray(vectors, dtype="float32")
    dim = prepared.shape[1]
    index = faiss.IndexFlatIP(dim)  # inner product on L2-normed = cosine similarity
    index.add(prepared)

    meta = DocumentMeta(
        doc_id=doc_id,
        filename=filename,
        page_count=page_count,
        chunk_count=len(chunks),
    )

    with _lock:
        _indices[doc_id] = index
        _chunk_stores[doc_id] = chunks
        _meta[doc_id] = asdict(meta)

    _persist(doc_id, index, chunks, asdict(meta))
    logger.info(f"[{doc_id[:8]}] FAISS index created: {len(chunks)} chunks, dim={dim}")


def search(doc_id: str, query_vector: np.ndarray, k: int) -> list[dict]:
    logger.debug(f"[vector_store] Searching doc_id={doc_id[:8]}, k={k}")
    with _lock:
        index = _indices.get(doc_id)
        chunks = _chunk_stores.get(doc_id)

    if index is None or chunks is None:
        raise KeyError(f"Document '{doc_id}' not indexed.")

    top_k = max(1, min(k, index.ntotal))
    q = np.asarray(query_vector, dtype="float32").reshape(1, -1)
    scores, indices = index.search(q, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        results.append({**chunks[idx], "score": float(score)})

    top_score = results[0].get("score", 0) if results else 0
    logger.debug(f"[vector_store] Search returned {len(results)} results, top_score={top_score:.4f}")
    return results


def document_exists(doc_id: str) -> bool:
    with _lock:
        return doc_id in _indices


def document_count() -> int:
    with _lock:
        return len(_indices)


def get_meta(doc_id: str) -> dict | None:
    with _lock:
        return _meta.get(doc_id)


def delete_index(doc_id: str) -> None:
    with _lock:
        _indices.pop(doc_id, None)
        _chunk_stores.pop(doc_id, None)
        _meta.pop(doc_id, None)

    meta_file = settings.meta_dir / f"{doc_id}.json"
    meta_file.unlink(missing_ok=True)

    index_file = settings.meta_dir / f"{doc_id}.faiss"
    index_file.unlink(missing_ok=True)


# -----------------------------------------------------------------------
# Persistence
# -----------------------------------------------------------------------

def _persist(doc_id: str, index: faiss.Index, chunks: list[dict], meta: dict) -> None:
    settings.meta_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(settings.meta_dir / f"{doc_id}.faiss"))
    (settings.meta_dir / f"{doc_id}.json").write_text(
        json.dumps({"meta": meta, "chunks": chunks}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.debug(f"[vector_store] Persisted index and metadata for doc_id={doc_id[:8]}")


def load_persisted() -> None:
    """Called at startup — reloads all previously indexed documents."""
    logger.debug(f"[vector_store] Loading persisted indices from {settings.meta_dir}")
    if not settings.meta_dir.exists():
        logger.debug("[vector_store] No meta directory, skipping load")
        return

    for json_file in settings.meta_dir.glob("*.json"):
        doc_id = json_file.stem
        index_file = settings.meta_dir / f"{doc_id}.faiss"
        if not index_file.exists():
            logger.warning(f"Missing FAISS file for {doc_id}, skipping.")
            continue
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
            index = faiss.read_index(str(index_file))
            with _lock:
                _indices[doc_id] = index
                _chunk_stores[doc_id] = data["chunks"]
                _meta[doc_id] = data["meta"]
            logger.info(f"[{doc_id[:8]}] Reloaded from disk.")
        except Exception:
            logger.warning(f"Could not reload {doc_id}, skipping.", exc_info=True)
