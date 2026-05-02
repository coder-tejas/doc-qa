"""
test_api.py
-----------
Integration tests for all FastAPI endpoints.
Embedding model and Ollama are always mocked — no downloads, no GPU.
"""

import io
import json
import pytest
import numpy as np
from unittest.mock import patch, AsyncMock

from app.services import vector_store_service as vs


FAKE_PDF = b"%PDF-1.4 fake content"


def pdf_file(name="test.pdf"):
    return {"file": (name, io.BytesIO(FAKE_PDF), "application/pdf")}


def plant_doc(doc_id: str, sample_chunks, sample_vectors, meta_dir):
    """Insert a document directly into the in-memory vector store."""
    meta_dir.mkdir(parents=True, exist_ok=True)

    import faiss, numpy as np
    dim = sample_vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(sample_vectors)

    import json
    from dataclasses import asdict
    meta = {"doc_id": doc_id, "filename": "test.pdf", "page_count": 3, "chunk_count": len(sample_chunks)}

    vs._indices[doc_id] = index
    vs._chunk_stores[doc_id] = sample_chunks
    vs._meta[doc_id] = meta

    # Write files so delete can unlink them without error
    faiss.write_index(index, str(meta_dir / f"{doc_id}.faiss"))
    (meta_dir / f"{doc_id}.json").write_text(
        json.dumps({"meta": meta, "chunks": sample_chunks}), encoding="utf-8"
    )


# -----------------------------------------------------------------------
# GET /health
# -----------------------------------------------------------------------

class TestHealth:
    def test_returns_ok(self, api_client):
        resp = api_client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_has_ollama_available_field(self, api_client):
        resp = api_client.get("/health")
        assert "ollama_available" in resp.json()

    def test_has_embedding_model_field(self, api_client):
        resp = api_client.get("/health")
        assert "embedding_model" in resp.json()

    def test_has_indexed_documents_field(self, api_client):
        resp = api_client.get("/health")
        assert "indexed_documents" in resp.json()


# -----------------------------------------------------------------------
# POST /upload
# -----------------------------------------------------------------------

class TestUpload:
    def test_rejects_non_pdf(self, api_client):
        resp = api_client.post(
            "/upload",
            files={"file": ("doc.txt", io.BytesIO(b"text"), "text/plain")},
        )
        assert resp.status_code == 400
        assert "PDF" in resp.json()["detail"]

    def test_rejects_empty_file(self, api_client):
        resp = api_client.post(
            "/upload",
            files={"file": ("empty.pdf", io.BytesIO(b""), "application/pdf")},
        )
        assert resp.status_code == 400

    def test_successful_upload_returns_doc_id(self, api_client):
        with patch("app.routers.upload.pdf_service.extract_pages", return_value=[
            {"page": 1, "text": "Hello world. This is a test document with enough text."}
        ]):
            resp = api_client.post("/upload", files=pdf_file())
        assert resp.status_code == 200
        assert "doc_id" in resp.json()
        assert len(resp.json()["doc_id"]) > 0

    def test_successful_upload_returns_filename(self, api_client):
        with patch("app.routers.upload.pdf_service.extract_pages", return_value=[
            {"page": 1, "text": "Sample content for the document upload test."}
        ]):
            resp = api_client.post("/upload", files=pdf_file("my_paper.pdf"))
        assert resp.json()["filename"] == "my_paper.pdf"

    def test_successful_upload_returns_chunk_count(self, api_client):
        with patch("app.routers.upload.pdf_service.extract_pages", return_value=[
            {"page": 1, "text": "Some text. More text. Even more content here."}
        ]):
            resp = api_client.post("/upload", files=pdf_file())
        assert resp.json()["chunk_count"] >= 1

    def test_successful_upload_returns_page_count(self, api_client):
        with patch("app.routers.upload.pdf_service.extract_pages", return_value=[
            {"page": 1, "text": "Page one."},
            {"page": 2, "text": "Page two."},
        ]):
            resp = api_client.post("/upload", files=pdf_file())
        assert resp.json()["page_count"] == 2

    def test_status_is_ready(self, api_client):
        with patch("app.routers.upload.pdf_service.extract_pages", return_value=[
            {"page": 1, "text": "Content here."}
        ]):
            resp = api_client.post("/upload", files=pdf_file())
        assert resp.json()["status"] == "ready"

    def test_empty_pdf_returns_400(self, api_client):
        from app.services.pdf_service import EmptyPDFError
        with patch("app.routers.upload.pdf_service.extract_pages",
                   side_effect=EmptyPDFError("No text found.")):
            resp = api_client.post("/upload", files=pdf_file())
        assert resp.status_code == 400

    def test_ingestion_error_returns_500(self, api_client):
        with patch("app.routers.upload.pdf_service.extract_pages",
                   side_effect=Exception("unexpected crash")):
            resp = api_client.post("/upload", files=pdf_file())
        assert resp.status_code == 500


# -----------------------------------------------------------------------
# POST /ask
# -----------------------------------------------------------------------

class TestAsk:
    def test_unknown_doc_returns_404(self, api_client):
        resp = api_client.post("/ask", json={"doc_id": "ghost", "question": "anything"})
        assert resp.status_code == 404

    def test_blank_question_rejected(self, api_client, sample_chunks, sample_vectors, tmp_path):
        plant_doc("doc-blank", sample_chunks, sample_vectors, tmp_path / "meta")
        resp = api_client.post("/ask", json={"doc_id": "doc-blank", "question": "   "})
        assert resp.status_code == 422

    def test_returns_answer(self, api_client, sample_chunks, sample_vectors, tmp_path):
        plant_doc("doc-ask", sample_chunks, sample_vectors, tmp_path / "meta")
        with patch("app.routers.ask.llm_service.generate_answer", new_callable=AsyncMock,
                   return_value="Transformers use self-attention."):
            resp = api_client.post("/ask", json={"doc_id": "doc-ask", "question": "What is a transformer?"})
        assert resp.status_code == 200
        assert resp.json()["answer"] == "Transformers use self-attention."

    def test_sources_present(self, api_client, sample_chunks, sample_vectors, tmp_path):
        plant_doc("doc-src", sample_chunks, sample_vectors, tmp_path / "meta")
        with patch("app.routers.ask.llm_service.generate_answer", new_callable=AsyncMock,
                   return_value="answer"):
            resp = api_client.post("/ask", json={"doc_id": "doc-src", "question": "question"})
        assert isinstance(resp.json()["sources"], list)

    def test_sources_have_page_numbers(self, api_client, sample_chunks, sample_vectors, tmp_path):
        plant_doc("doc-page", sample_chunks, sample_vectors, tmp_path / "meta")
        with patch("app.routers.ask.llm_service.generate_answer", new_callable=AsyncMock,
                   return_value="answer"):
            resp = api_client.post("/ask", json={"doc_id": "doc-page", "question": "question"})
        sources = resp.json()["sources"]
        assert any(s.get("page") is not None for s in sources)

    def test_sources_have_excerpt(self, api_client, sample_chunks, sample_vectors, tmp_path):
        plant_doc("doc-exc", sample_chunks, sample_vectors, tmp_path / "meta")
        with patch("app.routers.ask.llm_service.generate_answer", new_callable=AsyncMock,
                   return_value="answer"):
            resp = api_client.post("/ask", json={"doc_id": "doc-exc", "question": "question"})
        for s in resp.json()["sources"]:
            assert "excerpt" in s and len(s["excerpt"]) > 0

    def test_latency_ms_present(self, api_client, sample_chunks, sample_vectors, tmp_path):
        plant_doc("doc-lat", sample_chunks, sample_vectors, tmp_path / "meta")
        with patch("app.routers.ask.llm_service.generate_answer", new_callable=AsyncMock,
                   return_value="answer"):
            resp = api_client.post("/ask", json={"doc_id": "doc-lat", "question": "question"})
        assert isinstance(resp.json()["latency_ms"], (int, float))

    def test_top_k_respected(self, api_client, sample_chunks, sample_vectors, tmp_path):
        plant_doc("doc-topk", sample_chunks, sample_vectors, tmp_path / "meta")
        with patch("app.routers.ask.llm_service.generate_answer", new_callable=AsyncMock,
                   return_value="answer"):
            resp = api_client.post("/ask", json={"doc_id": "doc-topk", "question": "question", "top_k": 2})
        assert len(resp.json()["sources"]) <= 2

    def test_score_in_sources(self, api_client, sample_chunks, sample_vectors, tmp_path):
        plant_doc("doc-score", sample_chunks, sample_vectors, tmp_path / "meta")
        with patch("app.routers.ask.llm_service.generate_answer", new_callable=AsyncMock,
                   return_value="answer"):
            resp = api_client.post("/ask", json={"doc_id": "doc-score", "question": "transformer"})
        for s in resp.json()["sources"]:
            assert "score" in s
            assert isinstance(s["score"], float)


# -----------------------------------------------------------------------
# GET /ask/stream
# -----------------------------------------------------------------------

class TestAskStream:
    def test_unknown_doc_returns_404(self, api_client):
        resp = api_client.get("/ask/stream?doc_id=ghost&question=hello")
        assert resp.status_code == 404

    def test_blank_question_returns_400(self, api_client, sample_chunks, sample_vectors, tmp_path):
        plant_doc("doc-stream-blank", sample_chunks, sample_vectors, tmp_path / "meta")
        resp = api_client.get("/ask/stream?doc_id=doc-stream-blank&question=")
        assert resp.status_code == 400

    def test_returns_sse_content_type(self, api_client, sample_chunks, sample_vectors, tmp_path):
        plant_doc("doc-sse", sample_chunks, sample_vectors, tmp_path / "meta")

        async def fake_stream(question, chunks):
            yield 'data: {"token": "Hello"}\n\n'
            yield "data: [DONE]\n\n"

        with patch("app.routers.ask.llm_service.stream_answer", side_effect=fake_stream):
            resp = api_client.get("/ask/stream?doc_id=doc-sse&question=what+is+this")
        assert "text/event-stream" in resp.headers["content-type"]

    def test_stream_contains_done_sentinel(self, api_client, sample_chunks, sample_vectors, tmp_path):
        plant_doc("doc-done", sample_chunks, sample_vectors, tmp_path / "meta")

        async def fake_stream(question, chunks):
            yield 'data: {"token": "answer"}\n\n'
            yield "data: [DONE]\n\n"

        with patch("app.routers.ask.llm_service.stream_answer", side_effect=fake_stream):
            resp = api_client.get("/ask/stream?doc_id=doc-done&question=test")
        assert "[DONE]" in resp.text

    def test_stream_appends_sources_event(self, api_client, sample_chunks, sample_vectors, tmp_path):
        plant_doc("doc-srcev", sample_chunks, sample_vectors, tmp_path / "meta")

        async def fake_stream(question, chunks):
            yield 'data: {"token": "answer"}\n\n'
            yield "data: [DONE]\n\n"

        with patch("app.routers.ask.llm_service.stream_answer", side_effect=fake_stream):
            resp = api_client.get("/ask/stream?doc_id=doc-srcev&question=test")
        assert '"sources"' in resp.text

    def test_sources_in_stream_have_pages(self, api_client, sample_chunks, sample_vectors, tmp_path):
        plant_doc("doc-pgstream", sample_chunks, sample_vectors, tmp_path / "meta")

        async def fake_stream(question, chunks):
            yield 'data: {"token": "answer"}\n\n'
            yield "data: [DONE]\n\n"

        with patch("app.routers.ask.llm_service.stream_answer", side_effect=fake_stream):
            resp = api_client.get("/ask/stream?doc_id=doc-pgstream&question=test")

        # Parse the sources event from the SSE body
        sources_event = next(
            (line for line in resp.text.splitlines() if '"sources"' in line), None
        )
        assert sources_event is not None
        data = json.loads(sources_event.replace("data: ", "", 1))
        assert any(s.get("page") is not None for s in data["sources"])


# -----------------------------------------------------------------------
# DELETE /document/{doc_id}
# -----------------------------------------------------------------------

class TestDelete:
    def test_delete_returns_deleted_id(self, api_client, sample_chunks, sample_vectors, tmp_path):
        plant_doc("del-1", sample_chunks, sample_vectors, tmp_path / "meta")
        resp = api_client.delete("/document/del-1")
        assert resp.status_code == 200
        assert resp.json()["deleted"] == "del-1"

    def test_document_inaccessible_after_delete(self, api_client, sample_chunks, sample_vectors, tmp_path):
        plant_doc("del-2", sample_chunks, sample_vectors, tmp_path / "meta")
        api_client.delete("/document/del-2")
        resp = api_client.post("/ask", json={"doc_id": "del-2", "question": "anything"})
        assert resp.status_code == 404

    def test_delete_nonexistent_is_safe(self, api_client):
        resp = api_client.delete("/document/ghost-999")
        assert resp.status_code == 200
