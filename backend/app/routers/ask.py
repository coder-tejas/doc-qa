from __future__ import annotations

import time

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from app.config import settings
from app.models.schemas import AskRequest, AskResponse, SourceSnippet
from app.services import embedding_service, llm_service, vector_store_service

router = APIRouter(tags=["questions"])

REFUSAL = "I couldn't find that information in the document."


def _filter(results: list[dict]) -> list[dict]:
    """Drop results below similarity floor; keep at least one."""
    if not results:
        return []
    best = results[0]["score"]
    if best < settings.min_similarity_score:
        return []
    floor = max(settings.min_similarity_score, best * 0.55)
    filtered = [r for r in results if r["score"] >= floor]
    return filtered or [results[0]]


def _to_sources(chunks: list[dict]) -> list[SourceSnippet]:
    return [
        SourceSnippet(
            chunk_id=c["chunk_id"],
            page=c.get("page"),
            score=round(c["score"], 4),
            excerpt=(c["text"][:200] + "…") if len(c["text"]) > 200 else c["text"],
        )
        for c in chunks
    ]


# -----------------------------------------------------------------------
# POST /ask  — single-shot JSON response
# -----------------------------------------------------------------------

@router.post("/ask", response_model=AskResponse)
async def ask(payload: AskRequest) -> AskResponse:
    if not vector_store_service.document_exists(payload.doc_id):
        raise HTTPException(status_code=404, detail="Document not found.")

    t0 = time.perf_counter()

    query_vec = await run_in_threadpool(embedding_service.encode_single, payload.question)
    raw = vector_store_service.search(
        payload.doc_id, query_vec, k=min(payload.top_k, settings.max_top_k)
    )
    chunks = _filter(raw)

    if not chunks:
        return AskResponse(
            answer=REFUSAL,
            sources=[],
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )

    answer = await llm_service.generate_answer(payload.question, chunks)

    return AskResponse(
        answer=answer,
        sources=_to_sources(chunks),
        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
    )


# -----------------------------------------------------------------------
# GET /ask/stream  — Server-Sent Events (typing cursor in the browser)
# -----------------------------------------------------------------------

@router.get("/ask/stream")
async def ask_stream(
    doc_id: str,
    question: str,
    top_k: int = 5,
):
    """
    SSE endpoint — use with EventSource on the frontend.
    Yields:  data: {"token": "..."}\n\n   per LLM token
             data: {"sources": [...]}\n\n  after generation (page citations!)
             data: [DONE]\n\n              sentinel
    """
    if not vector_store_service.document_exists(doc_id):
        raise HTTPException(status_code=404, detail="Document not found.")

    question = question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    bounded_k = max(1, min(top_k, settings.max_top_k))

    query_vec = await run_in_threadpool(embedding_service.encode_single, question)
    raw = vector_store_service.search(doc_id, query_vec, k=bounded_k)
    chunks = _filter(raw)

    import json

    async def event_stream():
        if not chunks:
            yield f"data: {json.dumps({'token': REFUSAL})}\n\n"
            yield "data: [DONE]\n\n"
            return

        # Stream LLM tokens
        async for event in llm_service.stream_answer(question, chunks):
            yield event

        # After generation: send source citations with page numbers
        sources = [s.model_dump() for s in _to_sources(chunks)]
        yield f"data: {json.dumps({'sources': sources})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
