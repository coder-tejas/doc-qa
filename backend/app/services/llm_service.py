"""
services/llm_service.py
------------------------
Ollama wrapper with two modes:
  - generate_answer()  → single-shot response (for /ask endpoint)
  - stream_answer()    → async SSE generator (for /ask/stream endpoint)

Extractive fallback: if Ollama is unreachable, both modes return the
best-matching chunk text rather than erroring out entirely.

System prompt is tuned to avoid hallucination and cite page numbers
when relevant — a deliberate quality decision.
"""

from __future__ import annotations

import json
import logging
import textwrap

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = textwrap.dedent("""
    You are a precise document assistant. Your only knowledge source is the CONTEXT below.
    Never use outside knowledge. Never fabricate.

    RULES:
    - Answer using only what appears in the context.
    - Yes/No questions: start with "Yes" or "No", then support briefly.
    - If the answer isn't present, say exactly: "I couldn't find that in the document."
    - Cite the page number (e.g. "on page 3") when it helps the reader locate the info.
    - Prose only — no bullet points, no headers, no reasoning traces.
    - Be concise but complete.
""").strip()

REFUSAL = "I couldn't find that information in the document."
OLLAMA_DOWN = "[Ollama unavailable — showing raw excerpt]\n\n"


def _build_prompt(question: str, chunks: list[dict]) -> str:
    blocks = []
    for i, c in enumerate(chunks, 1):
        page_tag = f"[Page {c['page']}] " if c.get("page") else ""
        blocks.append(f"--- CHUNK {i} ---\n{page_tag}{c['text']}")
    context = "\n\n".join(blocks)
    return f"CONTEXT:\n{context}\n\nQUESTION: {question}"


def _ollama_payload(prompt: str, stream: bool) -> dict:
    return {
        "model": settings.ollama_model,
        "system": SYSTEM_PROMPT,
        "prompt": prompt,
        "stream": stream,
        "options": {
            "temperature": 0.1,
            "top_p": 0.9,
            "num_predict": 512,
        },
    }


def _extractive(chunks: list[dict]) -> str:
    if not chunks:
        return REFUSAL
    best = chunks[0]
    page_ref = f" (Page {best['page']})" if best.get("page") else ""
    return f"{OLLAMA_DOWN}{page_ref}{best['text']}"


# -----------------------------------------------------------------------
# Single-shot answer
# -----------------------------------------------------------------------

async def generate_answer(question: str, chunks: list[dict]) -> str:
    logger.debug(f"[llm] Generating answer for question: {question[:50]}... with {len(chunks)} chunks")
    prompt = _build_prompt(question, chunks)
    payload = _ollama_payload(prompt, stream=False)

    try:
        async with httpx.AsyncClient(timeout=settings.ollama_timeout) as client:
            logger.debug(f"[llm] Calling Ollama at {settings.ollama_url}")
            resp = await client.post(
                f"{settings.ollama_url.rstrip('/')}/api/generate",
                json=payload,
            )
            resp.raise_for_status()
            answer = resp.json().get("response", "").strip()
            logger.debug(f"[llm] Received answer: {answer[:100]}...")
            return answer or REFUSAL
    except httpx.RequestError:
        logger.warning("Ollama unreachable — using extractive fallback.")
        return _extractive(chunks)
    except httpx.HTTPStatusError as e:
        logger.warning(f"Ollama HTTP {e.response.status_code} — using extractive fallback.")
        return _extractive(chunks)


# -----------------------------------------------------------------------
# SSE streaming answer
# -----------------------------------------------------------------------

async def stream_answer(question: str, chunks: list[dict]):
    """
    Async generator yielding SSE-formatted strings.
    Yields: data: {"token": "..."}\n\n  for each token
            data: [DONE]\n\n            at end
    """
    logger.debug(f"[llm] Streaming answer for question: {question[:50]}... with {len(chunks)} chunks")
    prompt = _build_prompt(question, chunks)
    payload = _ollama_payload(prompt, stream=True)

    try:
        async with httpx.AsyncClient(timeout=settings.ollama_timeout) as client:
            logger.debug(f"[llm] Streaming from Ollama at {settings.ollama_url}")
            async with client.stream(
                "POST",
                f"{settings.ollama_url.rstrip('/')}/api/generate",
                json=payload,
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    if chunk.get("error"):
                        logger.warning(f"[llm] Ollama returned error: {chunk.get('error')}")
                        yield _sse({"token": _extractive(chunks)})
                        yield "data: [DONE]\n\n"
                        return

                    token = chunk.get("response", "")
                    if token:
                        yield _sse({"token": token})

                    if chunk.get("done"):
                        logger.debug(f"[llm] Stream complete")
                        yield "data: [DONE]\n\n"
                        return

    except (httpx.RequestError, httpx.HTTPStatusError):
        logger.warning("Ollama unavailable during stream — using extractive fallback.")
        yield _sse({"token": _extractive(chunks)})
        yield "data: [DONE]\n\n"


# -----------------------------------------------------------------------
# Health check
# -----------------------------------------------------------------------

async def is_ollama_available() -> bool:
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.get(f"{settings.ollama_url.rstrip('/')}/api/tags")
            return resp.status_code == 200
    except httpx.RequestError:
        return False


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"
