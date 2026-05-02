"""
test_llm_service.py
--------------------
Tests for LLM service: Ollama availability, prompt construction,
single-shot answer, SSE streaming, and extractive fallback.
All HTTP calls are mocked — Ollama never actually called.
"""

import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.services.llm_service import (
    _build_prompt,
    _extractive,
    generate_answer,
    is_ollama_available,
    stream_answer,
    REFUSAL,
    OLLAMA_DOWN,
)


@pytest.fixture
def chunks():
    return [
        {"chunk_id": "d_0", "doc_id": "d", "page": 1,
         "text": "Paris is the capital of France.", "score": 0.9},
        {"chunk_id": "d_1", "doc_id": "d", "page": 2,
         "text": "The Eiffel Tower stands 330 metres tall.", "score": 0.7},
    ]


@pytest.fixture
def chunks_no_page():
    return [
        {"chunk_id": "d_0", "doc_id": "d", "page": None,
         "text": "Some text without page metadata.", "score": 0.8},
    ]


# -----------------------------------------------------------------------
# Prompt construction
# -----------------------------------------------------------------------

class TestBuildPrompt:
    def test_includes_page_tags(self, chunks):
        prompt = _build_prompt("What is the capital?", chunks)
        assert "[Page 1]" in prompt
        assert "[Page 2]" in prompt

    def test_includes_chunk_text(self, chunks):
        prompt = _build_prompt("question", chunks)
        assert "Paris" in prompt
        assert "Eiffel" in prompt

    def test_includes_question(self, chunks):
        prompt = _build_prompt("What is the capital?", chunks)
        assert "What is the capital?" in prompt

    def test_omits_page_tag_when_none(self, chunks_no_page):
        prompt = _build_prompt("question", chunks_no_page)
        assert "[Page" not in prompt

    def test_chunk_separators_present(self, chunks):
        prompt = _build_prompt("q", chunks)
        assert "CHUNK 1" in prompt
        assert "CHUNK 2" in prompt


# -----------------------------------------------------------------------
# Extractive fallback
# -----------------------------------------------------------------------

class TestExtractive:
    def test_returns_first_chunk_text(self, chunks):
        result = _extractive(chunks)
        assert "Paris" in result

    def test_includes_page_reference(self, chunks):
        result = _extractive(chunks)
        assert "Page 1" in result

    def test_no_page_when_none(self, chunks_no_page):
        result = _extractive(chunks_no_page)
        assert "Page" not in result

    def test_empty_returns_refusal(self):
        result = _extractive([])
        assert result == REFUSAL


# -----------------------------------------------------------------------
# is_ollama_available
# -----------------------------------------------------------------------

class TestIsOllamaAvailable:
    @pytest.mark.asyncio
    async def test_true_on_200(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(return_value=mock_resp)
        with patch("app.services.llm_service.httpx.AsyncClient", return_value=mock_client):
            assert await is_ollama_available() is True

    @pytest.mark.asyncio
    async def test_false_on_connection_error(self):
        import httpx
        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(side_effect=httpx.RequestError("conn failed"))
        with patch("app.services.llm_service.httpx.AsyncClient", return_value=mock_client):
            assert await is_ollama_available() is False


# -----------------------------------------------------------------------
# generate_answer
# -----------------------------------------------------------------------

class TestGenerateAnswer:
    @pytest.mark.asyncio
    async def test_returns_ollama_response(self, chunks):
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"response": "Paris is the capital."}
        mock_resp.raise_for_status = MagicMock()
        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.post = AsyncMock(return_value=mock_resp)
        with patch("app.services.llm_service.httpx.AsyncClient", return_value=mock_client):
            result = await generate_answer("What is the capital?", chunks)
        assert result == "Paris is the capital."

    @pytest.mark.asyncio
    async def test_strips_whitespace(self, chunks):
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"response": "  answer  \n"}
        mock_resp.raise_for_status = MagicMock()
        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.post = AsyncMock(return_value=mock_resp)
        with patch("app.services.llm_service.httpx.AsyncClient", return_value=mock_client):
            result = await generate_answer("q", chunks)
        assert result == "answer"

    @pytest.mark.asyncio
    async def test_fallback_on_request_error(self, chunks):
        import httpx
        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.post = AsyncMock(side_effect=httpx.RequestError("down"))
        with patch("app.services.llm_service.httpx.AsyncClient", return_value=mock_client):
            result = await generate_answer("q", chunks)
        assert "Paris" in result or OLLAMA_DOWN in result

    @pytest.mark.asyncio
    async def test_empty_response_returns_refusal(self, chunks):
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"response": ""}
        mock_resp.raise_for_status = MagicMock()
        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.post = AsyncMock(return_value=mock_resp)
        with patch("app.services.llm_service.httpx.AsyncClient", return_value=mock_client):
            result = await generate_answer("q", chunks)
        assert result == REFUSAL


# -----------------------------------------------------------------------
# stream_answer
# -----------------------------------------------------------------------

class TestStreamAnswer:
    @pytest.mark.asyncio
    async def test_yields_tokens(self, chunks):
        """Mock Ollama streaming — check we get SSE token events."""
        lines = [
            json.dumps({"response": "Paris", "done": False}),
            json.dumps({"response": " is", "done": False}),
            json.dumps({"response": " great.", "done": True}),
        ]

        async def fake_aiter_lines():
            for line in lines:
                yield line

        mock_stream_ctx = AsyncMock()
        mock_stream_ctx.__aenter__ = AsyncMock(return_value=mock_stream_ctx)
        mock_stream_ctx.__aexit__ = AsyncMock(return_value=False)
        mock_stream_ctx.raise_for_status = MagicMock()
        mock_stream_ctx.aiter_lines = fake_aiter_lines

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.stream = MagicMock(return_value=mock_stream_ctx)

        with patch("app.services.llm_service.httpx.AsyncClient", return_value=mock_client):
            events = []
            async for event in stream_answer("question", chunks):
                events.append(event)

        token_events = [e for e in events if '"token"' in e]
        assert len(token_events) >= 2
        done_events = [e for e in events if "[DONE]" in e]
        assert len(done_events) == 1

    @pytest.mark.asyncio
    async def test_fallback_on_connection_error(self, chunks):
        import httpx

        mock_stream_ctx = AsyncMock()
        mock_stream_ctx.__aenter__ = AsyncMock(side_effect=httpx.RequestError("down"))
        mock_stream_ctx.__aexit__ = AsyncMock(return_value=False)

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.stream = MagicMock(return_value=mock_stream_ctx)

        with patch("app.services.llm_service.httpx.AsyncClient", return_value=mock_client):
            events = []
            async for event in stream_answer("q", chunks):
                events.append(event)

        assert any("[DONE]" in e for e in events)
        assert any('"token"' in e for e in events)
