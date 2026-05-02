from __future__ import annotations
from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    doc_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=10)

    @field_validator("doc_id", "question")
    @classmethod
    def must_not_be_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("must not be blank")
        return stripped


class SourceSnippet(BaseModel):
    chunk_id: str
    page: int | None = None
    score: float
    excerpt: str


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    chunk_count: int
    page_count: int | str
    status: str = "ready"


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceSnippet]
    latency_ms: float
