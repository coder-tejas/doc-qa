from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from app.config import settings
from app.routers import ask, upload
from app.services import embedding_service, llm_service, vector_store_service

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.debug("[main] Starting up...")
    settings.ensure_directories()
    await run_in_threadpool(embedding_service.load_model)
    logger.debug("[main] Loading persisted FAISS indices...")
    vector_store_service.load_persisted()
    logger.info(f"[main] Startup complete, {vector_store_service.document_count()} documents indexed")
    yield
    logger.debug("[main] Shutting down...")


app = FastAPI(title="DocQA", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload.router)
app.include_router(ask.router)


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "indexed_documents": vector_store_service.document_count(),
        "ollama_available": await llm_service.is_ollama_available(),
        "embedding_model": settings.embedding_model,
    }


@app.delete("/document/{doc_id}")
async def delete_document(doc_id: str) -> dict:
    vector_store_service.delete_index(doc_id)
    pdf = settings.upload_dir / f"{doc_id}.pdf"
    pdf.unlink(missing_ok=True)
    return {"deleted": doc_id}
