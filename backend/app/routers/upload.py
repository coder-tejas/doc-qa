from __future__ import annotations

import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app.config import settings
from app.models.schemas import UploadResponse
from app.services import embedding_service, pdf_service, vector_store_service

router = APIRouter(tags=["documents"])
logger = logging.getLogger(__name__)


@router.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    doc_id = str(uuid.uuid4())
    settings.ensure_directories()
    dest: Path = settings.upload_dir / f"{doc_id}.pdf"
    logger.debug(f"[upload] Starting upload for {filename}, doc_id={doc_id[:8]}")

    # Stream to disk with size check
    total = 0
    with dest.open("wb") as f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > settings.max_file_size_bytes:
                dest.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds {settings.max_file_size_mb}MB limit.",
                )
            f.write(chunk)

    if total == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    logger.debug(f"[upload] File saved, size={total} bytes, extracting pages...")
    try:
        pages = await run_in_threadpool(pdf_service.extract_pages, dest)
        if not pages:
            raise pdf_service.EmptyPDFError(
                "No extractable text found. The PDF may be scanned — try OCR preprocessing."
            )

        logger.debug(f"[upload] Extracted {len(pages)} pages, chunking...")
        chunks = pdf_service.chunk_pages(doc_id, pages)
        logger.debug(f"[upload] Created {len(chunks)} chunks, encoding vectors...")
        vectors = await run_in_threadpool(embedding_service.encode_batch, [c["text"] for c in chunks])

        logger.debug(f"[upload] Creating FAISS index for doc_id={doc_id[:8]}...")
        vector_store_service.create_index(
            doc_id=doc_id,
            vectors=vectors,
            chunks=chunks,
            filename=filename,
            page_count=len(pages),
        )

    except pdf_service.EmptyPDFError as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except pdf_service.PDFProcessingError as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Processing failed: {exc}") from exc

    return UploadResponse(
        doc_id=doc_id,
        filename=filename,
        chunk_count=len(chunks),
        page_count=len(pages),
    )
