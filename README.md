# DocQA — Ask Your Documents

A local-first document Q&A system. Upload a PDF, ask questions in plain English, get answers streamed back token-by-token — grounded strictly in the document's content.

No cloud APIs. No subscriptions. Everything runs on your machine.

---

## How it works

![Architecture diagram](./diagram.png)

```
PDF upload
   ↓
Text extraction + chunking          (pdfplumber, sentence-aware sliding window)
   ↓
Semantic embedding                  (all-MiniLM-L6-v2 via sentence-transformers)
   ↓
FAISS vector index built per doc    (cosine similarity via IndexFlatIP on L2-normed vectors)
   ↓
Query arrives
   ↓
Query embedded → FAISS search → top-k chunks with page metadata
   ↓
Chunks passed to local LLM          (Ollama, llama3)
   ↓
Answer streamed token-by-token      (SSE → typing cursor in UI)
   ↓
Source citations with page numbers  (e.g. "p.3")
```

**Why semantic embeddings over TF-IDF?**
Keyword search fails silently on paraphrase queries — "What causes the issue described in the introduction?" returns nothing useful if no keywords match. Sentence-transformers understand meaning, so synonyms, paraphrases, and indirect references all work correctly.

**Why FAISS?**
Vectors are indexed once at upload time. Queries run in milliseconds even on CPU — no GPU required.

**What if Ollama isn't running?**
Both the single-shot and streaming endpoints degrade gracefully — they return the highest-scoring chunk's raw text with a clear note, rather than erroring out.

---

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| Backend | FastAPI | Async, typed, excellent SSE support |
| PDF parsing | pdfplumber | Better multi-column and table text extraction |
| Embeddings | all-MiniLM-L6-v2 | 80MB, fast on CPU, strong semantic quality |
| Vector search | FAISS (IndexFlatIP) | Exact cosine search, zero ops overhead |
| LLM | Ollama + llama3 | Fully local, model-agnostic |
| Frontend | React + TypeScript + Vite | Type safety, fast dev loop |

---

## Project structure

```
docqa/
├── backend/
│   ├── app/
│   │   ├── config.py                  # Env-based settings (frozen dataclass)
│   │   ├── main.py                    # FastAPI app + lifespan
│   │   ├── models/
│   │   │   └── schemas.py             # Pydantic request/response models
│   │   ├── routers/
│   │   │   ├── upload.py              # POST /upload
│   │   │   └── ask.py                 # POST /ask  +  GET /ask/stream (SSE)
│   │   └── services/
│   │       ├── pdf_service.py         # Extraction, cleaning, chunking
│   │       ├── embedding_service.py   # sentence-transformers, thread-safe lazy load
│   │       ├── vector_store_service.py # FAISS index with page metadata + persistence
│   │       └── llm_service.py         # Ollama: single-shot + SSE streaming
│   ├── tests/
│   │   ├── conftest.py
│   │   ├── test_pdf_service.py
│   │   ├── test_vector_store.py
│   │   ├── test_llm_service.py
│   │   └── test_api.py
│   ├── .env.example
│   ├── pytest.ini
│   └── requirements.txt
│
└── frontend/
    └── src/
        ├── App.tsx
        ├── components/
        │   ├── UploadZone.tsx          # Drag-and-drop PDF upload
        │   └── ChatPanel.tsx           # Streaming chat with typing cursor + page citations
        └── utils/
            └── api.ts                  # Typed API client (upload + SSE stream)
```

---

## Setup

### Prerequisites

- Python 3.10+
- Node.js 18+
- [Ollama](https://ollama.com) installed and running

### 1. Clone

```bash
git clone https://github.com/yourusername/docqa.git
cd docqa
```

### 2. Backend

```bash
cd backend
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Copy and edit environment variables (all have sensible defaults):

```bash
cp .env.example .env
```

Start the server:

```bash
uvicorn app.main:app --reload --port 8000
```

The embedding model (~80MB) downloads automatically on first run.

### 3. Pull the LLM

```bash
ollama pull llama3
```

To use a different model, set `OLLAMA_MODEL` in `.env`.

### 4. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173).

---

## Configuration

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_MODEL` | `llama3` | Any model available in Ollama |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server |
| `OLLAMA_TIMEOUT` | `120` | LLM request timeout (seconds) |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace model ID |
| `CHUNK_SIZE` | `400` | Target chunk size in characters |
| `CHUNK_OVERLAP` | `80` | Overlap between consecutive chunks |
| `MAX_FILE_SIZE_MB` | `50` | Upload size limit |

---

## API reference

```
POST /upload          Ingest a PDF → { doc_id, filename, chunk_count, page_count }
POST /ask             { doc_id, question } → { answer, sources, latency_ms }
GET  /ask/stream      ?doc_id=&question=  → SSE stream of tokens + source citations
DELETE /document/:id  Remove document and FAISS index
GET  /health          Server status + Ollama availability
```

### SSE stream event format

```
data: {"token": "Paris"}          ← one per LLM token
data: {"token": " is..."}
data: {"sources": [{...}]}        ← sent after generation completes (with page numbers)
data: [DONE]                      ← stream sentinel
```

---

## Running tests

```bash
cd backend
pytest
```

```
77 passed in 79.31s
```

Tests run fully offline — no Ollama, no GPU, no real PDF files. The suite covers text cleaning and chunking, FAISS indexing and search correctness (including exact-match score ≈ 1.0), Ollama streaming with mock SSE, graceful fallback on connection failure, and all HTTP endpoints including error paths.

---

## Limitations and tradeoffs

- **Scanned PDFs** — pdfplumber extracts digital text only. OCR preprocessing (e.g. tesseract) needed for image-based scans.
- **Very long documents** — FAISS indices are held in memory. For 1000+ page documents, a disk-backed index (FAISS IVF or HNSW) would be more appropriate.
- **No conversation history** — each question is independent. Follow-up questions that reference previous answers won't work correctly.
- **Single user** — no authentication. Not hardened for multi-user deployment.

## Possible next steps

- Add OCR support via pytesseract for scanned documents
- Conversation history with sliding context window
- Hybrid retrieval: FAISS semantic search + BM25 keyword re-ranking
- Token-level streaming directly from Ollama to browser (already implemented — extend with abort signal)

---

## Screenshots

![App screenshot](./img/image.png)

*Built as part of a Webseeder internship assignment.*

## Demo Video

[![Watch the demo](https://img.youtube.com/vi/tPWyCNwP6M0/maxresdefault.jpg)](https://youtu.be/tPWyCNwP6M0)
