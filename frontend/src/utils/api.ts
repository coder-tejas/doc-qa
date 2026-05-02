const BASE = '/api'

export interface UploadResponse {
  doc_id: string
  filename: string
  chunk_count: number
  page_count: number | string
}

export interface Source {
  chunk_id: string
  page: number | null
  score: number
  excerpt: string
}

export interface AskResponse {
  answer: string
  sources: Source[]
  latency_ms: number
}

export async function uploadPDF(file: File): Promise<UploadResponse> {
  const form = new FormData()
  form.append('file', file)
  const res = await fetch(`${BASE}/upload`, { method: 'POST', body: form })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Upload failed' }))
    throw new Error(err.detail ?? 'Upload failed')
  }
  return res.json()
}

export async function deleteDocument(doc_id: string): Promise<void> {
  await fetch(`${BASE}/document/${doc_id}`, { method: 'DELETE' })
}

/**
 * Stream an answer via SSE.
 * Calls onToken for each streamed token, onSources when citations arrive, onDone when finished.
 * Returns a cancel function.
 */
export function streamQuestion(
  doc_id: string,
  question: string,
  {
    onToken,
    onSources,
    onDone,
    onError,
  }: {
    onToken: (token: string) => void
    onSources: (sources: Source[]) => void
    onDone: () => void
    onError: (msg: string) => void
  }
): () => void {
  const url = `${BASE}/ask/stream?${new URLSearchParams({ doc_id, question, top_k: '5' })}`
  const es = new EventSource(url)

  es.onmessage = (e) => {
    const raw = e.data
    if (raw === '[DONE]') {
      es.close()
      onDone()
      return
    }
    try {
      const payload = JSON.parse(raw)
      if (payload.token !== undefined) onToken(payload.token)
      if (payload.sources !== undefined) onSources(payload.sources)
    } catch {
      // non-JSON line, ignore
    }
  }

  es.onerror = () => {
    es.close()
    onError('Connection lost. Is the server running?')
  }

  return () => es.close()
}
