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
  console.debug('[api] Uploading PDF:', file.name, file.size)
  const form = new FormData()
  form.append('file', file)
  const res = await fetch(`${BASE}/upload`, { method: 'POST', body: form })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Upload failed' }))
    console.error('[api] Upload failed:', err.detail ?? 'Upload failed')
    throw new Error(err.detail ?? 'Upload failed')
  }
  const data = await res.json()
  console.debug('[api] Upload success:', data)
  return data
}

export async function deleteDocument(doc_id: string): Promise<void> {
  console.debug('[api] Deleting document:', doc_id)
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
  console.debug('[api] Opening SSE stream:', url)
  const es = new EventSource(url)

  es.onmessage = (e) => {
    const raw = e.data
    if (raw === '[DONE]') {
      console.debug('[api] SSE stream done')
      es.close()
      onDone()
      return
    }
    try {
      const payload = JSON.parse(raw)
      if (payload.token !== undefined) onToken(payload.token)
      if (payload.sources !== undefined) {
        console.debug('[api] SSE sources:', payload.sources.length)
        onSources(payload.sources)
      }
    } catch {
      // non-JSON line, ignore
    }
  }

  es.onerror = () => {
    console.error('[api] SSE error')
    es.close()
    onError('Connection lost. Is the server running?')
  }

  return () => es.close()
}
