import { useState, useRef, useEffect, useCallback } from 'react'
import ReactMarkdown from 'react-markdown'
import { streamQuestion, Source } from '../utils/api'
import styles from './ChatPanel.module.css'

interface Message {
  id: string
  role: 'user' | 'assistant'
  content: string
  sources?: Source[]
  streaming?: boolean
  error?: boolean
}

interface Props {
  docId: string
  filename: string
}

export default function ChatPanel({ docId, filename }: Props) {
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const cancelRef = useRef<(() => void) | null>(null)
  const bottomRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  const send = useCallback(() => {
    const q = input.trim()
    if (!q || loading) return

    console.debug('[ChatPanel] Sending question:', q)
    const userMsg: Message = { id: crypto.randomUUID(), role: 'user', content: q }
    const assistantId = crypto.randomUUID()
    const assistantMsg: Message = {
      id: assistantId,
      role: 'assistant',
      content: '',
      streaming: true,
    }

    setMessages(prev => [...prev, userMsg, assistantMsg])
    setInput('')
    setLoading(true)

    const cancel = streamQuestion(docId, q, {
      onToken: (token) => {
        console.debug('[ChatPanel] Token received:', token)
        setMessages(prev =>
          prev.map(m =>
            m.id === assistantId ? { ...m, content: m.content + token } : m
          )
        )
      },
      onSources: (sources) => {
        console.debug('[ChatPanel] Sources received:', sources.length)
        setMessages(prev =>
          prev.map(m => (m.id === assistantId ? { ...m, sources } : m))
        )
      },
      onDone: () => {
        console.debug('[ChatPanel] Stream complete')
        setMessages(prev =>
          prev.map(m => (m.id === assistantId ? { ...m, streaming: false } : m))
        )
        setLoading(false)
        inputRef.current?.focus()
      },
      onError: (msg) => {
        console.error('[ChatPanel] Stream error:', msg)
        setMessages(prev =>
          prev.map(m =>
            m.id === assistantId
              ? { ...m, content: msg, streaming: false, error: true }
              : m
          )
        )
        setLoading(false)
      },
    })

    cancelRef.current = cancel
  }, [input, loading, docId])

  const onKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      send()
    }
  }

  return (
    <div className={styles.panel}>
      <div className={styles.header}>
        <div className={styles.fileChip}>
          <svg width="14" height="14" viewBox="0 0 16 16" fill="none">
            <rect x="2" y="1" width="9" height="13" rx="1.5" stroke="currentColor" strokeWidth="1.2" />
            <path d="M11 1l3 3v10a1.5 1.5 0 01-1.5 1.5H5" stroke="currentColor" strokeWidth="1.2" />
            <path d="M11 1v3h3" stroke="currentColor" strokeWidth="1.2" />
          </svg>
          <span>{filename}</span>
        </div>
        <span className={styles.hint}>Ask anything about the document</span>
      </div>

      <div className={styles.messages}>
        {messages.length === 0 && (
          <div className={styles.empty}>
            <p className={styles.emptyText}>Your document is ready. What would you like to know?</p>
            <div className={styles.suggestions}>
              {['Summarize this document', 'What are the key findings?', 'List the main topics covered'].map(s => (
                <button key={s} className={styles.suggestion}
                  onClick={() => { setInput(s); inputRef.current?.focus() }}>
                  {s}
                </button>
              ))}
            </div>
          </div>
        )}

        {messages.map(msg => (
          <div key={msg.id}
            className={[styles.msg, styles[msg.role], msg.error && styles.errMsg].filter(Boolean).join(' ')}>
            <div className={styles.bubble}>
              {msg.role === 'assistant' ? (
                <>
                  <ReactMarkdown>{msg.content}</ReactMarkdown>
                  {msg.streaming && msg.content === '' && (
                    <span className={styles.thinking}>
                      <span /><span /><span />
                    </span>
                  )}
                  {msg.streaming && msg.content !== '' && (
                    <span className={styles.cursor} aria-hidden="true" />
                  )}
                </>
              ) : (
                <p>{msg.content}</p>
              )}
            </div>

            {msg.sources && msg.sources.length > 0 && !msg.streaming && (
              <details className={styles.sources}>
                <summary>
                  {msg.sources.length} source{msg.sources.length > 1 ? 's' : ''}
                </summary>
                <div className={styles.sourceList}>
                  {msg.sources.map(src => (
                    <div key={src.chunk_id} className={styles.sourceItem}>
                      {src.page && <span className={styles.page}>p.{src.page}</span>}
                      <span className={styles.excerpt}>{src.excerpt}</span>
                    </div>
                  ))}
                </div>
              </details>
            )}
          </div>
        ))}

        <div ref={bottomRef} />
      </div>

      <div className={styles.inputArea}>
        <textarea
          ref={inputRef}
          className={styles.textarea}
          value={input}
          onChange={e => setInput(e.target.value)}
          onKeyDown={onKeyDown}
          placeholder="Ask a question… (Enter to send)"
          rows={1}
          disabled={loading}
        />
        <button
          className={styles.sendBtn}
          onClick={send}
          disabled={!input.trim() || loading}
          aria-label="Send"
        >
          <svg width="18" height="18" viewBox="0 0 18 18" fill="none">
            <path d="M2 9h14M9 2l7 7-7 7" stroke="currentColor" strokeWidth="1.8"
              strokeLinecap="round" strokeLinejoin="round" />
          </svg>
        </button>
      </div>
    </div>
  )
}
