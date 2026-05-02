import { useState } from 'react'
import UploadZone from './components/UploadZone'
import ChatPanel from './components/ChatPanel'
import { UploadResponse, deleteDocument } from './utils/api'
import styles from './App.module.css'

export default function App() {
  const [doc, setDoc] = useState<UploadResponse | null>(null)

  const handleUploaded = (uploaded: UploadResponse) => {
    setDoc(uploaded)
  }

  const handleReset = async () => {
    if (doc) {
      await deleteDocument(doc.doc_id).catch(() => {})
    }
    setDoc(null)
  }

  return (
    <div className={styles.root}>
      <header className={styles.header}>
        <div className={styles.logo}>
          <svg width="22" height="22" viewBox="0 0 22 22" fill="none">
            <rect x="3" y="2" width="11" height="15" rx="2" stroke="currentColor" strokeWidth="1.5" />
            <path d="M14 2l5 5v12a2 2 0 01-2 2H7" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
            <path d="M14 2v5h5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
            <path d="M7 10h5M7 13h3" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
          </svg>
          <span>DocQA</span>
        </div>
        <p className={styles.tagline}>Ask questions about any PDF — answers grounded in the document</p>
        {doc && (
          <button className={styles.resetBtn} onClick={handleReset}>
            ← New document
          </button>
        )}
      </header>

      <main className={styles.main}>
        {!doc ? (
          <div className={styles.uploadWrapper}>
            <div className={styles.uploadIntro}>
              <h1 className={styles.headline}>
                Your document,<br />
                <em>on the record.</em>
              </h1>
              <p className={styles.description}>
                Upload a PDF and ask anything about it. Answers come only from
                what's in the document — no hallucinations, no fluff.
                Everything runs locally.
              </p>
              <ul className={styles.featureList}>
                <li>
                  <span className={styles.dot} />
                  100% local — no data leaves your machine
                </li>
                <li>
                  <span className={styles.dot} />
                  Retrieval-augmented answers with source citations
                </li>
                <li>
                  <span className={styles.dot} />
                  Powered by Ollama + llama3
                </li>
              </ul>
            </div>
            <div className={styles.uploadBox}>
              <UploadZone onUploaded={handleUploaded} />
              <p className={styles.uploadNote}>Supports PDFs up to 50MB</p>
            </div>
          </div>
        ) : (
          <div className={styles.chatWrapper}>
            <div className={styles.docMeta}>
              <div className={styles.metaItem}>
                <span className={styles.metaLabel}>Pages</span>
                <span className={styles.metaValue}>{doc.page_count}</span>
              </div>
              <div className={styles.metaDivider} />
              <div className={styles.metaItem}>
                <span className={styles.metaLabel}>Chunks indexed</span>
                <span className={styles.metaValue}>{doc.chunk_count}</span>
              </div>
            </div>
            <ChatPanel docId={doc.doc_id} filename={doc.filename} />
          </div>
        )}
      </main>

      <footer className={styles.footer}>
        <span>Built with FastAPI · TF-IDF + Cross-Encoder · Ollama llama3</span>
      </footer>
    </div>
  )
}
