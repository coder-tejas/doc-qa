import { useCallback, useState } from 'react'
import { useDropzone } from 'react-dropzone'
import { uploadPDF, UploadResponse } from '../utils/api'
import styles from './UploadZone.module.css'

interface Props {
  onUploaded: (doc: UploadResponse) => void
}

export default function UploadZone({ onUploaded }: Props) {
  const [status, setStatus] = useState<'idle' | 'uploading' | 'error'>('idle')
  const [error, setError] = useState('')

  const onDrop = useCallback(async (accepted: File[]) => {
    const file = accepted[0]
    if (!file) return

    console.debug('[UploadZone] File dropped:', file.name, file.size)
    setStatus('uploading')
    setError('')

    try {
      const doc = await uploadPDF(file)
      console.debug('[UploadZone] Upload successful:', doc)
      onUploaded(doc)
    } catch (e: any) {
      console.error('[UploadZone] Upload failed:', e.message)
      setStatus('error')
      setError(e.message)
    }
  }, [onUploaded])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'application/pdf': ['.pdf'] },
    maxFiles: 1,
    disabled: status === 'uploading',
  })

  return (
    <div className={styles.wrapper}>
      <div
        {...getRootProps()}
        className={[
          styles.zone,
          isDragActive && styles.active,
          status === 'uploading' && styles.loading,
        ].filter(Boolean).join(' ')}
      >
        <input {...getInputProps()} />

        <div className={styles.icon}>
          {status === 'uploading' ? (
            <svg width="32" height="32" viewBox="0 0 32 32" fill="none">
              <circle cx="16" cy="16" r="13" stroke="currentColor" strokeWidth="2" strokeDasharray="4 3" className={styles.spin} />
            </svg>
          ) : (
            <svg width="32" height="32" viewBox="0 0 32 32" fill="none">
              <rect x="6" y="4" width="14" height="18" rx="2" stroke="currentColor" strokeWidth="1.5" />
              <path d="M20 4l6 6v14a2 2 0 01-2 2H8" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
              <path d="M20 4v6h6" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
              <path d="M13 14v6M10 17l3-3 3 3" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          )}
        </div>

        {status === 'uploading' ? (
          <p className={styles.label}>Processing your document…</p>
        ) : isDragActive ? (
          <p className={styles.label}>Release to upload</p>
        ) : (
          <>
            <p className={styles.label}>Drop a PDF here</p>
            <p className={styles.sub}>or <span className={styles.link}>browse to upload</span></p>
          </>
        )}
      </div>

      {status === 'error' && (
        <p className={styles.error}>⚠ {error}</p>
      )}
    </div>
  )
}
