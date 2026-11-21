import React, { useState, useRef, useEffect } from 'react'
import {
  sendChatMessage,
  getUserDocuments,
  getRegulatoryBaselines,
  getDocumentVersions,
  extractErrorMessage
} from '../api.js'

function displayDocType(docType) {
  return docType === 'regulatory' ? 'Main Regulatory Document' : 'Policy / Master Circular'
}

export default function ChatPanel({ sessionId }) {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [isSending, setIsSending] = useState(false)
  const [error, setError] = useState(null)
  const logRef = useRef(null)

  // Document and version selectors
  const [savedDocs, setSavedDocs] = useState([])
  const [selectedDocId, setSelectedDocId] = useState(null)
  const [docVersions, setDocVersions] = useState([])
  const [selectedVersion, setSelectedVersion] = useState(null)

  // Regulatory baseline selector
  const [baselines, setBaselines] = useState([])
  const [selectedBaselineId, setSelectedBaselineId] = useState(null)
  const [loadingDocs, setLoadingDocs] = useState(true)

  // Fetch documents and baselines on mount
  useEffect(() => {
    async function loadMetadata() {
      setLoadingDocs(true)
      try {
        const [docs, baseList] = await Promise.all([
          getUserDocuments(),
          getRegulatoryBaselines()
        ])
        setSavedDocs(docs)
        setBaselines(baseList)

        // Find active baseline
        const activeBase = baseList.find((b) => b.is_active === 1) || baseList[0]
        if (activeBase) setSelectedBaselineId(activeBase.baseline_id)

        // Find initial policy doc
        const policyDocs = docs.filter((d) => d.doc_type === 'policy')
        const initialDoc = policyDocs.length > 0 ? policyDocs[0] : docs[0]
        if (initialDoc) {
          setSelectedDocId(initialDoc.doc_id)
          setSelectedVersion(initialDoc.current_version)
        }
      } catch (e) {
        console.warn('Failed to load chat metadata:', e)
      } finally {
        setLoadingDocs(false)
      }
    }
    loadMetadata()
  }, [])

  // When selectedDocId changes, load available versions
  useEffect(() => {
    if (!selectedDocId) {
      setDocVersions([])
      return
    }
    getDocumentVersions(selectedDocId)
      .then((vers) => {
        setDocVersions(vers)
        if (vers.length > 0) {
          const doc = savedDocs.find((d) => d.doc_id === selectedDocId)
          setSelectedVersion(doc?.current_version || vers[vers.length - 1].version_num)
        }
      })
      .catch((e) => console.warn('Could not fetch versions for doc:', e))
  }, [selectedDocId, savedDocs])

  useEffect(() => {
    if (logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight
    }
  }, [messages, isSending])

  async function handleSend() {
    const message = input.trim()
    if (!message || isSending) return

    if (!selectedDocId) {
      setError('Select a saved Policy / Master Circular document before asking a question.')
      return
    }

    setMessages((prev) => [...prev, { role: 'user', content: message }])
    setInput('')
    setIsSending(true)
    setError(null)

    try {
      const data = await sendChatMessage(
        sessionId,
        message,
        [],
        selectedDocId,
        selectedVersion,
        selectedBaselineId
      )
      setMessages((prev) => [...prev, {
        role: 'assistant',
        content: data.answer,
        sources: data.sources || []
      }])
    } catch (err) {
      setError(extractErrorMessage(err))
    } finally {
      setIsSending(false)
    }
  }

  const selectedDoc = savedDocs.find((d) => d.doc_id === selectedDocId)
  const comparisonDocs = savedDocs.filter((d) => d.doc_type === 'policy')
  const selectedBase = baselines.find((b) => b.baseline_id === selectedBaselineId)

  return (
    <div className="chat-panel">
      <span className="eyebrow">Graph RAG Intelligence</span>
      <h1 className="page-title">Version-Aware Regulatory Chatbot</h1>
      <p className="page-lede">
        Ask how Policy / Master Circular clauses relate to requirements in the Main Regulatory Document.
        Answers are grounded in pre-computed knowledge graph relationships and source clauses.
      </p>

      {/* Selectors Bar */}
      <div style={{
        marginBottom: '16px',
        padding: '12px 14px',
        backgroundColor: 'var(--surface, #f8fafc)',
        border: '1px solid var(--line, #e2e8f0)',
        borderRadius: '4px',
        display: 'flex',
        alignItems: 'center',
        gap: '12px',
        flexWrap: 'wrap'
      }}>
        {/* Policy / Master Circular document */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <span style={{ fontSize: '11px', fontWeight: 600, color: 'var(--muted, #64748b)', textTransform: 'uppercase' }}>
            Policy / Circular Doc:
          </span>
          {loadingDocs ? (
            <span style={{ fontSize: '12px', color: 'var(--muted, #64748b)' }}>Loading…</span>
          ) : comparisonDocs.length === 0 ? (
            <span style={{ fontSize: '12px', color: '#dc2626' }}>
              {savedDocs.length === 0 ? 'No documents uploaded.' : 'No Policy / Master Circular documents uploaded yet.'}
            </span>
          ) : (
            <select
              value={selectedDocId || ''}
              onChange={(e) => {
                setSelectedDocId(e.target.value || null)
                setMessages([])
                setError(null)
              }}
              style={{
                padding: '4px 8px',
                fontSize: '12px',
                border: '1px solid var(--line, #e2e8f0)',
                borderRadius: '3px',
                backgroundColor: '#fff',
                minWidth: '180px'
              }}
            >
              {comparisonDocs.map((d) => (
                <option key={d.doc_id} value={d.doc_id}>
                  {d.filename || d.title} ({displayDocType(d.doc_type)})
                </option>
              ))}
            </select>
          )}
        </div>

        {/* Policy / Master Circular version */}
        {docVersions.length > 0 && (
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            <span style={{ fontSize: '11px', fontWeight: 600, color: 'var(--muted, #64748b)', textTransform: 'uppercase' }}>
              Version:
            </span>
            <select
              value={selectedVersion || ''}
              onChange={(e) => setSelectedVersion(Number(e.target.value))}
              style={{
                padding: '4px 8px',
                fontSize: '12px',
                border: '1px solid var(--line, #e2e8f0)',
                borderRadius: '3px',
                backgroundColor: '#fff'
              }}
            >
              {docVersions.map((v) => (
                <option key={v.version_num} value={v.version_num}>
                  v{v.version_num} {v.is_active ? '(Active)' : ''}
                </option>
              ))}
            </select>
          </div>
        )}

        {/* Main Regulatory Document baseline */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <span style={{ fontSize: '11px', fontWeight: 600, color: 'var(--muted, #64748b)', textTransform: 'uppercase' }}>
            Main Regulatory Document:
          </span>
          {baselines.length === 0 ? (
            <span style={{ fontSize: '12px', color: 'var(--muted)' }}>Default (All active regulations)</span>
          ) : (
            <select
              value={selectedBaselineId || ''}
              onChange={(e) => {
                setSelectedBaselineId(e.target.value || null)
                setMessages([])
              }}
              style={{
                padding: '4px 8px',
                fontSize: '12px',
                border: '1px solid var(--line, #e2e8f0)',
                borderRadius: '3px',
                backgroundColor: '#fff',
                minWidth: '200px'
              }}
            >
              {baselines.map((b) => (
                <option key={b.baseline_id} value={b.baseline_id}>
                  {b.baseline_name} {b.is_active ? '★ (Active)' : ''}
                </option>
              ))}
            </select>
          )}
        </div>
      </div>

      {error && <div className="error-banner">{error}</div>}

      <div className="chat-log" ref={logRef}>
        {messages.length === 0 && (
          <div className="chat-typing">
            {savedDocs.length === 0
              ? 'Upload a Main Regulatory Document and a Policy / Master Circular document through Document Management to begin.'
              : comparisonDocs.length === 0
              ? 'Upload a Policy / Master Circular document to compare against your Main Regulatory Document.'
              : selectedDocId
              ? `Querying: ${selectedDoc?.filename || selectedDocId} (v${selectedVersion || 1}) against ${selectedBase?.baseline_name || 'Active Baseline'}. Ask any compliance or dependency question.`
              : 'Select a saved Policy / Master Circular document above to start.'}
          </div>
        )}
        {messages.map((m, i) => (
          <div className={`chat-bubble ${m.role}`} key={i}>
            <div style={{ whiteSpace: 'pre-wrap', lineHeight: '1.5' }}>{m.content}</div>
            {m.role === 'assistant' && m.sources && m.sources.length > 0 && (
              <div style={{
                marginTop: '10px',
                paddingTop: '8px',
                borderTop: '1px solid rgba(0,0,0,0.1)',
                fontSize: '11px'
              }}>
                <div style={{ fontWeight: 600, color: 'var(--ink)', marginBottom: '4px' }}>
                  Grounded Evidence Paths:
                </div>
                {m.sources.map((s, idx) => (
                  <div key={idx} style={{
                    marginBottom: '4px',
                    padding: '4px 8px',
                    backgroundColor: 'rgba(0,0,0,0.03)',
                    borderRadius: '3px'
                  }}>
                    <strong>Policy / Circular {s.policy_id}</strong> &rarr;{' '}
                    <span style={{
                      fontWeight: 600,
                      color: s.relationship === 'CONFLICTS_WITH' ? '#c0392b' : s.relationship === 'COMPLIES_WITH' ? '#27ae60' : '#2980b9'
                    }}>
                      [{s.relationship}]
                    </span>{' '}
                    &rarr; Main Regulatory {s.regulatory_id}
                    {s.reasoning && <div style={{ color: 'var(--muted)', marginTop: '2px' }}>{s.reasoning}</div>}
                  </div>
                ))}
              </div>
            )}
          </div>
        ))}
        {isSending && <div className="chat-typing">Reasoning against knowledge graph & clauses…</div>}
      </div>

      <div className="chat-input-row">
        <input
          type="text"
          placeholder={selectedDocId ? 'e.g. Which Policy / Master Circular clauses are affected by the latest requirement?' : 'Select a document above first'}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => { if (e.key === 'Enter') handleSend() }}
          disabled={!selectedDocId || savedDocs.length === 0}
        />
        <button
          className="btn btn-primary"
          onClick={handleSend}
          disabled={isSending || !input.trim() || !selectedDocId || savedDocs.length === 0}
        >
          Ask
        </button>
      </div>
    </div>
  )
}
