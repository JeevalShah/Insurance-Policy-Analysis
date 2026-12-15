import React, { useState, useRef, useEffect } from 'react'
import {
  sendChatMessage,
  getChatConversations,
  createChatConversation,
  getChatConversation,
  deleteChatConversation,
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
  const [conversations, setConversations] = useState([])
  const [currentConversationId, setCurrentConversationId] = useState(null)
  const [isLoadingConversation, setIsLoadingConversation] = useState(false)

  // Document and version selectors
  const [savedDocs, setSavedDocs] = useState([])
  const [selectedDocId, setSelectedDocId] = useState(null)
  const [docVersions, setDocVersions] = useState([])
  const [selectedVersion, setSelectedVersion] = useState(null)

  // Regulatory baseline selector
  const [baselines, setBaselines] = useState([])
  const [selectedBaselineId, setSelectedBaselineId] = useState(null)
  const [loadingDocs, setLoadingDocs] = useState(true)

  // Slash-command explicit document/version selector (Mode A / Mode B / Mode C)
  const [slashSelectedDocs, setSlashSelectedDocs] = useState([])
  const [slashOpen, setSlashOpen] = useState(false)
  const [slashFilter, setSlashFilter] = useState('')
  const inputRef = useRef(null)

  // Fetch documents and baselines on mount
  useEffect(() => {
    async function loadMetadata() {
      setLoadingDocs(true)
      try {
        const [docs, baseList, savedConversations] = await Promise.all([
          getUserDocuments(null, true),
          getRegulatoryBaselines(),
          getChatConversations(),
        ])
        setSavedDocs(docs)
        setBaselines(baseList)
        setConversations(savedConversations)

        // Find active baseline
        const activeBase = baseList.find((b) => b.is_active === 1) || baseList[0]
        if (activeBase) setSelectedBaselineId(activeBase.baseline_id)

        if (savedConversations.length > 0) {
          await openConversation(savedConversations[0].conversation_id)
        } else {
          // Start with the latest saved policy and active baseline for a new chat.
          const policyDocs = docs.filter((d) => d.doc_type === 'policy')
          const initialDoc = policyDocs.length > 0 ? policyDocs[0] : docs[0]
          if (initialDoc) {
            setSelectedDocId(initialDoc.doc_id)
            setSelectedVersion(initialDoc.current_version)
          }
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
          setSelectedVersion((current) => (
            vers.some((version) => version.version_num === current)
              ? current
              : doc?.current_version || vers[vers.length - 1].version_num
          ))
        }
      })
      .catch((e) => console.warn('Could not fetch versions for doc:', e))
  }, [selectedDocId, savedDocs])

  useEffect(() => {
    if (logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight
    }
  }, [messages, isSending])

  async function refreshConversations() {
    try {
      setConversations(await getChatConversations())
    } catch (err) {
      console.warn('Could not refresh saved conversations:', err)
    }
  }

  function startNewConversation() {
    setCurrentConversationId(null)
    setMessages([])
    setError(null)
  }

  async function openConversation(conversationId) {
    if (!conversationId) {
      startNewConversation()
      return
    }
    setIsLoadingConversation(true)
    setError(null)
    try {
      const conversation = await getChatConversation(conversationId)
      setCurrentConversationId(conversation.conversation_id)
      setMessages((conversation.messages || []).map((item) => ({
        role: item.role,
        content: item.content,
        sources: item.sources || [],
      })))
      setSelectedDocId(conversation.doc_id)
      setSelectedVersion(conversation.policy_version)
      setSelectedBaselineId(conversation.baseline_id || null)
    } catch (err) {
      setError(extractErrorMessage(err))
    } finally {
      setIsLoadingConversation(false)
    }
  }

  async function removeCurrentConversation() {
    if (!currentConversationId) return
    if (!window.confirm('Delete this saved conversation and its transcript permanently?')) return
    setIsLoadingConversation(true)
    setError(null)
    try {
      await deleteChatConversation(currentConversationId)
      startNewConversation()
      await refreshConversations()
    } catch (err) {
      setError(extractErrorMessage(err))
    } finally {
      setIsLoadingConversation(false)
    }
  }

  function handleInputChange(e) {
    const val = e.target.value
    setInput(val)
    const slashMatch = val.match(/(?:^|\s)\/([^\s]*)$/)
    if (slashMatch) {
      setSlashOpen(true)
      setSlashFilter((slashMatch[1] || '').toLowerCase())
    } else {
      setSlashOpen(false)
      setSlashFilter('')
    }
  }

  function addSlashDocument(doc, versionNum) {
    const ver = versionNum ?? doc.current_version ?? 1
    setSlashSelectedDocs((prev) => {
      if (prev.some((d) => d.doc_id === doc.doc_id && d.version === ver)) {
        return prev
      }
      return [
        ...prev,
        {
          doc_id: doc.doc_id,
          version: ver,
          filename: doc.filename || doc.title || doc.doc_id,
          doc_type: doc.doc_type || 'policy',
        },
      ]
    })
    setInput((prev) => prev.replace(/(?:^|\s)\/[^\s]*$/, '').trimStart())
    setSlashOpen(false)
    setSlashFilter('')
    if (inputRef.current) inputRef.current.focus()
  }

  function removeSlashDocument(docId, versionNum) {
    setSlashSelectedDocs((prev) => prev.filter((d) => !(d.doc_id === docId && d.version === versionNum)))
  }

  function swapSlashOrder() {
    setSlashSelectedDocs((prev) => (prev.length === 2 ? [prev[1], prev[0]] : prev))
  }

  async function handleSend() {
    const message = input.trim()
    if (!message || isSending) return

    const hasExplicitSlashSelection = slashSelectedDocs.length > 0
    if (!hasExplicitSlashSelection && !selectedDocId) {
      setError('Select a saved Policy / Master Circular document or use / to select document(s) before asking a question.')
      return
    }

    setMessages((prev) => [...prev, { role: 'user', content: message }])
    setInput('')
    setSlashOpen(false)
    setSlashFilter('')
    setIsSending(true)
    setError(null)

    const isSameDocTwoVersions = (
      slashSelectedDocs.length === 2
      && slashSelectedDocs[0].doc_id === slashSelectedDocs[1].doc_id
    )
    const payloadSelectedDocs = hasExplicitSlashSelection
      ? slashSelectedDocs.map((d, idx) => ({
          doc_id: d.doc_id,
          version: d.version,
          ...(isSameDocTwoVersions ? { role: idx === 0 ? 'previous' : 'new' } : {}),
        }))
      : null

    let activeConversationId = hasExplicitSlashSelection ? null : currentConversationId
    try {
      if (!hasExplicitSlashSelection && !activeConversationId && selectedDocId) {
        const conversation = await createChatConversation(
          selectedDocId,
          selectedVersion,
          selectedBaselineId,
        )
        activeConversationId = conversation.conversation_id
        setCurrentConversationId(activeConversationId)
      }

      const data = await sendChatMessage(
        sessionId,
        message,
        hasExplicitSlashSelection ? messages.slice(-6).map((m) => ({ role: m.role, content: m.content })) : [],
        hasExplicitSlashSelection ? null : selectedDocId,
        hasExplicitSlashSelection ? null : selectedVersion,
        hasExplicitSlashSelection ? null : selectedBaselineId,
        activeConversationId,
        payloadSelectedDocs,
      )
      setMessages((prev) => [...prev, {
        role: 'assistant',
        content: data.answer,
        sources: data.sources || [],
        evidenceStrength: data?.context_used?.evidence_strength || null,
        mode: data?.context_used?.mode || null,
      }])
      if (!hasExplicitSlashSelection) {
        refreshConversations()
      }
    } catch (err) {
      setError(extractErrorMessage(err))
      if (!hasExplicitSlashSelection) {
        refreshConversations()
      }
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
        Answers are grounded in pre-computed knowledge graph relationships and source clauses. For a same-document
        version comparison, name both versions; to compare separate saved Policy / Master Circular files, mention
        both filenames or name the second file alongside the selected document.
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
                setSelectedVersion(null)
                setCurrentConversationId(null)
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
              onChange={(e) => {
                setSelectedVersion(Number(e.target.value))
                setCurrentConversationId(null)
                setMessages([])
              }}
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
                setCurrentConversationId(null)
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

      <div style={{
        display: 'flex',
        alignItems: 'center',
        gap: '8px',
        flexWrap: 'wrap',
        marginBottom: '16px',
        padding: '10px 12px',
        backgroundColor: '#fff',
        border: '1px solid var(--line, #e2e8f0)',
        borderRadius: '4px',
      }}>
        <label htmlFor="saved-chat-conversations" style={{ fontSize: '11px', fontWeight: 600, color: 'var(--muted, #64748b)', textTransform: 'uppercase' }}>
          Saved conversations:
        </label>
        <select
          id="saved-chat-conversations"
          value={currentConversationId || ''}
          onChange={(e) => openConversation(e.target.value)}
          disabled={isLoadingConversation || isSending}
          style={{ padding: '6px 8px', border: '1px solid var(--line, #e2e8f0)', borderRadius: '3px', minWidth: '240px', maxWidth: '100%' }}
        >
          <option value="">New conversation</option>
          {conversations.map((conversation) => (
            <option key={conversation.conversation_id} value={conversation.conversation_id}>
              {conversation.title || 'Saved conversation'}
            </option>
          ))}
        </select>
        <button
          className="btn btn-secondary"
          type="button"
          onClick={startNewConversation}
          disabled={isLoadingConversation || isSending}
          style={{ padding: '6px 10px', fontSize: '12px' }}
        >
          New chat
        </button>
        <button
          className="btn btn-secondary"
          type="button"
          onClick={removeCurrentConversation}
          disabled={!currentConversationId || isLoadingConversation || isSending}
          style={{ padding: '6px 10px', fontSize: '12px', color: currentConversationId ? '#b91c1c' : undefined }}
        >
          Delete transcript
        </button>
        {isLoadingConversation && <span style={{ fontSize: '12px', color: 'var(--muted)' }}>Loading…</span>}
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
            {m.role === 'assistant' && m.evidenceStrength && (
              <div style={{ marginBottom: '6px', fontSize: '11px', fontWeight: 600, color: m.evidenceStrength === 'INSUFFICIENT' ? '#b91c1c' : m.evidenceStrength === 'PARTIAL' ? '#b45309' : '#047857' }}>
                Evidence: {m.evidenceStrength}{m.mode ? ` · ${m.mode.replace(/_/g, ' ').toUpperCase()}` : ''}
              </div>
            )}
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
                    <strong>{s.policy_id || s.source_doc}</strong> &rarr;{' '}
                    <span style={{
                      fontWeight: 600,
                      color: s.relationship === 'CONFLICTS_WITH' || s.relationship === 'CONTRADICTION' ? '#c0392b' : s.relationship === 'COMPLIES_WITH' || s.relationship === 'EQUIVALENT' ? '#27ae60' : '#2980b9'
                    }}>
                      [{s.relationship}]
                    </span>{' '}
                    &rarr; {s.regulatory_id || s.source_doc}
                    {s.reasoning && <div style={{ color: 'var(--muted)', marginTop: '2px' }}>{s.reasoning}</div>}
                  </div>
                ))}
              </div>
            )}
          </div>
        ))}
        {isSending && <div className="chat-typing">Reasoning against knowledge graph & clauses…</div>}
      </div>

      {/* Slash-command selected documents bar */}
      <div style={{ marginTop: '10px', marginBottom: '6px', display: 'flex', flexWrap: 'wrap', gap: '6px', alignItems: 'center' }}>
        <button
          type="button"
          className="btn btn-secondary"
          style={{ padding: '4px 8px', fontSize: '11px' }}
          onClick={() => { setSlashOpen((o) => !o); setSlashFilter('') }}
          disabled={savedDocs.length === 0}
        >
          / Select Doc(s)
        </button>
        {slashSelectedDocs.map((d, idx) => {
          const isVersionPair = slashSelectedDocs.length === 2 && slashSelectedDocs[0].doc_id === slashSelectedDocs[1].doc_id
          const roleLabel = isVersionPair ? (idx === 0 ? 'Prev' : 'New') : null
          return (
            <span
              key={`${d.doc_id}:${d.version}`}
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: '6px',
                padding: '3px 8px',
                fontSize: '11px',
                borderRadius: '12px',
                backgroundColor: '#e0f2fe',
                border: '1px solid #7dd3fc',
                color: '#0369a1',
              }}
            >
              {roleLabel && <strong>[{roleLabel}]</strong>}
              <span>{d.filename} (v{d.version})</span>
              <button
                type="button"
                aria-label={`Remove ${d.filename}`}
                onClick={() => removeSlashDocument(d.doc_id, d.version)}
                style={{ border: 'none', background: 'transparent', cursor: 'pointer', fontWeight: 700, color: '#0369a1', padding: 0 }}
              >
                ×
              </button>
            </span>
          )
        })}
        {slashSelectedDocs.length === 2 && slashSelectedDocs[0].doc_id === slashSelectedDocs[1].doc_id && (
          <button
            type="button"
            className="btn btn-secondary"
            style={{ padding: '3px 8px', fontSize: '11px' }}
            onClick={swapSlashOrder}
            title="Swap Previous and New version order"
          >
            ⇄ Swap Prev/New
          </button>
        )}
        {slashSelectedDocs.length > 0 && (
          <button
            type="button"
            className="btn btn-secondary"
            style={{ padding: '3px 8px', fontSize: '11px' }}
            onClick={() => setSlashSelectedDocs([])}
          >
            Clear
          </button>
        )}
      </div>

      {/* Slash-command autocomplete menu */}
      {slashOpen && savedDocs.length > 0 && (
        <div style={{
          marginBottom: '8px',
          maxHeight: '200px',
          overflowY: 'auto',
          border: '1px solid var(--line, #e2e8f0)',
          borderRadius: '4px',
          backgroundColor: '#fff',
          padding: '6px',
          boxShadow: '0 4px 12px rgba(0,0,0,0.08)',
        }}>
          <div style={{ fontSize: '11px', fontWeight: 600, color: 'var(--muted)', marginBottom: '4px' }}>
            Select document & version (isolated scope):
          </div>
          {savedDocs
            .filter((doc) => {
              if (!slashFilter) return true
              const hay = `${doc.filename || ''} ${doc.title || ''} ${doc.doc_id || ''}`.toLowerCase()
              return hay.includes(slashFilter)
            })
            .map((doc) => {
              const versions = (doc.versions && doc.versions.length > 0)
                ? doc.versions
                : [{ version_num: doc.current_version || 1, is_active: true }]
              return (
                <div key={doc.doc_id} style={{ padding: '4px 6px', borderBottom: '1px solid #f1f5f9', display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                  <div style={{ fontSize: '12px' }}>
                    <strong>{doc.filename || doc.title}</strong>{' '}
                    <span style={{ color: 'var(--muted)', fontSize: '11px' }}>({displayDocType(doc.doc_type)})</span>
                  </div>
                  <div style={{ display: 'flex', gap: '4px', flexWrap: 'wrap' }}>
                    {versions.map((v) => (
                      <button
                        key={v.version_num}
                        type="button"
                        className="btn btn-secondary"
                        style={{ padding: '2px 7px', fontSize: '11px' }}
                        onClick={() => addSlashDocument(doc, v.version_num)}
                      >
                        v{v.version_num}{v.is_active ? ' ★' : ''}
                      </button>
                    ))}
                  </div>
                </div>
              )
            })}
        </div>
      )}

      <div className="chat-input-row">
        <input
          ref={inputRef}
          type="text"
          placeholder={
            slashSelectedDocs.length > 0
              ? `Querying ${slashSelectedDocs.length} selected doc(s) — type / to add more`
              : selectedDocId
              ? 'Type / to select documents, or ask about the selected document...'
              : 'Type / to select documents or select one above first'
          }
          value={input}
          onChange={handleInputChange}
          onKeyDown={(e) => {
            if (e.key === 'Escape' && slashOpen) {
              setSlashOpen(false)
              return
            }
            if (e.key === 'Enter') handleSend()
          }}
          disabled={(!selectedDocId && slashSelectedDocs.length === 0 && savedDocs.length === 0)}
        />
        <button
          className="btn btn-primary"
          onClick={handleSend}
          disabled={isSending || !input.trim() || (!selectedDocId && slashSelectedDocs.length === 0)}
        >
          Ask
        </button>
      </div>
    </div>
  )
}
