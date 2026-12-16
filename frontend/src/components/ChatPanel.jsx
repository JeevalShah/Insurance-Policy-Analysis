import React, { useState, useRef, useEffect } from 'react'
import {
  sendChatMessage,
  getChatConversations,
  getChatConversation,
  deleteChatConversation,
  getUserDocuments,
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
  const [activeSavedContext, setActiveSavedContext] = useState(null)
  const [isLoadingConversation, setIsLoadingConversation] = useState(false)

  // Uploaded documents catalog for the / slash-command selector
  const [savedDocs, setSavedDocs] = useState([])
  const [loadingDocs, setLoadingDocs] = useState(true)

  // Slash-command explicit document/version selector (Mode A / Mode B / Mode C)
  const [slashSelectedDocs, setSlashSelectedDocs] = useState([])
  const [slashOpen, setSlashOpen] = useState(false)
  const [slashFilter, setSlashFilter] = useState('')
  const inputRef = useRef(null)

  // Fetch uploaded documents (with versions) and saved conversations on mount
  useEffect(() => {
    async function loadMetadata() {
      setLoadingDocs(true)
      try {
        const [docs, savedConversations] = await Promise.all([
          getUserDocuments(null, true),
          getChatConversations(),
        ])
        setSavedDocs(docs)
        setConversations(savedConversations)

        if (savedConversations.length > 0) {
          await openConversation(savedConversations[0].conversation_id)
        }
      } catch (e) {
        console.warn('Failed to load chat metadata:', e)
      } finally {
        setLoadingDocs(false)
      }
    }
    loadMetadata()
  }, [])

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
    setActiveSavedContext(null)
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
      setActiveSavedContext({
        doc_id: conversation.doc_id || null,
        policy_version: conversation.policy_version || null,
        baseline_id: conversation.baseline_id || null,
      })
      setSlashSelectedDocs([])
      setMessages((conversation.messages || []).map((item) => ({
        role: item.role,
        content: item.content,
        sources: item.sources || [],
      })))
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
    setCurrentConversationId(null)
    setActiveSavedContext(null)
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
    const useSavedContext = !hasExplicitSlashSelection && Boolean(currentConversationId && activeSavedContext?.doc_id)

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

    const activeConversationId = useSavedContext ? currentConversationId : null
    try {
      const data = await sendChatMessage(
        sessionId,
        message,
        !useSavedContext ? messages.slice(-6).map((m) => ({ role: m.role, content: m.content })) : [],
        useSavedContext ? activeSavedContext.doc_id : null,
        useSavedContext ? activeSavedContext.policy_version : null,
        useSavedContext ? activeSavedContext.baseline_id : null,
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
      if (useSavedContext) {
        refreshConversations()
      }
    } catch (err) {
      setError(extractErrorMessage(err))
      if (useSavedContext) {
        refreshConversations()
      }
    } finally {
      setIsSending(false)
    }
  }

  return (
    <div className="chat-panel">
      <span className="eyebrow">Graph RAG Intelligence</span>
      <h1 className="page-title">Version-Aware Regulatory Chatbot</h1>
      <p className="page-lede">
        Type <strong>/</strong> in the message box below to select one document (single-doc QA), two documents
        (inter-document or regulatory-to-policy comparison), or two versions of the same document (inter-version diff).
        Leave unselected to query across your general compliance corpus.
      </p>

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
            {loadingDocs
              ? 'Loading uploaded documents…'
              : savedDocs.length === 0
              ? 'Upload documents through Document Management, or ask a general compliance question below.'
              : slashSelectedDocs.length > 0
              ? `Scoped to ${slashSelectedDocs.map((d) => `${d.filename} (v${d.version})`).join(' vs ')}. Ask your question below.`
              : 'Use / in the chat input to explicitly select documents/versions, or ask a general question across your compliance corpus.'}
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
              <span>{d.filename}</span>
              <span style={{ opacity: 0.85 }}>· {displayDocType(d.doc_type)} · v{d.version}</span>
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
              : 'Type / to select document(s) & versions, or ask a general RAG question...'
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
          disabled={isSending}
        />
        <button
          className="btn btn-primary"
          onClick={handleSend}
          disabled={isSending || !input.trim()}
        >
          Ask
        </button>
      </div>
    </div>
  )
}
