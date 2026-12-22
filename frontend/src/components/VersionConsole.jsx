import React, { useState, useEffect } from 'react'
import ForceGraph2D from 'react-force-graph-2d'
import {
  getUserDocuments,
  uploadVersionDocument,
  getDocumentVersions,
  getDocumentHistory,
  computeVersionDiff,
  executeVersionRollback,
  getVersionGraph,
  getRegulatoryBaselines,
  getActiveRegulatoryBaseline,
  setActiveRegulatoryBaseline,
  flagForReview,
  extractErrorMessage,
} from '../api.js'

function displayDocType(docType) {
  return docType === 'regulatory' ? 'Main Regulatory Document' : 'Policy / Master Circular'
}

export default function VersionConsole({ user, onReviewFlagged }) {
  const [activeTab, setActiveTab] = useState('documents') // 'documents' | 'upload' | 'diff' | 'graph'
  const [documents, setDocuments] = useState([])
  const [selectedDocId, setSelectedDocId] = useState(null)
  const [docVersions, setDocVersions] = useState([])
  const [selectedGraphDocId, setSelectedGraphDocId] = useState(null)
  const [graphDocVersions, setGraphDocVersions] = useState([])
  const [docHistory, setDocHistory] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  // Regulatory Baselines State
  const [baselines, setBaselines] = useState([])
  const [selectedBaselineId, setSelectedBaselineId] = useState(null)

  // Isolated Review Flagging State
  const [flagNote, setFlagNote] = useState('')
  const [flagging, setFlagging] = useState(false)
  const [flagFeedback, setFlagFeedback] = useState(null)

  const handleFlagReview = async ({ graphId, clauseId = null, titleSummary, changeType = 'FLAGGED', severity = 'MEDIUM', note = '' }) => {
    setFlagging(true)
    setFlagFeedback(null)
    try {
      const res = await flagForReview({
        graph_id: graphId,
        clause_id: clauseId,
        title_summary: titleSummary,
        change_type: changeType,
        severity,
        comment: note,
        actor_name: user?.username || '',
      })
      setFlagFeedback({
        ok: true,
        text: res.already_flagged ? 'Already in Reviews queue (note logged).' : 'Flagged for Review.',
      })
      setFlagNote('')
      if (onReviewFlagged) onReviewFlagged()
    } catch (err) {
      setFlagFeedback({
        ok: false,
        text: `Could not flag: ${extractErrorMessage(err)}`,
      })
    } finally {
      setFlagging(false)
    }
  }

  // Upload Form State
  const [uploadMode, setUploadMode] = useState('new') // 'new' | 'update'
  const [targetDocId, setTargetDocId] = useState('')
  const [docType, setDocType] = useState('policy')
  const [explicitDocId, setExplicitDocId] = useState('')
  const [isAmendment, setIsAmendment] = useState(false)
  const [parentDocId, setParentDocId] = useState('')
  const [selectedFile, setSelectedFile] = useState(null)
  const [uploadProgressStep, setUploadProgressStep] = useState(null)
  const [uploadResult, setUploadResult] = useState(null)

  // Diff & Rollback State
  const [diffOldVer, setDiffOldVer] = useState(1)
  const [diffNewVer, setDiffNewVer] = useState(2)
  const [diffManifest, setDiffManifest] = useState(null)
  const [diffLoading, setDiffLoading] = useState(false)
  const [rollbackReport, setRollbackReport] = useState(null)

  // Graph State
  const [graphData, setGraphData] = useState({ nodes: [], links: [] })
  const [graphLoading, setGraphLoading] = useState(false)
  const [selectedGraphVersion, setSelectedGraphVersion] = useState(null)
  const [selectedGraphElement, setSelectedGraphElement] = useState(null)
  const [selectedBase, setSelectedBase] = useState(null);

  useEffect(() => {
    setFlagFeedback(null)
  }, [selectedGraphElement, uploadResult])

  // Load user documents and baselines on mount or user change
  useEffect(() => {
    if (user) {
      loadDocuments()
      loadBaselines()
    } else {
      setDocuments([])
      setSelectedDocId(null)
      setSelectedGraphDocId(null)
      setGraphDocVersions([])
      setBaselines([])
    }
  }, [user])

  async function loadBaselines() {
    try {
      const baseList = await getRegulatoryBaselines()
      setBaselines(baseList)
      const activeBase = baseList.find((b) => b.is_active === 1) || baseList[0]
      if (activeBase && !selectedBaselineId) setSelectedBaselineId(activeBase.baseline_id)
    } catch (e) {
      console.warn('Could not load baselines:', e)
    }
  }

  async function loadDocuments() {
    setLoading(true)
    setError(null)
    try {
      const docs = await getUserDocuments()
      setDocuments(docs)
      const comparisonDocs = docs.filter((doc) => doc.doc_type !== 'regulatory')
      const graphDoc = comparisonDocs.find((doc) => doc.doc_id === selectedGraphDocId) || comparisonDocs[0]
      if (graphDoc) {
        setSelectedGraphDocId(graphDoc.doc_id)
        loadGraphDocDetails(graphDoc.doc_id, graphDoc.current_version)
      } else if (comparisonDocs.length === 0) {
        setSelectedGraphDocId(null)
        setGraphDocVersions([])
        setGraphData({ nodes: [], links: [], edges: [] })
      }
      if (docs.length > 0 && !selectedDocId) {
        setSelectedDocId(docs[0].doc_id)
        loadDocDetails(docs[0].doc_id)
      }
    } catch (err) {
      setError(extractErrorMessage(err))
    } finally {
      setLoading(false)
    }
  }

  async function loadDocDetails(docId) {
    if (!docId) return
    try {
      const [versions, history] = await Promise.all([
        getDocumentVersions(docId),
        getDocumentHistory(docId),
      ])
      setDocVersions(versions)
      setDocHistory(history)
      if (versions.length >= 2) {
        setDiffOldVer(versions[versions.length - 2].version_num)
        setDiffNewVer(versions[versions.length - 1].version_num)
      } else if (versions.length === 1) {
        setDiffOldVer(versions[0].version_num)
        setDiffNewVer(versions[0].version_num)
      }
    } catch (err) {
      console.error('Failed to load document details', err)
    }
  }

  async function loadGraphDocDetails(docId, currentVersion = null) {
    if (!docId) {
      setGraphDocVersions([])
      setSelectedGraphVersion(null)
      return
    }
    try {
      const versions = await getDocumentVersions(docId)
      setGraphDocVersions(versions)
      const activeVersion = versions.find((version) => version.is_active)?.version_num
      setSelectedGraphVersion(currentVersion || activeVersion || versions.at(-1)?.version_num || null)
    } catch (err) {
      console.error('Failed to load comparison document versions', err)
      setGraphDocVersions([])
    }
  }

  function handleSelectGraphDoc(docId) {
    setSelectedGraphDocId(docId)
    setSelectedGraphElement(null)
    const selected = documents.find((doc) => doc.doc_id === docId)
    loadGraphDocDetails(docId, selected?.current_version)
  }

  function handleSelectDoc(docId) {
    setSelectedDocId(docId)
    setTargetDocId(docId)
    setSelectedGraphElement(null)
    loadDocDetails(docId)
  }

  // Handle Document Upload / Incremental Update
  async function handleUploadSubmit(e) {
    e.preventDefault()
    if (!selectedFile) {
      setError('Please select a file to upload.')
      return
    }

    setError(null)
    setUploadResult(null)
    setUploadProgressStep('Resolving document identity and checking existing versions…')

    const formData = new FormData()
    formData.append('file', selectedFile)
    formData.append('doc_type', docType)

    if (uploadMode === 'update' && targetDocId) {
      formData.append('target_doc_id', targetDocId)
    } else if (explicitDocId) {
      formData.append('doc_id', explicitDocId)
    }

    if (docType === 'regulatory' && isAmendment) {
      formData.append('is_amendment', 'true')
      if (parentDocId) formData.append('parent_doc_id', parentDocId)
    }

    let stepTimer1 = null
    let stepTimer2 = null
    try {
      stepTimer1 = setTimeout(() => setUploadProgressStep('Comparing content fingerprints & detecting changes…'), 300)
      stepTimer2 = setTimeout(() => setUploadProgressStep('Executing targeted graph update & reusing embeddings…'), 700)

      const result = await uploadVersionDocument(formData)
      setUploadResult(result)
      setSelectedFile(null)

      // Refresh documents and baselines
      await Promise.all([loadDocuments(), loadBaselines()])
      if (result.document_id) {
        setSelectedDocId(result.document_id)
        loadDocDetails(result.document_id)
        if (result.doc_type === 'policy' || (uploadMode === 'new' && docType === 'policy')) {
          setSelectedGraphDocId(result.document_id)
          loadGraphDocDetails(result.document_id, result.version_num || result.new_version || 1)
        }
      }
      if (result.baseline_id) {
        setSelectedBaselineId(result.baseline_id)
      }
    } catch (err) {
      setError(extractErrorMessage(err))
    } finally {
      if (stepTimer1) clearTimeout(stepTimer1)
      if (stepTimer2) clearTimeout(stepTimer2)
      setUploadProgressStep(null)
    }
  }

  // Run Version Diff
  async function handleRunDiff() {
    if (!selectedDocId) return
    setDiffLoading(true)
    setError(null)
    try {
      const manifest = await computeVersionDiff(selectedDocId, parseInt(diffOldVer), parseInt(diffNewVer))
      setDiffManifest(manifest)
    } catch (err) {
      setError(extractErrorMessage(err))
    } finally {
      setDiffLoading(false)
    }
  }

  // Execute Rollback
  async function handleRollback(dryRun = true) {
    if (!selectedDocId || !diffOldVer) return
    setLoading(true)
    setError(null)
    try {
      const report = await executeVersionRollback(selectedDocId, parseInt(diffOldVer), dryRun)
      setRollbackReport(report)
      if (!dryRun) {
        await Promise.all([loadDocuments(), loadBaselines()])
        loadDocDetails(selectedDocId)
      }
    } catch (err) {
      setError(extractErrorMessage(err))
    } finally {
      setLoading(false)
    }
  }

  // Load Document Knowledge Graph for Selected Baseline & Version
  async function handleLoadGraph() {
    if (!selectedGraphDocId) {
      setGraphData({ nodes: [], links: [], edges: [] })
      return
    }
    setGraphLoading(true)
    setSelectedGraphElement(null)
    try {
      const data = await getVersionGraph(selectedGraphDocId, selectedBaselineId, selectedGraphVersion)
      const rawNodes = Array.isArray(data?.nodes) ? data.nodes : []
      const rawEdges = Array.isArray(data?.edges) ? data.edges : (Array.isArray(data?.links) ? data.links : [])
      const nodeIds = new Set(rawNodes.map(n => n.id))
      const validLinks = rawEdges.filter(l => {
        const src = typeof l.source === 'object' ? l.source?.id : l.source
        const tgt = typeof l.target === 'object' ? l.target?.id : l.target
        return nodeIds.has(src) && nodeIds.has(tgt)
      })
      setGraphData({
        ...data,
        nodes: rawNodes,
        links: validLinks,
        edges: validLinks
      })
    } catch (err) {
      console.error('Failed to load version graph', err)
      setGraphData({ nodes: [], links: [], edges: [] })
    } finally {
      setGraphLoading(false)
    }
  }

  useEffect(() => {
    if (activeTab === 'graph' && selectedGraphDocId) {
      handleLoadGraph()
    }
  }, [activeTab, selectedGraphDocId, selectedBaselineId, selectedGraphVersion])

  if (!user) {
    return (
      <div className="empty-state" style={{ padding: '60px 20px', textAlign: 'center' }}>
        <div style={{ fontSize: '32px', marginBottom: '16px' }}>🔐</div>
        <h2>Multi-User Version-Aware Workspace</h2>
        <p style={{ maxWidth: '500px', margin: '0 auto 24px', color: 'var(--muted)' }}>
          Please sign in or create an account using the top bar to access isolated documents,
          automatic version tracking, intelligent graph reuse, and targeted incremental updates.
        </p>
      </div>
    )
  }

  const selectedDoc = documents.find((d) => d.doc_id === selectedDocId)

  return (
    <section className="version-console" style={{ marginTop: '24px' }}>
      {/* Metrics Banner */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
        gap: '16px',
        marginBottom: '24px'
      }}>
        <div style={{ backgroundColor: '#fff', border: '1px solid var(--line)', padding: '16px', borderRadius: '4px' }}>
          <div style={{ fontSize: '11px', textTransform: 'uppercase', color: 'var(--muted)', fontWeight: 600 }}>
            Registered Documents
          </div>
          <div style={{ fontSize: '24px', fontWeight: 600, color: 'var(--ink)', marginTop: '4px' }}>
            {documents.length}
          </div>
        </div>

        <div style={{ backgroundColor: '#fff', border: '1px solid var(--line)', padding: '16px', borderRadius: '4px' }}>
          <div style={{ fontSize: '11px', textTransform: 'uppercase', color: 'var(--muted)', fontWeight: 600 }}>
            Active Document Versions
          </div>
          <div style={{ fontSize: '24px', fontWeight: 600, color: 'var(--ink)', marginTop: '4px' }}>
            {documents.reduce((acc, d) => acc + (d.current_version || 1), 0)}
          </div>
        </div>

        <div style={{ backgroundColor: '#fff', border: '1px solid var(--line)', padding: '16px', borderRadius: '4px' }}>
          <div style={{ fontSize: '11px', textTransform: 'uppercase', color: 'var(--muted)', fontWeight: 600 }}>
            Ownership & Isolation
          </div>
          <div style={{ fontSize: '14px', fontWeight: 600, color: '#16a34a', marginTop: '8px' }}>
            ✓ Scoped to {user.username}
          </div>
        </div>
      </div>

      {/* Console Tab Navigation */}
      <div style={{ display: 'flex', borderBottom: '2px solid var(--line)', marginBottom: '24px', gap: '8px' }}>
        <button
          onClick={() => setActiveTab('documents')}
          style={{
            padding: '10px 18px',
            background: 'none',
            border: 'none',
            borderBottom: activeTab === 'documents' ? '2px solid var(--ink)' : '2px solid transparent',
            color: activeTab === 'documents' ? 'var(--ink)' : 'var(--muted)',
            fontWeight: 600,
            cursor: 'pointer',
            fontSize: '14px',
            marginBottom: '-2px',
          }}
        >
          My Documents & Versions
        </button>

        <button
          onClick={() => setActiveTab('upload')}
          style={{
            padding: '10px 18px',
            background: 'none',
            border: 'none',
            borderBottom: activeTab === 'upload' ? '2px solid var(--ink)' : '2px solid transparent',
            color: activeTab === 'upload' ? 'var(--ink)' : 'var(--muted)',
            fontWeight: 600,
            cursor: 'pointer',
            fontSize: '14px',
            marginBottom: '-2px',
          }}
        >
          Upload / Update Document
        </button>

        <button
          onClick={() => { setActiveTab('diff'); if (selectedDocId) handleRunDiff() }}
          style={{
            padding: '10px 18px',
            background: 'none',
            border: 'none',
            borderBottom: activeTab === 'diff' ? '2px solid var(--ink)' : '2px solid transparent',
            color: activeTab === 'diff' ? 'var(--ink)' : 'var(--muted)',
            fontWeight: 600,
            cursor: 'pointer',
            fontSize: '14px',
            marginBottom: '-2px',
          }}
        >
          Version Diff & Rollback
        </button>

        <button
          onClick={() => setActiveTab('graph')}
          style={{
            padding: '10px 18px',
            background: 'none',
            border: 'none',
            borderBottom: activeTab === 'graph' ? '2px solid var(--ink)' : '2px solid transparent',
            color: activeTab === 'graph' ? 'var(--ink)' : 'var(--muted)',
            fontWeight: 600,
            cursor: 'pointer',
            fontSize: '14px',
            marginBottom: '-2px',
          }}
        >
          Document Knowledge Graph
        </button>
      </div>

      {error && (
        <div className="error-banner" style={{ marginBottom: '16px' }}>
          {error}
        </div>
      )}

      {/* ------------------------------------------------------------- */}
      {/* TAB 1: Documents & Versions List                              */}
      {/* ------------------------------------------------------------- */}
      {activeTab === 'documents' && (
        <div>
          {loading && <div className="empty-state"><span className="spinner" /> Loading documents…</div>}

          {!loading && documents.length === 0 && (
            <div className="empty-state">
              <p>No documents registered yet for your account.</p>
              <button className="btn btn-primary" onClick={() => setActiveTab('upload')}>
                Upload your first document
              </button>
            </div>
          )}

          {!loading && documents.length > 0 && (
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 340px', gap: '24px' }}>
              <div>
                <h3 style={{ fontSize: '15px', fontWeight: 600, marginBottom: '12px' }}>Your Registered Filings</h3>
                <div style={{ border: '1px solid var(--line)', borderRadius: '4px', overflow: 'hidden', backgroundColor: '#fff' }}>
                  <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '13px' }}>
                    <thead>
                      <tr style={{ backgroundColor: 'var(--paper)', borderBottom: '1px solid var(--line)' }}>
                        <th style={{ padding: '10px 14px' }}>Document</th>
                        <th style={{ padding: '10px 14px' }}>ID</th>
                        <th style={{ padding: '10px 14px' }}>Type</th>
                        <th style={{ padding: '10px 14px' }}>Active Ver</th>
                        <th style={{ padding: '10px 14px' }}>Updated</th>
                        <th style={{ padding: '10px 14px' }}>Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {documents.map((doc) => (
                        <tr
                          key={doc.doc_id}
                          style={{
                            borderBottom: '1px solid var(--line)',
                            backgroundColor: selectedDocId === doc.doc_id ? '#f0fdf4' : 'transparent',
                            cursor: 'pointer',
                          }}
                          onClick={() => handleSelectDoc(doc.doc_id)}
                        >
                          <td style={{ padding: '12px 14px', fontWeight: 600, color: 'var(--ink)' }}>{doc.filename}</td>
                          <td style={{ padding: '12px 14px', fontFamily: 'monospace', color: 'var(--muted)' }}>{doc.doc_id}</td>
                          <td style={{ padding: '12px 14px' }}>
                            <span style={{
                              padding: '2px 8px',
                              borderRadius: '10px',
                              fontSize: '11px',
                              fontWeight: 600,
                              backgroundColor: doc.doc_type === 'regulatory' ? '#fee2e2' : '#e0e7ff',
                              color: doc.doc_type === 'regulatory' ? '#b91c1c' : '#3730a3',
                            }}>
                              {displayDocType(doc.doc_type)}
                            </span>
                          </td>
                          <td style={{ padding: '12px 14px', fontWeight: 600 }}>v{doc.current_version}</td>
                          <td style={{ padding: '12px 14px', color: 'var(--muted)', fontSize: '12px' }}>
                            {new Date(doc.updated_at * 1000).toLocaleDateString()}
                          </td>
                          <td style={{ padding: '12px 14px' }}>
                            <button
                              className="btn btn-secondary"
                              style={{ padding: '4px 8px', fontSize: '11px' }}
                              onClick={(e) => { e.stopPropagation(); handleSelectDoc(doc.doc_id); setActiveTab('diff') }}
                            >
                              Inspect
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Version History Sidebar for Selected Doc */}
              <div style={{ backgroundColor: '#fff', border: '1px solid var(--line)', padding: '18px', borderRadius: '4px', height: 'fit-content' }}>
                <h4 style={{ margin: '0 0 12px', fontSize: '14px', fontWeight: 600 }}>
                  Version History: <span style={{ color: 'var(--ink)' }}>{selectedDoc?.filename || selectedDocId || 'Select a document'}</span>
                </h4>

                {docVersions.length === 0 ? (
                  <p style={{ fontSize: '13px', color: 'var(--muted)' }}>Select a document to inspect snapshots.</p>
                ) : (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                    {docVersions.map((v) => (
                      <div
                        key={v.version_num}
                        style={{
                          border: '1px solid var(--line)',
                          padding: '10px 12px',
                          borderRadius: '4px',
                          backgroundColor: v.status === 'active' ? '#f0fdf4' : '#fafafa',
                        }}
                      >
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                          <span style={{ fontWeight: 600, fontSize: '13px' }}>
                            {v.version_tag || `v${v.version_num}`}
                          </span>
                          <span style={{
                            fontSize: '10px',
                            fontWeight: 600,
                            padding: '2px 6px',
                            borderRadius: '8px',
                            backgroundColor: v.status === 'active' ? '#bbf7d0' : '#e5e7eb',
                            color: v.status === 'active' ? '#166534' : '#4b5563',
                          }}>
                            {v.status.toUpperCase()}
                          </span>
                        </div>
                        <div style={{ fontSize: '11px', color: 'var(--muted)', marginTop: '4px' }}>
                          Clauses: {v.clause_count} &middot; {new Date(v.upload_timestamp * 1000).toLocaleString()}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {/* ------------------------------------------------------------- */}
      {/* TAB 2: Upload / Update Document                               */}
      {/* ------------------------------------------------------------- */}
      {activeTab === 'upload' && (
        <div style={{ maxWidth: '680px', backgroundColor: '#fff', border: '1px solid var(--line)', padding: '28px', borderRadius: '4px' }}>
          <h3 style={{ margin: '0 0 16px', fontSize: '17px', fontWeight: 600 }}>
            Dynamic Version-Aware Filing
          </h3>

          <div style={{ display: 'flex', gap: '16px', marginBottom: '20px' }}>
            <label style={{ display: 'flex', alignItems: 'center', gap: '8px', cursor: 'pointer', fontSize: '14px' }}>
              <input
                type="radio"
                name="uploadMode"
                value="new"
                checked={uploadMode === 'new'}
                onChange={() => setUploadMode('new')}
              />
              <strong>Register New Document</strong>
            </label>

            <label style={{ display: 'flex', alignItems: 'center', gap: '8px', cursor: 'pointer', fontSize: '14px' }}>
              <input
                type="radio"
                name="uploadMode"
                value="update"
                checked={uploadMode === 'update'}
                onChange={() => setUploadMode('update')}
              />
              <strong>Update Existing Document Version</strong>
            </label>
          </div>

          <form onSubmit={handleUploadSubmit}>
            {uploadMode === 'update' && (
              <div style={{ marginBottom: '16px' }}>
                <label style={{ display: 'block', fontSize: '12px', fontWeight: 600, marginBottom: '6px' }}>
                  Target Document to Update
                </label>
                <select
                  value={targetDocId}
                  onChange={(e) => setTargetDocId(e.target.value)}
                  style={{ width: '100%', padding: '8px 12px', borderRadius: '4px', border: '1px solid var(--line)', fontSize: '14px' }}
                  required
                >
                  <option value="">-- Choose document --</option>
                  {documents.map((d) => (
                    <option key={d.doc_id} value={d.doc_id}>
                      {d.filename} (current: v{d.current_version})
                    </option>
                  ))}
                </select>
              </div>
            )}

            {uploadMode === 'new' && (
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '16px', marginBottom: '16px' }}>
                <div>
                  <label style={{ display: 'block', fontSize: '12px', fontWeight: 600, marginBottom: '6px' }}>
                    Document Type
                  </label>
                  <select
                    value={docType}
                    onChange={(e) => setDocType(e.target.value)}
                    style={{ width: '100%', padding: '8px 12px', borderRadius: '4px', border: '1px solid var(--line)', fontSize: '14px' }}
                  >
                    <option value="policy">Policy / Master Circular (comparison document)</option>
                    <option value="regulatory">Main Regulatory Document (comparison baseline)</option>
                  </select>
                </div>

                <div>
                  <label style={{ display: 'block', fontSize: '12px', fontWeight: 600, marginBottom: '6px' }}>
                    Custom Document ID (Optional)
                  </label>
                  <input
                    type="text"
                    value={explicitDocId}
                    onChange={(e) => setExplicitDocId(e.target.value)}
                    placeholder="e.g. POLICY_HEALTH_CORP"
                    style={{ width: '100%', padding: '8px 12px', borderRadius: '4px', border: '1px solid var(--line)', fontSize: '14px', boxSizing: 'border-box' }}
                  />
                </div>
              </div>
            )}

            {uploadMode === 'new' && docType === 'regulatory' && (
              <div style={{ padding: '12px 14px', backgroundColor: '#fdf2f8', border: '1px solid #fbcfe8', borderRadius: '4px', marginBottom: '16px' }}>
                <label style={{ display: 'flex', alignItems: 'center', gap: '8px', cursor: 'pointer', fontSize: '13px', fontWeight: 600 }}>
                  <input
                    type="checkbox"
                    checked={isAmendment}
                    onChange={(e) => setIsAmendment(e.target.checked)}
                  />
                  This is an amendment to the Main Regulatory Document
                </label>
                {isAmendment && (
                  <div style={{ marginTop: '10px' }}>
                    <label style={{ display: 'block', fontSize: '12px', color: 'var(--muted)', marginBottom: '4px' }}>
                      Associated Main Regulatory Document
                    </label>
                    <select
                      value={parentDocId}
                      onChange={(e) => setParentDocId(e.target.value)}
                      style={{ width: '100%', padding: '6px 10px', fontSize: '13px', borderRadius: '3px', border: '1px solid var(--line)' }}
                    >
                      <option value="">-- Use the active Main Regulatory Document --</option>
                      {regulatoryDocs.map((r) => (
                        <option key={r.doc_id} value={r.doc_id}>
                          {r.filename} ({r.doc_id})
                        </option>
                      ))}
                    </select>
                  </div>
                )}
              </div>
            )}

            {uploadMode === 'new' && docType === 'policy' && (
              <div style={{ padding: '10px 14px', backgroundColor: '#f0fdf4', border: '1px solid #bbf7d0', borderRadius: '4px', marginBottom: '16px', fontSize: '12px', color: '#166534' }}>
                Main Regulatory Document baseline:{' '}
                <strong>{selectedBase ? selectedBase.baseline_name : 'Latest Active Baseline'}</strong>
                <div style={{ color: '#15803d', fontSize: '11px', marginTop: '2px' }}>
                  This Policy / Master Circular document will be evaluated against that baseline.
                </div>
              </div>
            )}

            <div style={{ marginBottom: '20px' }}>
              <label style={{ display: 'block', fontSize: '12px', fontWeight: 600, marginBottom: '6px' }}>
                Select File (.pdf, .docx, .txt)
              </label>
              <input
                type="file"
                accept=".pdf,.docx,.txt"
                onChange={(e) => setSelectedFile(e.target.files[0] || null)}
                style={{ width: '100%', padding: '8px', border: '1px dashed var(--line)', borderRadius: '4px', background: '#fafafa' }}
                required
              />
            </div>

            {uploadProgressStep && (
              <div style={{
                padding: '12px 16px',
                backgroundColor: '#f8fafc',
                border: '1px solid #cbd5e1',
                borderRadius: '4px',
                marginBottom: '16px',
                display: 'flex',
                alignItems: 'center',
                gap: '12px',
                fontSize: '13px'
              }}>
                <span className="spinner" />
                <span>{uploadProgressStep}</span>
              </div>
            )}

            <button
              type="submit"
              disabled={!!uploadProgressStep || !selectedFile}
              className="btn btn-primary"
              style={{ width: '100%', padding: '12px' }}
            >
              {uploadProgressStep ? 'Processing Document…' : uploadMode === 'update' ? 'Submit Version Update' : 'Register & Process Document'}
            </button>
          </form>

          {/* Actual Execution Outcome */}
          {uploadResult && (
            <div style={{
              marginTop: '24px',
              padding: '18px',
              backgroundColor: uploadResult.status === 'unchanged' ? '#eff6ff' : '#f0fdf4',
              border: `1px solid ${uploadResult.status === 'unchanged' ? '#93c5fd' : '#86efac'}`,
              borderRadius: '4px'
            }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '10px' }}>
                <strong style={{ fontSize: '15px' }}>
                  {uploadResult.status === 'unchanged' ? '⚡ Scenario B: Unchanged Document Reused' : uploadResult.status === 'created' ? '📄 Scenario A: First-Time Upload Registered' : '🔄 Scenario C: Targeted Incremental Update'}
                </strong>
                <span style={{ fontSize: '12px', fontWeight: 600, color: 'var(--muted)' }}>
                  Duration: {uploadResult.duration_seconds}s
                </span>
              </div>

              <p style={{ margin: '0 0 12px', fontSize: '13px' }}>{uploadResult.message}</p>

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '10px', fontSize: '12px' }}>
                <div style={{ backgroundColor: '#fff', padding: '8px', borderRadius: '3px', border: '1px solid var(--line)' }}>
                  <div style={{ color: 'var(--muted)' }}>Version</div>
                  <div style={{ fontWeight: 600, fontSize: '14px' }}>v{uploadResult.version_num || uploadResult.new_version}</div>
                </div>

                <div style={{ backgroundColor: '#fff', padding: '8px', borderRadius: '3px', border: '1px solid var(--line)' }}>
                  <div style={{ color: 'var(--muted)' }}>Embeddings Saved</div>
                  <div style={{ fontWeight: 600, fontSize: '14px', color: '#16a34a' }}>
                    {uploadResult.percentage_embeddings_saved ?? (uploadResult.reused ? 100 : 0)}%
                  </div>
                </div>

                <div style={{ backgroundColor: '#fff', padding: '8px', borderRadius: '3px', border: '1px solid var(--line)' }}>
                  <div style={{ color: 'var(--muted)' }}>Nodes Created/Updated</div>
                  <div style={{ fontWeight: 600, fontSize: '14px' }}>
                    {uploadResult.nodes_created ?? 0} / {uploadResult.nodes_updated ?? 0}
                  </div>
                </div>

                <div style={{ backgroundColor: '#fff', padding: '8px', borderRadius: '3px', border: '1px solid var(--line)' }}>
                  <div style={{ color: 'var(--muted)' }}>LLM Calls</div>
                  <div style={{ fontWeight: 600, fontSize: '14px' }}>{uploadResult.llm_calls_made ?? 0}</div>
                </div>

                <div style={{ backgroundColor: '#fffbeb', padding: '8px', borderRadius: '3px', border: '1px solid #fde68a' }}>
                  <div style={{ color: 'var(--muted)' }}>Unverified Conflicts Not Added</div>
                  <div style={{ fontWeight: 600, fontSize: '14px', color: '#b45309' }}>{uploadResult.potential_conflicts_held ?? 0}</div>
                </div>
              </div>

              {/* Scenario C incremental detail metrics */}
              {uploadResult.processing_mode === 'incremental' && (
                <div style={{ marginTop: '12px' }}>
                  <div style={{ fontSize: '11px', fontWeight: 700, color: 'var(--muted)', marginBottom: '6px', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                    Incremental Processing Detail
                  </div>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '8px', fontSize: '12px' }}>
                    <div style={{ backgroundColor: '#f0fdf4', padding: '7px', borderRadius: '3px', border: '1px solid #bbf7d0' }}>
                      <div style={{ color: 'var(--muted)' }}>Unchanged Clauses</div>
                      <div style={{ fontWeight: 600, fontSize: '14px', color: '#16a34a' }}>{uploadResult.unchanged_clauses ?? '—'}</div>
                    </div>
                    <div style={{ backgroundColor: '#fefce8', padding: '7px', borderRadius: '3px', border: '1px solid #fde68a' }}>
                      <div style={{ color: 'var(--muted)' }}>Modified Clauses</div>
                      <div style={{ fontWeight: 600, fontSize: '14px', color: '#d97706' }}>{uploadResult.modified_clauses ?? '—'}</div>
                    </div>
                    <div style={{ backgroundColor: '#eff6ff', padding: '7px', borderRadius: '3px', border: '1px solid #bfdbfe' }}>
                      <div style={{ color: 'var(--muted)' }}>Added Clauses</div>
                      <div style={{ fontWeight: 600, fontSize: '14px', color: '#2563eb' }}>{uploadResult.added_clauses ?? '—'}</div>
                    </div>
                    <div style={{ backgroundColor: '#fef2f2', padding: '7px', borderRadius: '3px', border: '1px solid #fecaca' }}>
                      <div style={{ color: 'var(--muted)' }}>Deleted Clauses</div>
                      <div style={{ fontWeight: 600, fontSize: '14px', color: '#dc2626' }}>{uploadResult.deleted_clauses ?? '—'}</div>
                    </div>
                    <div style={{ backgroundColor: '#f0fdf4', padding: '7px', borderRadius: '3px', border: '1px solid #bbf7d0' }}>
                      <div style={{ color: 'var(--muted)' }}>Relationships Reused</div>
                      <div style={{ fontWeight: 600, fontSize: '14px', color: '#16a34a' }}>{uploadResult.relationships_reused ?? '—'}</div>
                    </div>
                    <div style={{ backgroundColor: '#fefce8', padding: '7px', borderRadius: '3px', border: '1px solid #fde68a' }}>
                      <div style={{ color: 'var(--muted)' }}>Re-evaluated</div>
                      <div style={{ fontWeight: 600, fontSize: '14px', color: '#d97706' }}>{uploadResult.relationships_re_evaluated ?? '—'}</div>
                    </div>
                    <div style={{ backgroundColor: '#eff6ff', padding: '7px', borderRadius: '3px', border: '1px solid #bfdbfe' }}>
                      <div style={{ color: 'var(--muted)' }}>New Relationships</div>
                      <div style={{ fontWeight: 600, fontSize: '14px', color: '#2563eb' }}>{uploadResult.relationships_added ?? '—'}</div>
                    </div>
                    <div style={{ backgroundColor: '#fef2f2', padding: '7px', borderRadius: '3px', border: '1px solid #fecaca' }}>
                      <div style={{ color: 'var(--muted)' }}>Deactivated</div>
                      <div style={{ fontWeight: 600, fontSize: '14px', color: '#dc2626' }}>{uploadResult.relationships_deactivated ?? '—'}</div>
                    </div>
                  </div>
                </div>
              )}

              {/* Lightweight Flag for Review Action */}
              <div style={{ marginTop: '14px', paddingTop: '12px', borderTop: '1px solid #cbd5e1', display: 'flex', flexWrap: 'wrap', gap: '8px', alignItems: 'center' }}>
                <input
                  type="text"
                  value={flagNote}
                  onChange={(e) => setFlagNote(e.target.value)}
                  placeholder="Optional review note (e.g. Check Clause 4.2 conflict)"
                  style={{ flex: '1 1 220px', padding: '6px 10px', fontSize: '12px', border: '1px solid var(--line)', borderRadius: '4px' }}
                />
                <button
                  type="button"
                  disabled={flagging}
                  className="btn btn-secondary"
                  style={{ padding: '6px 12px', fontSize: '12px', whiteSpace: 'nowrap' }}
                  onClick={() => handleFlagReview({
                    graphId: uploadResult.graph_id || `${uploadResult.doc_id}:v${uploadResult.version_num || uploadResult.new_version || 1}`,
                    titleSummary: `${uploadResult.doc_id || 'Document'} v${uploadResult.version_num || uploadResult.new_version || 1}`,
                    changeType: uploadResult.processing_mode === 'incremental' ? 'INCREMENTAL_UPDATE' : 'SCAN_RESULT',
                    severity: (uploadResult.potential_conflicts_held || 0) > 0 ? 'HIGH' : 'MEDIUM',
                    note: flagNote,
                  })}
                >
                  {flagging ? 'Flagging…' : '🚩 Flag for Review'}
                </button>
                {flagFeedback && (
                  <span style={{ fontSize: '12px', color: flagFeedback.ok ? '#166534' : '#b45309', fontWeight: 500 }}>
                    {flagFeedback.text}
                  </span>
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {/* ------------------------------------------------------------- */}
      {/* TAB 3: Version Diff & Rollback Inspector                     */}
      {/* ------------------------------------------------------------- */}
      {activeTab === 'diff' && (
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '16px', marginBottom: '20px', backgroundColor: '#fff', padding: '16px', border: '1px solid var(--line)', borderRadius: '4px' }}>
            <div>
              <label style={{ fontSize: '12px', fontWeight: 600, display: 'block', marginBottom: '4px' }}>Document</label>
              <select
                value={selectedDocId || ''}
                onChange={(e) => handleSelectDoc(e.target.value)}
                style={{ padding: '6px 10px', fontSize: '13px' }}
              >
                {documents.map((d) => (
                  <option key={d.doc_id} value={d.doc_id}>{d.filename} ({d.doc_id})</option>
                ))}
              </select>
            </div>

            <div>
              <label style={{ fontSize: '12px', fontWeight: 600, display: 'block', marginBottom: '4px' }}>Base Version</label>
              <select
                value={diffOldVer}
                onChange={(e) => setDiffOldVer(e.target.value)}
                style={{ padding: '6px 10px', fontSize: '13px' }}
              >
                {docVersions.map((v) => (
                  <option key={v.version_num} value={v.version_num}>v{v.version_num}</option>
                ))}
              </select>
            </div>

            <div>
              <label style={{ fontSize: '12px', fontWeight: 600, display: 'block', marginBottom: '4px' }}>Target / New Version</label>
              <select
                value={diffNewVer}
                onChange={(e) => setDiffNewVer(e.target.value)}
                style={{ padding: '6px 10px', fontSize: '13px' }}
              >
                {docVersions.map((v) => (
                  <option key={v.version_num} value={v.version_num}>v{v.version_num}</option>
                ))}
              </select>
            </div>

            <div style={{ alignSelf: 'flex-end', display: 'flex', gap: '8px' }}>
              <button className="btn btn-primary" onClick={handleRunDiff} disabled={diffLoading}>
                {diffLoading ? 'Computing…' : 'Compute Version Diff'}
              </button>
              <button
                className="btn btn-secondary"
                style={{ color: '#b91c1c' }}
                onClick={() => handleRollback(true)}
              >
                Simulate Rollback to v{diffOldVer}
              </button>
            </div>
          </div>

          {rollbackReport && (
            <div style={{
              backgroundColor: '#fff7ed',
              border: '1px solid #fdba74',
              padding: '16px',
              borderRadius: '4px',
              marginBottom: '20px'
            }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <strong style={{ color: '#c2410c' }}>Rollback Plan (Target: v{rollbackReport.target_version})</strong>
                <button
                  className="btn btn-primary"
                  style={{ backgroundColor: '#c2410c', borderColor: '#c2410c', fontSize: '12px' }}
                  onClick={() => handleRollback(false)}
                >
                  Execute Live Rollback
                </button>
              </div>
              <p style={{ margin: '8px 0 0', fontSize: '13px' }}>
                Clauses to restore: <strong>{rollbackReport.clauses_restored}</strong> &middot;
                Clauses to deactivate: <strong>{rollbackReport.clauses_deactivated}</strong> &middot;
                Clauses to reactivate: <strong>{rollbackReport.clauses_reactivated}</strong>
              </p>
            </div>
          )}

          {/* Diff Manifest Breakdown */}
          {diffManifest && (
            <div style={{ backgroundColor: '#fff', border: '1px solid var(--line)', padding: '20px', borderRadius: '4px' }}>
              <h4 style={{ margin: '0 0 16px', fontSize: '15px' }}>
                Change Manifest: v{diffManifest.old_version} &rarr; v{diffManifest.new_version}
              </h4>

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '12px', marginBottom: '20px' }}>
                <div style={{ backgroundColor: '#dcfce7', padding: '12px', borderRadius: '4px', textAlign: 'center' }}>
                  <div style={{ color: '#166534', fontSize: '11px', fontWeight: 600 }}>ADDED</div>
                  <div style={{ fontSize: '20px', fontWeight: 600, color: '#166534' }}>{diffManifest.summary.added_count}</div>
                </div>
                <div style={{ backgroundColor: '#fef3c7', padding: '12px', borderRadius: '4px', textAlign: 'center' }}>
                  <div style={{ color: '#92400e', fontSize: '11px', fontWeight: 600 }}>MODIFIED</div>
                  <div style={{ fontSize: '20px', fontWeight: 600, color: '#92400e' }}>{diffManifest.summary.modified_count}</div>
                </div>
                <div style={{ backgroundColor: '#fee2e2', padding: '12px', borderRadius: '4px', textAlign: 'center' }}>
                  <div style={{ color: '#991b1b', fontSize: '11px', fontWeight: 600 }}>DELETED</div>
                  <div style={{ fontSize: '20px', fontWeight: 600, color: '#991b1b' }}>{diffManifest.summary.deleted_count}</div>
                </div>
                <div style={{ backgroundColor: '#f3f4f6', padding: '12px', borderRadius: '4px', textAlign: 'center' }}>
                  <div style={{ color: '#4b5563', fontSize: '11px', fontWeight: 600 }}>UNCHANGED</div>
                  <div style={{ fontSize: '20px', fontWeight: 600, color: '#4b5563' }}>{diffManifest.summary.unchanged_count}</div>
                </div>
              </div>

              {/* Clause Records */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                {diffManifest.records.map((r, i) => {
                  const bg = r.change_type === 'added' ? '#f0fdf4' : r.change_type === 'modified' ? '#fffbeb' : r.change_type === 'deleted' ? '#fef2f2' : '#f9fafb'
                  const color = r.change_type === 'added' ? '#166534' : r.change_type === 'modified' ? '#92400e' : r.change_type === 'deleted' ? '#991b1b' : '#374151'
                  return (
                    <div key={i} style={{ border: '1px solid var(--line)', padding: '10px 14px', borderRadius: '4px', backgroundColor: bg }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '4px' }}>
                        <span style={{ fontWeight: 600, fontSize: '13px', color }}>
                          [{r.change_type.toUpperCase()}] Clause {r.clause_id}
                        </span>
                        {r.similarity_score !== undefined && (
                          <span style={{ fontSize: '11px', color: 'var(--muted)' }}>
                            Similarity: {(r.similarity_score * 100).toFixed(1)}%
                          </span>
                        )}
                      </div>
                      <div style={{ fontSize: '12px', color: '#1f2937' }}>{r.new_text || r.old_text}</div>
                    </div>
                  )
                })}
              </div>
            </div>
          )}
        </div>
      )}

      {/* ------------------------------------------------------------- */}
      {/* TAB 4: Document Knowledge Graph                               */}
      {/* ------------------------------------------------------------- */}
      {activeTab === 'graph' && (
        <div style={{ backgroundColor: '#fff', border: '1px solid var(--line)', padding: '20px', borderRadius: '4px' }}>
          {/* Version-Pair Selector Controls */}
          <div style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            marginBottom: '16px',
            flexWrap: 'wrap',
            gap: '12px',
            paddingBottom: '16px',
            borderBottom: '1px solid var(--line)'
          }}>
            <div>
              <h3 style={{ margin: 0, fontSize: '16px' }}>
                Version-Pair Knowledge Graph
              </h3>
              <div style={{ fontSize: '12px', color: 'var(--muted)', marginTop: '4px' }}>
                User: <strong>{user.username}</strong> &middot; Nodes: {graphData.nodes?.length || 0} &middot; Edges: {graphData.links?.length || 0}
              </div>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
              {/* Comparison document selector */}
              <div>
                <label style={{ display: 'block', fontSize: '11px', fontWeight: 600, color: 'var(--muted)' }}>
                  Policy / Master Circular Document
                </label>
                <select
                  value={selectedGraphDocId || ''}
                  onChange={(e) => handleSelectGraphDoc(e.target.value)}
                  style={{ padding: '4px 8px', fontSize: '12px', borderRadius: '3px', border: '1px solid var(--line)' }}
                  disabled={documents.filter((doc) => doc.doc_type !== 'regulatory').length === 0}
                >
                  {documents.filter((doc) => doc.doc_type !== 'regulatory').map((d) => (
                    <option key={d.doc_id} value={d.doc_id}>
                      {d.filename}
                    </option>
                  ))}
                </select>
              </div>

              {/* Comparison document version selector */}
              {graphDocVersions.length > 0 && (
                <div>
                  <label style={{ display: 'block', fontSize: '11px', fontWeight: 600, color: 'var(--muted)' }}>
                    Policy / Master Circular Version
                  </label>
                  <select
                    value={selectedGraphVersion || ''}
                    onChange={(e) => setSelectedGraphVersion(Number(e.target.value))}
                    style={{ padding: '4px 8px', fontSize: '12px', borderRadius: '3px', border: '1px solid var(--line)' }}
                  >
                    {graphDocVersions.map((v) => (
                      <option key={v.version_num} value={v.version_num}>
                        v{v.version_num} {v.is_active ? '(Active)' : ''}
                      </option>
                    ))}
                  </select>
                </div>
              )}

              {/* Main regulatory document baseline selector */}
              {baselines.length > 0 && (
                <div>
                  <label style={{ display: 'block', fontSize: '11px', fontWeight: 600, color: 'var(--muted)' }}>
                    Main Regulatory Document
                  </label>
                  <select
                    value={selectedBaselineId || ''}
                    onChange={(e) => setSelectedBaselineId(e.target.value)}
                    style={{ padding: '4px 8px', fontSize: '12px', borderRadius: '3px', border: '1px solid var(--line)' }}
                  >
                    {baselines.map((b) => (
                      <option key={b.baseline_id} value={b.baseline_id}>
                        {b.baseline_name} {b.is_active ? '★ (Active)' : ''}
                      </option>
                    ))}
                  </select>
                </div>
              )}

              <div style={{ alignSelf: 'flex-end' }}>
                <button className="btn btn-secondary" onClick={handleLoadGraph} disabled={graphLoading || !selectedGraphDocId} style={{ fontSize: '12px', padding: '5px 12px' }}>
                  {graphLoading ? 'Loading…' : 'Refresh Graph'}
                </button>
              </div>
            </div>
          </div>

          {/* Graph Visualization Canvas */}
          <div style={{ height: '520px', border: '1px solid var(--line)', borderRadius: '4px', backgroundColor: '#fafafa', position: 'relative' }}>
            {graphLoading ? (
              <div className="empty-state" style={{ height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '10px' }}>
                <span className="spinner" />
                <span>Loading Knowledge Graph…</span>
              </div>
            ) : graphData.nodes?.length > 0 ? (
              <ForceGraph2D
                graphData={graphData}
                nodeAutoColorBy="group"
                nodeLabel={(n) => `${n.label}: ${n.text ? n.text.substring(0, 100) + '...' : ''}`}
                linkDirectionalArrowLength={3.5}
                linkDirectionalArrowRelPos={1}
                linkColor="color"
                linkLabel={(l) => `${l.label}${l.reasoning ? ': ' + l.reasoning : ''}`}
                onNodeClick={(node) => setSelectedGraphElement({ type: 'node', data: node })}
                onLinkClick={(link) => setSelectedGraphElement({ type: 'link', data: link })}
              />
            ) : (
              <div className="empty-state" style={{ height: '100%', display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center' }}>
                <p style={{ fontWeight: 600 }}>No graph nodes found for this version pair.</p>
                <p style={{ fontSize: '12px', color: 'var(--muted)', maxWidth: '400px', textAlign: 'center' }}>
                  {documents.some((doc) => doc.doc_type !== 'regulatory')
                    ? baselines.length > 0
                      ? 'Choose a Main Regulatory Document from the baseline selector above.'
                      : 'Upload a Main Regulatory Document to create a comparison baseline.'
                    : 'Upload a Main Regulatory Document, then add a Policy / Master Circular document to compare against it.'}
                </p>
              </div>
            )}
          </div>

          {/* Element Inspector Drawer */}
          {selectedGraphElement && (
            <div style={{
              marginTop: '16px',
              padding: '14px 18px',
              backgroundColor: '#f8fafc',
              border: '1px solid #cbd5e1',
              borderRadius: '4px'
            }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
                <span style={{ fontSize: '12px', fontWeight: 600, color: 'var(--ink)', textTransform: 'uppercase' }}>
                  {selectedGraphElement.type === 'node' ? 'Clause Inspector' : 'Relationship Inspector'}
                </span>
                <button
                  onClick={() => setSelectedGraphElement(null)}
                  style={{ background: 'none', border: 'none', cursor: 'pointer', fontSize: '14px', color: 'var(--muted)' }}
                >
                  &times;
                </button>
              </div>

              {selectedGraphElement.type === 'node' ? (
                <div>
                  <div style={{ display: 'flex', gap: '12px', marginBottom: '6px', fontSize: '12px' }}>
                    <span><strong>ID:</strong> {selectedGraphElement.data?.clause_id || selectedGraphElement.data?.id}</span>
                    <span><strong>Group:</strong> {selectedGraphElement.data?.group}</span>
                    <span><strong>Version:</strong> v{selectedGraphElement.data?.version_num || 1}</span>
                    <span><strong>Status:</strong> {selectedGraphElement.data?.status || 'active'}</span>
                  </div>
                  <div style={{ fontSize: '13px', color: '#1e293b', lineHeight: '1.5', whiteSpace: 'pre-wrap' }}>
                    {selectedGraphElement.data?.text}
                  </div>
                </div>
              ) : (
                <div>
                  <div style={{ display: 'flex', gap: '12px', marginBottom: '6px', fontSize: '12px' }}>
                    <span><strong>Source:</strong> {typeof selectedGraphElement.data?.source === 'object' ? (selectedGraphElement.data?.source?.id || selectedGraphElement.data?.source?.clause_id) : selectedGraphElement.data?.source}</span>
                    <span><strong>Target:</strong> {typeof selectedGraphElement.data?.target === 'object' ? (selectedGraphElement.data?.target?.id || selectedGraphElement.data?.target?.clause_id) : selectedGraphElement.data?.target}</span>
                    <span>
                      <strong>Relationship:</strong>{' '}
                      <span style={{
                        fontWeight: 600,
                        color: selectedGraphElement.data?.label === 'CONFLICTS_WITH' ? '#c0392b' : selectedGraphElement.data?.label === 'COMPLIES_WITH' ? '#27ae60' : '#2980b9'
                      }}>
                        {selectedGraphElement.data?.label}
                      </span>
                    </span>
                  </div>
                  {selectedGraphElement.data?.reasoning && (
                    <div style={{ fontSize: '13px', color: '#334155', fontStyle: 'italic', marginTop: '4px' }}>
                      &ldquo;{selectedGraphElement.data?.reasoning}&rdquo;
                    </div>
                  )}
                </div>
              )}

              <div style={{ marginTop: '10px', paddingTop: '10px', borderTop: '1px solid #e2e8f0', display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
                <button
                  type="button"
                  disabled={flagging}
                  className="btn btn-secondary"
                  style={{ padding: '5px 12px', fontSize: '12px' }}
                  onClick={() => {
                    const isNode = selectedGraphElement.type === 'node'
                    const rawCid = isNode
                      ? (selectedGraphElement.data?.clause_id || selectedGraphElement.data?.id)
                      : (typeof selectedGraphElement.data?.target === 'object'
                        ? (selectedGraphElement.data?.target?.clause_id || selectedGraphElement.data?.target?.id)
                        : selectedGraphElement.data?.target)
                    const groupPrefix = isNode && selectedGraphElement.data?.group
                      ? `${selectedGraphElement.data.group}:`
                      : ''
                    const cid = rawCid ? `${groupPrefix}${rawCid}` : null
                    const label = isNode
                      ? `Clause ${rawCid} (${selectedGraphElement.data?.group || 'clause'})`
                      : `${selectedGraphElement.data?.label || 'Relationship'} on ${rawCid}`
                    const isConflict = !isNode && selectedGraphElement.data?.label === 'CONFLICTS_WITH'
                    handleFlagReview({
                      graphId: `${selectedGraphDocId || 'graph'}:v${selectedGraphVersion || 1}`,
                      clauseId: cid,
                      titleSummary: label,
                      changeType: isNode ? 'CLAUSE_INSPECTION' : (selectedGraphElement.data?.label || 'RELATIONSHIP'),
                      severity: isConflict ? 'HIGH' : 'MEDIUM',
                      note: !isNode && selectedGraphElement.data?.reasoning ? selectedGraphElement.data.reasoning : '',
                    })
                  }}
                >
                  {flagging ? 'Flagging…' : '🚩 Flag for Review'}
                </button>
                {flagFeedback && (
                  <span style={{ fontSize: '12px', color: flagFeedback.ok ? '#166534' : '#b45309', fontWeight: 500 }}>
                    {flagFeedback.text}
                  </span>
                )}
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  )
}
