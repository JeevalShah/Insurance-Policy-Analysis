import React, { useEffect, useState, useCallback } from 'react'
import {
  getReviews,
  getReviewCount,
  getReviewHistory,
  updateReviewStatus,
  extractErrorMessage,
} from '../api.js'

const STATUS_META = {
  PENDING_REVIEW: { label: 'Pending Review', bg: '#fef3c7', color: '#92400e', border: '#fcd34d' },
  NEEDS_LEGAL_EDIT: { label: 'Needs Legal Edit', bg: '#fee2e2', color: '#991b1b', border: '#fca5a5' },
  APPROVED: { label: 'Approved', bg: '#dcfce7', color: '#166534', border: '#86efac' },
  DEFERRED: { label: 'Deferred', bg: '#e2e8f0', color: '#334155', border: '#cbd5e1' },
}

const SEVERITY_META = {
  HIGH: { bg: '#fee2e2', color: '#b91c1c' },
  CRITICAL: { bg: '#7f1d1d', color: '#ffffff' },
  MEDIUM: { bg: '#fef3c7', color: '#b45309' },
  LOW: { bg: '#e0f2fe', color: '#0369a1' },
}

function StatusPill({ status }) {
  const meta = STATUS_META[status] || STATUS_META.PENDING_REVIEW
  return (
    <span style={{
      display: 'inline-block',
      padding: '2px 8px',
      borderRadius: '12px',
      fontSize: '11px',
      fontWeight: 600,
      backgroundColor: meta.bg,
      color: meta.color,
      border: `1px solid ${meta.border}`,
      whiteSpace: 'nowrap',
    }}>
      {meta.label}
    </span>
  )
}

function SeverityPill({ severity }) {
  const key = (severity || 'MEDIUM').toUpperCase()
  const meta = SEVERITY_META[key] || SEVERITY_META.MEDIUM
  return (
    <span style={{
      display: 'inline-block',
      padding: '2px 7px',
      borderRadius: '4px',
      fontSize: '10px',
      fontWeight: 700,
      letterSpacing: '0.04em',
      backgroundColor: meta.bg,
      color: meta.color,
      whiteSpace: 'nowrap',
    }}>
      {key}
    </span>
  )
}

function formatTs(ts) {
  if (!ts) return '—'
  try {
    return new Date(ts * 1000).toLocaleString()
  } catch {
    return '—'
  }
}

export default function ReviewsPanel({ user, refreshTrigger = 0, onCountChange }) {
  const [items, setItems] = useState([])
  const [counts, setCounts] = useState({
    pending_count: 0,
    total_count: 0,
    counts_by_status: { PENDING_REVIEW: 0, NEEDS_LEGAL_EDIT: 0, APPROVED: 0, DEFERRED: 0 },
  })
  const [statusFilter, setStatusFilter] = useState('ALL')
  const [selectedItem, setSelectedItem] = useState(null)
  const [history, setHistory] = useState([])
  const [loading, setLoading] = useState(false)
  const [historyLoading, setHistoryLoading] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState('')
  const [actionError, setActionError] = useState('')
  const [reviewerName, setReviewerName] = useState(user?.username || '')
  const [comment, setComment] = useState('')

  useEffect(() => {
    if (user?.username && !reviewerName) {
      setReviewerName(user.username)
    }
  }, [user, reviewerName])

  const loadData = useCallback(async () => {
    if (!user) return
    setLoading(true)
    setError('')
    try {
      const [fetchedItems, fetchedCounts] = await Promise.all([
        getReviews({ status: statusFilter }),
        getReviewCount(),
      ])
      setItems(fetchedItems)
      setCounts(fetchedCounts)
      if (onCountChange) onCountChange(fetchedCounts.pending_count ?? 0)

      setSelectedItem((prev) => {
        if (!prev) return fetchedItems[0] || null
        const match = fetchedItems.find((i) => i.review_id === prev.review_id)
        return match || fetchedItems[0] || null
      })
    } catch (err) {
      setError(extractErrorMessage(err))
    } finally {
      setLoading(false)
    }
  }, [user, statusFilter, onCountChange])

  useEffect(() => {
    loadData()
  }, [loadData, refreshTrigger])

  const loadHistory = useCallback(async (reviewId) => {
    if (!reviewId || !user) {
      setHistory([])
      return
    }
    setHistoryLoading(true)
    try {
      const events = await getReviewHistory(reviewId)
      setHistory(events)
    } catch {
      setHistory([])
    } finally {
      setHistoryLoading(false)
    }
  }, [user])

  useEffect(() => {
    if (selectedItem?.review_id) {
      loadHistory(selectedItem.review_id)
      setActionError('')
    } else {
      setHistory([])
    }
  }, [selectedItem?.review_id, loadHistory])

  const handleTransition = async (toStatus) => {
    if (!selectedItem) return
    setActionError('')
    setSubmitting(true)
    try {
      const updated = await updateReviewStatus(selectedItem.review_id, {
        status: toStatus,
        actor_name: reviewerName.trim() || user?.username || 'Reviewer',
        comment: comment.trim(),
      })
      setComment('')
      setSelectedItem(updated)
      await loadData()
      await loadHistory(updated.review_id)
    } catch (err) {
      setActionError(extractErrorMessage(err))
    } finally {
      setSubmitting(false)
    }
  }

  if (!user) {
    return (
      <div style={{ padding: '40px', textAlign: 'center', backgroundColor: '#fff', border: '1px solid var(--line)', borderRadius: '6px' }}>
        <h3 style={{ marginTop: 0 }}>Sign in to access Reviews & Sign-Off</h3>
        <p style={{ color: 'var(--muted)', fontSize: '14px' }}>
          Flagged documents and clauses are scoped to your authenticated workspace.
        </p>
      </div>
    )
  }

  const byStatus = counts.counts_by_status || {}
  const totalCount = counts.total_count || 0
  const approvedCount = byStatus.APPROVED || 0
  const signedOffPct = totalCount > 0 ? Math.round((approvedCount / totalCount) * 100) : 0

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
      {/* Zone 1: Top Summary Bar */}
      <div style={{
        backgroundColor: '#fff',
        border: '1px solid var(--line)',
        borderRadius: '6px',
        padding: '16px 20px',
      }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px', marginBottom: '14px' }}>
          <div>
            <h2 style={{ margin: 0, fontSize: '18px' }}>Compliance Reviews & Sign-Off</h2>
            <div style={{ fontSize: '12px', color: 'var(--muted)', marginTop: '2px' }}>
              Curated queue of documents and clauses intentionally flagged from Version Console
            </div>
          </div>
          <button className="btn btn-secondary" onClick={loadData} disabled={loading} style={{ fontSize: '12px', padding: '6px 12px' }}>
            {loading ? 'Refreshing…' : '↻ Refresh Queue'}
          </button>
        </div>

        {/* KPI Chips + Progress Bar */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: '10px', marginBottom: '14px' }}>
          <div style={{ padding: '10px 12px', backgroundColor: '#fffbeb', border: '1px solid #fde68a', borderRadius: '4px' }}>
            <div style={{ fontSize: '11px', color: '#92400e', fontWeight: 600 }}>PENDING REVIEW</div>
            <div style={{ fontSize: '20px', fontWeight: 700, color: '#92400e' }}>{byStatus.PENDING_REVIEW || 0}</div>
          </div>
          <div style={{ padding: '10px 12px', backgroundColor: '#fef2f2', border: '1px solid #fecaca', borderRadius: '4px' }}>
            <div style={{ fontSize: '11px', color: '#991b1b', fontWeight: 600 }}>NEEDS LEGAL EDIT</div>
            <div style={{ fontSize: '20px', fontWeight: 700, color: '#991b1b' }}>{byStatus.NEEDS_LEGAL_EDIT || 0}</div>
          </div>
          <div style={{ padding: '10px 12px', backgroundColor: '#f0fdf4', border: '1px solid #bbf7d0', borderRadius: '4px' }}>
            <div style={{ fontSize: '11px', color: '#166534', fontWeight: 600 }}>APPROVED</div>
            <div style={{ fontSize: '20px', fontWeight: 700, color: '#166534' }}>{approvedCount}</div>
          </div>
          <div style={{ padding: '10px 12px', backgroundColor: '#f8fafc', border: '1px solid #cbd5e1', borderRadius: '4px' }}>
            <div style={{ fontSize: '11px', color: '#334155', fontWeight: 600 }}>DEFERRED</div>
            <div style={{ fontSize: '20px', fontWeight: 700, color: '#334155' }}>{byStatus.DEFERRED || 0}</div>
          </div>
          <div style={{ padding: '10px 12px', backgroundColor: '#f8fafc', border: '1px solid var(--line)', borderRadius: '4px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11px', fontWeight: 600, color: 'var(--muted)', marginBottom: '6px' }}>
              <span>SIGNED OFF</span>
              <span>{signedOffPct}%</span>
            </div>
            <div style={{ height: '8px', backgroundColor: '#e2e8f0', borderRadius: '999px', overflow: 'hidden' }}>
              <div style={{ width: `${signedOffPct}%`, height: '100%', backgroundColor: '#16a34a', transition: 'width 0.25s ease' }} />
            </div>
          </div>
        </div>

        {/* Status Filter Pills */}
        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
          {[
            { key: 'ALL', label: `All (${totalCount})` },
            { key: 'PENDING_REVIEW', label: 'Pending Review' },
            { key: 'NEEDS_LEGAL_EDIT', label: 'Needs Legal Edit' },
            { key: 'APPROVED', label: 'Approved' },
            { key: 'DEFERRED', label: 'Deferred' },
          ].map((f) => (
            <button
              key={f.key}
              onClick={() => setStatusFilter(f.key)}
              className={statusFilter === f.key ? 'btn btn-primary' : 'btn btn-secondary'}
              style={{ padding: '4px 12px', fontSize: '12px' }}
            >
              {f.label}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div style={{ padding: '10px 14px', backgroundColor: '#fef2f2', border: '1px solid #fecaca', color: '#991b1b', borderRadius: '4px', fontSize: '13px' }}>
          {error}
        </div>
      )}

      {/* Zones 2 & 3: Queue Table + Right-Side Detail & Sign-Off Drawer */}
      <div style={{ display: 'grid', gridTemplateColumns: selectedItem ? 'minmax(0, 1.35fr) minmax(320px, 1fr)' : '1fr', gap: '16px', alignItems: 'start' }}>
        {/* Zone 2: Queue Table */}
        <div style={{ backgroundColor: '#fff', border: '1px solid var(--line)', borderRadius: '6px', overflow: 'hidden' }}>
          {items.length === 0 ? (
            <div style={{ padding: '36px 24px', textAlign: 'center', color: 'var(--muted)', fontSize: '13px' }}>
              No items match this filter. Flag a scan or risky clause from <strong>Version &amp; Knowledge Graph Management</strong> to start a review.
            </div>
          ) : (
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '13px' }}>
              <thead>
                <tr style={{ backgroundColor: '#f8fafc', borderBottom: '1px solid var(--line)', textAlign: 'left', fontSize: '11px', color: 'var(--muted)', textTransform: 'uppercase' }}>
                  <th style={{ padding: '10px 12px' }}>Target</th>
                  <th style={{ padding: '10px 12px' }}>Summary</th>
                  <th style={{ padding: '10px 12px' }}>Severity</th>
                  <th style={{ padding: '10px 12px' }}>Status</th>
                  <th style={{ padding: '10px 12px' }}>Last Reviewer</th>
                </tr>
              </thead>
              <tbody>
                {items.map((item) => {
                  const isSelected = selectedItem?.review_id === item.review_id
                  return (
                    <tr
                      key={item.review_id}
                      onClick={() => setSelectedItem(item)}
                      style={{
                        cursor: 'pointer',
                        borderBottom: '1px solid var(--line)',
                        backgroundColor: isSelected ? '#eff6ff' : '#fff',
                      }}
                    >
                      <td style={{ padding: '10px 12px', fontFamily: 'monospace', fontSize: '12px' }}>
                        <div style={{ fontWeight: 600, color: 'var(--ink)' }}>
                          {item.clause_id || 'Document / Version'}
                        </div>
                        <div style={{ fontSize: '11px', color: 'var(--muted)' }}>{item.graph_id}</div>
                      </td>
                      <td style={{ padding: '10px 12px' }}>
                        <div style={{ fontWeight: 500, color: 'var(--ink)' }}>{item.title_summary}</div>
                        {item.latest_comment && (
                          <div style={{ fontSize: '11px', color: 'var(--muted)', marginTop: '2px', maxWidth: '280px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                            &ldquo;{item.latest_comment}&rdquo;
                          </div>
                        )}
                      </td>
                      <td style={{ padding: '10px 12px' }}>
                        <SeverityPill severity={item.severity} />
                      </td>
                      <td style={{ padding: '10px 12px' }}>
                        <StatusPill status={item.status} />
                      </td>
                      <td style={{ padding: '10px 12px', fontSize: '12px', color: 'var(--muted)' }}>
                        {item.reviewer_name || '—'}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          )}
        </div>

        {/* Zone 3: Right-Side Detail & Sign-Off Drawer */}
        {selectedItem && (
          <div style={{
            backgroundColor: '#fff',
            border: '1px solid var(--line)',
            borderRadius: '6px',
            padding: '16px 18px',
            display: 'flex',
            flexDirection: 'column',
            gap: '14px',
          }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: '8px' }}>
              <div>
                <div style={{ fontSize: '11px', fontWeight: 700, color: 'var(--muted)', textTransform: 'uppercase' }}>
                  Review Item · {selectedItem.review_id}
                </div>
                <h3 style={{ margin: '4px 0 0', fontSize: '15px' }}>{selectedItem.title_summary}</h3>
              </div>
              <StatusPill status={selectedItem.status} />
            </div>

            <div style={{ backgroundColor: '#f8fafc', border: '1px solid var(--line)', borderRadius: '4px', padding: '10px 12px', fontSize: '12px', display: 'grid', gap: '4px' }}>
              <div><strong>Graph / Version:</strong> <span style={{ fontFamily: 'monospace' }}>{selectedItem.graph_id}</span></div>
              <div><strong>Clause:</strong> {selectedItem.clause_id || 'Whole Document / Version Pair'}</div>
              <div><strong>Type / Severity:</strong> {selectedItem.change_type} · <SeverityPill severity={selectedItem.severity} /></div>
              {selectedItem.latest_comment && (
                <div style={{ marginTop: '4px', color: '#334155' }}>
                  <strong>Latest Note:</strong> &ldquo;{selectedItem.latest_comment}&rdquo;
                </div>
              )}
            </div>

            {/* Sign-off Form */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
              <label style={{ fontSize: '12px', fontWeight: 600 }}>
                Reviewer Name
                <input
                  type="text"
                  value={reviewerName}
                  onChange={(e) => setReviewerName(e.target.value)}
                  placeholder="Enter reviewer name"
                  style={{ width: '100%', marginTop: '4px', padding: '7px 10px', border: '1px solid var(--line)', borderRadius: '4px', boxSizing: 'border-box', fontSize: '13px' }}
                />
              </label>

              <label style={{ fontSize: '12px', fontWeight: 600 }}>
                Review Comment <span style={{ fontWeight: 400, color: 'var(--muted)' }}>(required for Needs Legal Edit, Defer, or Reopen)</span>
                <textarea
                  rows={3}
                  value={comment}
                  onChange={(e) => setComment(e.target.value)}
                  placeholder="Add sign-off rationale, legal edit instructions, or deferral reason..."
                  style={{ width: '100%', marginTop: '4px', padding: '7px 10px', border: '1px solid var(--line)', borderRadius: '4px', boxSizing: 'border-box', fontSize: '13px', resize: 'vertical' }}
                />
              </label>

              {actionError && (
                <div style={{ padding: '8px 10px', backgroundColor: '#fef2f2', border: '1px solid #fecaca', color: '#991b1b', borderRadius: '4px', fontSize: '12px' }}>
                  {actionError}
                </div>
              )}

              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px', marginTop: '2px' }}>
                {selectedItem.status !== 'APPROVED' && (
                  <button
                    className="btn btn-primary"
                    disabled={submitting}
                    onClick={() => handleTransition('APPROVED')}
                    style={{ backgroundColor: '#16a34a', borderColor: '#16a34a', fontSize: '12px', padding: '6px 12px' }}
                  >
                    ✓ Approve
                  </button>
                )}
                {selectedItem.status === 'APPROVED' && (
                  <button
                    className="btn btn-secondary"
                    disabled={submitting}
                    onClick={() => handleTransition('PENDING_REVIEW')}
                    style={{ fontSize: '12px', padding: '6px 12px' }}
                  >
                    ↺ Reopen Review
                  </button>
                )}
                <button
                  className="btn btn-secondary"
                  disabled={submitting}
                  onClick={() => handleTransition('NEEDS_LEGAL_EDIT')}
                  style={{ color: '#991b1b', borderColor: '#fca5a5', fontSize: '12px', padding: '6px 12px' }}
                >
                  ✎ Needs Legal Edit
                </button>
                <button
                  className="btn btn-secondary"
                  disabled={submitting}
                  onClick={() => handleTransition('DEFERRED')}
                  style={{ fontSize: '12px', padding: '6px 12px' }}
                >
                  ⏸ Defer
                </button>
              </div>
            </div>

            {/* Chronological Audit Timeline */}
            <div style={{ borderTop: '1px solid var(--line)', paddingTop: '12px' }}>
              <div style={{ fontSize: '11px', fontWeight: 700, color: 'var(--muted)', textTransform: 'uppercase', marginBottom: '8px' }}>
                Audit Trail ({history.length})
              </div>
              {historyLoading ? (
                <div style={{ fontSize: '12px', color: 'var(--muted)' }}>Loading audit history…</div>
              ) : history.length === 0 ? (
                <div style={{ fontSize: '12px', color: 'var(--muted)' }}>No audit events yet.</div>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', maxHeight: '220px', overflowY: 'auto' }}>
                  {history.map((evt) => (
                    <div key={evt.event_id} style={{ fontSize: '12px', padding: '8px 10px', backgroundColor: '#f8fafc', borderLeft: '3px solid #94a3b8', borderRadius: '2px' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', gap: '8px' }}>
                        <strong>{evt.actor_name}</strong>
                        <span style={{ fontSize: '11px', color: 'var(--muted)' }}>{formatTs(evt.created_at)}</span>
                      </div>
                      <div style={{ fontSize: '11px', color: '#475569', marginTop: '2px' }}>
                        {evt.from_status ? `${evt.from_status} → ${evt.to_status}` : `Flagged as ${evt.to_status}`}
                      </div>
                      {evt.comment && (
                        <div style={{ marginTop: '4px', color: '#1e293b' }}>&ldquo;{evt.comment}&rdquo;</div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
