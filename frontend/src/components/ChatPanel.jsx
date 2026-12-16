import React, { useState, useRef, useEffect } from 'react'
import {
  sendChatMessage,
  saveChatAssistantMessage,
  getChatConversations,
  createChatConversation,
  getChatConversation,
  deleteChatConversation,
  getUserDocuments,
  extractErrorMessage
} from '../api.js'

function displayDocType(docType) {
  return docType === 'regulatory' ? 'Main Regulatory Document' : 'Policy / Master Circular'
}

function outcomeBadgeClass(outcome, relationship) {
  const val = (relationship || outcome || '').toUpperCase()
  if (val === 'CONTRADICTION' || val === 'CONTRADICTORY' || val === 'CONFLICTS_WITH' || val === 'DELETED') return 'conflict'
  if (val === 'DIRECT_SUPPORT' || val === 'MATCHED' || val === 'EQUIVALENT' || val === 'COMPLIES_WITH' || val === 'WORDING_DIFF_NO_MATERIAL_CHANGE' || val === 'ADDED') return 'matched'
  if (val === 'PARTIAL_MATCH' || val === 'PARTIAL_COVERAGE' || val === 'NUMERICAL_OR_DEADLINE_DIFF' || val === 'DIFFERENT_CONDITIONS' || val === 'MODIFIED' || val === 'SPLIT' || val === 'MERGED') return 'partial'
  if (val === 'NOT_PRESENT_VERIFIED' || val === 'NO_MATCH_FOUND' || val === 'INSUFFICIENT_EVIDENCE') return 'missing'
  return 'neutral'
}

function OutcomeBadge({ outcome, relationship }) {
  const label = relationship && relationship !== outcome ? `${outcome} (${relationship})` : (outcome || relationship || 'INFO')
  return <span className={`rag-badge ${outcomeBadgeClass(outcome, relationship)}`}>{label}</span>
}

function MarkdownFallback({ text }) {
  if (!text) return null
  const lines = String(text).split('\n')
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
      {lines.map((line, idx) => {
        const trimmed = line.trim()
        if (!trimmed) return <div key={idx} style={{ height: '6px' }} />
        if (trimmed.startsWith('### ')) {
          return <h4 key={idx} style={{ margin: '8px 0 2px', fontSize: '0.9rem', fontWeight: 600 }}>{trimmed.slice(4)}</h4>
        }
        if (trimmed.startsWith('## ')) {
          return <h3 key={idx} style={{ margin: '10px 0 4px', fontSize: '0.96rem', fontWeight: 600 }}>{trimmed.slice(3)}</h3>
        }
        if (trimmed.startsWith('- ') || trimmed.startsWith('* ')) {
          return (
            <div key={idx} style={{ paddingLeft: '14px', position: 'relative' }}>
              <span style={{ position: 'absolute', left: '2px' }}>•</span>
              <span>{trimmed.slice(2)}</span>
            </div>
          )
        }
        return <p key={idx} style={{ margin: 0 }}>{line}</p>
      })}
    </div>
  )
}

function renderModeABody(text) {
  if (!text) return null
  const lines = String(text).split('\n')
  const blocks = []
  let i = 0

  while (i < lines.length) {
    const trimmed = lines[i].trim()
    // Markdown table block
    if (trimmed.startsWith('|') && trimmed.endsWith('|')) {
      const tableLines = []
      while (i < lines.length && lines[i].trim().startsWith('|')) {
        tableLines.push(lines[i].trim())
        i += 1
      }
      const parseRow = (row) => row.slice(1, -1).split('|').map((c) => c.trim())
      if (tableLines.length >= 2) {
        const headers = parseRow(tableLines[0])
        const hasSep = /^[:\-\s|]+$/.test(tableLines[1])
        const bodyRows = tableLines.slice(hasSep ? 2 : 1).map(parseRow)
        blocks.push(
          <div key={`tbl-${i}`} style={{ overflowX: 'auto', margin: '6px 0' }}>
            <table className="rag-table">
              <thead>
                <tr>
                  {headers.map((h, hIdx) => <th key={hIdx}>{h}</th>)}
                </tr>
              </thead>
              <tbody>
                {bodyRows.map((row, rIdx) => (
                  <tr key={rIdx}>
                    {headers.map((_, cIdx) => <td key={cIdx}>{row[cIdx] || ''}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )
        continue
      }
    }

    // Ordered step block
    if (/^\d+\.\s+/.test(trimmed)) {
      const steps = []
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        steps.push(lines[i].trim().replace(/^\d+\.\s+/, ''))
        i += 1
      }
      blocks.push(
        <ol key={`ol-${i}`} style={{ margin: '4px 0', paddingLeft: '20px', display: 'flex', flexDirection: 'column', gap: '4px' }}>
          {steps.map((s, sIdx) => <li key={sIdx}>{s}</li>)}
        </ol>
      )
      continue
    }

    if (!trimmed) {
      blocks.push(<div key={`sp-${i}`} style={{ height: '4px' }} />)
    } else if (trimmed.startsWith('### ')) {
      blocks.push(<h4 key={`h4-${i}`} style={{ margin: '6px 0 2px', fontSize: '0.88rem', fontWeight: 600 }}>{trimmed.slice(4)}</h4>)
    } else if (trimmed.startsWith('## ')) {
      blocks.push(<h3 key={`h3-${i}`} style={{ margin: '8px 0 4px', fontSize: '0.94rem', fontWeight: 600 }}>{trimmed.slice(3)}</h3>)
    } else if (trimmed.startsWith('- ') || trimmed.startsWith('* ')) {
      blocks.push(
        <div key={`li-${i}`} style={{ paddingLeft: '14px', position: 'relative' }}>
          <span style={{ position: 'absolute', left: '2px' }}>•</span>
          <span>{trimmed.slice(2)}</span>
        </div>
      )
    } else {
      blocks.push(<p key={`p-${i}`} style={{ margin: 0 }}>{lines[i]}</p>)
    }
    i += 1
  }

  return <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>{blocks}</div>
}

function ModeAResponse({ message }) {
  const sa = message.structuredAnswer
  if (!sa) {
    return <MarkdownFallback text={message.content} />
  }
  const hasSections = Array.isArray(sa.sections) && sa.sections.length > 0
  const scopeSummary = sa.document_scope_summary
  const docsWith = scopeSummary?.docs_with_evidence || []
  const docsWithout = scopeSummary?.docs_without_evidence || []
  const conflicts = Array.isArray(sa.conflicts) ? sa.conflicts : []
  const supportingEvidence = Array.isArray(sa.supporting_evidence) ? sa.supporting_evidence : []
  const relatedEvidence = Array.isArray(sa.related_evidence) ? sa.related_evidence : []

  return (
    <div>
      {sa.document_scope === 'multi_document' && (docsWith.length > 0 || docsWithout.length > 0) && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px', marginBottom: '10px', fontSize: '0.76rem' }}>
          {docsWith.map((d, idx) => (
            <span key={`with-${idx}`} className="rag-badge matched" title="Selected document with retrieved evidence">
              {d.filename || d.doc_id} v{d.version || 1} ({d.clause_count} clauses)
            </span>
          ))}
          {docsWithout.map((d, idx) => (
            <span key={`without-${idx}`} className="rag-badge neutral" title="Selected document with no relevant clauses retrieved">
              {d.filename || d.doc_id} v{d.version || 1} (no relevant clauses)
            </span>
          ))}
        </div>
      )}

      {hasSections ? (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
          {sa.sections.map((sec, idx) => (
            <div key={idx} className="rag-section">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px', flexWrap: 'wrap', marginBottom: '4px' }}>
                <div className="rag-heading" style={{ marginBottom: 0 }}>{sec.title || 'Answer'}</div>
                <div style={{ display: 'flex', gap: '4px', flexWrap: 'wrap' }}>
                  {Array.isArray(sec.source_docs) && sec.source_docs.map((src, sIdx) => (
                    <span key={`src-${sIdx}`} className="rag-badge neutral">{src}</span>
                  ))}
                  {Array.isArray(sec.citations) && sec.citations.slice(0, 4).map((cid, cIdx) => (
                    <span key={`cid-${cIdx}`} className="rag-badge neutral">Clause {cid}</span>
                  ))}
                </div>
              </div>
              {renderModeABody(sec.content)}
            </div>
          ))}
        </div>
      ) : (
        <div className="rag-section">
          <div className="rag-heading">Direct Answer</div>
          <MarkdownFallback text={sa.direct_answer || message.content} />
        </div>
      )}

      {conflicts.length > 0 && (
        <div className="rag-callout warning" style={{ marginTop: '10px' }}>
          <div className="rag-heading" style={{ marginBottom: '4px' }}>
            Conflicting Provisions Detected ({conflicts.length})
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '4px', fontSize: '0.82rem' }}>
            {conflicts.map((c, i) => (
              <div key={i}>
                • <strong>{c.doc_a} Clause {c.clause_a}</strong> vs <strong>{c.doc_b} Clause {c.clause_b}</strong>: {c.summary}
              </div>
            ))}
          </div>
        </div>
      )}

      {sa.limitations && (
        <div className="rag-callout warning" style={{ marginTop: '10px' }}>
          <div className="rag-heading" style={{ marginBottom: '2px' }}>Limitations &amp; Evidence Note</div>
          <div style={{ fontSize: '0.83rem' }}>{sa.limitations}</div>
        </div>
      )}

      {supportingEvidence.length > 0 && (
        <div className="rag-section" style={{ marginTop: '10px' }}>
          <div className="rag-heading">
            Supporting Evidence ({supportingEvidence.length} clause{supportingEvidence.length === 1 ? '' : 's'})
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
            {supportingEvidence.map((ev, i) => {
              const cls = ev.classification || 'DIRECT_SUPPORT'
              return (
                <div key={i} className="rag-callout" style={{ marginBottom: 0 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '6px', flexWrap: 'wrap', marginBottom: '3px' }}>
                    <span style={{ fontSize: '0.76rem', fontWeight: 600 }}>
                      {ev.source_doc || ev.doc_id} (v{ev.version || 1}) · Clause {ev.clause_id}
                      {ev.section ? ` · ${ev.section}` : ''}
                    </span>
                    <span className={`rag-badge ${cls === 'CONTRADICTORY' ? 'conflict' : 'matched'}`}>
                      {cls.replace(/_/g, ' ')}
                    </span>
                  </div>
                  <div style={{ fontSize: '0.82rem', color: 'var(--ink-soft)' }}>{ev.excerpt}</div>
                  {Array.isArray(ev.corroborated_by) && ev.corroborated_by.length > 0 && (
                    <div style={{ fontSize: '0.74rem', color: 'var(--muted)', marginTop: '3px' }}>
                      Also corroborated in: {ev.corroborated_by.map((c) => `${c.source_doc || c.doc_id} v${c.version || 1} Clause ${c.clause_id}`).join(', ')}
                    </div>
                  )}
                </div>
              )
            })}
          </div>
        </div>
      )}

      {relatedEvidence.length > 0 && (
        <details className="rag-details" style={{ marginTop: '8px' }}>
          <summary>Related Context ({relatedEvidence.length} clause{relatedEvidence.length === 1 ? '' : 's'})</summary>
          <div style={{ marginTop: '8px', display: 'flex', flexDirection: 'column', gap: '6px' }}>
            {relatedEvidence.map((ev, i) => (
              <div key={i} className="rag-callout" style={{ marginBottom: 0 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '6px', flexWrap: 'wrap', marginBottom: '3px' }}>
                  <span style={{ fontSize: '0.76rem', fontWeight: 600 }}>
                    {ev.source_doc || ev.doc_id} (v{ev.version || 1}) · Clause {ev.clause_id}
                    {ev.section ? ` · ${ev.section}` : ''}
                  </span>
                  <span className="rag-badge neutral">RELATED CONTEXT</span>
                </div>
                <div style={{ fontSize: '0.82rem', color: 'var(--ink-soft)' }}>{ev.excerpt}</div>
                {ev.classification_reason && (
                  <div style={{ fontSize: '0.74rem', color: 'var(--muted)', marginTop: '2px' }}>{ev.classification_reason}</div>
                )}
              </div>
            ))}
          </div>
        </details>
      )}
    </div>
  )
}

function ModeBResponse({ message }) {
  const rep = message.comparisonReport
  if (!rep) {
    return <MarkdownFallback text={message.content} />
  }
  const cov = rep.coverage || message.comparisonCoverage || {}
  const dir = rep.direction || {}
  const missingVerified = (rep.missing_provisions || []).filter((m) => m.outcome === 'NOT_PRESENT_VERIFIED')
  const retrievalMisses = (rep.missing_provisions || []).filter((m) => m.outcome === 'NO_MATCH_FOUND')
  const unevalItems = rep.unevaluated_items || []
  const notAppSummary = rep.not_applicable_summary || []

  return (
    <div>
      <div className="rag-section">
        <div className="rag-heading">
          {dir.intent === 'regulatory_to_policy'
            ? `Regulatory Coverage Evaluation (${dir.authoritative_doc} → ${dir.evaluated_doc})`
            : 'Inter-Document Comparison Overview'}
        </div>
        {rep.conclusion && <div className="rag-callout" style={{ fontSize: '0.84rem' }}>{rep.conclusion}</div>}

        <div className="rag-metrics-grid">
          <div className="rag-metric-card">
            <div className="rag-metric-label">Applicable</div>
            <div className="rag-metric-val">{cov.applicable_clauses ?? 0}</div>
          </div>
          <div className="rag-metric-card">
            <div className="rag-metric-label">Evaluated</div>
            <div className="rag-metric-val">{cov.evaluated_clauses ?? 0}</div>
          </div>
          <div className="rag-metric-card">
            <div className="rag-metric-label">Matched</div>
            <div className="rag-metric-val">{cov.matched_count ?? 0}</div>
          </div>
          <div className="rag-metric-card">
            <div className="rag-metric-label">Partial Match</div>
            <div className="rag-metric-val">{cov.partial_match_count ?? 0}</div>
          </div>
          <div className="rag-metric-card">
            <div className="rag-metric-label">Verified Missing</div>
            <div className="rag-metric-val">{cov.not_present_verified_count ?? 0}</div>
          </div>
          <div className="rag-metric-card">
            <div className="rag-metric-label">Retrieval Miss</div>
            <div className="rag-metric-val">{cov.no_match_found_count ?? 0}</div>
          </div>
          <div className="rag-metric-card">
            <div className="rag-metric-label">Not Applicable</div>
            <div className="rag-metric-val">{cov.not_applicable_count ?? 0}</div>
          </div>
          <div className="rag-metric-card">
            <div className="rag-metric-label">Unevaluated</div>
            <div className="rag-metric-val">{cov.unevaluated_applicable_clauses ?? cov.unevaluated_clauses ?? 0}</div>
          </div>
          <div className="rag-metric-card">
            <div className="rag-metric-label">Completeness</div>
            <div className="rag-metric-val">{cov.overall_comparison_completeness || 'PARTIAL'}</div>
          </div>
        </div>
        <div style={{ fontSize: '0.75rem', color: 'var(--ink-soft)' }}>
          Retrieved candidates: {cov.retrieved_candidates ?? 0} (distinct from {cov.evaluated_clauses ?? 0} evaluated clauses). {cov.verification_scope}
        </div>
      </div>

      {((rep.highlights && rep.highlights.length > 0) || (rep.numerical_differences && rep.numerical_differences.length > 0) || (rep.contradictions && rep.contradictions.length > 0)) && (
        <div className="rag-section">
          <div className="rag-heading">Key Findings, Numerical Differences &amp; Conflicts</div>
          {rep.contradictions && rep.contradictions.length > 0 && (
            <div className="rag-callout danger">
              <strong>Contradictions ({rep.contradictions.length}):</strong>
              {rep.contradictions.map((c, i) => (
                <div key={i} style={{ marginTop: '4px', fontSize: '0.82rem' }}>
                  • {c.source_doc} Clause {c.source_clause_id} vs {c.counterpart_doc} Clause {c.counterpart_clause_id}: {c.summary}
                </div>
              ))}
            </div>
          )}
          {rep.numerical_differences && rep.numerical_differences.length > 0 && (
            <div className="rag-callout warning">
              <strong>Numerical &amp; Deadline Discrepancies ({rep.numerical_differences.length}):</strong>
              {rep.numerical_differences.map((nd, i) => (
                <div key={i} style={{ marginTop: '4px', fontSize: '0.82rem' }}>
                  • {nd.source_doc} Clause {nd.source_clause_id} vs {nd.counterpart_doc} Clause {nd.counterpart_clause_id}:{' '}
                  <strong>{(nd.numerical_differences || []).join('; ')}</strong>
                </div>
              ))}
            </div>
          )}
          {rep.highlights && rep.highlights.length > 0 && (
            <ul style={{ margin: '4px 0', paddingLeft: '18px', fontSize: '0.83rem' }}>
              {rep.highlights.slice(0, 8).map((h, i) => <li key={i}>{h}</li>)}
            </ul>
          )}
        </div>
      )}

      {rep.specific_comparisons && rep.specific_comparisons.length > 0 && (
        <div className="rag-section">
          <div className="rag-heading">Clause-Level Comparison ({rep.specific_comparisons.length})</div>
          <div className="rag-table-wrap">
            <table className="rag-table">
              <thead>
                <tr>
                  <th>Source / Requirement</th>
                  <th>Counterpart</th>
                  <th>Outcome</th>
                  <th>Explanation &amp; Unsatisfied Scope</th>
                </tr>
              </thead>
              <tbody>
                {rep.specific_comparisons.map((sp, i) => (
                  <tr key={i}>
                    <td>
                      <strong>Clause {sp.source_clause_id}</strong>
                      <div style={{ fontSize: '0.73rem', color: 'var(--ink-soft)' }}>{sp.source_doc}</div>
                    </td>
                    <td>
                      <strong>Clause {sp.counterpart_clause_id}</strong>
                      <div style={{ fontSize: '0.73rem', color: 'var(--ink-soft)' }}>{sp.counterpart_doc}</div>
                    </td>
                    <td><OutcomeBadge outcome={sp.outcome} relationship={sp.relationship} /></td>
                    <td>
                      <div>{sp.summary}</div>
                      {Array.isArray(sp.substantive_differences) && sp.substantive_differences.length > 0 && (
                        <ul style={{ margin: '4px 0 0', paddingLeft: '16px', fontSize: '0.78rem', color: 'var(--ink-soft)' }}>
                          {sp.substantive_differences.map((d, j) => <li key={j}>{d}</li>)}
                        </ul>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {missingVerified.length > 0 && (
        <details className="rag-details" open={missingVerified.length <= 6}>
          <summary>Verified Missing Requirements — NOT_PRESENT_VERIFIED ({missingVerified.length})</summary>
          <div style={{ marginTop: '6px', fontSize: '0.82rem' }}>
            {missingVerified.map((m, i) => (
              <div key={i} style={{ marginBottom: '4px' }}>
                • <strong>{m.source_doc} Clause {m.source_clause_id}</strong>: {m.summary}
              </div>
            ))}
          </div>
        </details>
      )}

      {retrievalMisses.length > 0 && (
        <div className="rag-callout warning" style={{ marginTop: '8px' }}>
          <div className="rag-heading" style={{ marginBottom: '4px' }}>Unverified Retrieval Misses — NO_MATCH_FOUND ({retrievalMisses.length})</div>
          <div style={{ fontSize: '0.82rem' }}>
            Retrieval did not locate counterparts for these clauses and full verification could not complete:
            {retrievalMisses.map((m, i) => (
              <div key={i} style={{ marginTop: '3px' }}>• {m.source_doc} Clause {m.source_clause_id}: {m.summary}</div>
            ))}
          </div>
        </div>
      )}

      {rep.additional_policy_provisions && rep.additional_policy_provisions.length > 0 && (
        <details className="rag-details">
          <summary>Policy-Only Additional Provisions ({rep.additional_policy_provisions.length} — Not Regulatory Compliance Gaps)</summary>
          <div style={{ marginTop: '6px', fontSize: '0.82rem' }}>
            {rep.additional_policy_provisions.map((p, i) => (
              <div key={i} style={{ marginBottom: '4px' }}>
                • <strong>{p.source_doc} Clause {p.source_clause_id}</strong>: {p.summary}
              </div>
            ))}
          </div>
        </details>
      )}

      {(notAppSummary.length > 0 || unevalItems.length > 0) && (
        <details className="rag-details">
          <summary>
            Inapplicable ({cov.not_applicable_count ?? 0}) &amp; Unevaluated ({unevalItems.length}) Clauses
          </summary>
          <div style={{ marginTop: '6px', fontSize: '0.81rem' }}>
            {notAppSummary.map((row, i) => (
              <div key={i} style={{ marginBottom: '4px' }}>
                • <strong>NOT_APPLICABLE</strong> ({row.doc} · {row.domain}): Clauses {row.clause_ids.join(', ')} ({row.count})
              </div>
            ))}
            {unevalItems.map((u, i) => (
              <div key={`u-${i}`} style={{ marginBottom: '4px' }}>
                • <strong>UNEVALUATED</strong> ({u.source_doc} Clause {u.source_clause_id}): {u.summary}
              </div>
            ))}
          </div>
        </details>
      )}

      <details className="rag-details">
        <summary>Full Narrative Summary</summary>
        <div style={{ marginTop: '6px', fontSize: '0.82rem' }}>
          <MarkdownFallback text={message.content} />
        </div>
      </details>
    </div>
  )
}

function ModeCResponse({ message }) {
  const vr = message.versionReport
  if (!vr) {
    return <MarkdownFallback text={message.content} />
  }
  const counts = vr.counts || {}
  return (
    <div>
      <div className="rag-section">
        <div className="rag-heading">
          Version Comparison Overview ({vr.old_label} v{vr.old_version} → {vr.new_label} v{vr.new_version})
        </div>
        <div style={{ fontSize: '0.84rem', marginBottom: '8px' }}>{vr.summary}</div>
        <div className="rag-metrics-grid">
          <div className="rag-metric-card"><div className="rag-metric-label">Modified</div><div className="rag-metric-val">{counts.modified ?? 0}</div></div>
          <div className="rag-metric-card"><div className="rag-metric-label">Added</div><div className="rag-metric-val">{counts.added ?? 0}</div></div>
          <div className="rag-metric-card"><div className="rag-metric-label">Deleted</div><div className="rag-metric-val">{counts.deleted ?? 0}</div></div>
          <div className="rag-metric-card"><div className="rag-metric-label">Unchanged</div><div className="rag-metric-val">{counts.unchanged ?? 0}</div></div>
          <div className="rag-metric-card"><div className="rag-metric-label">Split</div><div className="rag-metric-val">{counts.split ?? 0}</div></div>
          <div className="rag-metric-card"><div className="rag-metric-label">Merged</div><div className="rag-metric-val">{counts.merged ?? 0}</div></div>
        </div>
        {counts.metadata_only > 0 && (
          <div style={{ fontSize: '0.75rem', color: 'var(--ink-soft)' }}>
            Note: {counts.metadata_only} metadata-only preamble/header difference(s) excluded from substantive MODIFIED counts.
          </div>
        )}
      </div>

      {vr.modified_items && vr.modified_items.length > 0 && (
        <div className="rag-section">
          <div className="rag-heading">Modified Clauses — Side-by-Side Comparison ({vr.modified_items.length})</div>
          {vr.modified_items.map((item, i) => (
            <div key={i} className="rag-callout" style={{ marginBottom: '10px' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: '6px', marginBottom: '4px' }}>
                <strong>
                  Clause {item.old_clause_id} → Clause {item.new_clause_id}
                  {item.renumbered ? ' (Renumbered & Modified)' : ''}
                </strong>
                <OutcomeBadge outcome="MODIFIED" relationship={item.stricter_or_relaxed ? `MODIFIED (${item.stricter_or_relaxed})` : 'MODIFIED'} />
              </div>
              <div style={{ fontSize: '0.82rem', fontWeight: 500, marginBottom: '4px' }}>
                Change highlight: {item.explanation}
              </div>
              <div className="rag-diff-grid">
                <div className="rag-diff-pane old">
                  <div className="rag-heading" style={{ marginBottom: '3px' }}>Previous (v{vr.old_version} · {item.old_clause_id})</div>
                  <div>{item.old_text}</div>
                </div>
                <div className="rag-diff-pane new">
                  <div className="rag-heading" style={{ marginBottom: '3px' }}>New (v{vr.new_version} · {item.new_clause_id})</div>
                  <div>{item.new_text}</div>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}

      {vr.split_items && vr.split_items.length > 0 && (
        <div className="rag-section">
          <div className="rag-heading">Split Clauses ({vr.split_items.length})</div>
          {vr.split_items.map((sp, i) => (
            <div key={i} className="rag-callout">
              <OutcomeBadge outcome="SPLIT" /> <strong>{(sp.source_ids || []).join(', ')} → {(sp.target_ids || []).join(', ')}</strong>
              {sp.notes && <div style={{ fontSize: '0.8rem', marginTop: '4px' }}>{sp.notes}</div>}
              <div className="rag-diff-grid">
                <div className="rag-diff-pane old">
                  {(sp.previous_snippets || []).map((s, j) => <div key={j}><strong>{s.clause_id}:</strong> {s.text}</div>)}
                </div>
                <div className="rag-diff-pane new">
                  {(sp.new_snippets || []).map((s, j) => <div key={j}><strong>{s.clause_id}:</strong> {s.text}</div>)}
                </div>
              </div>
            </div>
          ))}
        </div>
      )}

      {vr.merged_items && vr.merged_items.length > 0 && (
        <div className="rag-section">
          <div className="rag-heading">Merged Clauses ({vr.merged_items.length})</div>
          {vr.merged_items.map((mg, i) => (
            <div key={i} className="rag-callout">
              <OutcomeBadge outcome="MERGED" /> <strong>{(mg.source_ids || []).join(', ')} → {(mg.target_ids || []).join(', ')}</strong>
              {mg.notes && <div style={{ fontSize: '0.8rem', marginTop: '4px' }}>{mg.notes}</div>}
              <div className="rag-diff-grid">
                <div className="rag-diff-pane old">
                  {(mg.previous_snippets || []).map((s, j) => <div key={j}><strong>{s.clause_id}:</strong> {s.text}</div>)}
                </div>
                <div className="rag-diff-pane new">
                  {(mg.new_snippets || []).map((s, j) => <div key={j}><strong>{s.clause_id}:</strong> {s.text}</div>)}
                </div>
              </div>
            </div>
          ))}
        </div>
      )}

      {vr.added_items && vr.added_items.length > 0 && (
        <div className="rag-section">
          <div className="rag-heading">Added Clauses ({vr.added_items.length})</div>
          {vr.added_items.map((a, i) => (
            <div key={i} className="rag-callout">
              <OutcomeBadge outcome="ADDED" /> <strong>Clause {a.clause_id}</strong>: {a.text}
            </div>
          ))}
        </div>
      )}

      {vr.deleted_items && vr.deleted_items.length > 0 && (
        <div className="rag-section">
          <div className="rag-heading">Deleted Clauses ({vr.deleted_items.length})</div>
          {vr.deleted_items.map((d, i) => (
            <div key={i} className="rag-callout danger">
              <OutcomeBadge outcome="DELETED" /> <strong>Clause {d.clause_id}</strong>: {d.text}
            </div>
          ))}
        </div>
      )}

      {((vr.unchanged_items && vr.unchanged_items.length > 0) || (vr.renumbered_items && vr.renumbered_items.length > 0)) && (
        <details className="rag-details">
          <summary>
            Unchanged Clauses ({(vr.unchanged_items?.length || 0) + (vr.renumbered_items?.length || 0)}
            {vr.renumbered_items?.length ? ` · ${vr.renumbered_items.length} renumbered without content change` : ''})
          </summary>
          <div style={{ marginTop: '6px', fontSize: '0.81rem' }}>
            {(vr.renumbered_items || []).map((r, i) => (
              <div key={`ren-${i}`} style={{ marginBottom: '4px' }}>
                • <OutcomeBadge outcome="UNCHANGED" /> <strong>{r.old_clause_id} → {r.new_clause_id}</strong> (Renumbered): {r.text}
              </div>
            ))}
            {(vr.unchanged_items || []).map((u, i) => (
              <div key={`unc-${i}`} style={{ marginBottom: '4px' }}>
                • <OutcomeBadge outcome="UNCHANGED" /> <strong>Clause {u.clause_id}</strong>: {u.text}
              </div>
            ))}
          </div>
        </details>
      )}
    </div>
  )
}

export default function ChatPanel({ sessionId, userId = 'anonymous' }) {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [isSending, setIsSending] = useState(false)
  const [error, setError] = useState(null)
  const [failedTurn, setFailedTurn] = useState(null)
  const logRef = useRef(null)
  const loadSeqRef = useRef(0)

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

  const activeStorageKey = `sentra_active_conversation_${userId || 'anonymous'}`

  function setActiveConversationPersisted(convId) {
    setCurrentConversationId(convId || null)
    try {
      if (convId) {
        localStorage.setItem(activeStorageKey, convId)
      } else {
        localStorage.removeItem(activeStorageKey)
      }
    } catch (_) {
      // Ignore storage errors in restricted environments
    }
  }

  function mapStoredMessage(item) {
    const meta = item.metadata || {}
    return {
      role: item.role,
      content: item.content,
      sources: item.sources || [],
      evidenceStrength: meta.evidence_strength || null,
      mode: meta.mode || null,
      comparisonReport: meta.comparison_report || null,
      comparisonCoverage: meta.comparison_coverage || null,
      versionReport: meta.version_report || null,
      structuredAnswer: meta.structured_answer || null,
      savePending: false,
    }
  }

  // Fetch uploaded documents (with versions) and restore active conversation on mount / refresh
  useEffect(() => {
    let cancelled = false
    const seq = ++loadSeqRef.current
    async function loadMetadata() {
      setLoadingDocs(true)
      try {
        const [docs, savedConversations] = await Promise.all([
          getUserDocuments(null, true),
          getChatConversations(),
        ])
        if (cancelled || seq !== loadSeqRef.current) return
        setSavedDocs(docs)
        setConversations(savedConversations)

        let preferredId = null
        try {
          preferredId = localStorage.getItem(activeStorageKey)
        } catch (_) {
          preferredId = null
        }
        const targetId = savedConversations.some((c) => c.conversation_id === preferredId)
          ? preferredId
          : (savedConversations[0]?.conversation_id || null)
        if (targetId) {
          await openConversation(targetId)
        }
      } catch (e) {
        if (!cancelled) console.warn('Failed to load chat metadata:', e)
      } finally {
        if (!cancelled) setLoadingDocs(false)
      }
    }
    loadMetadata()
    return () => { cancelled = true }
  }, [userId])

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
    loadSeqRef.current += 1
    setActiveConversationPersisted(null)
    setActiveSavedContext(null)
    setSlashSelectedDocs([])
    setMessages([])
    setError(null)
    setFailedTurn(null)
  }

  async function openConversation(conversationId) {
    if (!conversationId) {
      startNewConversation()
      return
    }
    const seq = ++loadSeqRef.current
    setIsLoadingConversation(true)
    setError(null)
    setFailedTurn(null)
    try {
      const conversation = await getChatConversation(conversationId)
      if (seq !== loadSeqRef.current) return
      setActiveConversationPersisted(conversation.conversation_id)
      const savedSelDocs = Array.isArray(conversation.selected_documents) ? conversation.selected_documents : []
      setSlashSelectedDocs(savedSelDocs)
      setActiveSavedContext(
        savedSelDocs.length === 0 && conversation.doc_id
          ? {
              doc_id: conversation.doc_id || null,
              policy_version: conversation.policy_version || null,
              baseline_id: conversation.baseline_id || null,
            }
          : null,
      )
      setMessages((conversation.messages || []).map(mapStoredMessage))
    } catch (err) {
      if (seq === loadSeqRef.current) {
        setError(extractErrorMessage(err))
      }
    } finally {
      if (seq === loadSeqRef.current) {
        setIsLoadingConversation(false)
      }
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

  async function retrySaveMessage(msgIndex) {
    const target = messages[msgIndex]
    if (!target || !currentConversationId) return
    setError(null)
    try {
      await saveChatAssistantMessage(
        currentConversationId,
        target.content,
        target.sources || [],
        {
          mode: target.mode,
          evidence_strength: target.evidenceStrength,
          comparison_report: target.comparisonReport,
          comparison_coverage: target.comparisonCoverage,
          version_report: target.versionReport,
          structured_answer: target.structuredAnswer,
        },
      )
      setMessages((prev) => prev.map((m, idx) => (idx === msgIndex ? { ...m, savePending: false } : m)))
      await refreshConversations()
    } catch (err) {
      setError(`Retry save failed: ${extractErrorMessage(err)}`)
    }
  }

  async function handleSend(retryPayload = null) {
    const isRetry = Boolean(retryPayload)
    const message = (isRetry ? retryPayload.message : input).trim()
    if (!message || isSending) return

    const docsSnapshot = isRetry ? (retryPayload.slashDocs || []) : slashSelectedDocs
    const hasExplicitSlashSelection = docsSnapshot.length > 0
    const savedCtxSnapshot = isRetry ? retryPayload.savedContext : activeSavedContext
    const useLegacySavedContext = !hasExplicitSlashSelection && Boolean(savedCtxSnapshot?.doc_id)

    if (!isRetry) {
      setMessages((prev) => [...prev, { role: 'user', content: message }])
      setInput('')
    }
    setSlashOpen(false)
    setSlashFilter('')
    setIsSending(true)
    setError(null)
    setFailedTurn(null)

    const isSameDocTwoVersions = (
      docsSnapshot.length === 2
      && docsSnapshot[0].doc_id === docsSnapshot[1].doc_id
    )
    const payloadSelectedDocs = hasExplicitSlashSelection
      ? docsSnapshot.map((d, idx) => ({
          doc_id: d.doc_id,
          version: d.version,
          filename: d.filename,
          doc_type: d.doc_type,
          ...(isSameDocTwoVersions ? { role: idx === 0 ? 'previous' : 'new' } : {}),
        }))
      : null

    let activeConversationId = isRetry ? (retryPayload.conversationId || currentConversationId) : currentConversationId
    let createdFresh = false
    try {
      if (!activeConversationId) {
        const created = await createChatConversation(
          useLegacySavedContext ? savedCtxSnapshot.doc_id : null,
          useLegacySavedContext ? savedCtxSnapshot.policy_version : null,
          useLegacySavedContext ? savedCtxSnapshot.baseline_id : null,
          payloadSelectedDocs,
          message.slice(0, 100),
        )
        activeConversationId = created.conversation_id
        createdFresh = true
        setActiveConversationPersisted(activeConversationId)
        setConversations((prev) => [created, ...prev.filter((c) => c.conversation_id !== activeConversationId)])
      }

      const data = await sendChatMessage(
        sessionId,
        message,
        messages.slice(-6).map((m) => ({ role: m.role, content: m.content })),
        useLegacySavedContext ? savedCtxSnapshot.doc_id : null,
        useLegacySavedContext ? savedCtxSnapshot.policy_version : null,
        useLegacySavedContext ? savedCtxSnapshot.baseline_id : null,
        activeConversationId,
        payloadSelectedDocs,
        Boolean(isRetry && !createdFresh),
      )

      const ctx = data?.context_used || {}
      const persistedOk = data.persisted !== false
      setMessages((prev) => [...prev, {
        role: 'assistant',
        content: data.answer,
        sources: data.sources || [],
        evidenceStrength: ctx.evidence_strength || null,
        mode: ctx.mode || null,
        comparisonReport: ctx.comparison_report || null,
        comparisonCoverage: ctx.comparison_coverage || null,
        versionReport: ctx.version_report || null,
        structuredAnswer: ctx.structured_answer || null,
        savePending: !persistedOk,
      }])
      if (!persistedOk) {
        setError('Assistant response generated, but saving to conversation history failed. Use "Retry Save" on the message below.')
      }
      await refreshConversations()
    } catch (err) {
      setError(`Message could not be completed or saved: ${extractErrorMessage(err)}`)
      setFailedTurn({
        message,
        slashDocs: docsSnapshot,
        savedContext: savedCtxSnapshot,
        conversationId: activeConversationId,
      })
      if (activeConversationId) {
        await refreshConversations()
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

      {error && (
        <div className="error-banner" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
          <span>{error}</span>
          {failedTurn && (
            <button
              type="button"
              className="btn btn-secondary"
              style={{ padding: '4px 10px', fontSize: '12px' }}
              onClick={() => handleSend(failedTurn)}
              disabled={isSending}
            >
              Retry Send
            </button>
          )}
        </div>
      )}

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
              <div style={{ marginBottom: '8px', fontSize: '11px', fontWeight: 600, color: m.evidenceStrength === 'INSUFFICIENT' ? '#b91c1c' : m.evidenceStrength === 'PARTIAL' ? '#b45309' : '#047857', display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                <span>
                  Evidence: {m.evidenceStrength}{m.mode ? ` · ${m.mode.replace(/_/g, ' ').toUpperCase()}` : ''}
                </span>
                {m.savePending && (
                  <button
                    type="button"
                    className="btn btn-secondary"
                    style={{ padding: '2px 8px', fontSize: '11px' }}
                    onClick={() => retrySaveMessage(i)}
                  >
                    Retry Save
                  </button>
                )}
              </div>
            )}
            {m.role === 'user' ? (
              <div style={{ whiteSpace: 'pre-wrap' }}>{m.content}</div>
            ) : m.mode === 'mode_b_inter_doc' && m.comparisonReport ? (
              <ModeBResponse message={m} />
            ) : m.mode === 'mode_c_inter_version' && m.versionReport ? (
              <ModeCResponse message={m} />
            ) : (m.mode === 'mode_a_single_doc' || m.mode === 'mode_a_multi_doc') && m.structuredAnswer ? (
              <ModeAResponse message={m} />
            ) : (
              <MarkdownFallback text={m.content} />
            )}

            {m.role === 'assistant' && m.sources && m.sources.length > 0 && (
              <details className="rag-details" style={{ marginTop: '10px' }}>
                <summary>Grounded Evidence Paths ({m.sources.length})</summary>
                <div style={{ marginTop: '6px', fontSize: '11px' }}>
                  {m.sources.map((s, idx) => (
                    <div key={idx} style={{
                      marginBottom: '4px',
                      padding: '5px 8px',
                      backgroundColor: 'rgba(0,0,0,0.03)',
                      borderRadius: '3px',
                    }}>
                      <strong>{s.policy_id || s.source_doc}</strong> &rarr;{' '}
                      <OutcomeBadge outcome={s.outcome} relationship={s.relationship} />{' '}
                      &rarr; {s.regulatory_id || s.source_doc}
                      {s.reasoning && <div style={{ color: 'var(--ink-soft)', marginTop: '2px' }}>{s.reasoning}</div>}
                    </div>
                  ))}
                </div>
              </details>
            )}
          </div>
        ))}
        {isSending && <div className="chat-typing">Reasoning against knowledge graph &amp; clauses…</div>}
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
            Select document &amp; version (isolated scope):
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
          onClick={() => handleSend()}
          disabled={isSending || !input.trim()}
        >
          Ask
        </button>
      </div>
    </div>
  )
}
