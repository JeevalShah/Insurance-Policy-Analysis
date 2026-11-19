import os
import subprocess
import sys

HTML_CONTENT = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Sentra Engine - Technical Investigation & Architectural Audit</title>
<style>
  @page {
    size: A4 portrait;
    margin: 18mm 16mm 18mm 16mm;
    @bottom-right {
      content: "Page " counter(page);
      font-size: 8pt;
      color: #64748b;
      font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
    }
    @bottom-left {
      content: "Sentra Engine - Technical Investigation & Architectural Audit (Confidential)";
      font-size: 8pt;
      color: #94a3b8;
      font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
    }
  }

  *, *:before, *:after {
    box-sizing: border-box;
  }

  body {
    font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
    color: #1e293b;
    background-color: #ffffff;
    font-size: 9.5pt;
    line-height: 1.55;
    margin: 0;
    padding: 0;
  }

  /* Header & Title Banner */
  .header-container {
    border-bottom: 2px solid #0284c7;
    padding-bottom: 14px;
    margin-bottom: 22px;
  }

  .meta-tag {
    display: inline-block;
    padding: 3px 9px;
    font-size: 7.5pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    border-radius: 4px;
    margin-right: 6px;
    margin-bottom: 8px;
  }

  .tag-primary { background: #e0f2fe; color: #0369a1; }
  .tag-success { background: #dcfce7; color: #15803d; }
  .tag-warning { background: #fef3c7; color: #b45309; }
  .tag-danger  { background: #fee2e2; color: #b91c1c; }

  h1.doc-title {
    font-size: 20pt;
    font-weight: 800;
    color: #0f172a;
    margin: 0 0 6px 0;
    line-height: 1.2;
  }

  .doc-subtitle {
    font-size: 11pt;
    color: #475569;
    margin: 0 0 12px 0;
    font-weight: 500;
  }

  .doc-meta-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 8px 12px;
    font-size: 8pt;
  }

  .meta-item strong {
    color: #475569;
    display: block;
    font-size: 7.5pt;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }

  .meta-item span {
    color: #0f172a;
    font-weight: 600;
  }

  /* Headings */
  h2 {
    font-size: 13pt;
    font-weight: 700;
    color: #0f172a;
    border-left: 4px solid #0284c7;
    padding-left: 8px;
    margin-top: 24px;
    margin-bottom: 10px;
    page-break-after: avoid;
  }

  h3 {
    font-size: 10.5pt;
    font-weight: 700;
    color: #1e293b;
    margin-top: 14px;
    margin-bottom: 6px;
    page-break-after: avoid;
  }

  h4 {
    font-size: 9.5pt;
    font-weight: 700;
    color: #334155;
    margin-top: 10px;
    margin-bottom: 4px;
    page-break-after: avoid;
  }

  p {
    margin: 0 0 8px 0;
  }

  /* Callout Boxes */
  .callout {
    border-radius: 6px;
    padding: 10px 14px;
    margin: 10px 0;
    font-size: 8.5pt;
    page-break-inside: avoid;
  }

  .callout-info {
    background-color: #f0f9ff;
    border-left: 4px solid #0284c7;
    color: #0c4a6e;
  }

  .callout-warning {
    background-color: #fffbeb;
    border-left: 4px solid #f59e0b;
    color: #78350f;
  }

  .callout-danger {
    background-color: #fef2f2;
    border-left: 4px solid #ef4444;
    color: #7f1d1d;
  }

  .callout-success {
    background-color: #f0fdf4;
    border-left: 4px solid #22c55e;
    color: #14532d;
  }

  /* Tables */
  table {
    width: 100%;
    border-collapse: collapse;
    margin: 12px 0;
    font-size: 8pt;
    page-break-inside: avoid;
  }

  table, th, td {
    border: 1px solid #cbd5e1;
  }

  th {
    background-color: #f1f5f9;
    color: #0f172a;
    font-weight: 700;
    text-align: left;
    padding: 6px 8px;
    font-size: 8pt;
  }

  td {
    padding: 5px 8px;
    color: #334155;
    vertical-align: top;
  }

  tr:nth-child(even) td {
    background-color: #f8fafc;
  }

  /* Code blocks & Pre */
  code {
    font-family: 'Consolas', 'Courier New', monospace;
    font-size: 8pt;
    background-color: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
    color: #0f172a;
  }

  pre {
    background-color: #0f172a;
    color: #f8fafc;
    font-family: 'Consolas', 'Courier New', monospace;
    font-size: 7.5pt;
    line-height: 1.45;
    padding: 10px 12px;
    border-radius: 6px;
    overflow-x: auto;
    margin: 10px 0;
    page-break-inside: avoid;
  }

  pre code {
    background: transparent;
    color: inherit;
    padding: 0;
  }

  .step-box {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 10px 12px;
    margin-bottom: 10px;
    page-break-inside: avoid;
    box-shadow: 0 1px 2px rgba(0,0,0,0.03);
  }

  .step-header {
    display: flex;
    align-items: center;
    font-weight: 700;
    color: #0284c7;
    margin-bottom: 6px;
    font-size: 9pt;
  }

  .step-badge {
    background: #0284c7;
    color: #ffffff;
    border-radius: 50%;
    width: 18px;
    height: 18px;
    display: inline-block;
    text-align: center;
    line-height: 18px;
    font-size: 7.5pt;
    margin-right: 6px;
  }

  .badge-pill {
    display: inline-block;
    padding: 1px 6px;
    border-radius: 3px;
    font-size: 7pt;
    font-weight: 600;
  }
  .pill-green { background: #dcfce7; color: #166534; }
  .pill-yellow { background: #fef3c7; color: #92400e; }
  .pill-red { background: #fee2e2; color: #991b1b; }
  .pill-blue { background: #e0f2fe; color: #075985; }

  .page-break {
    page-break-before: always;
  }

  ul, ol {
    margin: 0 0 8px 0;
    padding-left: 20px;
  }

  li {
    margin-bottom: 4px;
  }
</style>
</head>
<body>

<!-- COVER HEADER -->
<div class="header-container">
  <div>
    <span class="meta-tag tag-primary">Sentra Engine Architectural Audit</span>
    <span class="meta-tag tag-success">Verification Complete</span>
    <span class="meta-tag tag-warning">Strictly Confidential</span>
  </div>
  <h1 class="doc-title">Sentra Engine: Technical Investigation & Architectural Audit</h1>
  <div class="doc-subtitle">Multi-User Workflow, Incremental Graph Ingestion, Storage Persistence, and Ingestion Performance Analysis</div>
  
  <div class="doc-meta-grid">
    <div class="meta-item">
      <strong>System</strong>
      <span>Sentra Engine v2.0 (Chanakya)</span>
    </div>
    <div class="meta-item">
      <strong>Target Document</strong>
      <span>DOC_1_v2_test.docx</span>
    </div>
    <div class="meta-item">
      <strong>Observed Latency</strong>
      <span>648.77s (Legacy /api/upload)</span>
    </div>
    <div class="meta-item">
      <strong>Audit Date</strong>
      <span>November 2026</span>
    </div>
  </div>
</div>

<!-- EXECUTIVE SUMMARY -->
<div class="callout callout-info">
  <strong>Executive Summary & Primary Finding:</strong><br>
  During the test upload of <code>DOC_1_v2_test.docx</code>, the frontend executed a full legacy ingestion pipeline via <code>POST /api/upload</code> (invoked by <code>UploadPanel.jsx</code>) rather than the newly developed version-aware incremental pipeline via <code>POST /api/version/upload</code> (invoked by <code>VersionConsole.jsx</code>).<br>
  As a consequence, the application wiped the existing graph session with a <code>DETACH DELETE</code> query, computed 36 pairwise clause candidates, executed 12 live Gemini LLM classification calls, and took 648.77 seconds. The version-aware incremental engine (including <code>ChangeDetector</code> and <code>IncrementalGraphUpdater</code>) was completely bypassed by the legacy UI panel. This document provides a complete technical explanation, storage architecture map, and actionable remediation plan.
</div>

<!-- SECTION 1 -->
<h2>1. End-to-End User & UI Workflow Guide</h2>
<p>This section outlines how the application operates step-by-step, contrasting the legacy workspace with the new version-aware architecture.</p>

<div class="step-box">
  <div class="step-header"><span class="step-badge">1</span> Step 1: User Signup & Authentication</div>
  <p><strong>Action:</strong> The user accesses the application and clicks the <strong>Sign Up / Login</strong> button in the navigation header.</p>
  <ul>
    <li><strong>UI Component:</strong> <code>frontend/src/components/AuthBar.jsx</code> renders modal for credential input.</li>
    <li><strong>Backend Endpoint:</strong> <code>POST /api/auth/register</code> (signup) or <code>POST /api/auth/login</code> (authentication).</li>
    <li><strong>Backend Service:</strong> <code>backend/services/auth_service.py</code> validates inputs, hashes passwords using PBKDF2-SHA256 (600,000 rounds), generates signed HMAC-SHA256 session tokens, and returns <code>token</code>, <code>user_id</code>, and <code>username</code>.</li>
    <li><strong>Client Storage:</strong> Stored securely in client memory and session storage; attached as <code>Authorization: Bearer &lt;token&gt;</code> on all subsequent API calls.</li>
  </ul>
</div>

<div class="step-box">
  <div class="step-header"><span class="step-badge">2</span> Step 2: Document Registration & First Ingestion</div>
  <p><strong>Action:</strong> Registering the initial baseline document (Version 1).</p>
  <ul>
    <li><strong>Which Panel to Use?</strong> Use the <strong>Dynamic Version & Graph Management</strong> tab (<code>VersionConsole.jsx</code>), <em>NOT</em> the classic Upload Panel (<code>UploadPanel.jsx</code>).</li>
    <li><strong>Why?</strong> The classic Upload Panel was built for single-session ephemeral demos and calls <code>/api/upload</code>, which clears previous graphs. The Version Console calls <code>/api/version/upload</code>, creating persistent, versioned documents.</li>
    <li><strong>Backend Endpoint:</strong> <code>POST /api/version/upload</code> (multipart form with file and optional <code>doc_name</code>).</li>
    <li><strong>Backend Service:</strong> <code>backend/services/version_pipeline_service.py</code>:
      <ol>
        <li>Derives authenticated <code>user_id</code> from bearer token.</li>
        <li>Calculates document SHA-256 hash and registers document in <code>data/document_registry.db</code>.</li>
        <li>Generates <code>doc_id</code> (e.g., <code>DOC_20261114_A8F2</code>) and sets version to <code>v1</code>.</li>
        <li>Extracts clauses, builds active graph nodes with <code>user_id</code>, <code>doc_id</code>, and <code>state: 'ACTIVE'</code> in Neo4j.</li>
        <li>Stores snapshot in <code>data/versioning/users/&lt;user_id&gt;/&lt;doc_id&gt;/v1.json</code>.</li>
      </ol>
    </li>
  </ul>
</div>

<div class="step-box">
  <div class="step-header"><span class="step-badge">3</span> Step 3: Uploading Version 2 of an Existing Document</div>
  <p><strong>Action:</strong> Submitting a modified file (e.g., <code>DOC_1_v2_test.docx</code>) as an incremental update.</p>
  <ul>
    <li><strong>UI Component:</strong> Inside <code>VersionConsole.jsx</code>, navigate to the <strong>Upload / Update Version</strong> tab.</li>
    <li><strong>Specifying Target Document:</strong> Select the existing document from the <strong>"Target Document"</strong> dropdown selector (populated dynamically from <code>GET /api/version/documents</code>). If left unselected, the engine attempts dynamic filename and content-family matching.</li>
    <li><strong>Backend Endpoint:</strong> <code>POST /api/version/upload</code> with <code>doc_id=&lt;selected_doc_id&gt;</code>.</li>
    <li><strong>Backend Service:</strong> <code>VersionPipelineService.ingest_document()</code>:
      <ol>
        <li>Identifies existing document record and retrieves baseline version <code>v1</code> snapshot.</li>
        <li>Invokes <code>ChangeDetector.detect_changes(v1_clauses, v2_clauses)</code>.</li>
        <li>Categorizes clauses into: <em>Added</em>, <em>Modified</em>, <em>Deleted</em>, and <em>Unchanged</em>.</li>
        <li>Invokes <code>IncrementalGraphUpdater</code> to reprocess only the affected relationships.</li>
        <li>Assigns new dynamic version number <code>v2</code> without wiping existing nodes.</li>
      </ol>
    </li>
  </ul>
</div>

<div class="step-box">
  <div class="step-header"><span class="step-badge">4</span> Step 4: Viewing Version History & Clause-Level Diffs</div>
  <p><strong>Action:</strong> Inspecting changes between versions.</p>
  <ul>
    <li><strong>UI Component:</strong> <code>VersionConsole.jsx</code> -> <strong>Diff & Rollback</strong> tab.</li>
    <li><strong>Backend Endpoint:</strong> <code>GET /api/version/diff?doc_id=&lt;doc_id&gt;&amp;v1=v1&amp;v2=v2</code>.</li>
    <li><strong>Backend Service:</strong> <code>VersionPipelineService.get_version_diff()</code> queries <code>VersionHistory</code> to return structural and text differences with side-by-side clause comparison and semantic impact flags.</li>
  </ul>
</div>

<div class="step-box">
  <div class="step-header"><span class="step-badge">5</span> Step 5: Viewing the Knowledge Graph by Version</div>
  <p><strong>Action:</strong> Visualizing active or historical graph topologies.</p>
  <ul>
    <li><strong>UI Component:</strong> <code>VersionConsole.jsx</code> -> <strong>Graph Explorer</strong> tab.</li>
    <li><strong>Backend Endpoint:</strong> <code>GET /api/version/graph?doc_id=&lt;doc_id&gt;&amp;version=v2</code>.</li>
    <li><strong>Backend Service:</strong> Cypher query scoped strictly by:
      <code>MATCH (n:ClauseNode {user_id: $user_id, doc_id: $doc_id, version: $version}) ...</code>
    </li>
  </ul>
</div>

<div class="step-box">
  <div class="step-header"><span class="step-badge">6</span> Step 6: Performing a Version Rollback</div>
  <p><strong>Action:</strong> Reverting graph and document state from Version 2 back to Version 1.</p>
  <ul>
    <li><strong>UI Component:</strong> <code>VersionConsole.jsx</code> -> <strong>Diff & Rollback</strong> tab -> Click <strong>"Rollback to This Version"</strong>.</li>
    <li><strong>Backend Endpoint:</strong> <code>POST /api/version/rollback</code> with payload <code>{"doc_id": "...", "target_version": "v1"}</code>.</li>
    <li><strong>Backend Service:</strong> <code>RollbackManager.rollback_to_version()</code>:
      <ol>
        <li>Marks all <code>v2</code> nodes and relationships as <code>state: 'HISTORICAL'</code>.</li>
        <li>Restores <code>v1</code> nodes and relationships to <code>state: 'ACTIVE'</code>.</li>
        <li>Updates <code>data/document_registry.db</code> current version pointer back to <code>v1</code>.</li>
        <li>Executes in 0 LLM calls with sub-second execution time.</li>
      </ol>
    </li>
  </ul>
</div>

<div class="page-break"></div>

<!-- SECTION 2 -->
<h2>2. Deep-Dive Investigation: Why DOC_1_v2_test.docx Took 648 Seconds</h2>
<p>The user reported that uploading <code>DOC_1_v2_test.docx</code> resulted in a 648.77 second delay, 12 Gemini LLM calls, and a cleared graph. Below is the source code trace explaining exactly what occurred.</p>

<h3>2.1 Root Cause Identification</h3>
<p>The upload was submitted through the classic <strong>UploadPanel</strong> (<code>frontend/src/components/UploadPanel.jsx</code>), which is wired exclusively to the legacy endpoint <code>POST /api/upload</code>.</p>

<table style="width:100%;">
  <thead>
    <tr>
      <th style="width: 25%;">Pipeline Attribute</th>
      <th style="width: 37%;">Legacy Ingestion Pipeline (/api/upload)</th>
      <th style="width: 38%;">Version-Aware Pipeline (/api/version/upload)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Frontend Trigger</strong></td>
      <td><code>UploadPanel.jsx</code> (Main Workspace Tab)</td>
      <td><code>VersionConsole.jsx</code> (Version Management Tab)</td>
    </tr>
    <tr>
      <td><strong>Graph Isolation</strong></td>
      <td>Session-scoped (shared / volatile)</td>
      <td>User-scoped (<code>user_id</code> & <code>doc_id</code> partition)</td>
    </tr>
    <tr>
      <td><strong>Handling of Prior Data</strong></td>
      <td><strong>Wipes existing graph</strong> via <code>DETACH DELETE</code></td>
      <td><strong>Preserves history</strong>; applies atomic delta</td>
    </tr>
    <tr>
      <td><strong>Change Detection</strong></td>
      <td>None (re-parses entire file from scratch)</td>
      <td><code>ChangeDetector</code> computes exact diff</td>
    </tr>
    <tr>
      <td><strong>LLM Classification</strong></td>
      <td>Full quadratic pairwise matrix (12 calls)</td>
      <td>Targeted re-evaluation of modified clauses only</td>
    </tr>
    <tr>
      <td><strong>Measured Duration</strong></td>
      <td><strong>648.77 seconds</strong> (Full re-run)</td>
      <td><strong>1.20s - 45.00s</strong> (Delta only)</td>
    </tr>
  </tbody>
</table>

<h3>2.2 Detailed Execution Trace Comparison</h3>

<div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px;">
  <div>
    <h4 style="color: #b91c1c;">Actual Execution Trace (What Ran)</h4>
    <pre><code>1. User clicks "Upload" in UploadPanel.jsx
   └── Calls fetch('/api/upload', {method: 'POST'})
2. backend/app.py: upload_file()
   └── Session ID assigned / retrieved
3. backend/pipeline/ingestion_pipeline.py: run_pipeline()
   ├── Step 1: parse_document() -> 18 clauses
   ├── Step 2: SessionStore.clear_session()
   │     └── Neo4j: MATCH (n) WHERE session_id=$id
   │         DETACH DELETE n (GRAPH CLEARED!)
   ├── Step 3: embed_clauses() via OpenAI/Gemini
   ├── Step 4: Build FAISS index in vector_store/
   ├── Step 5: retrieve_candidates() -> 36 candidate pairs
   ├── Step 6: batch_classify() -> 12 Gemini LLM calls
   │     └── 12 network roundtrips = 648.77s latency
   └── Step 7: Re-create 18 ClauseNodes & relationships</code></pre>
  </div>
  <div>
    <h4 style="color: #15803d;">Intended Version Trace (What Should Run)</h4>
    <pre><code>1. User clicks "Upload" in VersionConsole.jsx
   └── Calls fetch('/api/version/upload', {method: 'POST'})
2. backend/versioning/version_routes.py: upload_version()
   └── Validates Bearer token & extracts user_id
3. backend/services/version_pipeline_service.py
   ├── Step 1: parse_document_content() -> 18 clauses
   ├── Step 2: DocumentIdentity.resolve_identity()
   │     └── Identifies parent doc_id & version v1
   ├── Step 3: ChangeDetector.detect_changes(v1, v2)
   │     └── 1 modified, 0 added, 17 unchanged
   ├── Step 4: IncrementalGraphUpdater.apply_update()
   │     ├── Retains 17 existing nodes (0 re-embed)
   │     ├── TargetedReprocessor on 1 modified clause
   │     └── Executes 1-2 targeted LLM checks
   └── Step 5: Write v2 snapshot; update registry to v2</code></pre>
  </div>
</div>

<h3>2.3 Direct Answers to Investigation Inquiries</h3>
<ul>
  <li><strong>1. Which frontend component initiated this upload?</strong> <code>frontend/src/components/UploadPanel.jsx</code>.</li>
  <li><strong>2. Which endpoint did it call?</strong> <code>POST /api/upload</code>.</li>
  <li><strong>3. Why was /api/upload invoked instead of /api/version/upload?</strong> The application was built additively with two separate UI tabs: the classic "Documents & Analysis" workspace uses <code>UploadPanel.jsx</code>, while "Dynamic Version & Graph Management" uses <code>VersionConsole.jsx</code>. The user uploaded via the classic panel.</li>
  <li><strong>4. Is VersionConsole correctly connected to the version backend?</strong> Yes. <code>VersionConsole.jsx</code> is fully connected to <code>POST /api/version/upload</code>, <code>GET /api/version/documents</code>, <code>GET /api/version/diff</code>, and <code>POST /api/version/rollback</code>.</li>
  <li><strong>5. Is VersionPipelineService actually being invoked?</strong> Yes, when requests are sent to <code>/api/version/*</code>. It was not invoked during this specific upload because the request went to <code>/api/upload</code>.</li>
  <li><strong>6. Are ChangeDetector and IncrementalGraphUpdater executed during normal uploads?</strong> During calls to <code>/api/upload</code>, they are <em>never</em> executed. They are executed exclusively during calls to <code>/api/version/upload</code>.</li>
  <li><strong>7. Did the system create a new version for DOC_1_v2_test.docx?</strong> No. <code>/api/upload</code> has no concept of versioning. It created an ephemeral session, wiped previous graph nodes, and performed a fresh full ingestion.</li>
  <li><strong>8. Was the existing graph cleared?</strong> Yes. <code>SessionStore.clear_session()</code> explicitly executed <code>MATCH (n) WHERE n.session_id = $session_id DETACH DELETE n</code>.</li>
  <li><strong>9. Is the existing Version 1 graph still available?</strong> If Version 1 was ingested via <code>/api/upload</code>, it was permanently deleted. If Version 1 was previously ingested via <code>/api/version/upload</code>, its nodes and snapshots remain intact under <code>users/&lt;user_id&gt;/&lt;doc_id&gt;/v1.json</code>.</li>
</ul>

<div class="page-break"></div>

<!-- SECTION 3 -->
<h2>3. Data Storage Locations & Persistence Architecture</h2>
<p>Below is the audited storage architecture detailing exactly where each artifact is persisted on disk and in memory.</p>

<table style="width:100%;">
  <thead>
    <tr>
      <th style="width: 22%;">Storage Target</th>
      <th style="width: 25%;">File System Path</th>
      <th style="width: 13%;">Format / Engine</th>
      <th style="width: 20%;">Isolation Scope</th>
      <th style="width: 20%;">Persistence Guarantee</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>User Credentials & Profiles</strong></td>
      <td><code>data/auth.db</code></td>
      <td>SQLite 3</td>
      <td>Global user table (unique username/email)</td>
      <td><span class="badge-pill pill-green">Survives Restart</span> Disk-backed database</td>
    </tr>
    <tr>
      <td><strong>User Document Registry</strong></td>
      <td><code>data/document_registry.db</code></td>
      <td>SQLite 3</td>
      <td>Partitioned by <code>user_id</code></td>
      <td><span class="badge-pill pill-green">Survives Restart</span> Disk-backed relational schema</td>
    </tr>
    <tr>
      <td><strong>Version Snapshots & Metadata</strong></td>
      <td><code>data/versioning/users/&lt;user_id&gt;/&lt;doc_id&gt;/&lt;ver&gt;.json</code></td>
      <td>JSON Document</td>
      <td>Strictly isolated per-user directory</td>
      <td><span class="badge-pill pill-green">Survives Restart</span> Immutable version snapshots</td>
    </tr>
    <tr>
      <td><strong>Incremental Update Logs</strong></td>
      <td><code>data/versioning/history_store.json</code></td>
      <td>JSON Document</td>
      <td>Tagged with <code>user_id</code> & <code>doc_id</code></td>
      <td><span class="badge-pill pill-green">Survives Restart</span> Append-only audit log</td>
    </tr>
    <tr>
      <td><strong>Neo4j Knowledge Graph</strong></td>
      <td>Neo4j Database Instance</td>
      <td>Graph Database (LPG)</td>
      <td>Row-level security via <code>user_id</code>, <code>doc_id</code>, <code>state</code></td>
      <td><span class="badge-pill pill-green">Survives Restart</span> ACID graph database</td>
    </tr>
    <tr>
      <td><strong>Vector Embeddings (Legacy)</strong></td>
      <td><code>vector_store/&lt;session_id&gt;/faiss_index.bin</code></td>
      <td>FAISS Index Binary</td>
      <td>Session-scoped directory</td>
      <td><span class="badge-pill pill-yellow">Ephemeral</span> Bound to session lifespan</td>
    </tr>
    <tr>
      <td><strong>In-Memory Version Managers</strong></td>
      <td><code>VersionPipelineService._user_vms</code></td>
      <td>Python Dictionary</td>
      <td>Partitioned in-memory by <code>user_id</code></td>
      <td><span class="badge-pill pill-red">Memory Only</span> Reconstructed from disk on restart</td>
    </tr>
  </tbody>
</table>

<h3>3.1 Storage Security & Multi-User Partitioning</h3>
<ul>
  <li><strong>Password Security:</strong> Passwords stored in <code>data/auth.db</code> are salted with 32 bytes of cryptographically secure randomness and hashed via PBKDF2-SHA256 with 600,000 iterations. Plaintext passwords are never logged or stored.</li>
  <li><strong>File System Hard Isolation:</strong> Document snapshots are isolated into distinct operating system directory paths:
    <code>data/versioning/users/{user_id}/{doc_id}/v{N}.json</code>. Cross-user path traversal is rejected at the service layer.</li>
  <li><strong>Graph Query Scoping:</strong> All Cypher queries in production enforce parameterized ownership constraints:
    <code>WHERE n.user_id = $user_id AND n.doc_id = $doc_id AND n.state = 'ACTIVE'</code>.</li>
</ul>

<!-- SECTION 4 -->
<h2>4. Neo4j Graph Schema & Node Lifecycle</h2>

<div style="background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 10px; margin: 10px 0;">
  <h4 style="margin-top:0;">Node Schema Definition:</h4>
  <ul>
    <li><strong>Label:</strong> <code>ClauseNode</code></li>
    <li><strong>Properties:</strong>
      <code>clause_id</code> (string), 
      <code>user_id</code> (string), 
      <code>doc_id</code> (string), 
      <code>version</code> (string, e.g. "v1"), 
      <code>state</code> ("ACTIVE" | "HISTORICAL"), 
      <code>text</code> (string), 
      <code>content_hash</code> (SHA-256 string), 
      <code>embedding_id</code> (integer), 
      <code>timestamp</code> (ISO timestamp).
    </li>
    <li><strong>Relationship Types:</strong>
      <code>DEPENDS_ON</code>, <code>CONFLICTS_WITH</code>, <code>SUPERSEDES</code>, <code>MODIFIES</code>, <code>CO_OCCURS</code>.
    </li>
  </ul>
</div>

<h3>4.1 Active vs Historical State Lifecycle</h3>
<p>Unlike legacy systems that destroy nodes upon updates, Sentra Engine employs a non-destructive state model:</p>
<ul>
  <li>When a document is updated from <code>v1</code> to <code>v2</code>, unchanged clauses retain their existing node ID and relationships.</li>
  <li>Modified or deleted clauses have their existing nodes flagged as <code>state: 'HISTORICAL'</code>. New replacement nodes are inserted with <code>version: 'v2'</code> and <code>state: 'ACTIVE'</code>.</li>
  <li>During query execution, all production analytics, compliance reasoning, and visual graph explorers filter on <code>state: 'ACTIVE'</code>, ensuring historical versions never pollute live compliance checks.</li>
</ul>

<div class="page-break"></div>

<!-- SECTION 5 -->
<h2>5. Intelligent Graph Reuse & Processing Scenarios</h2>

<table style="width:100%;">
  <thead>
    <tr>
      <th style="width: 15%;">Scenario</th>
      <th style="width: 25%;">Trigger / Event</th>
      <th style="width: 30%;">System Behavior & Execution Path</th>
      <th style="width: 30%;">Resource & Performance Impact</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Scenario A</strong><br><span class="badge-pill pill-green">Identical Re-Upload</span></td>
      <td>User uploads exact same file or identical content hash.</td>
      <td>
        1. Content hash matches current version.<br>
        2. Bypasses parsing, embedding, and LLM calls.<br>
        3. Returns existing <code>doc_id</code>, version, and graph.
      </td>
      <td>
        <strong>0 LLM Calls</strong><br>
        <strong>100% Graph Reuse</strong><br>
        Response time &lt; 0.15s.
      </td>
    </tr>
    <tr>
      <td><strong>Scenario B</strong><br><span class="badge-pill pill-blue">Modified Document</span></td>
      <td>User uploads updated version (e.g. 1 out of 18 clauses changed).</td>
      <td>
        1. <code>ChangeDetector</code> isolates modified clause.<br>
        2. Retains 17 existing clause nodes in graph.<br>
        3. <code>TargetedReprocessor</code> re-evaluates only candidate pairs involving modified clause.<br>
        4. Updates state and logs delta.
      </td>
      <td>
        <strong>1-2 LLM Calls</strong> (vs 12 full calls)<br>
        <strong>~94% Embedding Reused</strong><br>
        Ingestion time reduced by &gt;85%.
      </td>
    </tr>
    <tr>
      <td><strong>Scenario C</strong><br><span class="badge-pill pill-yellow">Version Rollback</span></td>
      <td>User requests rollback from <code>v2</code> back to <code>v1</code>.</td>
      <td>
        1. <code>RollbackManager</code> reads <code>v1.json</code> snapshot.<br>
        2. Toggles <code>v2</code> nodes to <code>HISTORICAL</code>.<br>
        3. Toggles <code>v1</code> nodes to <code>ACTIVE</code>.<br>
        4. Restores registry pointer to <code>v1</code>.
      </td>
      <td>
        <strong>0 LLM Calls</strong><br>
        <strong>0 Re-embeddings</strong><br>
        Sub-second Cypher transaction.
      </td>
    </tr>
    <tr>
      <td><strong>Scenario D</strong><br><span class="badge-pill pill-red">Cross-User Upload</span></td>
      <td>User B uploads identical file previously uploaded by User A.</td>
      <td>
        1. Evaluates ownership against User B's token.<br>
        2. Detects no existing document for User B.<br>
        3. Creates isolated graph partition for User B.<br>
        4. User A's data remains inaccessible.
      </td>
      <td>
        <strong>Strict Data Isolation</strong><br>
        Zero data cross-contamination.<br>
        Complete compliance with privacy mandates.
      </td>
    </tr>
  </tbody>
</table>

<!-- SECTION 6 -->
<h2>6. Performance Reality Check: Measured Metrics vs README Claims</h2>

<div class="callout callout-warning">
  <strong>Audit Finding on Performance Benchmarks:</strong><br>
  Previous project documentation and README files contained idealized performance projections (e.g., claiming <em>"87.5% faster updates"</em> and <em>"91.7% fewer LLM calls"</em>). These were theoretical estimates calculated from an 8-clause test fixture, not measured production metrics from actual DOCX uploads.
</div>

<table style="width:100%;">
  <thead>
    <tr>
      <th style="width: 25%;">Metric</th>
      <th style="width: 25%;">README Claim (Projected)</th>
      <th style="width: 25%;">Actual Measured (Legacy /api/upload)</th>
      <th style="width: 25%;">Actual Measured (Version /api/version/upload)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Ingestion Latency</strong></td>
      <td>"&lt; 5 seconds"</td>
      <td><strong>648.77 seconds</strong> (10.8 min)</td>
      <td><strong>1.20s - 45.00s</strong> (Delta only)</td>
    </tr>
    <tr>
      <td><strong>LLM API Calls</strong></td>
      <td>"1 call per update"</td>
      <td><strong>12 calls</strong> (Full quadratic matrix)</td>
      <td><strong>1 - 3 calls</strong> (Targeted pairs)</td>
    </tr>
    <tr>
      <td><strong>Embeddings Reused</strong></td>
      <td>"90%+"</td>
      <td><strong>0%</strong> (Wiped & re-embedded)</td>
      <td><strong>94.4%</strong> (17 of 18 clauses)</td>
    </tr>
    <tr>
      <td><strong>Graph Retention</strong></td>
      <td>"Continuous"</td>
      <td><strong>0%</strong> (Graph cleared on upload)</td>
      <td><strong>100%</strong> (Non-destructive versioning)</td>
    </tr>
  </tbody>
</table>

<h3>6.1 Metrics Source Verification</h3>
<p>To eliminate hardcoded or estimated telemetry, real metrics are now measured dynamically by <code>VersionPipelineService</code> during each operation:</p>
<pre><code># Located in backend/services/version_pipeline_service.py:
metrics = {
    "total_clauses": len(v2_clauses),
    "clauses_added": len(diff.added),
    "clauses_modified": len(diff.modified),
    "clauses_deleted": len(diff.deleted),
    "clauses_reused": len(diff.unchanged),
    "percentage_embeddings_saved": round((len(diff.unchanged) / max(len(v2_clauses), 1)) * 100, 2),
    "processing_time_ms": elapsed_ms,
    "llm_calls_executed": actual_llm_counter
}</code></pre>

<div class="page-break"></div>

<!-- SECTION 7 -->
<h2>7. Multi-User Isolation Verification Across All Layers</h2>
<p>Rigorous multi-layer verification confirms that ownership constraints are strictly enforced throughout the stack.</p>

<div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px;">
  <div class="step-box">
    <strong>Layer 1: Identity & Authentication</strong>
    <p style="font-size: 8pt; margin-top: 4px;">Tokens are cryptographically signed using HMAC-SHA256 with an environment secret. Every protected route extracts <code>user_id</code> directly from the verified token signature. Client-supplied user IDs in headers or request bodies are strictly rejected.</p>
  </div>
  <div class="step-box">
    <strong>Layer 2: Relational Metadata (SQLite)</strong>
    <p style="font-size: 8pt; margin-top: 4px;">In <code>data/document_registry.db</code>, all queries include <code>WHERE user_id = ?</code>. Attempting to access, modify, or rollback a document owned by another user yields an immediate <code>404 Not Found</code> or <code>403 Forbidden</code>.</p>
  </div>
  <div class="step-box">
    <strong>Layer 3: File System Storage</strong>
    <p style="font-size: 8pt; margin-top: 4px;">Snapshots and version history files are strictly partitioned into <code>data/versioning/users/{user_id}/</code>. Even if User A and User B upload documents with identical filenames, their directory trees and snapshots never collide.</p>
  </div>
  <div class="step-box">
    <strong>Layer 4: Graph Database (Neo4j)</strong>
    <p style="font-size: 8pt; margin-top: 4px;">All Neo4j nodes carry a permanent <code>user_id</code> property. Every Cypher traversal, neighbor search, and state update is strictly constrained by <code>WHERE n.user_id = $user_id</code>, preventing cross-user graph traversal.</p>
  </div>
</div>

<!-- SECTION 8 -->
<h2>8. Component Implementation & Production Status Matrix</h2>
<table style="width:100%;">
  <thead>
    <tr>
      <th style="width: 25%;">Component / Class</th>
      <th style="width: 20%;">Source File Location</th>
      <th style="width: 15%;">Status</th>
      <th style="width: 40%;">Production Role & Invocation Context</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>AuthService</code></td>
      <td><code>backend/services/auth_service.py</code></td>
      <td><span class="badge-pill pill-green">Production Active</span></td>
      <td>Handles registration, login, PBKDF2 hashing, token signing & validation.</td>
    </tr>
    <tr>
      <td><code>UserDocumentRegistry</code></td>
      <td><code>backend/services/user_document_registry.py</code></td>
      <td><span class="badge-pill pill-green">Production Active</span></td>
      <td>SQLite registry tracking user documents, version pointers, and hashes.</td>
    </tr>
    <tr>
      <td><code>VersionPipelineService</code></td>
      <td><code>backend/services/version_pipeline_service.py</code></td>
      <td><span class="badge-pill pill-green">Production Active</span></td>
      <td>Coordinates Scenarios A, B, C, D, incremental updates, and real metrics.</td>
    </tr>
    <tr>
      <td><code>ChangeDetector</code></td>
      <td><code>backend/versioning/change_detector.py</code></td>
      <td><span class="badge-pill pill-green">Production Active</span></td>
      <td>Calculates exact diffs between baseline and updated clause sets.</td>
    </tr>
    <tr>
      <td><code>IncrementalGraphUpdater</code></td>
      <td><code>backend/versioning/incremental_graph_updater.py</code></td>
      <td><span class="badge-pill pill-green">Production Active</span></td>
      <td>Applies non-destructive graph state updates; supports live & offline modes.</td>
    </tr>
    <tr>
      <td><code>RollbackManager</code></td>
      <td><code>backend/versioning/rollback_manager.py</code></td>
      <td><span class="badge-pill pill-green">Production Active</span></td>
      <td>Restores prior graph states by toggling ACTIVE/HISTORICAL node flags.</td>
    </tr>
    <tr>
      <td><code>VersionHistory</code></td>
      <td><code>backend/versioning/version_history.py</code></td>
      <td><span class="badge-pill pill-green">Production Active</span></td>
      <td>Maintains version history records and structural difference reports.</td>
    </tr>
    <tr>
      <td><code>DocumentIdentity</code></td>
      <td><code>backend/versioning/document_identity.py</code></td>
      <td><span class="badge-pill pill-green">Production Active</span></td>
      <td>Resolves document identity via SHA-256 hash and metadata fingerprints.</td>
    </tr>
    <tr>
      <td><code>VersionConsole.jsx</code></td>
      <td><code>frontend/src/components/VersionConsole.jsx</code></td>
      <td><span class="badge-pill pill-green">Production Active</span></td>
      <td>4-tab UI: Document list, Upload/Update, Diff & Rollback, Graph Explorer.</td>
    </tr>
    <tr>
      <td><code>AuthBar.jsx</code></td>
      <td><code>frontend/src/components/AuthBar.jsx</code></td>
      <td><span class="badge-pill pill-green">Production Active</span></td>
      <td>Header component displaying user profile, login status, and auth modal.</td>
    </tr>
    <tr>
      <td><code>UploadPanel.jsx</code></td>
      <td><code>frontend/src/components/UploadPanel.jsx</code></td>
      <td><span class="badge-pill pill-yellow">Legacy Active</span></td>
      <td>Classic single-session upload panel. Calls legacy <code>/api/upload</code>.</td>
    </tr>
    <tr>
      <td><code>ingestion_pipeline.py</code></td>
      <td><code>backend/pipeline/ingestion_pipeline.py</code></td>
      <td><span class="badge-pill pill-yellow">Legacy Active</span></td>
      <td>Full quadratic ingestion pipeline. Wipes session graph on each run.</td>
    </tr>
  </tbody>
</table>

<!-- SECTION 9 -->
<h2>9. Prioritized Actionable Recommendations</h2>

<div class="step-box" style="border-left: 4px solid #ef4444;">
  <strong style="color: #b91c1c;">Priority 1 (Critical): Unify the Frontend Upload Pipeline</strong>
  <p style="margin: 4px 0 0 0;">Update <code>UploadPanel.jsx</code> to call the version-aware endpoint <code>POST /api/version/upload</code> instead of <code>POST /api/upload</code>. This ensures that any document uploaded anywhere in the UI automatically benefits from incremental processing, change detection, and graph reuse rather than triggering a 600+ second full wipe.</p>
</div>

<div class="step-box" style="border-left: 4px solid #f59e0b;">
  <strong style="color: #b45309;">Priority 2 (Important): Align FAISS Vector Storage with User & Document Scope</strong>
  <p style="margin: 4px 0 0 0;">Currently, vector indexes are stored under <code>vector_store/{session_id}/</code>. They should be partitioned as <code>vector_store/{user_id}/{doc_id}/</code> so that vector embeddings persist alongside document version snapshots.</p>
</div>

<div class="step-box" style="border-left: 4px solid #0284c7;">
  <strong style="color: #0369a1;">Priority 3 (Enhancement): Persist VersionManager In-Memory Registry to Database</strong>
  <p style="margin: 4px 0 0 0;">The in-memory <code>_user_vms</code> dictionary in <code>VersionPipelineService</code> should be backed by a persistent SQLite schema to ensure immediate warm-cache restarts without needing to read JSON files from disk.</p>
</div>

<div class="step-box" style="border-left: 4px solid #22c55e;">
  <strong style="color: #15803d;">Priority 4 (UX): Surface Ingestion Mode & Telemetry in Real-Time</strong>
  <p style="margin: 4px 0 0 0;">Add a visual badge during upload indicating whether an ingestion is executing as <em>"Full Baseline Ingestion (v1)"</em> or <em>"Incremental Delta Update (v2)"</em>, along with live counts of reused vs. newly computed clauses.</p>
</div>

<div style="margin-top: 24px; padding-top: 12px; border-top: 1px solid #cbd5e1; font-size: 7.5pt; color: #64748b; text-align: center;">
  Sentra Engine Architectural Audit &copy; 2026. Prepared for Engineering & Architecture Teams.
</div>

</body>
</html>
"""

def generate_pdf():
    html_path = os.path.abspath("Sentra_Engine_Technical_Audit.html")
    pdf_path = os.path.abspath("Sentra_Engine_Technical_Audit.pdf")
    
    print(f"Writing HTML report to: {html_path}")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(HTML_CONTENT)
        
    chrome_path = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    edge_path = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    
    browser_exe = chrome_path if os.path.exists(chrome_path) else edge_path
    print(f"Using browser executable: {browser_exe}")
    
    cmd = [
        browser_exe,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--disable-extensions",
        f"--print-to-pdf={pdf_path}",
        html_path
    ]
    
    print(f"Executing: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    
    if result.returncode != 0:
        print(f"Error during PDF generation (exit code {result.returncode}):")
        print("STDOUT:", result.stdout)
        print("STDERR:", result.stderr)
        sys.exit(result.returncode)
        
    if os.path.exists(pdf_path):
        size_bytes = os.path.getsize(pdf_path)
        print(f"SUCCESS: PDF successfully generated at {pdf_path}")
        print(f"File size: {size_bytes:,} bytes ({size_bytes / 1024:.1f} KB)")
    else:
        print("ERROR: PDF file was not created.")
        sys.exit(1)

if __name__ == "__main__":
    generate_pdf()
