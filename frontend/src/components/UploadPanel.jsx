import React, { useState } from 'react'
import Dropzone from './Dropzone.jsx'

export default function UploadPanel({ onSubmit, isProcessing }) {
  const [regulationFiles, setRegulationFiles] = useState([])
  const [policyFiles, setPolicyFiles] = useState([])

  const canSubmit = regulationFiles.length > 0 && policyFiles.length > 0 && !isProcessing

  return (
    <section>
      <span className="eyebrow">Step 01</span>
      <h1 className="page-title">Bring in the filings</h1>
      <p className="page-lede">
        Upload the main regulatory document first. Its clauses are compared
        against the documents you add in the Policy / Master Circulars section.
      </p>

      <div className="upload-grid">
        <Dropzone
          title="Main regulatory document"
          description="The primary file whose clauses will be used as the comparison baseline."
          files={regulationFiles}
          onFilesChange={setRegulationFiles}
        />
        <Dropzone
          title="Policy / Master Circular documents"
          description="Upload master circulars and policy wording to compare against the Main Regulatory Document. Multiple files are combined into one corpus."
          files={policyFiles}
          onFilesChange={setPolicyFiles}
        />
      </div>

      <button
        className="btn btn-primary"
        disabled={!canSubmit}
        onClick={() => onSubmit(regulationFiles, policyFiles)}
      >
        {isProcessing ? (<><span className="spinner" />Processing…</>) : 'Extract & index clauses'}
      </button>
    </section>
  )
}
