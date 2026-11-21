"""Document-level IRDAI hierarchy edges backed by explicit source evidence."""

import json
from typing import Any, Dict, List, Optional


SUPPORTED_RELATIONSHIPS = {
    "ISSUED_UNDER", "AMENDS", "CLARIFIES", "CONSOLIDATES",
    "REPEALS", "SUPERSEDES", "REFERENCES",
}


def upsert_regulatory_documents(
    driver,
    documents: List[Dict[str, Any]],
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Write document metadata and only resolve references to known exact IDs.

    Unmatched citations are returned for review and do not become graph edges.
    Scope is the authenticated user where available, otherwise the upload
    session, so documents from different users cannot be linked together.
    """
    if not driver or not documents:
        return {"documents_written": 0, "relationships_written": 0, "unresolved_references": []}
    if not user_id and not session_id:
        raise ValueError("A user_id or session_id is required to scope regulatory documents.")

    scope_key = f"user:{user_id}" if user_id else f"session:{session_id}"
    unresolved = []
    writes = 0
    relationships_written = 0
    with driver.session() as session:
        for document in documents:
            if document.get("document_type") not in {"master_circular", "circular", "gazette_regulation", "regulation", "unknown"}:
                continue
            doc_key = str(document.get("doc_id") or document.get("filename") or "").strip()
            if not doc_key:
                continue
            identifiers = [str(value).upper().replace(" ", "").rstrip(".,;:") for value in document.get("identifiers", []) if value]
            props = {
                "scope_key": scope_key,
                "user_id": user_id or "",
                "session_id": session_id or "",
                "doc_id": doc_key,
                "id": f"document:{doc_key}",
                "title": str(document.get("title") or doc_key)[:500],
                "document_type": str(document.get("document_type") or "unknown"),
                "issuer": str(document.get("issuer") or "")[:250],
                "identifiers": identifiers,
                "issue_dates": list(document.get("issue_dates") or []),
                "effective_dates": list(document.get("effective_dates") or []),
                "source_doc": str(document.get("filename") or doc_key)[:500],
                "source_file": str(document.get("source_file") or "")[:1000],
                "extraction_sidecar": str(document.get("extraction_sidecar") or "")[:1000],
                "version_num": int(document.get("version_num") or 1),
                "warnings": list(document.get("warnings") or []),
                "relationship_evidence_json": json.dumps(document.get("relationship_evidence") or [], ensure_ascii=False),
            }
            session.run(
                "MERGE (d:RegulatoryDocument {scope_key: $scope_key, doc_id: $doc_id}) "
                "SET d += $props",
                {"scope_key": scope_key, "doc_id": doc_key, "props": props},
            )
            writes += 1

        # Resolve current and previously uploaded citations. This supports the
        # common case where a circular is uploaded before the regulation it cites.
        stored_sources = session.run(
            "MATCH (s:RegulatoryDocument {scope_key: $scope_key}) "
            "RETURN s.doc_id AS doc_id, s.relationship_evidence_json AS evidence_json",
            {"scope_key": scope_key},
        )
        for stored in stored_sources:
            source_key = str(stored.get("doc_id") or "").strip()
            try:
                stored_evidence = json.loads(stored.get("evidence_json") or "[]")
            except (TypeError, ValueError):
                stored_evidence = []
            resolved_evidence = []
            for ref in stored_evidence:
                relation = str(ref.get("relationship", "")).upper()
                target_id = str(ref.get("target_identifier", "")).upper().replace(" ", "")
                if relation not in SUPPORTED_RELATIONSHIPS or not target_id:
                    continue
                result = session.run(
                    f"MATCH (s:RegulatoryDocument {{scope_key: $scope_key, doc_id: $source_key}}) "
                    "MATCH (t:RegulatoryDocument {scope_key: $scope_key}) "
                    "WHERE $target_id IN t.identifiers AND t.doc_id <> s.doc_id "
                    "WITH s, collect(t) AS targets WHERE size(targets) = 1 "
                    "WITH s, targets[0] AS t "
                    f"MERGE (s)-[r:{relation}]->(t) "
                    "SET r.evidence = $evidence, r.confidence = $confidence "
                    "RETURN count(r) AS linked",
                    {
                        "scope_key": scope_key,
                        "source_key": source_key,
                        "target_id": target_id,
                        "evidence": str(ref.get("evidence", ""))[:900],
                        "confidence": str(ref.get("confidence", "explicit_reference")),
                    },
                )
                record = result.single()
                if not record or not record.get("linked"):
                    uncertain_ref = dict(ref)
                    uncertain_ref["resolution_status"] = "uncertain_unresolved_target"
                    resolved_evidence.append(uncertain_ref)
                    unresolved.append({
                        "source_doc": source_key,
                        "target_identifier": target_id,
                        "relationship": relation,
                        "evidence": str(ref.get("evidence", ""))[:900],
                        "status": "uncertain_unresolved_target",
                    })
                else:
                    relationships_written += int(record.get("linked", 0))
                    linked_ref = dict(ref)
                    linked_ref["resolution_status"] = "linked"
                    resolved_evidence.append(linked_ref)
            session.run(
                "MATCH (s:RegulatoryDocument {scope_key: $scope_key, doc_id: $doc_id}) "
                "SET s.relationship_evidence_json = $evidence_json",
                {
                    "scope_key": scope_key,
                    "doc_id": source_key,
                    "evidence_json": json.dumps(resolved_evidence, ensure_ascii=False),
                },
            )

    return {
        "documents_written": writes,
        "relationships_written": relationships_written,
        "unresolved_references": unresolved,
    }
