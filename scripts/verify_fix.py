import os
import sys
import sqlite3
import json

backend_dir = os.path.abspath("backend")
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from reasoning.relationship_guard import is_definition_clause, conflict_is_textually_supported, same_source_document, validated_relationship
from versioning.version_manager import DocumentVersion, VersionedClause, compute_clause_fingerprint, compute_document_fingerprint
from versioning.targeted_reprocessor import TargetedReprocessor
from services.user_document_registry import document_registry

print("=== CHECKING DATABASE ===")
db_path = "backend/data/document_registry.db"
if os.path.exists(db_path):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    docs = cur.execute("SELECT user_id, doc_id, filename, doc_type, current_version FROM user_documents").fetchall()
    print("Documents in DB:")
    for d in docs:
        print(" ", d)
    conn.close()

print("\n=== RUNNING 3 CONFLICTS & 3 SUPPORTS TEST ===")

# Test Regulatory Baseline Document (REGULATORY_DOC_v1)
regulatory_clauses = [
    {
        "id": "REG_101",
        "clause_id": "REG_101",
        "doc_id": "REGULATORY_DOC_v1",
        "section": "Preamble & Definitions",
        "text": "Preamble: In these regulations, unless the context otherwise requires, 'insurer' means any insurance company registered under Section 3."
    },
    {
        "id": "REG_102",
        "clause_id": "REG_102",
        "doc_id": "REGULATORY_DOC_v1",
        "section": "Turnaround Times",
        "text": "Every insurer shall settle or reject all claims within 30 days from the date of receipt of the last necessary document."
    },
    {
        "id": "REG_103",
        "clause_id": "REG_103",
        "doc_id": "REGULATORY_DOC_v1",
        "section": "Pre-Existing Diseases",
        "text": "The maximum waiting period for Pre-Existing Diseases (PED) across all health policies shall not exceed 48 months."
    },
    {
        "id": "REG_104",
        "clause_id": "REG_104",
        "doc_id": "REGULATORY_DOC_v1",
        "section": "Alternative Treatments",
        "text": "All health insurance policies shall provide coverage for AYUSH treatments on par with other treatments."
    },
    {
        "id": "REG_105",
        "clause_id": "REG_105",
        "doc_id": "REGULATORY_DOC_v1",
        "section": "Cashless Authorization",
        "text": "Insurers shall implement a cashless claims procedure for network hospitals."
    },
    {
        "id": "REG_106",
        "clause_id": "REG_106",
        "doc_id": "REGULATORY_DOC_v1",
        "section": "Customer Grievance",
        "text": "Insurers shall maintain an online portal for registration and tracking of customer grievances and claims."
    },
    {
        "id": "REG_107",
        "clause_id": "REG_107",
        "doc_id": "REGULATORY_DOC_v1",
        "section": "Standard Reporting",
        "text": "Insurers shall submit quarterly compliance reporting regarding claims settlement ratios."
    }
]

def make_clause(cid, section, text):
    return VersionedClause(
        stable_clause_id=f"RULE_CHANGE_DOC_v2:{cid}",
        clause_id=cid,
        doc_id="RULE_CHANGE_DOC_v2",
        version_num=2,
        section=section,
        text=text,
        text_fingerprint=compute_clause_fingerprint(text)
    )

# Test Rule Change / Comparison Document (RULE_CHANGE_DOC_v2)
comparison_clauses = [
    # Definition clause that must NOT generate a conflict
    make_clause(
        "RULE_201",
        "Short Title and Scope",
        "Preamble: In this circular, unless context otherwise requires, 'policyholder' means an insured customer."
    ),
    # Conflict 1: Timeline contradiction (15 days vs 30 days)
    make_clause(
        "RULE_202",
        "Claims TAT Amendment",
        "In modification of existing guidelines, the insurer shall settle or reject all claims within 15 days of final document submission."
    ),
    # Conflict 2: Waiting period contradiction (24 months vs 48 months)
    make_clause(
        "RULE_203",
        "PED Moratorium Amendment",
        "The waiting period for Pre-Existing Diseases shall not exceed 24 months for all renewed and new policies."
    ),
    # Conflict 3: Exclusion vs mandatory coverage (AYUSH excluded from coverage)
    make_clause(
        "RULE_204",
        "AYUSH Exclusion",
        "Coverage for AYUSH alternative treatments is strictly excluded from coverage under this policy schedule."
    ),
    # Support 1: Cashless 1-hour SLA operationalizing cashless procedure
    make_clause(
        "RULE_205",
        "Cashless SOP & SLA",
        "Cashless pre-authorization decisions shall be communicated to network hospitals within 1 hour turnaround time (SLA) via the insurer portal."
    ),
    # Support 2: Online claim tracking portal procedure
    make_clause(
        "RULE_206",
        "Portal Tracking Step",
        "The insurer provides an automated online portal step allowing policyholders to track claims submission and status in real time."
    ),
    # Support 3: Quarterly template reporting procedure
    make_clause(
        "RULE_207",
        "Reporting Template SOP",
        "Insurers shall submit quarterly claims settlement data using the standard Annexure-A template within the designated reporting portal."
    )
]

policy_version = DocumentVersion(
    doc_id="RULE_CHANGE_DOC_v2",
    version_num=2,
    content_fingerprint=compute_document_fingerprint(comparison_clauses),
    clauses=comparison_clauses
)

# Test targeted reprocessor evaluation
reprocessor = TargetedReprocessor()
report = reprocessor.evaluate_policy_against_baseline(
    policy_version=policy_version,
    regulatory_clauses=regulatory_clauses,
    session_id="test_session",
    user_id="test_user",
    baseline_id="REGULATORY_DOC_v1",
    dry_run=True
)

edges = report.details.get("edges", [])
print(f"\nGenerated {len(edges)} cross-document edges:")
conflicts = []
supports = []
complies = []

for e in edges:
    print(f"  {e['rid']} -> {e['pid']} | {e['rel']} | {e.get('reasoning')}")
    if e["rel"] in ("CONFLICTS_WITH", "AMENDS"):
        conflicts.append(e)
    elif e["rel"] in ("SUPPORTS", "OPERATIONALIZES"):
        supports.append(e)
    elif e["rel"] == "COMPLIES_WITH":
        complies.append(e)

print(f"\nSummary:")
print(f"Conflicts count: {len(conflicts)}")
print(f"Supports count: {len(supports)}")
print(f"Complies count: {len(complies)}")

assert len(conflicts) == 3, f"Expected 3 conflicts, got {len(conflicts)}"
assert len(supports) == 3, f"Expected 3 supports, got {len(supports)}"

# Check that definition clause REG_101 and RULE_201 generated 0 conflicts
for e in conflicts:
    assert e["rid"] != "REG_101", "REG_101 (definition) caused false conflict!"
    assert e["pid"] != "RULE_201", "RULE_201 (definition) caused false conflict!"

print("\nALL ASSERTIONS PASSED! Exactly 3 conflicts and 3 supports correctly identified with 0 false definition conflicts.")

print("\n=== VERIFYING GRAPH PAYLOAD COMPATIBILITY ===")
# Simulate Flask route response format
node_map = {}
for r in regulatory_clauses:
    r_key = f"RegulatoryClause:{r['clause_id']}"
    node_map[r_key] = {"id": r_key, "label": f"Regulatory {r['clause_id']}", "group": "RegulatoryClause"}
for p in comparison_clauses:
    p_key = f"PolicyClause:{p.clause_id}"
    node_map[p_key] = {"id": p_key, "label": f"Policy {p.clause_id}", "group": "PolicyClause"}

graph_edges = [
    {
        "source": f"RegulatoryClause:{e['rid']}",
        "target": f"PolicyClause:{e['pid']}",
        "label": e["rel"],
        "color": "#C0392B" if e["rel"] == "CONFLICTS_WITH" else "#3498DB" if e["rel"] == "SUPPORTS" else "#2ECC71",
        "reasoning": e.get("reasoning", "")
    }
    for e in edges
]

# Verify all links connect existing nodes
valid_links = [e for e in graph_edges if e["source"] in node_map and e["target"] in node_map]
assert len(valid_links) == len(graph_edges), "Dangling links detected!"

payload = {
    "document_id": "RULE_CHANGE_DOC_v2",
    "baseline_id": "REGULATORY_DOC_v1",
    "version_num": 2,
    "node_count": len(node_map),
    "edge_count": len(valid_links),
    "nodes": list(node_map.values()),
    "edges": valid_links,
    "links": valid_links
}

assert "nodes" in payload and "edges" in payload and "links" in payload
assert payload["node_count"] == 14
assert payload["edge_count"] == 6
print(f"Graph JSON payload verified: {payload['node_count']} nodes, {payload['edge_count']} edges.")
print("Both 'edges' and 'links' keys present for frontend ForceGraph2D & table compatibility.")
