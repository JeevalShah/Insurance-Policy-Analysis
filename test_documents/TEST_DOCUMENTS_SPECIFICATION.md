# Sentra Engine - Test Documents Specification & Expected Results Matrix

This document defines the official test document suite for Sentra Engine, located in the `test_documents/` directory.
Each test file exists in both `.docx` (Microsoft Word OpenXML) and `.txt` (Hierarchical text) formats.

---

## 1. Document Inventory & Testing Objectives

| File Name | Doc Type | Identifier | Version | Core Objective & Test Scenario |
|:---|:---|:---|:---:|:---|
| **DOC_01_IRDAI_Health_Master_Regulation_2026** | `regulatory` | `REG_IRDAI_HEALTH_MASTER` | `v1` | **Regulatory Baseline v1**: Establishes statutory parent rules (waiting periods, grace period, AYUSH parity). |
| **DOC_02_StarCare_Health_Policy_v1_Baseline** | `policy` | `POL_STARCARE_HEALTH` | `v1` | **Full Baseline Ingestion (with conflicts)**: Ingests 6 policy clauses against Baseline v1; discovers 3 statutory violations. |
| **DOC_03_StarCare_Health_Policy_v2_Amended** | `policy` | `POL_STARCARE_HEALTH` | `v2` | **Incremental Policy Update (Scenario C)**: Modifies 2 clauses, adds 2 clauses, deletes 1 clause. Reuses unchanged nodes; resolves violations. |
| **DOC_04_StarCare_Health_Policy_v2_Identical_Reupload** | `policy` | `POL_STARCARE_HEALTH` | `v2` | **Identical Re-upload (Scenario B fast path)**: SHA-256 fingerprint matches active version. 100% embeddings saved; 0 LLM calls. |
| **DOC_05_IRDAI_Amendment_MentalHealth_2027** | `regulatory` | `AMEND_IRDAI_2027` | `v1` (Overlay) | **Regulatory Amendment (Baseline v2 Overlay)**: Overlays on parent baseline without re-embedding parent rules. |
| **DOC_06_Rival_Shield_Health_Policy_UserB** | `policy` | `POL_RIVAL_SHIELD` | `v1` | **Multi-User Hard Isolation**: Uploaded by User B; completely invisible and inaccessible to User A. |

---

## 2. Detailed Clause-Level Breakdown & Expected System Results

### Document 1: IRDAI Health Master Regulation 2026
- **Files**: `test_documents/DOC_01_IRDAI_Health_Master_Regulation_2026.docx` / `.txt`
- **Role**: Master Regulatory Parent Baseline
- **Ingestion Route**: `POST /api/version/upload` with `doc_type="regulatory"`

#### Key Clauses
1. `1.1 SCOPE_AND_APPLICABILITY`: Mandates compliance across all Indian health indemnity insurers.
2. `2.1 PRE_EXISTING_CONDITIONS`: Pre-existing conditions waiting period **shall not exceed 24 months**.
3. `3.1 CLAIMS_INTIMATION`: Written claim intimation must be acknowledged within **24 hours**.
4. `3.2 GRACE_PERIOD`: Mandatory grace period of **not less than 30 consecutive calendar days**.
5. `4.1 AYUSH_TREATMENTS`: Mandatory equal in-patient coverage for **AYUSH treatments**.
6. `5.1 GRIEVANCE_RESOLUTION`: Maximum turnaround time of **30 days** for claim disputes.
7. `6.1 SUICIDE_EXCLUSION`: Suicide exclusion capped at **12 months** from policy inception.

#### Expected Results
- **Status**: `created`
- **Baseline Assigned**: `baseline_id` created (e.g. `baseline_<uid>_REG_IRDAI_HEALTH_MASTER_v1`)
- **Active Regulatory Baseline**: Set to active (`is_active=True`, `version_number=1`)
- **Graph Nodes**: 7 regulatory clauses indexed
- **LLM Calls**: `0` (Statutory baseline onboarding requires no cross-document evaluation)

---

### Document 2: StarCare Comprehensive Health Policy v1 (Baseline)
- **Files**: `test_documents/DOC_02_StarCare_Health_Policy_v1_Baseline.docx` / `.txt`
- **Role**: Initial Policy Ingestion against Active Baseline v1
- **Ingestion Route**: `POST /api/version/upload` with `doc_type="policy"`

#### Clause-by-Clause Evaluation against Regulatory Baseline v1
| Policy Clause | Policy Text Summary | Matched Reg Clause | Expected Relationship | Semantic Rationale |
|:---|:---|:---|:---:|:---|
| **1.1 INSURING_AGREEMENT** | Inpatient indemnity up to sum insured. | `REG_1.1` | `COMPLIES_WITH` | Standard hospitalization coverage aligns with scope. |
| **2.1 PRE_EXISTING_EXCLUSION** | Waiting period is **36 months**. | `REG_2.1` (Cap: 24mo) | **`CONFLICTS_WITH`** | **Violation**: 36 months exceeds the 24-month statutory ceiling. |
| **3.1 CLAIMS_PROCEDURE** | Written intimation within 24 hours. | `REG_3.1` (Ack: 24h) | `COMPLIES_WITH` | Standard claims notification turnaround. |
| **4.1 PREMIUM_RENEWAL** | Grace period allowed is **15 days**. | `REG_3.2` (Min: 30d) | **`CONFLICTS_WITH`** | **Violation**: 15 days is less than the mandatory 30-day minimum. |
| **5.1 ALTERNATIVE_MEDICINE** | AYUSH treatments **strictly excluded**. | `REG_4.1` (Mandatory) | **`CONFLICTS_WITH`** | **Violation**: Explicit exclusion violates mandatory parity. |
| **6.1 GENERAL_EXCLUSIONS** | War, radiation, rebellion excluded. | `REG_6.1` | `SUPPORTS` | Standard statutory peril exclusions. |

#### Expected Results
- **Status**: `created`
- **Document Version**: `v1`
- **Regulatory Baseline Linked**: `baseline_id` (Baseline v1)
- **Detected Violations**: **3 Active Conflicts** (`POL_2.1`, `POL_4.1`, `POL_5.1`)
- **Version Snapshot Registered**: `(user_id, baseline_id, POL_STARCARE_HEALTH, 1)`
- **Graph State**: Saved in Neo4j with `state: 'ACTIVE'` and registered in SQLite

---

### Document 3: StarCare Comprehensive Health Policy v2 (Amended)
- **Files**: `test_documents/DOC_03_StarCare_Health_Policy_v2_Amended.docx` / `.txt`
- **Role**: Incremental Policy Revision (Scenario C)
- **Ingestion Route**: `POST /api/version/upload` with `doc_id="POL_STARCARE_HEALTH"`

#### Change Detection Manifest (v1 vs. v2)
| Clause ID | Status | Previous Text (v1) | Amended Text (v2) | Expected Impact |
|:---|:---:|:---|:---|:---|
| **1.1** | `UNCHANGED` | Inpatient indemnity up to sum insured. | Same | **Zero re-embedding / Retained** |
| **2.1** | `MODIFIED` | 36 months waiting period | **24 months** waiting period | **Resolves Conflict &rarr; `COMPLIES_WITH`** |
| **3.1** | `UNCHANGED` | 24 hours intimation | Same | **Zero re-embedding / Retained** |
| **4.1** | `MODIFIED` | 15 days grace period | **30 days** grace period | **Resolves Conflict &rarr; `COMPLIES_WITH`** |
| **5.1** | `DELETED` | AYUSH strictly excluded | *(Omitted from v2)* | **Marked `HISTORICAL` / Decoupled** |
| **5.2** | `ADDED` | *(New clause)* | AYUSH covered up to full Sum Insured | **Resolves Conflict &rarr; `COMPLIES_WITH`** |
| **6.1** | `UNCHANGED` | War & radiation exclusions | Same | **Zero re-embedding / Retained** |
| **7.1** | `ADDED` | *(New clause)* | 1 annual preventive health checkup | **New benefit node &rarr; `SUPPORTS`** |

#### Expected Results
- **Processing Mode**: `Incremental` (Scenario C)
- **Old Version &rarr; New Version**: `v1` &rarr; `v2`
- **Embeddings Reused**: $\ge 3$ clauses ($\ge 42.8\%$ savings)
- **Relationships Reused**: Retains non-affected compliance edges from v1
- **Targeted LLM Calls**: Only evaluates modified/added clauses (`2.1`, `4.1`, `5.2`, `7.1`)
- **Resolved Violations**: Prior 3 conflicts reduced to **0 Conflicts**!
- **Historical Snapshot**: Both `v1` and `v2` graph snapshots remain queryable in the registry.

---

### Document 4: StarCare Comprehensive Health Policy v2 (Identical Re-upload)
- **Files**: `test_documents/DOC_04_StarCare_Health_Policy_v2_Identical_Reupload.docx` / `.txt`
- **Role**: Scenario B Fast Path
- **Ingestion Route**: `POST /api/version/upload`

#### Expected Results
- **Status**: `unchanged`
- **Scenario**: `B_UNCHANGED_REUSE`
- **Embeddings Reused**: $100\%$ ($0$ new embeddings generated)
- **LLM Calls Made**: **0 calls**
- **Duration**: $< 0.15$ seconds
- **Message**: *"Document content is identical to active version v2. Reused existing graph without reprocessing."*

---

### Document 5: IRDAI Amendment Circular 2027 (Overlay)
- **Files**: `test_documents/DOC_05_IRDAI_Amendment_MentalHealth_2027.docx` / `.txt`
- **Role**: Regulatory Amendment Circular (`is_amendment=True`)
- **Ingestion Route**: `POST /api/version/upload` with `is_amendment=true, parent_doc_id="REG_IRDAI_HEALTH_MASTER"`

#### Key Clauses
1. `1.1 MENTAL_HEALTH_PARITY`: Mental illness must be covered on parity with physical illness without sub-limits.
2. `2.1 EXPEDITED_GRIEVANCE`: Dispute turnaround reduced from 30 days to 15 days.

#### Expected Results
- **Status**: `created`
- **Is Amendment**: `True`
- **New Regulatory Baseline**: `baseline_v2` created
- **Composite Baseline**: Combines 7 parent clauses + 2 amendment clauses = 9 effective regulatory rules.
- **Parent Recompute**: **Zero recomputation of parent rules**.

---

### Document 6: Rival Shield Health Policy (User B Isolated)
- **Files**: `test_documents/DOC_06_Rival_Shield_Health_Policy_UserB.docx` / `.txt`
- **Role**: Multi-User Privacy & Isolation Verification
- **Ingestion Route**: `POST /api/version/upload` authenticated as `User B`

#### Expected Results
- **User A Visibility**: `User A` querying `GET /api/documents` or `GET /api/version/documents` sees **0 traces** of `POL_RIVAL_SHIELD`.
- **User B Visibility**: `User B` sees only `POL_RIVAL_SHIELD` at `v1`.
- **Cross-User Access Denial**: If User A tries to request `/api/version/graph?doc_id=POL_RIVAL_SHIELD`, server returns `404 Not Found`.

---

## 3. Automated Verification Script

To re-run the automated end-to-end verification across all 6 test documents at any time:
```powershell
python -c "import sys; sys.path.insert(0, 'backend'); import unittest; suite = unittest.defaultTestLoader.discover('backend/tests', pattern='test_document_scenarios_validation.py'); runner = unittest.TextTestRunner(verbosity=2); res = runner.run(suite); sys.exit(0 if res.wasSuccessful() else 1)"
```
Expected output: **`Ran 1 test ... OK` (All 7 scenarios pass in $< 1.0\text{s}$)**.
