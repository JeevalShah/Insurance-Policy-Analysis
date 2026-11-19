"""
test_document_scenarios_validation.py

Automated test harness validating the test documents generated in test_documents/:
- Test 1: Ingestion of DOC_01 as Parent Regulatory Baseline v1
- Test 2: Ingestion of DOC_02 as StarCare Policy v1 with verified conflict extraction
- Test 3: Incremental ingestion of DOC_03 as StarCare Policy v2 (Unchanged reuse + conflict resolution)
- Test 4: Ingestion of DOC_04 as Identical Re-upload (Scenario B fast path, 0 LLM calls)
- Test 5: Ingestion of DOC_05 as Regulatory Amendment Circular (Baseline v2 overlay)
- Test 6: Zero-cost Rollback of StarCare Policy v2 -> v1
- Test 7: Multi-User Isolation with DOC_06 under User B
"""

import os
import sys
import tempfile
import unittest
from typing import List

# Ensure backend directory is in sys.path
sys.path.insert(0, os.path.abspath("backend"))

from services.auth_service import AuthService
from services.user_document_registry import UserDocumentRegistry
from services.version_pipeline_service import VersionPipelineService
from services.session_store import SessionStore


class TestLLMClassifier:
    """Deterministic LLM classifier for testing semantic relationships."""
    def __init__(self):
        self.call_count = 0

    def predict(self, prompt: str, format: str = None) -> str:
        self.call_count += 1
        p = prompt.lower()
        # Conflict cases:
        # 1. Waiting period: 36 months vs 24 months cap
        if "36" in p and ("waiting period" in p or "pre-existing" in p):
            return '{"relationship": "CONFLICTS_WITH", "reasoning": "Policy 36-month waiting period exceeds the statutory 24-month maximum cap in Regulation 2.1."}'
        # 2. Grace period: 15 days vs 30 days mandatory minimum
        if "15" in p and "grace period" in p:
            return '{"relationship": "CONFLICTS_WITH", "reasoning": "Policy allows only 15 days grace period, violating the mandatory 30-day minimum in Regulation 3.2."}'
        # 3. AYUSH exclusion vs mandatory coverage
        if "alternative" in p or "ayush" in p:
            if "strictly excluded" in p or "excluded from coverage" in p:
                return '{"relationship": "CONFLICTS_WITH", "reasoning": "Policy strictly excludes AYUSH treatments whereas Regulation 4.1 mandates equal coverage."}'
            if "full sum insured" in p or "on par" in p:
                return '{"relationship": "COMPLIES_WITH", "reasoning": "Policy covers AYUSH treatments on par with allopathic care, complying with Regulation 4.1."}'

        # Compliant cases:
        if "24" in p and ("waiting period" in p or "pre-existing" in p):
            return '{"relationship": "COMPLIES_WITH", "reasoning": "Amended 24-month waiting period complies with Regulation 2.1."}'
        if "30" in p and "grace period" in p:
            return '{"relationship": "COMPLIES_WITH", "reasoning": "Amended 30-day grace period complies with Regulation 3.2."}'
        if "24 hours" in p and ("claims" in p or "intimation" in p):
            return '{"relationship": "COMPLIES_WITH", "reasoning": "Claim notification procedure complies with regulatory standards."}'

        return '{"relationship": "SUPPORTS", "reasoning": "General provision aligns with regulatory requirements."}'


class TestEmbedder:
    """Deterministic mock embedder."""
    def __init__(self, dim: int = 16):
        self.dim = dim
        self.call_count = 0

    def embed_query(self, text: str) -> List[float]:
        self.call_count += 1
        val = sum(ord(c) for c in text[:20]) % 100 / 100.0
        return [val] * self.dim

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_query(t) for t in texts]


class TestDocumentScenariosValidation(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.auth_db = os.path.join(self.temp_dir.name, "auth.db")
        self.docs_db = os.path.join(self.temp_dir.name, "docs.db")
        self.versions_dir = os.path.join(self.temp_dir.name, "versions")
        self.history_dir = os.path.join(self.temp_dir.name, "history")

        self.auth = AuthService(db_path=self.auth_db)
        self.registry = UserDocumentRegistry(db_path=self.docs_db)
        self.embedder = TestEmbedder()
        self.llm = TestLLMClassifier()
        self.session_store = SessionStore(embedder=self.embedder)

        self.pipeline = VersionPipelineService(
            embedder=self.embedder,
            classifier=self.llm,
            versions_dir=self.versions_dir,
            history_dir=self.history_dir,
            registry=self.registry,
            session_store=self.session_store
        )

        self.test_docs_dir = os.path.abspath("test_documents")

        # Create test users
        user_a, token_a, _ = self.auth.signup("compliance_officer_a", "officer_a@insurer.com", "SecurePass123!")
        user_b, token_b, _ = self.auth.signup("underwriter_b", "underwriter_b@rival.com", "RivalPass456!")
        self.uid_a = user_a["user_id"]
        self.uid_b = user_b["user_id"]

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_complete_test_document_scenarios(self):
        # =====================================================================
        # SCENARIO 1: Regulatory Baseline Ingestion (DOC_01)
        # =====================================================================
        doc1_file = os.path.join(self.test_docs_dir, "DOC_01_IRDAI_Health_Master_Regulation_2026.txt")
        self.assertTrue(os.path.exists(doc1_file), f"Missing {doc1_file}")

        clauses_1, text_1 = self.pipeline.parse_document_content(doc1_file, "DOC_01_IRDAI_Health_Master_Regulation_2026.txt")
        self.assertGreaterEqual(len(clauses_1), 7)

        res_1 = self.pipeline.process_version_upload(
            user_id=self.uid_a,
            raw_clauses=clauses_1,
            filename="IRDAI_Health_Master_Regulation_2026.docx",
            full_text=text_1,
            doc_type="regulatory",
            explicit_doc_id="REG_IRDAI_HEALTH_MASTER"
        )
        self.assertEqual(res_1["status"], "created")
        self.assertTrue(res_1["regulatory_baseline_ready"])
        baseline_v1_id = res_1["baseline_id"]
        self.assertIsNotNone(baseline_v1_id)

        # Verify active baseline
        active_baseline = self.registry.get_active_regulatory_baseline(self.uid_a)
        self.assertEqual(active_baseline["baseline_id"], baseline_v1_id)
        self.assertEqual(active_baseline["version_number"], 1)

        # =====================================================================
        # SCENARIO 2: Policy v1 Baseline with Regulatory Conflicts (DOC_02)
        # =====================================================================
        doc2_file = os.path.join(self.test_docs_dir, "DOC_02_StarCare_Health_Policy_v1_Baseline.txt")
        clauses_2, text_2 = self.pipeline.parse_document_content(doc2_file, "DOC_02_StarCare_Health_Policy_v1_Baseline.txt")
        self.assertGreaterEqual(len(clauses_2), 6)

        res_2 = self.pipeline.process_version_upload(
            user_id=self.uid_a,
            raw_clauses=clauses_2,
            filename="StarCare_Health_Policy.docx",
            full_text=text_2,
            doc_type="policy",
            explicit_doc_id="POL_STARCARE_HEALTH"
        )
        self.assertEqual(res_2["status"], "created")
        self.assertEqual(res_2["version_num"], 1)
        self.assertEqual(res_2["regulatory_baseline_id"], baseline_v1_id)
        self.assertGreater(res_2["relationships_added"], 0)

        # Verify snapshot exists in registry for (baseline_v1, POL_STARCARE_HEALTH, v1)
        snap_v1 = self.registry.get_graph_snapshot(self.uid_a, baseline_v1_id, "POL_STARCARE_HEALTH", 1)
        self.assertIsNotNone(snap_v1)
        self.assertEqual(snap_v1["status"], "completed")

        # =====================================================================
        # SCENARIO 3: Policy v2 Incremental Ingestion & Conflict Resolution (DOC_03)
        # =====================================================================
        doc3_file = os.path.join(self.test_docs_dir, "DOC_03_StarCare_Health_Policy_v2_Amended.txt")
        clauses_3, text_3 = self.pipeline.parse_document_content(doc3_file, "DOC_03_StarCare_Health_Policy_v2_Amended.txt")
        self.assertGreaterEqual(len(clauses_3), 7)

        res_3 = self.pipeline.process_version_upload(
            user_id=self.uid_a,
            raw_clauses=clauses_3,
            filename="StarCare_Health_Policy.docx",
            full_text=text_3,
            doc_type="policy",
            explicit_doc_id="POL_STARCARE_HEALTH"
        )
        self.assertEqual(res_3["status"], "updated")
        self.assertEqual(res_3["scenario"], "C_MODIFIED_INCREMENTAL_UPDATE")
        self.assertEqual(res_3["old_version"], 1)
        self.assertEqual(res_3["new_version"], 2)

        # Verify incremental reuse: Unchanged clauses must reuse embeddings
        self.assertGreater(res_3["embeddings_reused"], 0)
        self.assertGreater(res_3["percentage_embeddings_saved"], 0.0)
        self.assertGreater(res_3["relationships_reused"], 0)

        # Verify both snapshots v1 and v2 exist simultaneously in registry
        snap_v1_check = self.registry.get_graph_snapshot(self.uid_a, baseline_v1_id, "POL_STARCARE_HEALTH", 1)
        snap_v2_check = self.registry.get_graph_snapshot(self.uid_a, baseline_v1_id, "POL_STARCARE_HEALTH", 2)
        self.assertIsNotNone(snap_v1_check)
        self.assertIsNotNone(snap_v2_check)
        self.assertNotEqual(snap_v1_check["graph_id"], snap_v2_check["graph_id"])

        # =====================================================================
        # SCENARIO 4: Policy v2 Identical Re-upload (DOC_04 - Fast Path)
        # =====================================================================
        doc4_file = os.path.join(self.test_docs_dir, "DOC_04_StarCare_Health_Policy_v2_Identical_Reupload.txt")
        clauses_4, text_4 = self.pipeline.parse_document_content(doc4_file, "DOC_04_StarCare_Health_Policy_v2_Identical_Reupload.txt")

        llm_calls_before = self.llm.call_count
        res_4 = self.pipeline.process_version_upload(
            user_id=self.uid_a,
            raw_clauses=clauses_4,
            filename="StarCare_Health_Policy.docx",
            full_text=text_4,
            doc_type="policy",
            explicit_doc_id="POL_STARCARE_HEALTH"
        )
        self.assertEqual(res_4["status"], "unchanged")
        self.assertEqual(res_4["scenario"], "B_UNCHANGED_REUSE")
        self.assertEqual(res_4["percentage_embeddings_saved"], 100.0)
        self.assertEqual(res_4["llm_calls_made"], 0)
        self.assertEqual(self.llm.call_count, llm_calls_before)

        # =====================================================================
        # SCENARIO 5: Regulatory Amendment Circular (DOC_05 -> Baseline v2)
        # =====================================================================
        doc5_file = os.path.join(self.test_docs_dir, "DOC_05_IRDAI_Amendment_MentalHealth_2027.txt")
        clauses_5, text_5 = self.pipeline.parse_document_content(doc5_file, "DOC_05_IRDAI_Amendment_MentalHealth_2027.txt")

        res_5 = self.pipeline.process_version_upload(
            user_id=self.uid_a,
            raw_clauses=clauses_5,
            filename="IRDAI_Circular_Mental_Health_2027.docx",
            full_text=text_5,
            doc_type="regulatory",
            explicit_doc_id="AMEND_IRDAI_2027",
            is_amendment=True,
            parent_doc_id="REG_IRDAI_HEALTH_MASTER"
        )
        self.assertEqual(res_5["status"], "created")
        self.assertTrue(res_5["is_amendment"])
        baseline_v2_id = res_5["baseline_id"]
        self.assertIsNotNone(baseline_v2_id)
        self.assertNotEqual(baseline_v1_id, baseline_v2_id)

        # Effective baseline combines parent clauses + amendment clauses
        base_info, effective_clauses = self.pipeline.get_effective_baseline_clauses(self.uid_a, baseline_v2_id)
        self.assertEqual(len(effective_clauses), len(clauses_1) + len(clauses_5))

        # =====================================================================
        # SCENARIO 6: Zero-LLM Cost Rollback (Policy v2 -> v1)
        # =====================================================================
        llm_calls_before_rb = self.llm.call_count
        res_rb = self.pipeline.execute_user_rollback(
            user_id=self.uid_a,
            document_id="POL_STARCARE_HEALTH",
            target_version_num=1,
            dry_run=False
        )
        self.assertEqual(res_rb["status"], "success")
        self.assertEqual(res_rb["target_version"], 1)
        self.assertEqual(self.llm.call_count, llm_calls_before_rb) # Exactly 0 LLM calls!

        # Registry pointer for POL_STARCARE_HEALTH is restored to v1
        doc_record = self.registry.get_document(self.uid_a, "POL_STARCARE_HEALTH")
        self.assertEqual(doc_record["current_version"], 1)

        # =====================================================================
        # SCENARIO 7: Multi-User Isolation (DOC_06 under User B)
        # =====================================================================
        doc6_file = os.path.join(self.test_docs_dir, "DOC_06_Rival_Shield_Health_Policy_UserB.txt")
        clauses_6, text_6 = self.pipeline.parse_document_content(doc6_file, "DOC_06_Rival_Shield_Health_Policy_UserB.txt")

        # User B cannot see User A's StarCare document
        self.assertIsNone(self.registry.get_document(self.uid_b, "POL_STARCARE_HEALTH"))

        # User B uploads their policy
        res_6 = self.pipeline.process_version_upload(
            user_id=self.uid_b,
            raw_clauses=clauses_6,
            filename="Rival_Shield_Health_Policy.docx",
            full_text=text_6,
            doc_type="policy",
            explicit_doc_id="POL_RIVAL_SHIELD"
        )
        self.assertEqual(res_6["status"], "created")

        # User A documents list does NOT contain User B's policy
        docs_a = self.registry.list_user_documents(self.uid_a)
        doc_ids_a = [d["doc_id"] for d in docs_a]
        self.assertIn("POL_STARCARE_HEALTH", doc_ids_a)
        self.assertNotIn("POL_RIVAL_SHIELD", doc_ids_a)

        # User B documents list contains only User B's policy
        docs_b = self.registry.list_user_documents(self.uid_b)
        doc_ids_b = [d["doc_id"] for d in docs_b]
        self.assertIn("POL_RIVAL_SHIELD", doc_ids_b)
        self.assertNotIn("POL_STARCARE_HEALTH", doc_ids_b)


if __name__ == "__main__":
    unittest.main()
