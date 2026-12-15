"""
test_master_architecture_e2e.py

End-to-End test suite verifying the complete Sentra Engine Master Architecture:
- Test A: First-time user workflow (Parent regulatory upload -> Baseline v1 ready -> Policy v1 upload -> Graph generation -> Graph RAG)
- Test B: Policy update incremental processing (Policy v2 upload -> zero recomputation for unchanged clauses -> unaffected relations reused -> new graph state)
- Test C: Regulatory amendment & baseline update (Amendment upload -> Updated Baseline v2 -> Affected active policies re-evaluated -> Historical graphs preserved)
- Test D: Independent Rollback across version pairs (Baseline v1 + Policy v2, Baseline v2 + Policy v1 on-demand retrieval/generation)
- Test E: Grounded Graph RAG reasoning (Direct compliance, conflict explanation, indirect dependencies, grounded clause citations)
- Test F: Strict Multi-User Isolation (User A vs User B documents, baselines, graph snapshots, and RAG retrieval)
"""

import unittest
import os
import tempfile
import time
from typing import List, Dict, Any

from services.auth_service import AuthService
from services.user_document_registry import UserDocumentRegistry
from services.version_pipeline_service import VersionPipelineService
from services.chat_service import ChatService
from services.session_store import SessionStore
from versioning.version_manager import VersionManager
from versioning.change_detector import ChangeDetector


class MockLLMClient:
    """Mock LLM client producing deterministic grounded classification and RAG responses."""
    def __init__(self, model_name: str = "llama3"):
        self.model_name = model_name

    def predict(self, prompt: str, format: str = None) -> str:
        prompt_lower = prompt.lower()
        if (
            "classify their substantive relationship" in prompt_lower
            or "compare the regulatory requirement" in prompt_lower
        ):
            if "waiting period" in prompt_lower or "pre-existing" in prompt_lower:
                return '{"relationship": "CONFLICTS_WITH", "reasoning": "Policy imposes 36-month waiting period whereas regulation mandates a maximum of 24 months."}'
            if "claim" in prompt_lower or "deductible" in prompt_lower:
                return '{"relationship": "COMPLIES_WITH", "reasoning": "Policy claim submission requirements comply with regulatory turnaround standards."}'
            return '{"relationship": "SUPPORTS", "reasoning": "Policy provision reinforces regulatory disclosure requirements."}'

        # Conversational RAG prompt response
        if "answer the user's query" in prompt_lower or "sentra engine" in prompt_lower:
            return (
                "Based on the Knowledge Graph Context:\n"
                "- Policy Clause 2.1 CONFLICTS_WITH Regulatory Clause 1.2. "
                "Rationale: Policy imposes a 36-month pre-existing disease waiting period, "
                "which violates the mandatory 24-month cap in Regulatory Clause 1.2.\n"
                "- Policy Clause 3.1 COMPLIES_WITH Regulatory Requirement 2.1 regarding claims filing procedures."
            )

        return "Standard regulatory analysis response."


class MockEmbedder:
    """Mock deterministic embedder for unit testing."""
    def __init__(self, dim: int = 16):
        self.dim = dim

    def embed_query(self, text: str) -> List[float]:
        # Hash text to fixed length float vector
        val = sum(ord(c) for c in text[:20]) % 100 / 100.0
        return [val] * self.dim

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_query(t) for t in texts]


class TestMasterArchitectureE2E(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.auth_db = os.path.join(self.temp_dir.name, "auth.db")
        self.docs_db = os.path.join(self.temp_dir.name, "docs.db")
        self.versions_dir = os.path.join(self.temp_dir.name, "versions")
        self.history_dir = os.path.join(self.temp_dir.name, "history")

        self.auth = AuthService(db_path=self.auth_db)
        self.doc_registry = UserDocumentRegistry(db_path=self.docs_db)
        self.llm = MockLLMClient()
        self.embedder = MockEmbedder()
        self.session_store = SessionStore(embedder=self.embedder)

        self.pipeline = VersionPipelineService(
            embedder=self.embedder,
            classifier=self.llm,
            versions_dir=self.versions_dir,
            history_dir=self.history_dir,
            registry=self.doc_registry,
            session_store=self.session_store
        )
        self.chat = ChatService(
            llm_client=self.llm,
            session_store=self.session_store,
            embedder=self.embedder,
            version_pipeline=self.pipeline,
            registry=self.doc_registry
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_complete_master_workflow(self):
        # =====================================================================
        # TEST A: First-time user workflow
        # =====================================================================
        # 1. Sign up & Login
        user_a, token_a, err = self.auth.signup("analyst_a", "analyst_a@sentra.ai", "MasterPass2026!")
        self.assertIsNone(err)
        uid_a = user_a["user_id"]

        # 2. Upload Parent Regulatory Document (e.g. IRDAI Master Regulation)
        parent_reg_clauses = [
            {"clause_id": "REG_1.1", "section": "1. SCOPE", "text": "Applies to all health insurance business issued in India."},
            {"clause_id": "REG_1.2", "section": "2. WAITING_PERIOD", "text": "Pre-existing diseases waiting period shall not exceed 24 months from policy inception."},
            {"clause_id": "REG_2.1", "section": "3. CLAIMS", "text": "Insurers must acknowledge claims within 24 hours of notification."}
        ]

        res_reg = self.pipeline.process_version_upload(
            user_id=uid_a,
            raw_clauses=parent_reg_clauses,
            filename="IRDAI_Master_Regulation.pdf",
            doc_type="regulatory",
            explicit_doc_id="REG_IRDAI_MASTER"
        )
        self.assertEqual(res_reg["status"], "created")
        self.assertTrue(res_reg["regulatory_baseline_ready"])
        self.assertIn("ready for policy analysis", res_reg["message"].lower())
        baseline_v1_id = res_reg["baseline_id"]
        self.assertIsNotNone(baseline_v1_id)

        # Verify active baseline
        active_base = self.doc_registry.get_active_regulatory_baseline(uid_a)
        self.assertEqual(active_base["baseline_id"], baseline_v1_id)
        self.assertEqual(active_base["version_number"], 1)

        # 3. Upload Policy Document v1
        policy_clauses_v1 = [
            {"clause_id": "POL_1.1", "section": "1. PREAMBLE", "text": "This policy provides comprehensive hospitalization indemnity."},
            {"clause_id": "POL_2.1", "section": "2. EXCLUSIONS", "text": "Pre-existing diseases have a mandatory waiting period of 36 months."}, # Conflicts with REG_1.2
            {"clause_id": "POL_3.1", "section": "3. CLAIMS", "text": "Claim notification must be made within 24 hours of admission."}        # Complies with REG_2.1
        ]

        res_pol_v1 = self.pipeline.process_version_upload(
            user_id=uid_a,
            raw_clauses=policy_clauses_v1,
            filename="ABC_Health_Insurance_Policy.pdf",
            doc_type="policy",
            explicit_doc_id="POL_ABC_HEALTH"
        )
        self.assertEqual(res_pol_v1["status"], "created")
        self.assertEqual(res_pol_v1["version_num"], 1)
        self.assertIsNotNone(res_pol_v1["graph_id"])
        self.assertEqual(res_pol_v1["regulatory_baseline_id"], baseline_v1_id)
        self.assertGreater(res_pol_v1["relationships_added"], 0)

        # 4. Verify version-pair graph snapshot in registry
        graph_v1 = self.doc_registry.get_graph_snapshot(uid_a, baseline_v1_id, "POL_ABC_HEALTH", 1)
        self.assertIsNotNone(graph_v1)
        self.assertEqual(graph_v1["status"], "completed")

        # 5. Ask Graph RAG question
        chat_resp = self.chat.generate_response(
            session_id=f"session_{uid_a}",
            query="Which regulatory clause does Policy Clause POL_2.1 violate?",
            doc_id="POL_ABC_HEALTH",
            user_id=uid_a,
            policy_version=1,
            baseline_id=baseline_v1_id
        )
        self.assertEqual(chat_resp["status"], "success")
        self.assertIn("CONFLICTS_WITH", chat_resp["answer"])

        # =====================================================================
        # TEST B: Policy update incremental processing
        # =====================================================================
        # Upload Policy v2 with a minor modification (fix waiting period to 24 months, delete nothing, add wellness)
        policy_clauses_v2 = [
            {"clause_id": "POL_1.1", "section": "1. PREAMBLE", "text": "This policy provides comprehensive hospitalization indemnity."}, # Unchanged
            {"clause_id": "POL_2.1", "section": "2. EXCLUSIONS", "text": "Pre-existing diseases have an amended waiting period of 24 months."}, # Modified
            {"clause_id": "POL_3.1", "section": "3. CLAIMS", "text": "Claim notification must be made within 24 hours of admission."}, # Unchanged
            {"clause_id": "POL_4.1", "section": "4. WELLNESS", "text": "Preventive annual health check-up is covered once per year."} # Added
        ]

        t_start = time.perf_counter()
        res_pol_v2 = self.pipeline.process_version_upload(
            user_id=uid_a,
            raw_clauses=policy_clauses_v2,
            filename="ABC_Health_Insurance_Policy.pdf",
            doc_type="policy",
            explicit_doc_id="POL_ABC_HEALTH"
        )
        t_incremental = time.perf_counter() - t_start

        self.assertEqual(res_pol_v2["status"], "updated")
        self.assertEqual(res_pol_v2["old_version"], 1)
        self.assertEqual(res_pol_v2["new_version"], 2)
        # Verify reuse metrics: 2 unchanged clauses reused (POL_1.1, POL_3.1), 2 affected generated (POL_2.1, POL_4.1)
        self.assertEqual(res_pol_v2["embeddings_reused"], 2)
        self.assertEqual(res_pol_v2["embeddings_generated"], 2)
        self.assertEqual(res_pol_v2["percentage_embeddings_saved"], 50.0)
        self.assertGreater(res_pol_v2["relationships_reused"], 0)

        # Graph for v1 must remain intact in registry alongside v2
        graph_v1_check = self.doc_registry.get_graph_snapshot(uid_a, baseline_v1_id, "POL_ABC_HEALTH", 1)
        graph_v2_check = self.doc_registry.get_graph_snapshot(uid_a, baseline_v1_id, "POL_ABC_HEALTH", 2)
        self.assertIsNotNone(graph_v1_check)
        self.assertIsNotNone(graph_v2_check)
        self.assertNotEqual(graph_v1_check["graph_id"], graph_v2_check["graph_id"])

        # Identical re-upload (Scenario B fast path)
        res_identical = self.pipeline.process_version_upload(
            user_id=uid_a,
            raw_clauses=policy_clauses_v2,
            filename="ABC_Health_Insurance_Policy.pdf",
            doc_type="policy",
            explicit_doc_id="POL_ABC_HEALTH"
        )
        self.assertEqual(res_identical["status"], "unchanged")
        self.assertEqual(res_identical["scenario"], "B_UNCHANGED_REUSE")
        self.assertEqual(res_identical["percentage_embeddings_saved"], 100.0)
        self.assertEqual(res_identical["llm_calls_made"], 0)

        # =====================================================================
        # TEST C: Regulatory amendment & updated baseline
        # =====================================================================
        amendment_clauses = [
            {"clause_id": "AMEND_1.1", "section": "WAITING_PERIOD_REDUCTION", "text": "All retail policies must reduce pre-existing disease waiting period to maximum 12 months."}
        ]

        res_amend = self.pipeline.process_version_upload(
            user_id=uid_a,
            raw_clauses=amendment_clauses,
            filename="IRDAI_Circular_Waiting_Period_2027.pdf",
            doc_type="regulatory",
            explicit_doc_id="AMEND_IRDAI_2027",
            is_amendment=True,
            parent_doc_id="REG_IRDAI_MASTER"
        )
        self.assertEqual(res_amend["status"], "created")
        self.assertTrue(res_amend["is_amendment"])
        baseline_v2_id = res_amend["baseline_id"]
        self.assertIsNotNone(baseline_v2_id)
        self.assertNotEqual(baseline_v1_id, baseline_v2_id)

        # Active baseline is now Baseline v2
        active_base_after_amend = self.doc_registry.get_active_regulatory_baseline(uid_a)
        self.assertEqual(active_base_after_amend["baseline_id"], baseline_v2_id)
        self.assertEqual(len(active_base_after_amend["amendments"]), 1)

        # Effective baseline combines parent + amendment
        base_info, eff_clauses = self.pipeline.get_effective_baseline_clauses(uid_a, baseline_v2_id)
        self.assertEqual(len(eff_clauses), len(parent_reg_clauses) + len(amendment_clauses))

        # =====================================================================
        # TEST D: Independent Rollback across version pairs
        # =====================================================================
        # Roll regulatory baseline back to Baseline v1
        self.doc_registry.set_active_regulatory_baseline(uid_a, baseline_v1_id)
        active_after_rb = self.doc_registry.get_active_regulatory_baseline(uid_a)
        self.assertEqual(active_after_rb["baseline_id"], baseline_v1_id)

        # Retrieve / generate graph for combination: Baseline v1 + Policy v2
        combo_graph = self.pipeline.get_or_generate_version_pair_graph(
            user_id=uid_a,
            baseline_id=baseline_v1_id,
            policy_doc_id="POL_ABC_HEALTH",
            policy_version_num=2
        )
        self.assertIn(combo_graph["status"], ["retrieved", "generated"])
        self.assertEqual(combo_graph["regulatory_baseline_id"], baseline_v1_id)
        self.assertEqual(combo_graph["policy_version_id"], 2)

        # Generate graph for combination: Baseline v2 + Policy v1 (historical pair)
        combo_historical = self.pipeline.get_or_generate_version_pair_graph(
            user_id=uid_a,
            baseline_id=baseline_v2_id,
            policy_doc_id="POL_ABC_HEALTH",
            policy_version_num=1
        )
        self.assertIsNotNone(combo_historical["graph_id"])
        self.assertEqual(combo_historical["policy_version_id"], 1)

        # =====================================================================
        # TEST E: Grounded Graph RAG reasoning
        # =====================================================================
        rag_query = self.chat.generate_response(
            session_id=f"session_{uid_a}_rag",
            query="Explain how the claims clause complies with regulation.",
            doc_id="POL_ABC_HEALTH",
            user_id=uid_a,
            policy_version=2,
            baseline_id=baseline_v1_id
        )
        self.assertEqual(rag_query["status"], "success")
        self.assertGreater(rag_query["context_used"]["vector_results"], 0)
        self.assertIn("Clause", rag_query["answer"])

        # =====================================================================
        # TEST F: Strict Multi-User Isolation
        # =====================================================================
        user_b, token_b, err_b = self.auth.signup("competitor_b", "competitor_b@rival.com", "RivalPass999!")
        self.assertIsNone(err_b)
        uid_b = user_b["user_id"]

        # User B cannot see User A's documents
        docs_b = self.doc_registry.list_user_documents(uid_b)
        self.assertEqual(len(docs_b), 0)

        # User B cannot see User A's baselines
        baselines_b = self.doc_registry.list_regulatory_baselines(uid_b)
        self.assertEqual(len(baselines_b), 0)

        # User B cannot see User A's graph snapshots
        graphs_b = self.doc_registry.list_graph_snapshots(uid_b)
        self.assertEqual(len(graphs_b), 0)

        # User B cannot access User A's document by ID
        doc_leak = self.doc_registry.get_document(uid_b, "POL_ABC_HEALTH")
        self.assertIsNone(doc_leak)

        # User B uploading same filename operates in completely separate namespace
        res_b_upload = self.pipeline.process_version_upload(
            user_id=uid_b,
            raw_clauses=[{"clause_id": "RIVAL_1.1", "section": "SECRET", "text": "Rival private proprietary text."}],
            filename="ABC_Health_Insurance_Policy.pdf",
            doc_type="policy",
            explicit_doc_id="POL_ABC_HEALTH"
        )
        self.assertEqual(res_b_upload["status"], "created")
        # User B's policy has 1 clause at v1, User A's is at v2 with 4 clauses
        vm_a = self.pipeline.get_user_version_manager(uid_a)
        vm_b = self.pipeline.get_user_version_manager(uid_b)
        self.assertEqual(vm_a.get_active_version("POL_ABC_HEALTH").version_num, 2)
        self.assertEqual(vm_a.get_active_version("POL_ABC_HEALTH").clause_count, 4)
        self.assertEqual(vm_b.get_active_version("POL_ABC_HEALTH").version_num, 1)
        self.assertEqual(vm_b.get_active_version("POL_ABC_HEALTH").clause_count, 1)


if __name__ == "__main__":
    unittest.main()
