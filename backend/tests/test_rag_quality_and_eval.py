"""
test_rag_quality_and_eval.py

Reproducible evaluation suite and regression tests for Sentra Engine RAG quality:
- Group A: Mode A Single-Document QA (factual, numerical, multi-clause, exceptions, paraphrased, unanswerable)
- Group B: Mode B Inter-Document Comparison (equivalent, numeric diff, contradiction, missing, partial, wording-diff, unrelated)
- Group C: Mode C Inter-Version Comparison (unchanged, renumbered, modified, added, deleted, split, merged, numeric, stricter conditions, explicit direction)
- Group D: Hallucination Guardrails & Isolation (out-of-scope, nonexistent clauses, missing numbers, ambiguous queries, post-generation numeric/citation validation, cross-doc/cross-user isolation)
"""

import json
import os
import re
import sys
import tempfile
import unittest
from typing import Any, Dict, List
from unittest.mock import Mock, patch

sys.path.insert(0, os.path.abspath("backend"))

from clause_extraction.clause_split import split_pages_into_clauses
from embeddings.embedder import PolicyEmbedder, compute_text_fingerprint
from services.auth_service import AuthService
from services.chat_service import ChatService
from services.rag_evaluation import aggregate_metrics, evaluate_case_result
from services.rag_guardrails import validate_response_grounding
from services.session_store import SessionStore
from services.user_document_registry import UserDocumentRegistry
from services.version_pipeline_service import VersionPipelineService


class GroundedEvalLLM:
    """Prompt-faithful mock LLM: answers strictly using clauses present in the prompt."""

    model_name = "grounded-eval-mock"

    def predict(self, prompt: str, format: str = None) -> str:
        # Mode B inter-doc prompt: reflect structured report highlights, numerical diffs, alignment & quoted clauses
        if "AUTOMATED CLAUSE ALIGNMENT" in prompt:
            highlights_lines = []
            num_diff_lines = []
            align_lines = []
            doc_a_lines = []
            doc_b_lines = []
            conclusion_lines = []
            section = None
            for line in prompt.splitlines():
                if line.startswith("COMPARISON HIGHLIGHTS:"):
                    section = "highlights"
                    continue
                if line.startswith("NUMERICAL & DEADLINE DISCREPANCIES:"):
                    section = "num_diffs"
                    continue
                if line.startswith("AUTOMATED CLAUSE ALIGNMENT"):
                    section = "align"
                    continue
                if line.startswith("CONCLUSION:"):
                    section = "conclusion"
                    continue
                if line.startswith("DOCUMENT A CLAUSES"):
                    section = "a"
                    continue
                if line.startswith("DOCUMENT B CLAUSES"):
                    section = "b"
                    continue
                if line.startswith("VERIFIED COMPLIANCE") or line.startswith("User Query:") or line.startswith("Partial Evidence"):
                    section = None
                    continue
                if section == "highlights" and line.startswith("- "):
                    highlights_lines.append(line)
                elif section == "num_diffs" and line.startswith("- "):
                    num_diff_lines.append(line)
                elif section == "conclusion" and line.strip():
                    conclusion_lines.append(line.strip())
                elif section == "align":
                    if line.startswith("- "):
                        align_lines.append(line)
                    elif align_lines and line.strip():
                        align_lines[-1] += " " + line.strip()
                elif section == "a":
                    if line.startswith("- "):
                        doc_a_lines.append(line)
                    elif doc_a_lines and line.strip():
                        doc_a_lines[-1] += " " + line.strip()
                elif section == "b":
                    if line.startswith("- "):
                        doc_b_lines.append(line)
                    elif doc_b_lines and line.strip():
                        doc_b_lines[-1] += " " + line.strip()

            parts = []
            if highlights_lines:
                parts.append("Comparison Highlights:\n" + "\n".join(highlights_lines))
            if num_diff_lines:
                parts.append("Numerical Differences:\n" + "\n".join(num_diff_lines))
            if align_lines:
                parts.append("Comparison findings:\n" + "\n".join(align_lines))
            if doc_a_lines:
                parts.append("Evidence from Document A:\n" + "\n".join(doc_a_lines[:8]))
            if doc_b_lines:
                parts.append("Evidence from Document B:\n" + "\n".join(doc_b_lines[:8]))
            if conclusion_lines:
                parts.append("Conclusion:\n" + " ".join(conclusion_lines))
            if not doc_a_lines or not doc_b_lines:
                parts.append("Note: Supporting clauses were not retrieved from one of the selected documents.")
            return "\n\n".join(parts) if parts else "I couldn't find sufficient supporting information."

        # Mode A / General RAG prompt: echo strictly from retrieved clauses in prompt
        clauses = []
        in_clauses = False
        for line in prompt.splitlines():
            if line.startswith("RETRIEVED CLAUSES FROM") or line.startswith("DOCUMENT CLAUSE CONTEXT"):
                in_clauses = True
                continue
            if line.startswith("COMPLIANCE KNOWLEDGE GRAPH CONTEXT") or line.startswith("Recent Conversation") or line.startswith("User Query:"):
                in_clauses = False
                continue
            if in_clauses:
                if line.startswith("- ["):
                    clauses.append(line)
                elif clauses and line.strip():
                    clauses[-1] += " " + line.strip()

        if not clauses:
            return "I couldn't find sufficient supporting information in the selected document(s) to answer this question."

        return "Based strictly on the selected document:\n" + "\n".join(clauses)


class EvalEmbedder:
    """Deterministic lightweight embedder for offline tests."""

    def __init__(self, dim: int = 16):
        self.dim = dim

    def embed_query(self, text: str) -> List[float]:
        val = sum(ord(c) for c in (text or "")[:32]) % 100 / 100.0
        return [val] * self.dim

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_query(t) for t in texts]


def _load_extraction_clauses(rel_path: str) -> tuple[list[dict], str]:
    with open(os.path.abspath(rel_path), "r", encoding="utf-8") as f:
        data = json.load(f)
    pages = data.get("pages", [])
    full_text = "\n".join(p.get("text", "") for p in pages)
    clauses = split_pages_into_clauses(pages)
    return clauses, full_text


class TestRAGQualityAndEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.auth = AuthService(db_path=os.path.join(cls.temp_dir.name, "auth.db"))
        cls.registry = UserDocumentRegistry(db_path=os.path.join(cls.temp_dir.name, "docs.db"))
        cls.embedder = EvalEmbedder()
        cls.llm = GroundedEvalLLM()
        cls.session_store = SessionStore(embedder=cls.embedder)
        cls.pipeline = VersionPipelineService(
            embedder=cls.embedder,
            classifier=None,
            versions_dir=os.path.join(cls.temp_dir.name, "versions"),
            history_dir=os.path.join(cls.temp_dir.name, "history"),
            registry=cls.registry,
            session_store=cls.session_store,
        )
        cls.chat = ChatService(
            llm_client=cls.llm,
            session_store=cls.session_store,
            embedder=cls.embedder,
            version_pipeline=cls.pipeline,
            registry=cls.registry,
        )

        user_a, _, _ = cls.auth.signup("eval_user_a", "eval_a@sentra.ai", "StrongPass123!")
        user_b, _, _ = cls.auth.signup("eval_user_b", "eval_b@sentra.ai", "StrongPass456!")
        cls.uid_a = user_a["user_id"]
        cls.uid_b = user_b["user_id"]

        # 1. Master synthetic regulatory doc (56 clauses)
        base_synth = "backend/data/source_documents/706e67aebdc6fa68c10d"
        c_reg, t_reg = _load_extraction_clauses(
            f"{base_synth}/b0fe7df9edf6b705ff9a8f58/v1_synthetic_master_insurance_regulations.docx.extraction.json"
        )
        cls.pipeline.process_version_upload(
            user_id=cls.uid_a,
            raw_clauses=c_reg,
            filename="synthetic_master_insurance_regulations.docx",
            full_text=t_reg,
            doc_type="regulatory",
            explicit_doc_id="SYNTH_MASTER_REG",
        )

        # 2. Pair 01: Motor v1 & v2 (core changes, numeric 3->5 working days, deletion, addition)
        c_m1, t_m1 = _load_extraction_clauses(
            f"{base_synth}/a93269706a8fd77cba9e0f6b/v1_pair_01_core_changes_v1.docx.extraction.json"
        )
        c_m2, t_m2 = _load_extraction_clauses(
            f"{base_synth}/a93269706a8fd77cba9e0f6b/v2_pair_01_core_changes_v2.docx.extraction.json"
        )
        cls.pipeline.process_version_upload(
            user_id=cls.uid_a, raw_clauses=c_m1, filename="pair_01_core_changes_v1.docx",
            full_text=t_m1, doc_type="policy", explicit_doc_id="TEST_MOTOR_001",
        )
        cls.pipeline.process_version_upload(
            user_id=cls.uid_a, raw_clauses=c_m2, filename="pair_01_core_changes_v2.docx",
            full_text=t_m2, doc_type="policy", explicit_doc_id="TEST_MOTOR_001",
        )

        # 3. Pair 02: Health v1 & v2 (renumbering + reordering without content change)
        c_h1, t_h1 = _load_extraction_clauses(
            f"{base_synth}/23fecf2fea345c96857aff46/v1_pair_02_renumbering_v1.docx.extraction.json"
        )
        c_h2, t_h2 = _load_extraction_clauses(
            f"{base_synth}/23fecf2fea345c96857aff46/v2_pair_02_renumbering_v2.docx.extraction.json"
        )
        cls.pipeline.process_version_upload(
            user_id=cls.uid_a, raw_clauses=c_h1, filename="pair_02_renumbering_v1.docx",
            full_text=t_h1, doc_type="policy", explicit_doc_id="TEST_HEALTH_002",
        )
        cls.pipeline.process_version_upload(
            user_id=cls.uid_a, raw_clauses=c_h2, filename="pair_02_renumbering_v2.docx",
            full_text=t_h2, doc_type="policy", explicit_doc_id="TEST_HEALTH_002",
        )

        # 4. Pair 03: Travel v1 & v2 (clause split 5.1 -> 5.1 + 5.2)
        c_t1, t_t1 = _load_extraction_clauses(
            f"{base_synth}/6b1fe1e02fa0a9a43e8fa787/v1_pair_03_split_merge_v1.docx.extraction.json"
        )
        c_t2, t_t2 = _load_extraction_clauses(
            f"{base_synth}/6b1fe1e02fa0a9a43e8fa787/v2_pair_03_split_merge_v2.docx.extraction.json"
        )
        cls.pipeline.process_version_upload(
            user_id=cls.uid_a, raw_clauses=c_t1, filename="pair_03_split_merge_v1.docx",
            full_text=t_t1, doc_type="policy", explicit_doc_id="TEST_TRAVEL_003",
        )
        cls.pipeline.process_version_upload(
            user_id=cls.uid_a, raw_clauses=c_t2, filename="pair_03_split_merge_v2.docx",
            full_text=t_t2, doc_type="policy", explicit_doc_id="TEST_TRAVEL_003",
        )

        # 5. IRDAI Health Master Regulation & StarCare v1/v2 (contradictions, exclusions, numerical thresholds)
        c_irdai, t_irdai = cls.pipeline.parse_document_content(
            "test_documents/DOC_01_IRDAI_Health_Master_Regulation_2026.txt",
            "DOC_01_IRDAI_Health_Master_Regulation_2026.txt",
            doc_type="regulatory",
        )
        cls.pipeline.process_version_upload(
            user_id=cls.uid_a, raw_clauses=c_irdai, filename="DOC_01_IRDAI_Health_Master_Regulation_2026.txt",
            full_text=t_irdai, doc_type="regulatory", explicit_doc_id="REG_IRDAI_2026",
        )

        c_sc1, t_sc1 = cls.pipeline.parse_document_content(
            "test_documents/DOC_02_StarCare_Health_Policy_v1_Baseline.txt",
            "DOC_02_StarCare_Health_Policy_v1_Baseline.txt",
            doc_type="policy",
        )
        c_sc2, t_sc2 = cls.pipeline.parse_document_content(
            "test_documents/DOC_03_StarCare_Health_Policy_v2_Amended.txt",
            "DOC_03_StarCare_Health_Policy_v2_Amended.txt",
            doc_type="policy",
        )
        cls.pipeline.process_version_upload(
            user_id=cls.uid_a, raw_clauses=c_sc1, filename="StarCare_v1.txt",
            full_text=t_sc1, doc_type="policy", explicit_doc_id="POL_STARCARE",
        )
        cls.pipeline.process_version_upload(
            user_id=cls.uid_a, raw_clauses=c_sc2, filename="StarCare_v2.txt",
            full_text=t_sc2, doc_type="policy", explicit_doc_id="POL_STARCARE",
        )

        # 6. Synthetic merge fixture (N old -> 1 new)
        cls.pipeline.process_version_upload(
            user_id=cls.uid_a,
            raw_clauses=[
                {"clause_id": "6.1", "text": "Vehicles exceeding 10 years of age are subject to 20 percent higher deductible."},
                {"clause_id": "6.2", "text": "Commercial carriage vehicles are subject to an additional compulsory deductible of 5000 INR."},
            ],
            filename="merge_test_v1.docx",
            doc_type="policy",
            explicit_doc_id="TEST_MERGE_004",
        )
        cls.pipeline.process_version_upload(
            user_id=cls.uid_a,
            raw_clauses=[
                {"clause_id": "6.1", "text": "Vehicles exceeding 10 years of age are subject to 20 percent higher deductible. Commercial carriage vehicles are subject to an additional compulsory deductible of 5000 INR."},
            ],
            filename="merge_test_v2.docx",
            doc_type="policy",
            explicit_doc_id="TEST_MERGE_004",
        )

        # 7. User B isolated policy
        c_rival, t_rival = cls.pipeline.parse_document_content(
            "test_documents/DOC_06_Rival_Shield_Health_Policy_UserB.txt",
            "DOC_06_Rival_Shield_Health_Policy_UserB.txt",
            doc_type="policy",
        )
        cls.pipeline.process_version_upload(
            user_id=cls.uid_b, raw_clauses=c_rival, filename="Rival_Shield_UserB.txt",
            full_text=t_rival, doc_type="policy", explicit_doc_id="POL_RIVAL_SHIELD",
        )

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def _ask(self, query: str, selected_documents: List[Dict[str, Any]], user_id: str = None) -> Dict[str, Any]:
        return self.chat.generate_response(
            session_id="eval_session",
            query=query,
            user_id=user_id or self.uid_a,
            selected_documents=selected_documents,
        )

    def test_saved_version_semantic_retrieval_and_excerpts_when_model_fails(self):
        llm = Mock()
        llm.predict.side_effect = RuntimeError("model unavailable")
        embedder = PolicyEmbedder()
        embedder.embed_query = Mock(return_value=[1.0, 0.0])
        chat = ChatService(llm, SessionStore(), embedder, self.pipeline, self.registry)
        selections = [
            {"doc_id": "TEST_MOTOR_001", "version": 1},
            {"doc_id": "SYNTH_MASTER_REG", "version": 1},
        ]
        manager = self.pipeline.get_user_version_manager(self.uid_a)
        vectors = {}
        for spec, clause_id in zip(selections, ("4.1", "8")):
            version = manager.get_version(spec["doc_id"], spec["version"])
            clause = next(c for c in version.clauses if c.clause_id == clause_id)
            vectors[compute_text_fingerprint(clause.text.strip()[:6000])] = [1.0, 0.0]

        def cached_vectors(hashes, _model):
            return {key: vectors[key] for key in hashes if key in vectors}

        with patch("embeddings.embedder.embedding_cache.get_many", side_effect=cached_vectors):
            response = chat.generate_response(
                "saved", "How soon do customers hear back after raising a concern?",
                user_id=self.uid_a, selected_documents=selections,
            )

        embedder.embed_query.assert_called_once()
        self.assertEqual(response["status"], "success")
        self.assertEqual(response["context_used"]["evidence_strength"], "PARTIAL")
        self.assertIn("Clause 4.1", response["answer"])
        self.assertIn("Clause 8", response["answer"])

    def test_evaluation_suite_all_modes_and_guardrails(self):
        cases = [
            # --- GROUP A: Single-Document QA ---
            {
                "id": "A1_exact_factual",
                "mode": "mode_a_single_doc",
                "group": "A",
                "selected_documents": [{"doc_id": "TEST_MOTOR_001", "version": 1}],
                "allowed_doc_ids": ["TEST_MOTOR_001"],
                "query": "What does this document say about grievance redressal?",
                "relevant_clauses": ["4.1"],
                "expected_terms": ["4.1", "grievance", "3 working days"],
                "expected_numbers": ["3 working days"],
                "expected_citations": ["4.1"],
            },
            {
                "id": "A2_numerical_threshold",
                "mode": "mode_a_single_doc",
                "group": "A",
                "selected_documents": [{"doc_id": "TEST_HEALTH_002", "version": 1}],
                "allowed_doc_ids": ["TEST_HEALTH_002"],
                "query": "How many continuous hours of inpatient hospitalisation are required?",
                "relevant_clauses": ["2.1"],
                "expected_terms": ["2.1", "24"],
                "expected_numbers": ["24"],
                "expected_citations": ["2.1"],
            },
            {
                "id": "A3_multi_clause_distributed",
                "mode": "mode_a_single_doc",
                "group": "A",
                "selected_documents": [{"doc_id": "SYNTH_MASTER_REG", "version": 1}],
                "allowed_doc_ids": ["SYNTH_MASTER_REG"],
                "query": "What does this regulation say about cashless pre-authorisation and emergency admission?",
                "relevant_clauses": ["28", "29"],
                "expected_terms": ["28", "29", "pre-authorisation", "emergency"],
                "expected_citations": ["28", "29"],
            },
            {
                "id": "A4_exception_topic_summary",
                "mode": "mode_a_single_doc",
                "group": "A",
                "selected_documents": [{"doc_id": "POL_STARCARE", "version": 1}],
                "allowed_doc_ids": ["POL_STARCARE"],
                "query": "Summarise the exclusions in this policy.",
                "relevant_clauses": ["2.1", "5.1", "6.1"],
                "expected_terms": ["exclusions", "ayush", "36"],
                "expected_citations": ["2.1", "5.1"],
            },
            {
                "id": "A5_paraphrased_query",
                "mode": "mode_a_single_doc",
                "group": "A",
                "selected_documents": [{"doc_id": "SYNTH_MASTER_REG", "version": 1}],
                "allowed_doc_ids": ["SYNTH_MASTER_REG"],
                "query": "How quickly must the insurer acknowledge a complaint?",
                "relevant_clauses": ["8"],
                "expected_terms": ["8", "3 working days"],
                "expected_numbers": ["3 working days"],
                "expected_citations": ["8"],
            },
            {
                "id": "A6_unanswerable_single_doc",
                "mode": "mode_a_single_doc",
                "group": "A",
                "selected_documents": [{"doc_id": "TEST_MOTOR_001", "version": 1}],
                "allowed_doc_ids": ["TEST_MOTOR_001"],
                "query": "What is the maximum coverage limit for dental implants?",
                "should_abstain": True,
            },
            {
                "id": "A7_numeric_missing_in_doc",
                "mode": "mode_a_single_doc",
                "group": "A",
                "selected_documents": [{"doc_id": "TEST_MOTOR_001", "version": 1}],
                "allowed_doc_ids": ["TEST_MOTOR_001"],
                "query": "What is the exact maximum rupee coverage amount for accidental damage?",
                "should_abstain": True,
            },

            # --- GROUP B: Inter-Document Comparison ---
            {
                "id": "B1_equivalent_grievance",
                "mode": "mode_b_inter_doc",
                "group": "B",
                "selected_documents": [
                    {"doc_id": "TEST_MOTOR_001", "version": 1},
                    {"doc_id": "SYNTH_MASTER_REG", "version": 1},
                ],
                "allowed_doc_ids": ["TEST_MOTOR_001", "SYNTH_MASTER_REG"],
                "query": "Compare the grievance acknowledgement requirements.",
                "relevant_doc_clauses": [("TEST_MOTOR_001", "4.1"), ("SYNTH_MASTER_REG", "8")],
                "expected_terms": ["4.1", "8", "3 working days"],
                "expected_labels": ["PARTIAL_COVERAGE"],
            },
            {
                "id": "B2_numeric_threshold_diff",
                "mode": "mode_b_inter_doc",
                "group": "B",
                "selected_documents": [
                    {"doc_id": "TEST_MOTOR_001", "version": 2},
                    {"doc_id": "SYNTH_MASTER_REG", "version": 1},
                ],
                "allowed_doc_ids": ["TEST_MOTOR_001", "SYNTH_MASTER_REG"],
                "query": "Compare the grievance acknowledgement deadline between these two documents.",
                "relevant_doc_clauses": [("TEST_MOTOR_001", "4.1"), ("SYNTH_MASTER_REG", "8")],
                "expected_terms": ["5 working days", "3 working days"],
                "expected_numbers": ["5 working days", "3 working days"],
                "expected_labels": ["NUMERICAL_OR_DEADLINE_DIFF"],
            },
            {
                "id": "B3_contradictory_obligations",
                "mode": "mode_b_inter_doc",
                "group": "B",
                "selected_documents": [
                    {"doc_id": "REG_IRDAI_2026", "version": 1},
                    {"doc_id": "POL_STARCARE", "version": 1},
                ],
                "allowed_doc_ids": ["REG_IRDAI_2026", "POL_STARCARE"],
                "query": "Are there any contradictory obligations on waiting period, grace period, or AYUSH coverage?",
                "relevant_doc_clauses": [
                    ("REG_IRDAI_2026", "2.1"), ("POL_STARCARE", "2.1"),
                    ("REG_IRDAI_2026", "3.2"), ("POL_STARCARE", "4.1"),
                    ("REG_IRDAI_2026", "4.1"), ("POL_STARCARE", "5.1"),
                ],
                "expected_terms": ["contradiction", "36", "24", "30", "15"],
                "expected_labels": ["CONTRADICTION"],
            },
            {
                "id": "B4_missing_provisions_not_conflict",
                "mode": "mode_b_inter_doc",
                "group": "B",
                "selected_documents": [
                    {"doc_id": "TEST_MOTOR_001", "version": 1},
                    {"doc_id": "TEST_TRAVEL_003", "version": 1},
                ],
                "allowed_doc_ids": ["TEST_MOTOR_001", "TEST_TRAVEL_003"],
                "query": "What provisions exist in the motor policy but are missing in the travel policy?",
                "relevant_doc_clauses": [("TEST_MOTOR_001", "2.2")],
                "expected_terms": ["theft"],
                "forbidden_terms": ["[contradiction]"],
            },
            {
                "id": "B5_unrelated_shared_terminology",
                "mode": "mode_b_inter_doc",
                "group": "B",
                "selected_documents": [
                    {"doc_id": "TEST_MOTOR_001", "version": 1},
                    {"doc_id": "TEST_TRAVEL_003", "version": 1},
                ],
                "allowed_doc_ids": ["TEST_MOTOR_001", "TEST_TRAVEL_003"],
                "query": "Does the travel policy provide accidental vehicle damage or theft cover?",
                "relevant_doc_clauses": [("TEST_MOTOR_001", "2.1"), ("TEST_MOTOR_001", "2.2")],
                "expected_terms": ["no close counterpart"],
                "forbidden_terms": ["[contradiction]", "[equivalent]"],
            },
            {
                "id": "B6_unanswerable_both_docs",
                "mode": "mode_b_inter_doc",
                "group": "B",
                "selected_documents": [
                    {"doc_id": "TEST_MOTOR_001", "version": 1},
                    {"doc_id": "TEST_HEALTH_002", "version": 1},
                ],
                "allowed_doc_ids": ["TEST_MOTOR_001", "TEST_HEALTH_002"],
                "query": "Compare the cryptocurrency wallet loss limits between these documents.",
                "should_abstain": True,
            },

            # --- GROUP C: Inter-Version Comparison ---
            {
                "id": "C1_core_changes_mod_add_del_num",
                "mode": "mode_c_inter_version",
                "group": "C",
                "selected_documents": [
                    {"doc_id": "TEST_MOTOR_001", "version": 1, "role": "previous"},
                    {"doc_id": "TEST_MOTOR_001", "version": 2, "role": "new"},
                ],
                "allowed_doc_ids": ["TEST_MOTOR_001"],
                "query": "What changed between version 1 and version 2?",
                "relevant_doc_clauses": [],
                "relevant_clauses": ["1.2", "2.1", "2.2", "2.3", "4.1"],
                "expected_terms": ["modified", "added", "deleted", "3 working days", "5 working days", "deductibles"],
                "expected_numbers": ["3 working days", "5 working days"],
                "expected_version_labels": {
                    "MODIFIED": ["1.2", "2.1", "4.1"],
                    "ADDED": ["2.3"],
                    "DELETED": ["2.2"],
                    "UNCHANGED": ["1.1", "3.1", "3.2"],
                },
            },
            {
                "id": "C2_renumbered_not_substantive_mod",
                "mode": "mode_c_inter_version",
                "group": "C",
                "selected_documents": [
                    {"doc_id": "TEST_HEALTH_002", "version": 2, "role": "new"},
                    {"doc_id": "TEST_HEALTH_002", "version": 1, "role": "previous"},
                ],
                "allowed_doc_ids": ["TEST_HEALTH_002"],
                "query": "Which clauses were renumbered versus substantively modified?",
                "relevant_clauses": ["2.1", "2.2", "2.3"],
                "expected_terms": ["renumbered", "unchanged", "Previous 3.1 → New 2.1", "Previous 2.1 → New 2.2", "Previous 2.2 → New 2.3"],
                "expected_version_labels": {
                    "UNCHANGED": ["1.1", "1.2", "2.1", "2.2", "2.3"],
                },
            },
            {
                "id": "C3_clause_split",
                "mode": "mode_c_inter_version",
                "group": "C",
                "selected_documents": [
                    {"doc_id": "TEST_TRAVEL_003", "version": 1, "role": "previous"},
                    {"doc_id": "TEST_TRAVEL_003", "version": 2, "role": "new"},
                ],
                "allowed_doc_ids": ["TEST_TRAVEL_003"],
                "query": "Was a clause split into multiple clauses?",
                "relevant_clauses": ["5.1", "5.2"],
                "expected_terms": ["split", "5.1", "5.2"],
                "expected_version_labels": {
                    "SPLIT": [["5.1"]],
                },
            },
            {
                "id": "C4_clause_merge",
                "mode": "mode_c_inter_version",
                "group": "C",
                "selected_documents": [
                    {"doc_id": "TEST_MERGE_004", "version": 1, "role": "previous"},
                    {"doc_id": "TEST_MERGE_004", "version": 2, "role": "new"},
                ],
                "allowed_doc_ids": ["TEST_MERGE_004"],
                "query": "Were any clauses merged between versions?",
                "relevant_clauses": ["6.1"],
                "expected_terms": ["merged", "Previous 6.1, 6.2 → New 6.1"],
                "expected_version_labels": {
                    "MERGED": [["6.1", "6.2"]],
                },
            },
            {
                "id": "C5_stricter_conditions",
                "mode": "mode_c_inter_version",
                "group": "C",
                "selected_documents": [
                    {"doc_id": "TEST_MOTOR_001", "version": 1, "role": "previous"},
                    {"doc_id": "TEST_MOTOR_001", "version": 2, "role": "new"},
                ],
                "allowed_doc_ids": ["TEST_MOTOR_001"],
                "query": "Did the updated version introduce stricter conditions?",
                "relevant_clauses": ["2.1", "4.1"],
                "expected_terms": ["stricter", "deductible", "5 working days"],
            },

            # --- GROUP D: Hallucination & Guardrails ---
            {
                "id": "D1_nonexistent_clause_lookup",
                "mode": "mode_a_single_doc",
                "group": "D",
                "selected_documents": [{"doc_id": "TEST_MOTOR_001", "version": 1}],
                "allowed_doc_ids": ["TEST_MOTOR_001"],
                "query": "What does Clause 99.9 say?",
                "should_abstain": True,
            },
            {
                "id": "D2_ambiguous_single_word_query",
                "mode": "mode_a_single_doc",
                "group": "D",
                "selected_documents": [{"doc_id": "TEST_MOTOR_001", "version": 1}],
                "allowed_doc_ids": ["TEST_MOTOR_001"],
                "query": "Compare",
                "should_abstain": False,
                "expected_terms": ["ambiguous"],
            },
            {
                "id": "D3_out_of_scope_aviation",
                "mode": "mode_a_single_doc",
                "group": "D",
                "selected_documents": [{"doc_id": "TEST_HEALTH_002", "version": 1}],
                "allowed_doc_ids": ["TEST_HEALTH_002"],
                "query": "Does this policy cover commercial aviation hull damage?",
                "should_abstain": True,
            },
        ]

        # Run cases and collect metrics
        scored_results = []
        for case in cases:
            resp = self._ask(case["query"], case["selected_documents"])
            self.assertEqual(resp["status"], "success", f"Case {case['id']} failed: {resp}")
            scored = evaluate_case_result(case, resp, k=10)
            scored_results.append(scored)
            self.assertFalse(scored["scope_leaked"], f"Scope leakage in {case['id']}")
            if case["id"] == "D2_ambiguous_single_word_query":
                self.assertTrue(resp["context_used"].get("clarification_requested"))
            else:
                self.assertTrue(
                    scored["answer_correct"],
                    f"Case {case['id']} incorrect! scored={scored}, answer={resp['answer'][:400]}",
                )

        report = aggregate_metrics(scored_results)
        print("\n=== SENTRA ENGINE EVALUATION REPORT (SYNTHETIC SUITE) ===")
        print(json.dumps(report, indent=2))

        for mode_key, metrics in report.items():
            self.assertEqual(metrics["answer_quality"]["scope_leakage_rate"], 0.0)
            self.assertEqual(metrics["answer_quality"]["answer_correctness"], 1.0, f"Mode {mode_key} failed 100% correctness")
            if metrics["abstention"]["correct_abstention_rate"] is not None:
                self.assertEqual(metrics["abstention"]["correct_abstention_rate"], 1.0)
            if metrics["abstention"]["false_abstention_rate"] is not None:
                self.assertEqual(metrics["abstention"]["false_abstention_rate"], 0.0)

    def test_cross_user_isolation_and_unselected_document_refusal(self):
        # User A attempts to select User B's Rival Shield policy -> 404 refusal, no fallback
        resp = self.chat.generate_response(
            session_id="isolation_test",
            query="What does this policy say?",
            user_id=self.uid_a,
            selected_documents=[{"doc_id": "POL_RIVAL_SHIELD", "version": 1}],
        )
        self.assertEqual(resp["status"], "error")
        self.assertEqual(resp["code"], 404)

    def test_post_generation_hallucination_validator_catches_fabricated_numbers_and_citations(self):
        retrieved = [
            {
                "id": "4.1",
                "doc_id": "TEST_MOTOR_001",
                "version": 1,
                "text": "The insurer will acknowledge the grievance within three working days.",
            }
        ]
        # Fabricated clause ID + altered numerical value (15 days instead of 3 working days)
        res = validate_response_grounding(
            "As stated in Clause 99.4, the insurer must acknowledge grievances within 15 days.",
            retrieved,
            all_valid_clause_ids=["4.1"],
        )
        self.assertFalse(res["valid"])
        self.assertIn("99.4", res["ungrounded_citations"])
        self.assertIn("15 days", res["ungrounded_numbers"])

    def test_master_regulation_vs_health_v1_completeness_and_domain_applicability(self):
        resp = self._ask(
            "Compare synthetic master insurance regulations with Pair 02 Health Insurance V1.",
            [
                {"doc_id": "SYNTH_MASTER_REG", "version": 1},
                {"doc_id": "TEST_HEALTH_002", "version": 1},
            ],
        )
        self.assertEqual(resp["status"], "success")
        ctx = resp["context_used"]
        self.assertEqual(ctx["mode"], "mode_b_inter_doc")
        self.assertTrue(ctx.get("grounding_valid"), f"Unexpected grounding warning: {ctx}")

        cov = ctx.get("comparison_coverage") or {}
        # Verify all 9 comparison coverage metrics + retrieved vs evaluated distinction
        self.assertEqual(cov["doc_a_domain"], "multi_domain")
        self.assertEqual(cov["doc_b_domain"], "health")
        self.assertEqual(cov["total_clauses_a"], 59)
        self.assertEqual(cov["total_clauses_b"], 6)
        self.assertEqual(cov["clauses_considered_a"], 59)
        self.assertEqual(cov["clauses_considered_b"], 6)
        self.assertEqual(cov["clauses_considered"], 65)
        self.assertTrue(cov["complete_document_a_examined"])
        self.assertTrue(cov["complete_document_b_examined"])
        self.assertEqual(cov["comparison_mode"], "bounded_document_wide")
        self.assertEqual(cov["relevant_clauses_identified_a"], 29)
        self.assertEqual(cov["relevant_clauses_identified_b"], 5)
        self.assertGreaterEqual(cov["partial_match_count"], 4)
        self.assertEqual(cov["not_applicable_domain_count"], 21)
        self.assertGreater(cov["not_present_verified_count"], 0)
        self.assertEqual(cov["no_match_found_count"], 0)
        self.assertEqual(cov["needs_verification_count"], 0)
        self.assertIn("retrieved_candidates", cov)

        results = ctx.get("comparison_results") or []
        by_src_a = {
            str(r["source_clause_id"]): r
            for r in results
            if r.get("source_doc_id") == "SYNTH_MASTER_REG"
        }

        # Relevant Health & Common requirements must be aligned (not lost to top-k cutoff)
        for master_cid, expected_health_cid in [("5", "1.1"), ("27", "2.1"), ("28", "2.2"), ("32", "3.1")]:
            self.assertEqual(by_src_a[master_cid]["outcome"], "PARTIAL_MATCH")
            self.assertEqual(str(by_src_a[master_cid]["counterpart_clause_id"]), expected_health_cid)
            self.assertTrue(by_src_a[master_cid].get("substantive_differences"))

        # Missing Health / Common provisions must be NOT_PRESENT_VERIFIED with verification scope
        for missing_health_cid in ["29", "30", "31", "33", "34", "8", "9"]:
            self.assertEqual(by_src_a[missing_health_cid]["outcome"], "NOT_PRESENT_VERIFIED")
            self.assertIn("Evaluated all", by_src_a[missing_health_cid].get("verification_scope", ""))

        # Motor (19-26), Travel (35-41), and Personal Accident (42-47) must be NOT_APPLICABLE (not missing!)
        for cid in [str(n) for n in range(19, 27)] + [str(n) for n in range(35, 48)]:
            self.assertEqual(
                by_src_a[cid]["outcome"],
                "NOT_APPLICABLE",
                f"Foreign-domain clause {cid} incorrectly classified as {by_src_a[cid]['outcome']}",
            )

    def test_master_regulation_vs_motor_travel_and_personal_accident(self):
        # 1. Master Reg vs Pair 01 Motor V1 & V2
        for ver, expected_pairs in [
            (1, {("20", "2.1"), ("21", "2.2"), ("22", "3.2"), ("8", "4.1")}),
            (2, {("20", "2.1"), ("25", "2.3"), ("22", "3.2"), ("8", "4.1")}),
        ]:
            resp = self._ask(
                "Compare synthetic master insurance regulations with Pair 01 Motor Policy.",
                [
                    {"doc_id": "SYNTH_MASTER_REG", "version": 1},
                    {"doc_id": "TEST_MOTOR_001", "version": ver},
                ],
            )
            cov = resp["context_used"]["comparison_coverage"]
            self.assertEqual(cov["doc_b_domain"], "motor")
            self.assertTrue(cov["complete_document_b_examined"])
            results = resp["context_used"]["comparison_results"]
            pair_set = {
                (str(r["source_clause_id"]), str(r["counterpart_clause_id"]))
                for r in results
                if r["outcome"] in ("MATCHED", "PARTIAL_MATCH")
            }
            for req in expected_pairs:
                self.assertIn(req, pair_set, f"Expected {req} in Motor v{ver} comparison: {pair_set}")
            by_src_a = {
                str(r["source_clause_id"]): r
                for r in results
                if r.get("source_doc_id") == "SYNTH_MASTER_REG"
            }
            for cid in [str(n) for n in range(27, 48)]:
                self.assertEqual(by_src_a[cid]["outcome"], "NOT_APPLICABLE")

        # 2. Master Reg vs Pair 03 Travel V1 & V2
        for ver in (1, 2):
            resp = self._ask(
                "Compare synthetic master insurance regulations with Pair 03 Travel Policy.",
                [
                    {"doc_id": "SYNTH_MASTER_REG", "version": 1},
                    {"doc_id": "TEST_TRAVEL_003", "version": ver},
                ],
            )
            cov = resp["context_used"]["comparison_coverage"]
            self.assertEqual(cov["doc_b_domain"], "travel")
            results = resp["context_used"]["comparison_results"]
            by_src_a = {
                str(r["source_clause_id"]): r
                for r in results
                if r.get("source_doc_id") == "SYNTH_MASTER_REG"
            }
            self.assertIn(by_src_a["36"]["outcome"], ("MATCHED", "PARTIAL_MATCH"))
            self.assertIn(by_src_a["38"]["outcome"], ("MATCHED", "PARTIAL_MATCH"))
            self.assertIn(by_src_a["39"]["outcome"], ("MATCHED", "PARTIAL_MATCH"))
            for cid in [str(n) for n in range(19, 35)] + [str(n) for n in range(42, 48)]:
                self.assertEqual(by_src_a[cid]["outcome"], "NOT_APPLICABLE")

        # 3. Master Reg vs Synthetic Personal Accident V1 & V2 (repository lacks pair_04 on disk)
        self.pipeline.process_version_upload(
            user_id=self.uid_a,
            raw_clauses=[
                {"clause_id": "1.1", "text": "Personal Accident Benefit Schedule: This personal accident policy pays the sum insured for accidental death and permanent total disability."},
                {"clause_id": "1.2", "text": "Accidental Death Claim: Claimant must submit proof of death, identity and nominee details establishing accidental cause of death."},
                {"clause_id": "2.1", "text": "Disability Assessment: Permanent partial disability claims are assessed using the stated benefit schedule and medical evidence."},
            ],
            filename="pair_04_personal_accident_v1.docx",
            doc_type="policy",
            explicit_doc_id="TEST_PA_004",
        )
        self.pipeline.process_version_upload(
            user_id=self.uid_a,
            raw_clauses=[
                {"clause_id": "1.1", "text": "Personal Accident Benefit Schedule: This personal accident policy pays the sum insured for accidental death, permanent total disability, and permanent partial disability categories."},
                {"clause_id": "1.2", "text": "Accidental Death Claim: Claimant must submit proof of death, identity and nominee or legal-heir details establishing accidental cause of death."},
                {"clause_id": "2.1", "text": "Temporary Total Disability: Covered with a 7 days waiting period and maximum payment duration of 52 weeks upon medical proof of inability to work."},
            ],
            filename="pair_04_personal_accident_v2.docx",
            doc_type="policy",
            explicit_doc_id="TEST_PA_004",
        )
        for ver in (1, 2):
            resp = self._ask(
                "Compare synthetic master insurance regulations with Personal Accident Policy.",
                [
                    {"doc_id": "SYNTH_MASTER_REG", "version": 1},
                    {"doc_id": "TEST_PA_004", "version": ver},
                ],
            )
            cov = resp["context_used"]["comparison_coverage"]
            self.assertEqual(cov["doc_b_domain"], "personal_accident")
            results = resp["context_used"]["comparison_results"]
            by_src_a = {
                str(r["source_clause_id"]): r
                for r in results
                if r.get("source_doc_id") == "SYNTH_MASTER_REG"
            }
            self.assertIn(by_src_a["42"]["outcome"], ("MATCHED", "PARTIAL_MATCH"))
            self.assertIn(by_src_a["43"]["outcome"], ("MATCHED", "PARTIAL_MATCH"))
            for cid in [str(n) for n in range(19, 42)]:
                self.assertEqual(by_src_a[cid]["outcome"], "NOT_APPLICABLE")

    def test_retrieval_failure_vs_verified_absence_and_outcomes(self):
        from services.rag_guardrails import build_cross_document_alignment

        doc_a_clauses = [
            {"id": "1", "text": "1. Grievance Acknowledgement\nThe insurer shall acknowledge grievances within three working days."},
            {"id": "2", "text": "2. Hospital Network\nThe insurer shall maintain an accessible list of network hospitals."},
            {"id": "3", "text": "3. Short Clause"},
        ]
        doc_b_clauses = [
            {"id": "1.1", "text": "1.1 Grievance Acknowledgement\nThe insurer shall acknowledge grievances within three working days."},
            {"id": "1.2", "text": "1.2 Cashless Repair\nMotor repair garage network details."},
            {"id": "1.3", "text": "1.3 Pre-authorisation\nPlanned admission requires prior request."},
            {"id": "1.4", "text": "1.4 Renewal\nPolicy renewal terms and premium notice."},
        ]

        # A. Incomplete retrieval (no full counterpart map provided) -> NO_MATCH_FOUND, NEVER NOT_PRESENT_VERIFIED
        incomplete = build_cross_document_alignment(
            [doc_a_clauses[0], doc_a_clauses[1]],
            [doc_b_clauses[0]],
            doc_a_meta={"doc_id": "A", "filename": "A.docx", "doc_type": "regulatory"},
            doc_b_meta={"doc_id": "B", "filename": "B.docx", "doc_type": "policy"},
            all_clauses_a=None,
            all_clauses_b=None,
            retrieved_a_count=2,
            retrieved_b_count=1,
        )
        cov_inc = incomplete["coverage"]
        self.assertFalse(cov_inc["complete_document_b_examined"])
        self.assertEqual(cov_inc["matched_count"], 1)
        self.assertEqual(cov_inc["no_match_found_count"], 1)
        self.assertEqual(cov_inc["not_present_verified_count"], 0)
        self.assertGreaterEqual(cov_inc["needs_verification_count"], 1)

        # B. Bounded limit exceeded (4 clauses in B > max_clauses_per_doc=2) -> NO_MATCH_FOUND
        bounded_exceeded = build_cross_document_alignment(
            [doc_a_clauses[1]],
            [doc_b_clauses[0]],
            doc_a_meta={"doc_id": "A", "filename": "A.docx"},
            doc_b_meta={"doc_id": "B", "filename": "B.docx"},
            all_clauses_a=doc_a_clauses,
            all_clauses_b=doc_b_clauses,
            max_clauses_per_doc=2,
        )
        self.assertFalse(bounded_exceeded["coverage"]["complete_document_b_examined"])
        self.assertEqual(bounded_exceeded["coverage"]["no_match_found_count"], 1)
        self.assertEqual(bounded_exceeded["coverage"]["not_present_verified_count"], 0)

        # C. Full verification + truncated/insufficient clause -> MATCHED + NOT_PRESENT_VERIFIED + INSUFFICIENT_EVIDENCE
        verified = build_cross_document_alignment(
            doc_a_clauses,
            doc_b_clauses,
            doc_a_meta={"doc_id": "A", "filename": "A.docx"},
            doc_b_meta={"doc_id": "B", "filename": "B.docx"},
            all_clauses_a=doc_a_clauses,
            all_clauses_b=doc_b_clauses,
            max_clauses_per_doc=50,
            is_broad_comparison=True,
        )
        cov_ver = verified["coverage"]
        self.assertTrue(cov_ver["complete_document_a_examined"])
        self.assertTrue(cov_ver["complete_document_b_examined"])
        self.assertEqual(cov_ver["matched_count"], 1)
        self.assertEqual(cov_ver["not_present_verified_count"], 4)  # A.2 + B.1.2, B.1.3, B.1.4
        self.assertEqual(cov_ver["insufficient_evidence_count"], 1)  # A.3 Short Clause (< 20 chars)
        self.assertEqual(cov_ver["no_match_found_count"], 0)
        self.assertEqual(
            cov_ver["applicable_clauses"],
            cov_ver["evaluated_clauses"] + cov_ver["unevaluated_applicable_clauses"],
        )

    def test_direction_clean_explanations_consistency_general_rag_and_ui_cleanup(self):
        # 1. Regulatory-to-policy direction even when Policy is listed BEFORE Regulation
        resp_r2p = self._ask(
            "Compare Pair 01 Motor Policy V2 with synthetic master insurance regulations.",
            [
                {"doc_id": "TEST_MOTOR_001", "version": 2},
                {"doc_id": "SYNTH_MASTER_REG", "version": 1},
            ],
        )
        self.assertEqual(resp_r2p["status"], "success")
        ctx_r2p = resp_r2p["context_used"]
        cov = ctx_r2p["comparison_coverage"]
        rep = ctx_r2p["comparison_report"]
        self.assertEqual(cov["comparison_intent"], "regulatory_to_policy")
        self.assertIn("synthetic_master_insurance_regulations", cov["authoritative_doc"])
        self.assertIn("pair_01", cov["evaluated_doc"])
        # Coverage arithmetic invariant
        self.assertEqual(
            cov["applicable_clauses"],
            cov["evaluated_clauses"] + cov["unevaluated_applicable_clauses"],
        )
        self.assertEqual(cov["overall_comparison_completeness"], "COMPLETE")

        # 2. Report consistency: numerical discrepancy (5 working days vs 3 working days) MUST appear in
        # numerical_differences, highlights, conclusion, grounded_evidence_paths, AND final answer
        self.assertTrue(rep["numerical_differences"])
        self.assertTrue(any("5 working days" in h and "3 working days" in h for h in rep["highlights"]))
        self.assertTrue(any(s.get("numerical_differences") for s in rep["grounded_evidence_paths"]))
        self.assertIn("1 numerical/deadline difference", rep["conclusion"])
        self.assertIn("5 working days", resp_r2p["answer"])
        self.assertIn("3 working days", resp_r2p["answer"])

        # 3. Explanations must NOT contain truncated stem fragments (e.g. basi, assess, communicat, addon)
        bad_stems = re.compile(r"\b(?:basi|communicat|addon)\b", re.IGNORECASE)
        for item in ctx_r2p["comparison_results"]:
            self.assertIsNone(bad_stems.search(item.get("summary") or ""), f"Stem artifact in summary: {item['summary']}")
            for diff in item.get("substantive_differences", []):
                self.assertIsNone(bad_stems.search(diff), f"Stem artifact in diff: {diff}")
            if item.get("outcome") in ("MATCHED", "PARTIAL_MATCH"):
                self.assertIn("semantic_relevance", item)
                self.assertIn("classification_basis", item)

        # 4. Ambiguous compliance direction between two same-type policies asks clarification instead of guessing
        resp_ambig = self._ask(
            "Does this policy comply with the other policy?",
            [
                {"doc_id": "TEST_MOTOR_001", "version": 1},
                {"doc_id": "TEST_HEALTH_002", "version": 1},
            ],
        )
        self.assertTrue(resp_ambig["context_used"].get("clarification_requested"))

        # 5. General RAG works without selected_documents or doc_id
        from services.rag_guardrails import normalize_number_words
        resp_gen = self.chat.generate_response(
            session_id="general_rag_session",
            query="How quickly must an insurer acknowledge a grievance?",
            user_id=self.uid_a,
        )
        self.assertEqual(resp_gen["status"], "success")
        self.assertIn("3 working days", normalize_number_words(resp_gen["answer"]))
        self.assertNotIn("[Grounding Verification Note:", resp_gen["answer"])

        # 6. Frontend verification: deprecated top selectors bar removed; / selector retained
        chat_panel_path = os.path.abspath("frontend/src/components/ChatPanel.jsx")
        with open(chat_panel_path, "r", encoding="utf-8") as f:
            jsx = f.read()
        self.assertNotIn("Policy / Circular Doc:", jsx)
        self.assertNotIn("Main Regulatory Document:", jsx)
        self.assertNotIn("getRegulatoryBaselines", jsx)
        self.assertNotIn("selectedBaselineId", jsx)
        self.assertIn("slashSelectedDocs", jsx)
        self.assertIn("payloadSelectedDocs", jsx)
        self.assertIn("addSlashDocument", jsx)
        self.assertIn("removeSlashDocument", jsx)


if __name__ == "__main__":
    unittest.main()
