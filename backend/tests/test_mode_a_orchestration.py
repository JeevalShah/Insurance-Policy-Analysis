"""Evaluation and latency benchmark suite for Mode A single and multi-document orchestration."""

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.abspath("backend"))

from services.auth_service import AuthService
from services.chat_service import ChatService
from services.mode_a_orchestrator import (
    HybridQueryPlanner,
    assess_retrieval_coverage,
    consolidate_scoped_evidence,
)
from services.rag_guardrails import classify_rag_query
from services.session_store import SessionStore
from services.user_document_registry import UserDocumentRegistry
from services.version_pipeline_service import VersionPipelineService


class CountingEmbedder:
    """Deterministic embedder that counts embed_query invocations per turn."""

    def __init__(self, dim: int = 8):
        self.dim = dim
        self.query_calls = 0

    def embed_query(self, text: str):
        self.query_calls += 1
        val = (sum(ord(ch) for ch in (text or "")[:32]) % 100) / 100.0
        return [val] * self.dim


class CountingMockLLM:
    """Mock LLM tracking exact predict() call counts and answering from prompt evidence."""

    def __init__(self):
        self.calls = 0
        self.prompts = []

    def predict(self, prompt: str, format: str = None) -> str:
        self.calls += 1
        self.prompts.append(prompt)

        if "Classify the user's question intent" in prompt:
            return json.dumps({"intent": "EXPLANATORY", "requires_clarification": False})

        # Extract consolidated clause lines from DOCUMENT CLAUSE CONTEXT
        evidence_lines = []
        in_ctx = False
        for line in prompt.splitlines():
            if line.startswith("DOCUMENT CLAUSE CONTEXT:"):
                in_ctx = True
                continue
            if line.startswith("Recent Conversation:") or line.startswith("User Query:") or line.startswith("VERIFIED GRAPH"):
                in_ctx = False
                continue
            if in_ctx and line.startswith("- ["):
                evidence_lines.append(line)

        if not evidence_lines:
            return "I couldn't find sufficient supporting information in the selected document(s) to answer this question."

        # Shape mocked response structure according to prompt's RESPONSE STRUCTURE header
        if "-> STEP_BY_STEP" in prompt:
            steps = "\n".join(f"{i+1}. {ln}" for i, ln in enumerate(evidence_lines[:4]))
            return f"## Procedural Steps\n{steps}"
        if "-> CONDITIONAL_BREAKDOWN" in prompt:
            return (
                "## Conditions & Eligibility\n"
                + "\n".join(evidence_lines[:2])
                + "\n\n## Coverage / Outcomes\n"
                + "\n".join(evidence_lines[2:4] or evidence_lines[:1])
            )
        if "-> COMPARISON_TABLE" in prompt:
            rows = ["| Provision | Evidence |", "| --- | --- |"]
            for idx, ln in enumerate(evidence_lines[:4], start=1):
                rows.append(f"| Item {idx} | {ln[:160].replace('|', '/')} |")
            return "## Document Comparison\n" + "\n".join(rows)
        if "-> MULTI_SECTION" in prompt:
            return (
                "## Part 1: Waiting Period & Eligibility\n"
                + (evidence_lines[0] if evidence_lines else "")
                + "\n\n## Part 2: Exclusions & Deadlines\n"
                + "\n".join(evidence_lines[1:4] or evidence_lines[:1])
            )
        if "-> KEY_POINTS" in prompt:
            return "## Key Points\n" + "\n".join(evidence_lines[:6])
        if "-> CROSS_DOCUMENT_SYNTHESIS" in prompt:
            return "## Synthesized Findings\n" + "\n".join(evidence_lines[:6])
        if "-> EXPLANATION" in prompt:
            return "## Explanation\n" + "\n".join(evidence_lines[:4])
        return "Based strictly on the retrieved evidence:\n" + "\n".join(evidence_lines[:4])


def _clause(cid, text, section="General", page=1):
    return {
        "clause_id": cid,
        "text": text,
        "section": section,
        "page_num": page,
        "doc_type": "policy",
    }


class TestModeAOrchestration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        root = cls.tmpdir.name
        cls.auth = AuthService(db_path=os.path.join(root, "auth.db"))
        cls.registry = UserDocumentRegistry(db_path=os.path.join(root, "reg.db"))
        cls.embedder = CountingEmbedder()
        cls.session_store = SessionStore(embedder=cls.embedder)
        cls.vp = VersionPipelineService(
            embedder=cls.embedder,
            classifier=None,
            versions_dir=os.path.join(root, "versions"),
            history_dir=os.path.join(root, "history"),
            registry=cls.registry,
            session_store=cls.session_store,
        )
        cls.user, _, _ = cls.auth.signup("orch_user", "orch@sentra.ai", "OrchPass123!")
        cls.uid = cls.user["user_id"]
        cls.sid = "sess_mode_a_orch"

        # Ingest 4 distinct synthetic documents for single & multi-doc Mode A testing
        docs = [
            (
                "DOC_HEALTH",
                "Health Policy A",
                "policy",
                [
                    _clause("H.1", "Pre-existing diseases are covered after a continuous waiting period of 36 months from policy inception.", "Waiting Periods"),
                    _clause("H.2", "The insurer shall settle all approved cashless and reimbursement hospitalisation claims within 30 days of receiving complete documents.", "Claim Settlement"),
                    _clause("H.3", "Procedure to file a claim: notify the third-party administrator within 48 hours of admission and submit discharge summary and itemized bills within 15 days.", "Claim Procedure"),
                    _clause("H.4", "Exclusion: Cosmetic surgery, experimental therapy, and self-inflicted injuries are strictly excluded unless caused by an accident requiring reconstructive surgery.", "Exclusions"),
                ],
            ),
            (
                "DOC_MOTOR",
                "Motor Policy B",
                "policy",
                [
                    _clause("M.1", "The insurer shall settle all approved motor own-damage claims within 15 days after receipt of the final surveyor report.", "Claim Settlement"),
                    _clause("M.2", "Theft claims require filing a First Information Report (FIR) with police within 24 hours and delivering the vehicle keys to the insurer.", "Claim Procedure"),
                    _clause("M.3", "Exclusion: Driving without a valid driving licence or under the influence of alcohol is excluded from coverage.", "Exclusions"),
                    _clause("M.4", "Deductions for plastic and rubber parts are fixed at 50 percent depreciation unless Zero Depreciation add-on applies.", "Limits"),
                ],
            ),
            (
                "DOC_TRAVEL",
                "Travel Policy C",
                "policy",
                [
                    _clause("T.1", "Baggage delay exceeding 12 hours outside the country of residence is reimbursed up to USD 500 with airline delay proof.", "Baggage Delay"),
                    _clause("T.2", "Emergency medical evacuation is covered up to USD 100,000 when certified by the treating physician and assistance provider.", "Medical Evacuation"),
                    _clause("T.3", "The insurer shall settle approved travel claims within 21 days of complete documentation.", "Claim Settlement"),
                ],
            ),
            (
                "DOC_REG",
                "Master Insurance Circular",
                "regulatory",
                [
                    _clause("R.1", "Insurers shall settle claims promptly and not later than 30 days after receiving final survey or claim documentation.", "Timely Settlement"),
                    _clause("R.2", "Every insurer must acknowledge customer grievances within 3 working days and resolve complaints within 15 days.", "Grievance Redressal"),
                ],
            ),
        ]
        for did, fname, dtype, clauses in docs:
            cls.vp.process_version_upload(
                user_id=cls.uid,
                raw_clauses=clauses,
                filename=fname,
                full_text="\n".join(c["text"] for c in clauses),
                doc_type=dtype,
                explicit_doc_id=did,
            )

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def test_conversational_summary_of_a_selected_amendment(self):
        doc_id = "AMENDMENT_SUMMARY"
        clauses = [
            _clause("Preamble", "Fast-Track Claims Amendment Circular"),
            _clause("1", "This circular amends IRDAI/HLT/REG/2026 by reducing the mandatory claim settlement timeline from 15 days to 10 days."),
        ]
        self.vp.process_version_upload(
            user_id=self.uid, raw_clauses=clauses, filename="amendment.docx",
            doc_type="policy", explicit_doc_id=doc_id,
        )
        llm = CountingMockLLM()
        embedder = CountingEmbedder()
        chat = ChatService(llm, self.session_store, embedder, version_pipeline=self.vp, registry=self.registry)
        selected = [{"doc_id": doc_id, "version": 1}]
        queries = [
            "what is this document talking about give a summary",
            "What is this document talking about? Give a summary.",
            "what is this document talking about give a sumamry",
        ]
        for query in queries:
            with self.subTest(query=query):
                response = chat.generate_response(self.sid, query, user_id=self.uid, selected_documents=selected)
                context = response["context_used"]
                self.assertEqual(context["orchestration_plan"]["intent"], "SUMMARIZATION")
                self.assertIn("from 15 days to 10 days", response["answer"])
                self.assertTrue(any(source.get("clause_id") == "1" for source in response["sources"]))

        self.assertEqual(embedder.query_calls, 0)
        self.assertFalse(classify_rag_query("What does this document say about exclusions?", selected)["is_broad_overview"])
        with patch.object(llm, "predict", side_effect=RuntimeError("model unavailable")):
            response = chat.generate_response(self.sid, queries[0], user_id=self.uid, selected_documents=selected)
        self.assertIn("from 15 days to 10 days", response["answer"])

    def test_hybrid_planner_deterministic_without_unnecessary_llm(self):
        planner = HybridQueryPlanner()
        llm = CountingMockLLM()
        single = [{"doc_id": "DOC_HEALTH", "version": 1, "doc_type": "policy", "filename": "Health Policy A"}]
        multi = [
            {"doc_id": "DOC_HEALTH", "version": 1, "doc_type": "policy", "filename": "Health Policy A"},
            {"doc_id": "DOC_MOTOR", "version": 1, "doc_type": "policy", "filename": "Motor Policy B"},
        ]

        cases = [
            ("What is the waiting period for pre-existing diseases?", single, "FACTUAL", "DIRECT_ANSWER", False),
            ("Explain why cosmetic surgery may still be covered after an accident.", single, "EXPLANATORY", "EXPLANATION", False),
            ("How do I file a claim and what steps are required?", single, "PROCEDURAL", "STEP_BY_STEP", False),
            ("Under what conditions are cosmetic surgery procedures excluded?", single, "CONDITIONAL", "CONDITIONAL_BREAKDOWN", False),
            ("Summarize the main provisions in this policy.", single, "SUMMARIZATION", "KEY_POINTS", False),
            ("What is the waiting period? And what are the exclusions?", single, "MULTI_PART", "MULTI_SECTION", False),
            ("Compare claim settlement deadlines across these policies.", multi, "COMPARATIVE", "COMPARISON_TABLE", False),
            ("Consolidate claim settlement obligations across all selected documents.", multi, "CROSS_DOCUMENT_SYNTHESIS", "CROSS_DOCUMENT_SYNTHESIS", False),
            ("Explain", single, "AMBIGUOUS", "CLARIFICATION", False),
        ]
        for query, docs, exp_intent, exp_type, exp_llm in cases:
            q_info = classify_rag_query(query, resolved_selected_docs=docs)
            plan = planner.plan(query, scoped_docs=docs, query_info=q_info, llm_client=llm, allow_llm=True)
            self.assertEqual(plan["intent"], exp_intent, f"Failed intent for {query}")
            self.assertEqual(plan["answer_type"], exp_type, f"Failed type for {query}")
            self.assertEqual(plan["planner_used_llm"], exp_llm, f"Unexpected LLM call for {query}")

        self.assertEqual(llm.calls, 0, "Deterministic queries must trigger 0 LLM planning calls")

        # Ambiguous non-trivial phrasing drops below 0.65 -> triggers selective LLM fallback once
        ambig_plan = planner.plan(
            "Tell me about coverage scope and general policyholder obligations.",
            scoped_docs=multi,
            query_info={},
            llm_client=llm,
            allow_llm=True,
        )
        self.assertTrue(ambig_plan["planner_used_llm"])
        self.assertEqual(llm.calls, 1)

    def test_routing_separates_mode_a_multi_doc_from_mode_b(self):
        two_policies = [
            {"doc_id": "DOC_HEALTH", "version": 1, "doc_type": "policy", "filename": "Health Policy A"},
            {"doc_id": "DOC_MOTOR", "version": 1, "doc_type": "policy", "filename": "Motor Policy B"},
        ]
        three_policies = two_policies + [
            {"doc_id": "DOC_TRAVEL", "version": 1, "doc_type": "policy", "filename": "Travel Policy C"},
        ]

        q_qa = classify_rag_query("What is the claim settlement deadline across these policies?", two_policies)
        self.assertEqual(q_qa["mode"], "mode_a_multi_doc")

        q_proc = classify_rag_query("How do I submit a claim?", two_policies)
        self.assertEqual(q_proc["mode"], "mode_a_multi_doc")

        q_comp = classify_rag_query("Compare the claim settlement requirements between these documents.", two_policies)
        self.assertEqual(q_comp["mode"], "mode_b_inter_doc")

        q_3comp = classify_rag_query("Compare claim settlement deadlines across all three policies.", three_policies)
        self.assertEqual(q_3comp["mode"], "mode_a_multi_doc")

    def test_consolidation_dedups_identical_and_flags_numerical_conflicts(self):
        scoped = [
            {"doc_id": "DOC_HEALTH", "version": 1, "filename": "Health Policy A", "doc_type": "policy"},
            {"doc_id": "DOC_MOTOR", "version": 1, "filename": "Motor Policy B", "doc_type": "policy"},
            {"doc_id": "DOC_TRAVEL", "version": 1, "filename": "Travel Policy C", "doc_type": "policy"},
        ]
        ctx = [
            {
                "id": "H.2",
                "doc_id": "DOC_HEALTH",
                "source_doc": "Health Policy A",
                "version": 1,
                "section": "Claim Settlement",
                "text": "The insurer shall settle all approved claims within 30 days of complete documents.",
                "_retrieval_score": 0.9,
            },
            {
                "id": "M.1",
                "doc_id": "DOC_MOTOR",
                "source_doc": "Motor Policy B",
                "version": 1,
                "section": "Claim Settlement",
                "text": "The insurer shall settle all approved claims within 15 days of complete documents.",
                "_retrieval_score": 0.88,
            },
        ]
        cons = consolidate_scoped_evidence(ctx, scoped, "What is the claim settlement deadline?")
        # 2 items must NOT be merged because 30 days != 15 days
        self.assertEqual(len(cons["evidence_items"]), 2)
        # Must flag conflict between 30 days and 15 days
        self.assertGreaterEqual(len(cons["conflicts"]), 1)
        self.assertEqual(cons["conflicts"][0]["conflict_type"], "numerical_difference")
        # Must report DOC_TRAVEL had no relevant retrieved clauses
        self.assertEqual([d["doc_id"] for d in cons["docs_without_evidence"]], ["DOC_TRAVEL"])

    def test_single_and_multi_doc_evaluation_and_latency_scaling(self):
        llm = CountingMockLLM()
        embedder = CountingEmbedder()
        chat = ChatService(llm, self.session_store, embedder, version_pipeline=self.vp, registry=self.registry)

        eval_cases = [
            {
                "name": "single_factual",
                "docs": [{"doc_id": "DOC_HEALTH", "version": 1}],
                "query": "What is the waiting period for pre-existing diseases?",
                "exp_mode": "mode_a_single_doc",
                "exp_intent": "FACTUAL",
                "exp_terms": ["36 months", "H.1"],
            },
            {
                "name": "single_procedural",
                "docs": [{"doc_id": "DOC_HEALTH", "version": 1}],
                "query": "What are the steps to file a hospitalisation claim?",
                "exp_mode": "mode_a_single_doc",
                "exp_intent": "PROCEDURAL",
                "exp_terms": ["48 hours", "15 days", "H.3"],
            },
            {
                "name": "single_conditional",
                "docs": [{"doc_id": "DOC_HEALTH", "version": 1}],
                "query": "Under what conditions is cosmetic surgery excluded?",
                "exp_mode": "mode_a_single_doc",
                "exp_intent": "CONDITIONAL",
                "exp_terms": ["H.4", "cosmetic"],
            },
            {
                "name": "single_multipart",
                "docs": [{"doc_id": "DOC_HEALTH", "version": 1}],
                "query": "What is the waiting period for pre-existing diseases? And what is the claim settlement deadline?",
                "exp_mode": "mode_a_single_doc",
                "exp_intent": "MULTI_PART",
                "exp_terms": ["36 months", "30 days"],
            },
            {
                "name": "multi_contradictory_2docs",
                "docs": [{"doc_id": "DOC_HEALTH", "version": 1}, {"doc_id": "DOC_MOTOR", "version": 1}],
                "query": "What are the claim settlement deadlines across these policies?",
                "exp_mode": "mode_a_multi_doc",
                "exp_intent": "FACTUAL",
                "exp_terms": ["30 days", "15 days"],
                "expect_conflicts": True,
            },
            {
                "name": "multi_synthesis_3docs",
                "docs": [
                    {"doc_id": "DOC_HEALTH", "version": 1},
                    {"doc_id": "DOC_MOTOR", "version": 1},
                    {"doc_id": "DOC_TRAVEL", "version": 1},
                ],
                "query": "Consolidate claim settlement deadlines across all selected documents.",
                "exp_mode": "mode_a_multi_doc",
                "exp_intent": "CROSS_DOCUMENT_SYNTHESIS",
                "exp_terms": ["30 days", "15 days", "21 days"],
                "expect_conflicts": True,
            },
            {
                "name": "multi_single_relevant_doc",
                "docs": [
                    {"doc_id": "DOC_HEALTH", "version": 1},
                    {"doc_id": "DOC_MOTOR", "version": 1},
                    {"doc_id": "DOC_TRAVEL", "version": 1},
                ],
                "query": "What is the coverage limit for emergency medical evacuation?",
                "exp_mode": "mode_a_multi_doc",
                "exp_terms": ["USD 100,000", "T.2"],
                "expect_scope_note": True,
            },
            {
                "name": "insufficient_evidence_abstain",
                "docs": [
                    {"doc_id": "DOC_HEALTH", "version": 1},
                    {"doc_id": "DOC_MOTOR", "version": 1},
                ],
                "query": "What is the cryptocurrency cold-wallet insurance cap?",
                "exp_mode": "mode_a_multi_doc",
                "expect_abstain": True,
            },
        ]

        benchmark_rows = []
        for tc in eval_cases:
            llm_before = llm.calls
            emb_before = embedder.query_calls
            resp = chat.generate_response(
                self.sid,
                tc["query"],
                [],
                user_id=self.uid,
                selected_documents=tc["docs"],
            )
            self.assertEqual(resp["status"], "success", f"Case {tc['name']} failed")
            ctx = resp["context_used"]
            self.assertEqual(ctx["mode"], tc["exp_mode"], f"Case {tc['name']} wrong mode")

            if tc.get("expect_abstain"):
                self.assertTrue(ctx.get("abstained"), f"Case {tc['name']} should abstain")
                self.assertEqual(llm.calls - llm_before, 0)
                continue

            self.assertFalse(
                ctx.get("abstained") or ctx.get("clarification_requested"),
                f"Case {tc['name']} unexpectedly abstained/clarified: answer={resp.get('answer')} ctx={ctx}",
            )
            plan = ctx["orchestration_plan"]
            metrics = ctx["orchestration_metrics"]
            sa = ctx["structured_answer"]
            self.assertEqual(llm.calls - llm_before, 1, f"Case {tc['name']} must use exactly 1 LLM call")
            self.assertLessEqual(metrics["retrieval_ops"], 2)
            self.assertEqual(emb_before, embedder.query_calls, "No vector store attached in this unit fixture")
            if "exp_intent" in tc:
                self.assertEqual(plan["intent"], tc["exp_intent"], f"Case {tc['name']} wrong intent")
            for term in tc.get("exp_terms", []):
                self.assertIn(term.casefold(), resp["answer"].casefold(), f"Case {tc['name']} missing {term}")
            if tc.get("expect_conflicts"):
                self.assertGreaterEqual(len(sa["conflicts"]), 1, f"Case {tc['name']} expected conflicts")
            if tc.get("expect_scope_note"):
                self.assertTrue(sa["document_scope_summary"]["docs_without_evidence"])
                self.assertIn("no relevant clauses", resp["answer"].casefold())
            self.assertTrue(sa.get("sections"), f"Case {tc['name']} missing structured sections")

            benchmark_rows.append({
                "case": tc["name"],
                "num_docs": len(tc["docs"]),
                "llm_calls": metrics["llm_calls"],
                "retrieval_ops": metrics["retrieval_ops"],
                "total_ms": metrics["total_ms"],
                "planner_ms": metrics["planner_ms"],
                "retrieval_ms": metrics["retrieval_ms"],
                "generation_ms": metrics["generation_ms"],
                "context_chars": metrics["context_chars"],
            })

        # Multi-doc scaling benchmark (1 -> 2 -> 3 -> 4 docs): must ALWAYS remain 1 LLM call
        scaling_rows = []
        all_four = [
            {"doc_id": "DOC_HEALTH", "version": 1},
            {"doc_id": "DOC_MOTOR", "version": 1},
            {"doc_id": "DOC_TRAVEL", "version": 1},
            {"doc_id": "DOC_REG", "version": 1},
        ]
        for n in (1, 2, 3, 4):
            resp = chat.generate_response(
                self.sid,
                "What are the claim settlement deadlines?",
                [],
                user_id=self.uid,
                selected_documents=all_four[:n],
            )
            m = resp["context_used"]["orchestration_metrics"]
            self.assertEqual(m["llm_calls"], 1, f"Scaling with {n} docs must remain 1 LLM call")
            scaling_rows.append({"docs": n, **m})

        print("\nMODE A ORCHESTRATION EVAL SUMMARY:", json.dumps(benchmark_rows, indent=2))
        print("MODE A SCALING (1->4 DOCS):", json.dumps(scaling_rows, indent=2))

    def test_single_embedding_invariant_and_neo4j_skip(self):
        uid_ref = self.uid

        class FakeVecDoc:
            def __init__(self, cid, did, vnum, text):
                self.page_content = text
                self.metadata = {"id": cid, "doc_id": did, "version_num": vnum, "user_id": uid_ref}

        class FakeVectorStore:
            def similarity_search_with_score_by_vector(self, vec, k=4, filter=None, fetch_k=20):
                # Force adaptive expansion on multi-part queries if desired, or return normal doc hit
                did = (filter or {}).get("doc_id")
                vnum = (filter or {}).get("version_num", 1)
                d = FakeVecDoc("H.1", did or "DOC_HEALTH", vnum, "Pre-existing diseases are covered after 36 months.")
                d.metadata["user_id"] = uid_ref
                return [(d, 0.25)]

        llm = CountingMockLLM()
        embedder = CountingEmbedder()
        sess_vs = "sess_vs_invariant"
        chat = ChatService(llm, self.session_store, embedder, version_pipeline=self.vp, registry=self.registry)
        prev_vs = self.session_store.vector_store
        self.session_store.vector_store = FakeVectorStore()

        try:
            with patch.object(chat, "_get_graph_context", wraps=chat._get_graph_context) as graph_spy:
                resp = chat.generate_response(
                    sess_vs,
                    "What is the waiting period for pre-existing diseases? And what are the exclusions for experimental cosmetic procedures and unlicensed driving?",
                    [],
                    user_id=self.uid,
                    selected_documents=[{"doc_id": "DOC_HEALTH", "version": 1}, {"doc_id": "DOC_MOTOR", "version": 1}],
                )
                self.assertEqual(resp["status"], "success")
                m = resp["context_used"]["orchestration_metrics"]
                self.assertEqual(embedder.query_calls, 1, "Embedder must be called at most once per turn")
                self.assertEqual(m["embedding_calls"], 1)
                self.assertEqual(graph_spy.call_count, 0, "Non-regulatory multi-doc QA should skip Neo4j graph query")
        finally:
            self.session_store.vector_store = prev_vs

    def test_planner_fallback_preserves_mode_a_execution(self):
        llm = CountingMockLLM()
        chat = ChatService(llm, self.session_store, CountingEmbedder(), version_pipeline=self.vp, registry=self.registry)
        with patch.object(chat._mode_a_planner, "plan", side_effect=RuntimeError("simulated planner failure")):
            resp = chat.generate_response(
                self.sid,
                "What is the waiting period for pre-existing diseases?",
                [],
                user_id=self.uid,
                selected_documents=[{"doc_id": "DOC_HEALTH", "version": 1}],
            )
        self.assertEqual(resp["status"], "success")
        self.assertIn("36 months", resp["answer"])
        self.assertEqual(llm.calls, 1)

    def test_evidence_classification_single_doc_scenarios(self):
        ev_user, _, _ = self.auth.signup("ev_single_u", "ev_single@sentra.ai", "EvPass123!")
        ev_uid = ev_user["user_id"]

        # Policy with 1 direct claim acknowledgement clause, 1 related grievance response clause,
        # 5 completely unrelated clauses (garages, add-ons, total loss, premium receipts, baggage),
        # plus 2 genuinely contradictory intra-document settlement clauses.
        clauses = [
            _clause("1.6", "Claim acknowledgement: The insurer shall acknowledge receipt of every submitted claim within 2 working days.", "Claim Acknowledgement"),
            _clause("1.7", "Grievance response: Customer complaints and grievances shall be resolved within 15 days of receipt.", "Grievance Redressal"),
            _clause("2.1", "Claim settlement: The insurer shall settle all approved cashless hospitalisation claims within 15 days of final bills.", "Settlement"),
            _clause("2.4", "Network garages: Cashless motor repairs are available only at empaneled network garages across listed cities.", "Garages"),
            _clause("3.1", "Optional add-ons: Zero depreciation add-on cover waives standard deduction on rubber and plastic parts.", "Add-ons"),
            _clause("4.2", "Constructive total loss: A vehicle is treated as a total loss when repair costs exceed 75 percent of insured declared value.", "Total Loss"),
            _clause("5.1", "Premium receipts: Electronic premium receipts and tax certificates are issued within 24 hours of payment confirmation.", "Billing"),
            _clause("6.3", "Baggage delay: Overseas checked-in baggage delay exceeding 12 hours is reimbursed up to USD 500.", "Baggage"),
            _clause("7.2", "Revised claim settlement: The insurer shall settle all approved cashless hospitalisation claims within 30 days of final bills.", "Settlement"),
        ]
        self.vp.process_version_upload(
            user_id=ev_uid,
            raw_clauses=clauses,
            filename="Single_Evidence_Policy.txt",
            full_text="\n".join(c["text"] for c in clauses),
            doc_type="policy",
            explicit_doc_id="DOC_EV_SINGLE",
        )
        llm = CountingMockLLM()
        chat = ChatService(llm, self.session_store, CountingEmbedder(), version_pipeline=self.vp, registry=self.registry)

        # 1. One direct clause + one related deadline clause among many irrelevant clauses
        resp_ack = chat.generate_response(
            "sess_ev_single",
            "What is the claim acknowledgement deadline?",
            [],
            user_id=ev_uid,
            selected_documents=[{"doc_id": "DOC_EV_SINGLE", "version": 1}],
        )
        self.assertEqual(resp_ack["status"], "success")
        sa_ack = resp_ack["context_used"]["structured_answer"]
        sup_ids = [str(e["clause_id"]) for e in sa_ack["supporting_evidence"]]
        rel_ids = [str(e["clause_id"]) for e in sa_ack["related_evidence"]]

        self.assertIn("1.6", sup_ids)
        # Unrelated clauses (garages, add-ons, total loss, premium receipts, baggage) must NEVER enter supporting_evidence
        for bad_id in ("2.4", "3.1", "4.2", "5.1", "6.3"):
            self.assertNotIn(bad_id, sup_ids, f"Irrelevant clause {bad_id} leaked into supporting_evidence")
            self.assertNotIn(bad_id, rel_ids, f"Irrelevant clause {bad_id} leaked into related_evidence")
        # Related grievance deadline (15 days) must NOT be flagged as contradicting claim acknowledgement (2 days)
        self.assertEqual(sa_ack["conflicts"], [])
        if "1.7" in rel_ids:
            self.assertNotIn("1.7", sup_ids)
        self.assertEqual(sa_ack["supporting_evidence"][0]["classification"], "DIRECT_SUPPORT")

        # 2. Genuinely contradictory intra-document clauses on the same settlement process
        resp_conflict = chat.generate_response(
            "sess_ev_single",
            "What is the claim settlement timeline for hospitalisation claims?",
            [],
            user_id=ev_uid,
            selected_documents=[{"doc_id": "DOC_EV_SINGLE", "version": 1}],
        )
        self.assertEqual(resp_conflict["status"], "success")
        sa_conf = resp_conflict["context_used"]["structured_answer"]
        self.assertGreaterEqual(len(sa_conf["conflicts"]), 1)
        self.assertEqual(sa_conf["conflicts"][0]["conflict_scope"], "intra_document")
        conf_sup_ids = {str(e["clause_id"]): e["classification"] for e in sa_conf["supporting_evidence"]}
        self.assertEqual(conf_sup_ids.get("2.1"), "CONTRADICTORY")
        self.assertEqual(conf_sup_ids.get("7.2"), "CONTRADICTORY")

    def test_evidence_classification_multi_doc_scenarios(self):
        ev_user, _, _ = self.auth.signup("ev_multi_u", "ev_multi@sentra.ai", "EvMulti123!")
        ev_uid = ev_user["user_id"]

        multi_fixtures = [
            (
                "M_ACK_MOTOR",
                "Motor Policy V1",
                [
                    _clause("M.1", "Claim acknowledgement: The insurer shall acknowledge all motor claim intimations within 2 working days.", "Claim Acknowledgement"),
                    _clause("M.2", "Network garages: Repairs are covered at authorized garages.", "Garages"),
                    _clause("M.3", "Emergency dental treatment following a covered accident is covered up to USD 1,000.", "Dental Cover"),
                    _clause("M.4", "Grace period for annual renewal premium payment is 30 days from due date.", "Renewal"),
                ],
            ),
            (
                "M_ACK_HEALTH",
                "Health Policy V1",
                [
                    _clause("H.1", "Claim acknowledgement: The insurer shall acknowledge hospitalisation claim filings within 5 working days.", "Claim Acknowledgement"),
                    _clause("H.2", "Grievance response: Policyholder complaints shall be resolved within 15 days.", "Grievance"),
                    _clause("H.3", "Emergency dental treatment following an accident is strictly excluded from coverage.", "Dental Exclusion"),
                    _clause("H.4", "Grace period for annual renewal premium payment is 30 days from due date.", "Renewal"),
                ],
            ),
            (
                "M_ACK_TRAVEL",
                "Travel Policy V1",
                [
                    _clause("T.1", "Baggage delay exceeding 12 hours abroad is reimbursed up to USD 500.", "Baggage"),
                    _clause("T.2", "Emergency dental care is provided up to USD 500 abroad.", "Dental Cover"),
                    _clause("T.3", "Zero depreciation add-on is not applicable to travel plans.", "Add-ons"),
                ],
            ),
            (
                "M_ACK_PA",
                "PA Policy V1",
                [
                    _clause("P.1", "Claim acknowledgement: All personal accident claim intimations are acknowledged within 2 working days.", "Claim Acknowledgement"),
                ],
            ),
        ]
        for did, fname, clist in multi_fixtures:
            self.vp.process_version_upload(
                user_id=ev_uid,
                raw_clauses=clist,
                filename=fname,
                full_text="\n".join(c["text"] for c in clist),
                doc_type="policy",
                explicit_doc_id=did,
            )

        llm = CountingMockLLM()
        chat = ChatService(llm, self.session_store, CountingEmbedder(), version_pipeline=self.vp, registry=self.registry)

        # 1. Mixed relevance + different quantities + similar-process distinction across 3 docs:
        # Motor (2 working days), Health (5 working days + grievance 15 days), Travel (only irrelevant baggage/add-on)
        resp = chat.generate_response(
            "sess_ev_multi",
            "What are the claim acknowledgement deadlines across these documents?",
            [],
            user_id=ev_uid,
            selected_documents=[
                {"doc_id": "M_ACK_MOTOR", "version": 1},
                {"doc_id": "M_ACK_HEALTH", "version": 1},
                {"doc_id": "M_ACK_TRAVEL", "version": 1},
            ],
        )
        self.assertEqual(resp["status"], "success")
        sa = resp["context_used"]["structured_answer"]
        self.assertEqual(resp["context_used"]["orchestration_metrics"]["llm_calls"], 1)

        # Travel has no claim acknowledgement clause -> must be reported in docs_without_evidence
        without_ids = [d["doc_id"] for d in sa["document_scope_summary"]["docs_without_evidence"]]
        self.assertEqual(without_ids, ["M_ACK_TRAVEL"])
        # Motor (2 working days) vs Health (5 working days) -> numerical difference detected
        self.assertTrue(
            any(c["conflict_type"] == "numerical_difference" and {c["doc_id_a"], c["doc_id_b"]} == {"M_ACK_MOTOR", "M_ACK_HEALTH"} for c in sa["conflicts"])
        )
        # Travel baggage/add-on clauses must NOT appear in supporting_evidence
        sup_docs_clauses = {(e["doc_id"], str(e["clause_id"])) for e in sa["supporting_evidence"]}
        self.assertIn(("M_ACK_MOTOR", "M.1"), sup_docs_clauses)
        self.assertIn(("M_ACK_HEALTH", "H.1"), sup_docs_clauses)
        self.assertNotIn(("M_ACK_TRAVEL", "T.1"), sup_docs_clauses)
        # Health grievance clause H.2 (15 days) must NOT be falsely flagged against acknowledgement 2/5 days
        self.assertFalse(any("H.2" in (c["clause_a"], c["clause_b"]) for c in sa["conflicts"]))

        # 2. Identical provisions across documents -> grouped with provenance (corroborated_by)
        resp_same = chat.generate_response(
            "sess_ev_multi",
            "What is the grace period for annual renewal premium payment?",
            [],
            user_id=ev_uid,
            selected_documents=[
                {"doc_id": "M_ACK_MOTOR", "version": 1},
                {"doc_id": "M_ACK_HEALTH", "version": 1},
            ],
        )
        sa_same = resp_same["context_used"]["structured_answer"]
        self.assertEqual(sa_same["conflicts"], [])
        self.assertTrue(any(e.get("corroborated_by") for e in sa_same["supporting_evidence"]))

        # 3. Different obligation polarities across documents (dental covered vs strictly excluded)
        resp_pol = chat.generate_response(
            "sess_ev_multi",
            "What do these documents say about emergency dental treatment after an accident?",
            [],
            user_id=ev_uid,
            selected_documents=[
                {"doc_id": "M_ACK_MOTOR", "version": 1},
                {"doc_id": "M_ACK_HEALTH", "version": 1},
            ],
        )
        sa_pol = resp_pol["context_used"]["structured_answer"]
        self.assertTrue(any(c["conflict_type"] == "obligation_polarity_conflict" for c in sa_pol["conflicts"]))

        # 4. Relevant evidence in every selected document
        resp_all = chat.generate_response(
            "sess_ev_multi",
            "What are the claim acknowledgement deadlines across these policies?",
            [],
            user_id=ev_uid,
            selected_documents=[
                {"doc_id": "M_ACK_MOTOR", "version": 1},
                {"doc_id": "M_ACK_HEALTH", "version": 1},
                {"doc_id": "M_ACK_PA", "version": 1},
            ],
        )
        sa_all = resp_all["context_used"]["structured_answer"]
        self.assertEqual(sa_all["document_scope_summary"]["docs_without_evidence"], [])
        self.assertEqual({d["doc_id"] for d in sa_all["document_scope_summary"]["docs_with_evidence"]}, {"M_ACK_MOTOR", "M_ACK_HEALTH", "M_ACK_PA"})

        # 5. Measure display evidence precision & classification latency
        print("EVIDENCE QUALITY METRICS:", json.dumps({
            "ack_3docs": sa["evidence_summary"],
            "grace_corrob": sa_same["evidence_summary"],
            "polarity_conflict": sa_pol["evidence_summary"],
        }, indent=2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
