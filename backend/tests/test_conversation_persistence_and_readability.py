"""
Focused regression tests for:
1. Conversation persistence (multi-turn, long RAG responses, / multi-doc & general RAG,
   tab/refresh restoration, multi-conversation independence, user isolation, DB migration, retry recovery).
2. Mode B accuracy refinements (provision roles, UNEVALUATED tracking, regulatory-to-policy coverage math).
3. Mode A / Mode C structured payloads (Mode C excluding metadata-only Preamble changes from MODIFIED) & frontend contract.
"""

import json
import os
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath("backend"))

from services.auth_service import AuthService
from services.chat_service import ChatService
from services.chat_transcript_store import ChatTranscriptStore
from services.rag_guardrails import (
    OUTCOME_NOT_APPLICABLE,
    OUTCOME_UNEVALUATED,
    build_cross_document_alignment,
    classify_provision_role,
)
from services.session_store import SessionStore
from services.user_document_registry import UserDocumentRegistry
from services.version_pipeline_service import VersionPipelineService
from tests.test_rag_quality_and_eval import EvalEmbedder, GroundedEvalLLM, _load_extraction_clauses


class TestConversationPersistenceAndReadability(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "transcripts.db")
        self.store = ChatTranscriptStore(db_path=self.db_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_legacy_db_migration_preserves_existing_conversations(self):
        legacy_db = os.path.join(self.temp_dir.name, "legacy.db")
        conn = sqlite3.connect(legacy_db)
        conn.execute("""
            CREATE TABLE chat_conversations (
                conversation_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT 'New conversation',
                doc_id TEXT NOT NULL,
                policy_version INTEGER NOT NULL,
                baseline_id TEXT,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE chat_messages (
                message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sources_json TEXT NOT NULL DEFAULT '[]',
                created_at REAL NOT NULL
            )
        """)
        conn.execute(
            "INSERT INTO chat_conversations VALUES ('conv_old', 'u1', 'Old Chat', 'DOC1', 1, NULL, 100.0, 100.0)"
        )
        conn.execute(
            "INSERT INTO chat_messages (conversation_id, user_id, role, content, sources_json, created_at) "
            "VALUES ('conv_old', 'u1', 'user', 'Hello legacy', '[]', 100.0)"
        )
        conn.commit()
        conn.close()

        migrated = ChatTranscriptStore(db_path=legacy_db)
        conv = migrated.get_conversation("u1", "conv_old")
        self.assertIsNotNone(conv)
        self.assertEqual(conv["title"], "Old Chat")
        self.assertEqual(conv["selected_documents"], [])
        self.assertEqual(len(conv["messages"]), 1)
        self.assertEqual(conv["messages"][0]["content"], "Hello legacy")
        self.assertEqual(conv["messages"][0]["metadata"], {})

    def test_conversation_lifecycle_long_rag_multi_conv_isolation_and_retry_recovery(self):
        # 1. General RAG conversation (no doc_id) + / multi-doc conversation
        c_gen = self.store.create_conversation(user_id="user_a", title="General chat")
        c_cmp = self.store.create_conversation(
            user_id="user_a",
            doc_id="DOC_A",
            policy_version=1,
            selected_documents=[
                {"doc_id": "DOC_A", "version": 1, "filename": "Master.docx", "doc_type": "regulatory"},
                {"doc_id": "DOC_B", "version": 1, "filename": "Health.docx", "doc_type": "policy"},
            ],
        )

        # 2. Persist multiple turns including very long RAG response (>20KB, no truncation)
        self.store.begin_turn("user_a", c_cmp["conversation_id"], "Compare Master and Health", history_limit=6)
        long_answer = "Detailed Clause Comparison:\n" + ("Clause 28 partial match evidence line. " * 600)
        meta_payload = {"mode": "mode_b_inter_doc", "evidence_strength": "STRONG", "comparison_coverage": {"matched_count": 1}}
        saved_ok = self.store.add_assistant_message(
            "user_a", c_cmp["conversation_id"], long_answer, sources=[{"policy_id": "Master :: Clause 28"}], metadata=meta_payload
        )
        self.assertTrue(saved_ok)

        # Simulate retry after transient LLM failure: user turn already stored -> retry_existing=True avoids duplicate user msg
        turn2 = self.store.begin_turn("user_a", c_cmp["conversation_id"], "Follow-up on Clause 29", history_limit=6, retry_existing=False)
        self.assertIsNotNone(turn2)
        turn2_retry = self.store.begin_turn("user_a", c_cmp["conversation_id"], "Follow-up on Clause 29", history_limit=6, retry_existing=True)
        self.assertIsNotNone(turn2_retry)
        self.store.add_assistant_message("user_a", c_cmp["conversation_id"], "Clause 29 answer.", metadata={"mode": "mode_b_inter_doc"})

        # 3. Verify complete history & ordering on reopen (simulates tab switch / page refresh)
        restored = self.store.get_conversation("user_a", c_cmp["conversation_id"])
        self.assertEqual([m["role"] for m in restored["messages"]], ["user", "assistant", "user", "assistant"])
        self.assertEqual(len(restored["messages"][1]["content"]), len(long_answer))
        self.assertEqual(restored["messages"][1]["metadata"]["evidence_strength"], "STRONG")
        self.assertEqual(len(restored["selected_documents"]), 2)

        # 4. Verify multiple conversations remain independent and ordered newest-first
        self.store.begin_turn("user_a", c_gen["conversation_id"], "General question", history_limit=6)
        self.store.add_assistant_message("user_a", c_gen["conversation_id"], "General answer", metadata={"mode": "general_compliance"})
        convs = self.store.list_conversations("user_a")
        self.assertEqual(len(convs), 2)
        self.assertEqual(convs[0]["conversation_id"], c_gen["conversation_id"])  # most recently updated
        self.assertEqual(convs[1]["conversation_id"], c_cmp["conversation_id"])

        # 5. User isolation & failed save detection
        self.assertIsNone(self.store.get_conversation("user_b", c_cmp["conversation_id"]))
        self.assertFalse(self.store.add_assistant_message("user_b", c_cmp["conversation_id"], "hijack"))
        self.assertFalse(self.store.add_assistant_message("user_a", "missing_conv_id", "orphan"))
        self.assertFalse(self.store.delete_conversation("user_b", c_cmp["conversation_id"]))

    def test_mode_b_provision_roles_unevaluated_and_mode_c_metadata_exclusion_and_frontend_contract(self):
        auth = AuthService(db_path=os.path.join(self.temp_dir.name, "auth.db"))
        registry = UserDocumentRegistry(db_path=os.path.join(self.temp_dir.name, "docs.db"))
        embedder = EvalEmbedder()
        llm = GroundedEvalLLM()
        session_store = SessionStore(embedder=embedder)
        pipeline = VersionPipelineService(
            embedder=embedder,
            classifier=None,
            versions_dir=os.path.join(self.temp_dir.name, "versions"),
            history_dir=os.path.join(self.temp_dir.name, "history"),
            registry=registry,
            session_store=session_store,
        )
        chat = ChatService(llm_client=llm, session_store=session_store, embedder=embedder, version_pipeline=pipeline, registry=registry)
        user_a, _, _ = auth.signup("persist_u", "persist@sentra.ai", "StrongPass123!")
        uid = user_a["user_id"]

        base_synth = "backend/data/source_documents/706e67aebdc6fa68c10d"
        c_reg, t_reg = _load_extraction_clauses(f"{base_synth}/b0fe7df9edf6b705ff9a8f58/v1_synthetic_master_insurance_regulations.docx.extraction.json")
        c_h1, t_h1 = _load_extraction_clauses(f"{base_synth}/23fecf2fea345c96857aff46/v1_pair_02_renumbering_v1.docx.extraction.json")
        c_h2, t_h2 = _load_extraction_clauses(f"{base_synth}/23fecf2fea345c96857aff46/v2_pair_02_renumbering_v2.docx.extraction.json")
        pipeline.process_version_upload(user_id=uid, raw_clauses=c_reg, filename="synthetic_master_insurance_regulations.docx", full_text=t_reg, doc_type="regulatory", explicit_doc_id="REG_SYNTH")
        pipeline.process_version_upload(user_id=uid, raw_clauses=c_h1, filename="pair_02_renumbering_v1.docx", full_text=t_h1, doc_type="policy", explicit_doc_id="HEALTH_02")
        pipeline.process_version_upload(user_id=uid, raw_clauses=c_h2, filename="pair_02_renumbering_v2.docx", full_text=t_h2, doc_type="policy", explicit_doc_id="HEALTH_02")

        # 1. Verify provision roles distinguish definitions, scope/preamble, mandatory vs permissive
        self.assertEqual(classify_provision_role({"id": "Preamble", "text": "Title"}), "structural_metadata")
        self.assertEqual(classify_provision_role({"id": "1", "text": "1. Short title and commencement"}), "scope_or_preamble")
        self.assertEqual(classify_provision_role({"id": "3", "text": "3. Definitions\nIn these Regulations, unless the context otherwise requires: ..."}), "definition")
        self.assertEqual(classify_provision_role({"id": "8", "text": "8. Grievance\nAn insurer shall acknowledge a grievance."}), "mandatory_operative")
        self.assertEqual(classify_provision_role({"id": "3.2", "text": "3.2 Survey\nThe insurer may appoint a licensed surveyor."}), "permissive_operative")

        # 2. Topic-scoped Mode B emits UNEVALUATED entries & reconciles applicable == evaluated + unevaluated
        align_topic = build_cross_document_alignment(
            [c_reg[8]],
            [],
            {"doc_id": "REG_SYNTH", "filename": "synthetic_master_insurance_regulations.docx", "doc_type": "regulatory"},
            {"doc_id": "HEALTH_02", "filename": "pair_02_renumbering_v1.docx", "doc_type": "policy"},
            all_clauses_a=c_reg,
            all_clauses_b=c_h1,
            is_broad_comparison=False,
        )
        cov = align_topic["coverage"]
        self.assertEqual(cov["applicable_clauses"], cov["evaluated_clauses"] + cov["unevaluated_applicable_clauses"])
        self.assertGreater(cov["unevaluated_applicable_clauses"], 0)
        self.assertTrue(any(r["outcome"] == OUTCOME_UNEVALUATED for r in align_topic["comparison_results"]))
        self.assertEqual(cov["overall_comparison_completeness"], "PARTIAL")

        # 3. Mode C: Renumbering v1 -> v2 excludes Preamble metadata change from MODIFIED count & returns version_report
        resp_c = chat.generate_response(
            session_id="s1",
            query="What changed between version 1 and version 2?",
            user_id=uid,
            selected_documents=[
                {"doc_id": "HEALTH_02", "version": 1, "role": "previous"},
                {"doc_id": "HEALTH_02", "version": 2, "role": "new"},
            ],
        )
        vr = resp_c["context_used"]["version_report"]
        self.assertEqual(vr["counts"]["modified"], 0)
        self.assertEqual(vr["counts"]["metadata_only"], 1)
        self.assertEqual(vr["counts"]["renumbered_unchanged"], 3)

        # 4. Mode A: Returns structured_answer with direct_answer & supporting_evidence
        resp_a = chat.generate_response(
            session_id="s1",
            query="What does this policy say about inpatient hospitalisation?",
            user_id=uid,
            selected_documents=[{"doc_id": "HEALTH_02", "version": 1}],
        )
        self.assertIn("structured_answer", resp_a["context_used"])
        self.assertTrue(resp_a["context_used"]["structured_answer"]["supporting_evidence"])

        # 5. Frontend persistence & structured rendering contract check
        with open("frontend/src/App.jsx", "r", encoding="utf-8") as f:
            app_jsx = f.read()
        self.assertIn("display: appMode === 'chat'", app_jsx)
        self.assertNotIn(":${sessionId", app_jsx)
        with open("frontend/src/components/ChatPanel.jsx", "r", encoding="utf-8") as f:
            panel_jsx = f.read()
        for sym in (
            "sentra_active_conversation_",
            "ModeAResponse",
            "ModeBResponse",
            "ModeCResponse",
            "MarkdownFallback",
            "retrySaveMessage",
            "Retry Send",
            "slashSelectedDocs",
        ):
            self.assertIn(sym, panel_jsx)


if __name__ == "__main__":
    unittest.main()
