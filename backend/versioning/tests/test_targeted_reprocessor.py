"""
test_targeted_reprocessor.py

Unit tests for targeted embedding generation, candidate retrieval,
and dependency re-evaluation.
"""

import json
import unittest
from unittest.mock import MagicMock
from types import SimpleNamespace

from backend.services.hybrid_retrieval import HybridCandidateRanker
from backend.versioning.version_manager import VersionManager
from backend.versioning.change_detector import ChangeDetector
from backend.versioning.targeted_reprocessor import TargetedReprocessor


class TestTargetedReprocessor(unittest.TestCase):

    def setUp(self):
        self.vm = VersionManager()
        self.detector = ChangeDetector()

        self.old_raw = [
            {"clause_id": "1.1", "text": "General scope and definitions."},
            {"clause_id": "2.1", "text": "Notice of claim must be filed within 30 days."},
            {"clause_id": "2.2", "text": "Settlement takes place under terms of Clause 2.1."},
        ]
        self.new_raw = [
            {"clause_id": "1.1", "text": "General scope and definitions."},
            {"clause_id": "2.1", "text": "Notice of claim must be filed within 15 days."},
            {"clause_id": "2.2", "text": "Settlement takes place under terms of Clause 2.1."},
            {"clause_id": "3.1", "text": "All claims require verification as per clause 2.1 and Clause 1.1."},
        ]

        self.v1 = self.vm.register_version("DOC_TARGET", self.old_raw, version_num=1)
        self.v2 = self.vm.register_version("DOC_TARGET", self.new_raw, version_num=2)
        self.detection = self.detector.detect_changes(self.v1, self.v2)

    def test_targeted_embedding_and_dependency_reprocessing(self):
        # Mock embedder to verify only affected clauses are embedded
        mock_embedder = MagicMock()
        mock_embedder.embed_query.return_value = [0.1] * 768

        reprocessor = TargetedReprocessor(embedder=mock_embedder, classifier=None, driver=None)

        reg_clauses = [
            {"clause_id": "REG_1", "text": "Insurers must provide clear notice of claim requirements within 15 days."},
            {"clause_id": "REG_2", "text": "Preamble and definitions statutory compliance."},
        ]

        report = reprocessor.reprocess_incremental_policy(
            manifest=self.detection.manifest,
            session_id="session_target",
            new_version=self.v2,
            old_version=self.v1,
            regulatory_clauses=reg_clauses,
            dry_run=False,
        )

        # In v2: 1.1 is unchanged, 2.2 is unchanged.
        # 2.1 is modified, 3.1 is added.
        # Total clauses in v2 = 4. Unchanged reused = 2. Affected embedded = 2.
        self.assertEqual(report.embeddings_reused, 2)
        self.assertEqual(report.embeddings_generated, 2)
        self.assertEqual(report.percentage_embeddings_saved, 50.0)

        # Mock embedder should have been called only 2 times (for 2.1 and 3.1), not 4 times!
        self.assertEqual(mock_embedder.embed_query.call_count, 2)

        # Dependency edge re-evaluation:
        # Clause 3.1 text references "clause 2.1" and "Clause 1.1" -> 2 dependency edges found
        self.assertTrue(report.dependency_edges_written >= 2)

    def test_hybrid_candidate_retrieval_keeps_lexical_match_beyond_weak_vector_hits(self):
        class WeakSemanticEmbedder:
            def generate_embeddings(self, clauses):
                self.clauses = clauses
                return SimpleNamespace(size=1), clauses

            def build_index(self, _vectors):
                return object()

            def embed_documents(self, texts):
                return [[0.0] for _ in texts]

            def secure_search(self, *, clauses, **_kwargs):
                return [
                    {
                        "clause_id": clause["clause_id"],
                        "stable_clause_id": clause["stable_clause_id"],
                        "text": clause["text"],
                        "distance": 3.9,
                    }
                    for clause in clauses[:8]
                ]

        raw_policy = [
            {"clause_id": str(index), "text": f"The insurer shall maintain routine business records number {index}."}
            for index in range(1, 26)
        ]
        raw_policy[-1] = {
            "clause_id": "25",
            "text": "For pre-existing disease claims, the waiting period shall not exceed 24 months from policy inception.",
        }
        policy_version = self.vm.register_version("POLICY-HYBRID", raw_policy, version_num=1)
        regulatory = [
            {
                "clause_id": f"REG-{index}",
                "doc_id": "REG-A",
                "text": "The insurer shall not impose a waiting period exceeding 24 months for pre-existing disease claims.",
            }
            for index in range(5)
        ]
        reprocessor = TargetedReprocessor(embedder=WeakSemanticEmbedder(), classifier=None, driver=None)

        pairs = reprocessor._select_candidate_pairs(regulatory, policy_version)

        self.assertGreater(len(regulatory) * len(policy_version.clauses), 100)
        self.assertTrue(any(policy.clause_id == "25" for _reg, policy in pairs))

    def test_policy_update_never_embeds_the_regulatory_baseline(self):
        embedder = MagicMock()
        embedder.embed_query.return_value = [1.0, 0.0]
        regs = [
            {"clause_id": str(i), "doc_id": "BASELINE", "text": f"Notice of claim must be filed within {i} days."}
            for i in range(101, 201)
        ]
        reprocessor = TargetedReprocessor(embedder=embedder)
        report = reprocessor.reprocess_incremental_policy(
            self.detection.manifest, "update", self.v2, self.v1, regs,
        )

        self.assertEqual(embedder.embed_query.call_count, 2)
        embedder.embed_documents.assert_not_called()
        embedder.generate_embeddings.assert_not_called()
        self.assertGreater(report.candidate_pairs_evaluated, 0)
        self.assertLessEqual(report.candidate_pairs_evaluated, 16)

    def test_regulatory_set_is_evaluated_independently_against_policies_b_c_and_d(self):
        regulatory = [{
            "clause_id": "R-CLAUSE-1",
            "doc_id": "REG-A",
            "text": "Claims must be acknowledged within 24 hours.",
        }]
        reprocessor = TargetedReprocessor(classifier=None, driver=None)

        for doc_id, text in (
            ("POLICY-B", "Claims must be acknowledged within 24 hours."),
            ("POLICY-C", "Claims must be acknowledged by a named claims officer."),
            ("POLICY-D", "Claims must be acknowledged through the online claims portal."),
        ):
            policy = self.vm.register_version(doc_id, [{"clause_id": "1", "text": text}], version_num=1)
            pairs = reprocessor._select_candidate_pairs(regulatory, policy)
            self.assertEqual(len(pairs), 1)
            self.assertEqual(pairs[0][1].doc_id, doc_id)

    def test_potential_coverage_gap_is_separate_from_not_related_pair_label(self):
        policy = self.vm.register_version(
            "POLICY-GAP",
            [{"clause_id": "1", "text": "The insurer must maintain a branch office register."}],
            version_num=1,
        )
        report = TargetedReprocessor(classifier=None, driver=None).evaluate_policy_against_baseline(
            policy,
            [{"clause_id": "R-1", "doc_id": "REG-A", "text": "Insurers must settle eligible hospital claims promptly."}],
            session_id="coverage-gap-test",
            dry_run=True,
        )

        self.assertEqual(report.details["potential_coverage_gaps"][0]["status"], "POTENTIAL_COVERAGE_GAP")
        self.assertIn("not proof", report.details["potential_coverage_gaps"][0]["reason"])

    def test_inter_version_manifest_still_finds_modified_and_added_clauses(self):
        self.assertEqual(self.detection.manifest.modified, ["2.1"])
        self.assertEqual(self.detection.manifest.added, ["3.1"])
        self.assertEqual(self.detection.manifest.unchanged, ["1.1", "2.2"])

    def test_regulatory_lookup_is_scoped_to_user_or_current_session(self):
        class Session:
            def __init__(self):
                self.query = ""
                self.parameters = {}

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def run(self, query, parameters):
                self.query = query
                self.parameters = parameters
                return []

        class Driver:
            def __init__(self):
                self.session_instance = Session()

            def session(self):
                return self.session_instance

        driver = Driver()
        reprocessor = TargetedReprocessor(driver=driver)

        reprocessor._fetch_active_regulatory_clauses("session-current")
        self.assertIn("r.session_id = $sid", driver.session_instance.query)
        self.assertEqual(driver.session_instance.parameters["sid"], "session-current")

        reprocessor._fetch_active_regulatory_clauses("ignored-session", user_id="user-current")
        self.assertIn("r.user_id = $uid", driver.session_instance.query)
        self.assertEqual(driver.session_instance.parameters["uid"], "user-current")

    def test_previously_connected_lookup_passes_session_id_and_doc_id(self):
        class Session:
            def __init__(self):
                self.query = ""
                self.parameters = {}

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def run(self, query, parameters):
                self.query = query
                self.parameters = parameters
                return [{"rid": "REG_1"}]

        class Driver:
            def __init__(self):
                self.session_instance = Session()

            def session(self):
                return self.session_instance

        driver = Driver()
        reprocessor = TargetedReprocessor(driver=driver)
        result = reprocessor._fetch_previously_connected_regulatory_ids(
            {"2.1"}, "session-current", user_id=None, doc_id="DOC_TARGET"
        )
        self.assertEqual(result, {"REG_1"})
        self.assertEqual(driver.session_instance.parameters["sid"], "session-current")
        self.assertEqual(driver.session_instance.parameters["doc_id"], "DOC_TARGET")

    def test_hybrid_ranker_combines_signals_respects_limit_and_isolates_doc_hits(self):
        clauses = [
            {
                "clause_id": "1",
                "doc_id": "DOC-A",
                "section": "Claims Settlement",
                "text": "The insurer shall settle routine claims promptly.",
            },
            {
                "clause_id": "1",
                "doc_id": "DOC-B",
                "section": "General",
                "text": "Unrelated office record retention clause.",
            },
            {
                "clause_id": "14(b)",
                "doc_id": "DOC-A",
                "section": "Claims Settlement",
                "text": "The insurer must refund 10 percent of the unearned premium within 15 days.",
            },
            {
                "clause_id": "15",
                "doc_id": "DOC-A",
                "section": "Claims Settlement",
                "text": "Partial refund processing applies to cancelled policies.",
            },
            {
                "clause_id": "16",
                "doc_id": "DOC-A",
                "section": "Claims Settlement",
                "text": "Additional insurer review takes up to 30 days.",
            },
        ]
        for idx in range(15):
            clauses.append({
                "clause_id": f"9.{idx}",
                "doc_id": "DOC-A",
                "section": "Other",
                "text": f"Administrative clause {idx} without matching terms.",
            })

        ranker = HybridCandidateRanker(clauses)
        ranked = ranker.rank(
            "As per Clause 14(b), the insurer must refund 10% within 15 days.",
            semantic_hits=[{"clause_id": "1", "doc_id": "DOC-A", "distance": 0.2}],
            limit=3,
            exhaustive=False,
            query_section="Claims Settlement",
        )

        self.assertEqual(len(ranked), 3)
        self.assertEqual(ranked[0]["clause_id"], "14(b)")
        self.assertTrue(ranked[0]["_retrieval_signals"]["explicit_reference"])
        self.assertGreater(ranked[0]["_retrieval_signals"]["context_features"], 0.0)
        # Semantic hit on DOC-A clause 1 must not leak semantic score onto DOC-B clause 1
        doc_a_c1 = next((r for r in ranked if r["doc_id"] == "DOC-A" and r["clause_id"] == "1"), None)
        doc_b_c1 = next((r for r in ranked if r["doc_id"] == "DOC-B" and r["clause_id"] == "1"), None)
        self.assertIsNotNone(doc_a_c1)
        self.assertGreater(doc_a_c1["_retrieval_signals"]["semantic"], 0.0)
        if doc_b_c1:
            self.assertEqual(doc_b_c1["_retrieval_signals"]["semantic"], 0.0)

    def test_classifier_receives_clause_context_and_fallback_never_auto_complies(self):
        captured_prompts = []

        class CapturingClassifier:
            model_name = "test-capturing"

            def predict(self, prompt, format=None):
                captured_prompts.append(prompt)
                return json.dumps({
                    "relationship": "CONFLICTS_WITH",
                    "reasoning": "Claimed conflict without textual incompatibility.",
                })

        policy = self.vm.register_version(
            "POLICY-CTX",
            [
                {"clause_id": "14(a)", "section": "Claims", "text": "The policyholder shall submit claim forms."},
                {"clause_id": "14(b)", "section": "Claims", "text": "Notice of claim applies as stated in Clause 14(a)."},
            ],
            version_num=1,
        )
        regs = [
            {"clause_id": "R-1", "doc_id": "REG-A", "section": "Claims", "text": "Insurers must register claims as per Clause R-2."},
            {"clause_id": "R-2", "doc_id": "REG-A", "section": "Claims", "text": "Claims registration requires policy number verification."},
        ]

        reprocessor = TargetedReprocessor(classifier=CapturingClassifier(), driver=None)
        report = reprocessor.evaluate_policy_against_baseline(
            policy, regs, session_id="ctx-test", dry_run=False
        )
        self.assertTrue(captured_prompts)
        self.assertTrue(any("14(a): The policyholder shall submit claim forms." in p for p in captured_prompts))
        self.assertTrue(any("R-2: Claims registration requires policy number verification." in p for p in captured_prompts))
        # Unsupported conflict is held and not written as an edge; gap recorded separately
        self.assertEqual(report.compliance_edges_written, 0)
        self.assertEqual(report.details["edges"], [])
        self.assertGreater(report.potential_conflicts_held, 0)
        self.assertTrue(any(g["status"] == "REVIEW_REQUIRED" for g in report.details["potential_coverage_gaps"]))

        # Deterministic fallback must never produce COMPLIES_WITH on shared vocabulary alone
        rel, _reason = reprocessor._deterministic_classify_pair(
            "Insurers shall process health claims within a reasonable time.",
            "The insurer processes health claims through its service desk.",
        )
        self.assertEqual(rel, "NOT_RELATED")


if __name__ == "__main__":
    unittest.main()
