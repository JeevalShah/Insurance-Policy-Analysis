"""Isolated unit tests for ReviewStore and /api/reviews endpoints."""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from services.review_store import ReviewStore


class TestReviewStore(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "test_reviews.db")
        self.store = ReviewStore(db_path=self.db_path)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_flag_idempotency_and_reflag_note_logging(self):
        item1, already1 = self.store.flag_item(
            user_id="user_1",
            graph_id="doc_a:v1",
            clause_id="4.2",
            title_summary="Clause 4.2 conflict",
            severity="HIGH",
            actor_name="",
            comment="Initial flag",
            fallback_actor="alice",
        )
        self.assertFalse(already1)
        self.assertEqual(item1["status"], "PENDING_REVIEW")
        self.assertEqual(item1["reviewer_name"], "alice")

        # Duplicate flag without comment returns existing idempotently
        item2, already2 = self.store.flag_item(
            user_id="user_1",
            graph_id="doc_a:v1",
            clause_id="4.2",
            fallback_actor="alice",
        )
        self.assertTrue(already2)
        self.assertEqual(item2["review_id"], item1["review_id"])

        # Duplicate flag WITH comment logs a re-flag event
        item3, already3 = self.store.flag_item(
            user_id="user_1",
            graph_id="doc_a:v1",
            clause_id="4.2",
            actor_name="   ",
            comment="Urgent legal check",
            fallback_actor="bob",
        )
        self.assertTrue(already3)
        self.assertEqual(item3["latest_comment"], "Urgent legal check")
        self.assertEqual(item3["reviewer_name"], "bob")

        history = self.store.get_history("user_1", item1["review_id"])
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["actor_name"], "alice")
        self.assertEqual(history[1]["actor_name"], "bob")
        self.assertIn("[Re-flagged] Urgent legal check", history[1]["comment"])

    def test_transition_rules_and_counts(self):
        item, _ = self.store.flag_item(
            user_id="user_1",
            graph_id="doc_b:v2",
            clause_id=None,
            title_summary="Doc B v2",
            fallback_actor="alice",
        )
        rid = item["review_id"]

        # NEEDS_LEGAL_EDIT requires non-empty comment
        with self.assertRaises(ValueError):
            self.store.update_status("user_1", rid, "NEEDS_LEGAL_EDIT", comment="   ")

        # DEFERRED requires non-empty comment
        with self.assertRaises(ValueError):
            self.store.update_status("user_1", rid, "DEFERRED", comment="")

        # APPROVE succeeds without comment
        approved = self.store.update_status("user_1", rid, "APPROVED", actor_name="", fallback_actor="alice")
        self.assertEqual(approved["status"], "APPROVED")

        # Reopening APPROVED requires comment
        with self.assertRaises(ValueError):
            self.store.update_status("user_1", rid, "PENDING_REVIEW", comment="")

        reopened = self.store.update_status(
            "user_1",
            rid,
            "PENDING_REVIEW",
            actor_name="legal_lead",
            comment="New circular arrived",
        )
        self.assertEqual(reopened["status"], "PENDING_REVIEW")

        counts = self.store.get_counts("user_1")
        self.assertEqual(counts["pending_count"], 1)
        self.assertEqual(counts["total_count"], 1)

        # User isolation check
        self.assertEqual(self.store.list_items("user_2"), [])


if __name__ == "__main__":
    unittest.main()
