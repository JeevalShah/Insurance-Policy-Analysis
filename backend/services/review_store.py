"""
review_store.py

Isolated SQLite store for the Sentra Engine Reviews / Sign-Off workflow.
Persists intentionally flagged document/version pairs and clauses in
backend/data/reviews.db with an append-only audit log.
"""

from contextlib import contextmanager
import os
import sqlite3
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple


VALID_STATUSES = {
    "PENDING_REVIEW",
    "APPROVED",
    "NEEDS_LEGAL_EDIT",
    "DEFERRED",
}

COMMENT_REQUIRED_STATUSES = {"NEEDS_LEGAL_EDIT", "DEFERRED"}


class ReviewStore:
    """Thread-safe, user-scoped SQLite store for review items and audit logs."""

    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            data_dir = os.path.join(base_dir, "data")
            os.makedirs(data_dir, exist_ok=True)
            self.db_path = os.path.join(data_dir, "reviews.db")
        else:
            self.db_path = db_path
            os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)

        self._init_db()

    @contextmanager
    def _connection(self):
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connection() as conn:
            with conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS review_items (
                        review_id TEXT PRIMARY KEY,
                        user_id TEXT NOT NULL,
                        graph_id TEXT NOT NULL,
                        clause_id TEXT DEFAULT NULL,
                        clause_id_key TEXT NOT NULL DEFAULT '',
                        title_summary TEXT NOT NULL DEFAULT '',
                        change_type TEXT NOT NULL DEFAULT 'FLAGGED',
                        severity TEXT NOT NULL DEFAULT 'MEDIUM',
                        status TEXT NOT NULL DEFAULT 'PENDING_REVIEW',
                        assigned_to TEXT DEFAULT '',
                        reviewer_name TEXT DEFAULT '',
                        latest_comment TEXT DEFAULT '',
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL,
                        UNIQUE(user_id, graph_id, clause_id_key)
                    )
                """)
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_review_items_user_status "
                    "ON review_items(user_id, status)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_review_items_user_graph "
                    "ON review_items(user_id, graph_id)"
                )

                conn.execute("""
                    CREATE TABLE IF NOT EXISTS review_audit_log (
                        event_id TEXT PRIMARY KEY,
                        review_id TEXT NOT NULL,
                        from_status TEXT DEFAULT NULL,
                        to_status TEXT NOT NULL,
                        actor_name TEXT NOT NULL,
                        comment TEXT DEFAULT '',
                        created_at REAL NOT NULL,
                        FOREIGN KEY (review_id) REFERENCES review_items(review_id) ON DELETE CASCADE
                    )
                """)
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_review_audit_review "
                    "ON review_audit_log(review_id, created_at)"
                )

    @staticmethod
    def _normalize_actor(actor_name: Optional[str], fallback_actor: Optional[str] = None) -> str:
        cleaned = (actor_name or "").strip()
        if cleaned:
            return cleaned
        fallback = (fallback_actor or "").strip()
        return fallback or "Reviewer"

    @staticmethod
    def _row_to_item(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "review_id": row["review_id"],
            "user_id": row["user_id"],
            "graph_id": row["graph_id"],
            "clause_id": row["clause_id"],
            "title_summary": row["title_summary"],
            "change_type": row["change_type"],
            "severity": row["severity"],
            "status": row["status"],
            "assigned_to": row["assigned_to"],
            "reviewer_name": row["reviewer_name"],
            "latest_comment": row["latest_comment"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "event_id": row["event_id"],
            "review_id": row["review_id"],
            "from_status": row["from_status"],
            "to_status": row["to_status"],
            "actor_name": row["actor_name"],
            "comment": row["comment"],
            "created_at": row["created_at"],
        }

    def flag_item(
        self,
        user_id: str,
        graph_id: str,
        clause_id: Optional[str] = None,
        title_summary: str = "",
        change_type: str = "FLAGGED",
        severity: str = "MEDIUM",
        assigned_to: str = "",
        actor_name: Optional[str] = None,
        comment: str = "",
        fallback_actor: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], bool]:
        """
        Flag a graph/version pair or specific clause for review.
        Idempotent on (user_id, graph_id, clause_id): if already flagged, returns
        the existing item and logs any non-empty re-flag note transactionally.
        Returns (item_dict, already_flagged).
        """
        clean_graph_id = (graph_id or "").strip()
        if not clean_graph_id:
            raise ValueError("graph_id is required")

        clean_clause_id = (clause_id or "").strip() or None
        clause_key = clean_clause_id or ""
        clean_comment = (comment or "").strip()
        actor = self._normalize_actor(actor_name, fallback_actor)
        now = time.time()

        with self._connection() as conn:
            with conn:
                existing = conn.execute(
                    """
                    SELECT * FROM review_items
                    WHERE user_id = ? AND graph_id = ? AND clause_id_key = ?
                    """,
                    (user_id, clean_graph_id, clause_key),
                ).fetchone()

                if existing is not None:
                    review_id = existing["review_id"]
                    current_status = existing["status"]
                    if clean_comment:
                        conn.execute(
                            """
                            UPDATE review_items
                            SET latest_comment = ?, reviewer_name = ?, updated_at = ?
                            WHERE review_id = ?
                            """,
                            (clean_comment, actor, now, review_id),
                        )
                        conn.execute(
                            """
                            INSERT INTO review_audit_log (
                                event_id, review_id, from_status, to_status,
                                actor_name, comment, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                f"evt_{uuid.uuid4().hex[:12]}",
                                review_id,
                                current_status,
                                current_status,
                                actor,
                                f"[Re-flagged] {clean_comment}",
                                now,
                            ),
                        )
                        existing = conn.execute(
                            "SELECT * FROM review_items WHERE review_id = ?",
                            (review_id,),
                        ).fetchone()
                    return self._row_to_item(existing), True

                review_id = f"rev_{uuid.uuid4().hex[:12]}"
                summary = (title_summary or "").strip() or (
                    f"Clause {clean_clause_id}" if clean_clause_id else f"Scan {clean_graph_id}"
                )
                clean_change_type = (change_type or "FLAGGED").strip().upper()
                clean_severity = (severity or "MEDIUM").strip().upper()

                conn.execute(
                    """
                    INSERT INTO review_items (
                        review_id, user_id, graph_id, clause_id, clause_id_key,
                        title_summary, change_type, severity, status,
                        assigned_to, reviewer_name, latest_comment,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PENDING_REVIEW', ?, ?, ?, ?, ?)
                    """,
                    (
                        review_id,
                        user_id,
                        clean_graph_id,
                        clean_clause_id,
                        clause_key,
                        summary,
                        clean_change_type,
                        clean_severity,
                        (assigned_to or "").strip(),
                        actor,
                        clean_comment,
                        now,
                        now,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO review_audit_log (
                        event_id, review_id, from_status, to_status,
                        actor_name, comment, created_at
                    ) VALUES (?, ?, NULL, 'PENDING_REVIEW', ?, ?, ?)
                    """,
                    (
                        f"evt_{uuid.uuid4().hex[:12]}",
                        review_id,
                        actor,
                        clean_comment or "Flagged for review",
                        now,
                    ),
                )
                created = conn.execute(
                    "SELECT * FROM review_items WHERE review_id = ?",
                    (review_id,),
                ).fetchone()
                return self._row_to_item(created), False

    def list_items(
        self,
        user_id: str,
        status: Optional[str] = None,
        graph_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query = "SELECT * FROM review_items WHERE user_id = ?"
        params: List[Any] = [user_id]

        if status:
            clean_status = status.strip().upper()
            if clean_status not in VALID_STATUSES:
                raise ValueError(f"Invalid status filter: {status}")
            query += " AND status = ?"
            params.append(clean_status)

        if graph_id:
            query += " AND graph_id = ?"
            params.append(graph_id.strip())

        query += " ORDER BY updated_at DESC, created_at DESC"

        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_item(r) for r in rows]

    def update_status(
        self,
        user_id: str,
        review_id: str,
        to_status: str,
        actor_name: Optional[str] = None,
        comment: str = "",
        fallback_actor: Optional[str] = None,
    ) -> Dict[str, Any]:
        clean_to_status = (to_status or "").strip().upper()
        if clean_to_status not in VALID_STATUSES:
            raise ValueError(
                f"Invalid status '{to_status}'. Must be one of: {', '.join(sorted(VALID_STATUSES))}"
            )

        clean_comment = (comment or "").strip()
        actor = self._normalize_actor(actor_name, fallback_actor)
        now = time.time()

        with self._connection() as conn:
            with conn:
                existing = conn.execute(
                    "SELECT * FROM review_items WHERE review_id = ? AND user_id = ?",
                    (review_id, user_id),
                ).fetchone()
                if existing is None:
                    raise LookupError(f"Review item '{review_id}' not found")

                from_status = existing["status"]
                needs_comment = (
                    clean_to_status in COMMENT_REQUIRED_STATUSES
                    or (from_status == "APPROVED" and clean_to_status != "APPROVED")
                )
                if needs_comment and not clean_comment:
                    raise ValueError(
                        f"A non-empty comment is required when transitioning from {from_status} to {clean_to_status}."
                    )

                latest_comment = clean_comment if clean_comment else existing["latest_comment"]
                conn.execute(
                    """
                    UPDATE review_items
                    SET status = ?, reviewer_name = ?, latest_comment = ?, updated_at = ?
                    WHERE review_id = ? AND user_id = ?
                    """,
                    (clean_to_status, actor, latest_comment, now, review_id, user_id),
                )
                conn.execute(
                    """
                    INSERT INTO review_audit_log (
                        event_id, review_id, from_status, to_status,
                        actor_name, comment, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"evt_{uuid.uuid4().hex[:12]}",
                        review_id,
                        from_status,
                        clean_to_status,
                        actor,
                        clean_comment,
                        now,
                    ),
                )
                updated = conn.execute(
                    "SELECT * FROM review_items WHERE review_id = ? AND user_id = ?",
                    (review_id, user_id),
                ).fetchone()
                return self._row_to_item(updated)

    def get_history(self, user_id: str, review_id: str) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            owner_check = conn.execute(
                "SELECT 1 FROM review_items WHERE review_id = ? AND user_id = ?",
                (review_id, user_id),
            ).fetchone()
            if owner_check is None:
                raise LookupError(f"Review item '{review_id}' not found")

            rows = conn.execute(
                """
                SELECT * FROM review_audit_log
                WHERE review_id = ?
                ORDER BY created_at ASC
                """,
                (review_id,),
            ).fetchall()
        return [self._row_to_event(r) for r in rows]

    def get_counts(self, user_id: str) -> Dict[str, Any]:
        counts = {status: 0 for status in VALID_STATUSES}
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT status, COUNT(*) AS cnt
                FROM review_items
                WHERE user_id = ?
                GROUP BY status
                """,
                (user_id,),
            ).fetchall()
        for row in rows:
            if row["status"] in counts:
                counts[row["status"]] = row["cnt"]

        pending_badge = counts["PENDING_REVIEW"] + counts["NEEDS_LEGAL_EDIT"]
        total = sum(counts.values())
        return {
            "pending_count": pending_badge,
            "total_count": total,
            "counts_by_status": counts,
        }


review_store = ReviewStore()
