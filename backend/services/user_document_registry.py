"""
user_document_registry.py

User-scoped document registry for the Sentra Engine.
Maintains reliable document identity, ownership, metadata, and version pointers
per authenticated user.
"""

from contextlib import contextmanager
import json
import logging
import os
import re
import sqlite3
import time
from typing import Optional, List, Dict, Any

from versioning.document_identity import (
    DocumentIdentity,
    DocumentType,
    resolve_document_identity,
    AmbiguousDocumentIdentityError,
)

logger = logging.getLogger(__name__)


class UserDocumentRegistry:
    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            data_dir = os.path.join(base_dir, "data")
            os.makedirs(data_dir, exist_ok=True)
            self.db_path = os.path.join(data_dir, "document_registry.db")
        else:
            self.db_path = db_path
            os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)

        self._init_db()

    @contextmanager
    def _connection(self):
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self):
        with self._connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS user_documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    doc_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT DEFAULT '',
                    metadata_json TEXT DEFAULT '{}',
                    current_version INTEGER NOT NULL DEFAULT 1,
                    content_fingerprint TEXT DEFAULT '',
                    family_id TEXT DEFAULT NULL,
                    parent_doc_id TEXT DEFAULT NULL,
                    is_amendment INTEGER DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    UNIQUE(user_id, doc_id)
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_user_docs_user ON user_documents(user_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_user_docs_filename ON user_documents(user_id, filename)")

            # Migrate columns if existing user_documents lacks them
            for col, col_def in [
                ("family_id", "TEXT DEFAULT NULL"),
                ("parent_doc_id", "TEXT DEFAULT NULL"),
                ("is_amendment", "INTEGER DEFAULT 0"),
                ("metadata_json", "TEXT DEFAULT '{}'"),
            ]:
                try:
                    conn.execute(f"ALTER TABLE user_documents ADD COLUMN {col} {col_def}")
                except sqlite3.OperationalError:
                    pass

            # Regulatory baselines table: tracks composite effective regulatory state
            conn.execute("""
                CREATE TABLE IF NOT EXISTS regulatory_baselines (
                    baseline_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    family_id TEXT NOT NULL,
                    baseline_name TEXT NOT NULL,
                    version_number INTEGER NOT NULL DEFAULT 1,
                    parent_doc_id TEXT NOT NULL,
                    parent_version INTEGER NOT NULL DEFAULT 1,
                    description TEXT DEFAULT '',
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_reg_base_user ON regulatory_baselines(user_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_reg_base_family ON regulatory_baselines(user_id, family_id)")

            # Regulatory baseline amendments junction table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS regulatory_baseline_amendments (
                    baseline_id TEXT NOT NULL,
                    amendment_doc_id TEXT NOT NULL,
                    amendment_version INTEGER NOT NULL,
                    PRIMARY KEY (baseline_id, amendment_doc_id)
                )
            """)

            # Version-pair graph snapshots table: tracks generated graph states
            conn.execute("""
                CREATE TABLE IF NOT EXISTS graph_snapshots (
                    graph_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    regulatory_baseline_id TEXT NOT NULL,
                    policy_doc_id TEXT NOT NULL,
                    policy_version_id INTEGER NOT NULL,
                    node_count INTEGER DEFAULT 0,
                    edge_count INTEGER DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'completed',
                    metrics TEXT DEFAULT '{}',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    UNIQUE(user_id, regulatory_baseline_id, policy_doc_id, policy_version_id)
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_graph_snaps_user ON graph_snapshots(user_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_graph_snaps_lookup ON graph_snapshots(user_id, regulatory_baseline_id, policy_doc_id, policy_version_id)")

            conn.commit()

    def register_document(
        self,
        user_id: str,
        doc_id: str,
        filename: str,
        doc_type: str = "policy",
        title: str = "",
        description: str = "",
        content_fingerprint: str = "",
        version_num: int = 1,
        family_id: Optional[str] = None,
        parent_doc_id: Optional[str] = None,
        is_amendment: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Registers a new document or updates existing document metadata under the given user."""
        now = time.time()
        title = title or filename or doc_id
        is_amend_int = 1 if is_amendment else 0
        with self._connection() as conn:
            conn.execute("""
                INSERT INTO user_documents (
                    user_id, doc_id, filename, doc_type, title, description,
                    current_version, content_fingerprint, family_id, parent_doc_id, is_amendment, metadata_json,
                    created_at, updated_at, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active')
                ON CONFLICT(user_id, doc_id) DO UPDATE SET
                    filename = excluded.filename,
                    doc_type = excluded.doc_type,
                    title = excluded.title,
                    description = excluded.description,
                    current_version = excluded.current_version,
                    content_fingerprint = excluded.content_fingerprint,
                    family_id = COALESCE(excluded.family_id, user_documents.family_id),
                    parent_doc_id = COALESCE(excluded.parent_doc_id, user_documents.parent_doc_id),
                    is_amendment = excluded.is_amendment,
                    metadata_json = CASE WHEN excluded.metadata_json = '{}' THEN user_documents.metadata_json ELSE excluded.metadata_json END,
                    updated_at = excluded.updated_at,
                    status = 'active'
            """, (
                user_id, doc_id, filename, doc_type, title, description,
                version_num, content_fingerprint, family_id, parent_doc_id, is_amend_int,
                json.dumps(metadata or {}, ensure_ascii=False),
                now, now
            ))
            conn.commit()

        return self.get_document(user_id, doc_id)

    def get_document(self, user_id: str, doc_id: str) -> Optional[Dict[str, Any]]:
        if not user_id or not doc_id:
            return None
        stem = os.path.splitext(doc_id)[0]
        with self._connection() as conn:
            cur = conn.execute("""
                SELECT user_id, doc_id, filename, doc_type, title, description,
                       current_version, content_fingerprint, family_id, parent_doc_id, is_amendment, metadata_json,
                       created_at, updated_at, status
                FROM user_documents
                WHERE user_id = ? AND (
                    doc_id = ?
                    OR lower(doc_id) = lower(?)
                    OR lower(filename) = lower(?)
                    OR lower(filename) = lower(? || '.docx')
                    OR lower(filename) = lower(? || '.pdf')
                    OR lower(doc_id) = lower(?)
                    OR lower(replace(replace(filename, '.docx', ''), '.pdf', '')) = lower(?)
                )
                ORDER BY CASE WHEN doc_id = ? THEN 0 ELSE 1 END, updated_at DESC
                LIMIT 1
            """, (user_id, doc_id, doc_id, doc_id, stem, stem, stem, stem, doc_id))
            row = cur.fetchone()
        if not row:
            return None
        result = dict(row)
        try:
            result["metadata"] = json.loads(result.get("metadata_json") or "{}")
        except (TypeError, ValueError):
            result["metadata"] = {}
        return result

    def get_document_by_filename(self, user_id: str, filename: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            cur = conn.execute("""
                SELECT user_id, doc_id, filename, doc_type, title, description,
                       current_version, content_fingerprint, family_id, parent_doc_id, is_amendment, metadata_json,
                       created_at, updated_at, status
                FROM user_documents
                WHERE user_id = ? AND lower(filename) = lower(?) AND status = 'active'
                ORDER BY updated_at DESC
                LIMIT 1
            """, (user_id, filename))
            row = cur.fetchone()
        if not row:
            return None
        result = dict(row)
        try:
            result["metadata"] = json.loads(result.get("metadata_json") or "{}")
        except (TypeError, ValueError):
            result["metadata"] = {}
        return result

    def list_user_documents(self, user_id: str, doc_type: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            if doc_type:
                cur = conn.execute("""
                    SELECT user_id, doc_id, filename, doc_type, title, description,
                           current_version, content_fingerprint, family_id, parent_doc_id, is_amendment, metadata_json,
                           created_at, updated_at, status
                    FROM user_documents
                    WHERE user_id = ? AND doc_type = ? AND status = 'active'
                    ORDER BY updated_at DESC
                """, (user_id, doc_type))
            else:
                cur = conn.execute("""
                    SELECT user_id, doc_id, filename, doc_type, title, description,
                           current_version, content_fingerprint, family_id, parent_doc_id, is_amendment, metadata_json,
                           created_at, updated_at, status
                    FROM user_documents
                    WHERE user_id = ? AND status = 'active'
                    ORDER BY updated_at DESC
                """, (user_id,))
            rows = cur.fetchall()
        results = []
        for row in rows:
            item = dict(row)
            try:
                item["metadata"] = json.loads(item.get("metadata_json") or "{}")
            except (TypeError, ValueError):
                item["metadata"] = {}
            results.append(item)
        return results

    def update_document_metadata(self, user_id: str, doc_id: str, metadata: Dict[str, Any]) -> bool:
        with self._connection() as conn:
            cur = conn.execute(
                "UPDATE user_documents SET metadata_json = ?, updated_at = ? WHERE user_id = ? AND doc_id = ?",
                (json.dumps(metadata or {}, ensure_ascii=False), time.time(), user_id, doc_id),
            )
            conn.commit()
            return cur.rowcount > 0

    # --- REGULATORY BASELINE MANAGEMENT ---

    def register_regulatory_baseline(
        self,
        user_id: str,
        family_id: str,
        parent_doc_id: str,
        parent_version: int,
        baseline_name: str,
        version_number: int = 1,
        description: str = "",
        amendments: Optional[List[Dict[str, Any]]] = None,
        set_active: bool = True
    ) -> Dict[str, Any]:
        """Registers a regulatory baseline representing parent regulation + optional amendments."""
        now = time.time()
        baseline_id = f"baseline_{user_id}_{family_id}_v{version_number}"
        amendments = amendments or []

        with self._connection() as conn:
            if set_active:
                conn.execute(
                    "UPDATE regulatory_baselines SET is_active = 0 WHERE user_id = ? AND family_id = ?",
                    (user_id, family_id)
                )

            conn.execute("""
                INSERT INTO regulatory_baselines (
                    baseline_id, user_id, family_id, baseline_name, version_number,
                    parent_doc_id, parent_version, description, is_active, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(baseline_id) DO UPDATE SET
                    baseline_name = excluded.baseline_name,
                    parent_version = excluded.parent_version,
                    description = excluded.description,
                    is_active = excluded.is_active,
                    updated_at = excluded.updated_at
            """, (
                baseline_id, user_id, family_id, baseline_name, version_number,
                parent_doc_id, parent_version, description, 1 if set_active else 0, now, now
            ))

            # Replace amendments
            conn.execute("DELETE FROM regulatory_baseline_amendments WHERE baseline_id = ?", (baseline_id,))
            for a in amendments:
                a_id = a.get("amendment_doc_id") or a.get("doc_id")
                a_ver = a.get("amendment_version") or a.get("version", 1)
                if a_id:
                    conn.execute("""
                        INSERT OR REPLACE INTO regulatory_baseline_amendments (
                            baseline_id, amendment_doc_id, amendment_version
                        ) VALUES (?, ?, ?)
                    """, (baseline_id, a_id, a_ver))

            conn.commit()

        return self.get_regulatory_baseline(user_id, baseline_id)

    def get_regulatory_baseline(self, user_id: str, baseline_id: str) -> Optional[Dict[str, Any]]:
        if not baseline_id:
            return None
        with self._connection() as conn:
            # 1. Direct match on baseline_id
            cur = conn.execute("""
                SELECT baseline_id, user_id, family_id, baseline_name, version_number,
                       parent_doc_id, parent_version, description, is_active, created_at, updated_at
                FROM regulatory_baselines
                WHERE user_id = ? AND baseline_id = ?
            """, (user_id, baseline_id))
            row = cur.fetchone()
            # 2. Match on baseline_name, parent_doc_id, or document filename
            if not row:
                base_stripped = os.path.splitext(baseline_id)[0]
                cur = conn.execute("""
                    SELECT b.baseline_id, b.user_id, b.family_id, b.baseline_name, b.version_number,
                           b.parent_doc_id, b.parent_version, b.description, b.is_active, b.created_at, b.updated_at
                    FROM regulatory_baselines b
                    LEFT JOIN user_documents d ON d.user_id = b.user_id AND d.doc_id = b.parent_doc_id
                    WHERE b.user_id = ? AND (
                        b.baseline_name = ?
                        OR lower(b.baseline_name) = lower(?)
                        OR b.parent_doc_id = ?
                        OR lower(b.parent_doc_id) = lower(?)
                        OR b.parent_doc_id = ?
                        OR (d.filename IS NOT NULL AND (lower(d.filename) = lower(?) OR lower(d.filename) = lower(?)))
                    )
                    ORDER BY b.is_active DESC, b.updated_at DESC
                    LIMIT 1
                """, (user_id, baseline_id, baseline_id, baseline_id, baseline_id, base_stripped, baseline_id, f"{base_stripped}.docx"))
                row = cur.fetchone()
            if not row:
                return None
            base = dict(row)

            cur2 = conn.execute("""
                SELECT amendment_doc_id, amendment_version
                FROM regulatory_baseline_amendments
                WHERE baseline_id = ?
            """, (base["baseline_id"],))
            base["amendments"] = [dict(r) for r in cur2.fetchall()]
            return base

    def get_active_regulatory_baseline(self, user_id: str, family_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            if family_id:
                cur = conn.execute("""
                    SELECT baseline_id FROM regulatory_baselines
                    WHERE user_id = ? AND family_id = ? AND is_active = 1
                    ORDER BY updated_at DESC LIMIT 1
                """, (user_id, family_id))
            else:
                cur = conn.execute("""
                    SELECT baseline_id FROM regulatory_baselines
                    WHERE user_id = ? AND is_active = 1
                    ORDER BY updated_at DESC LIMIT 1
                """, (user_id,))
            row = cur.fetchone()
            if not row:
                # If no active baseline marked, pick latest created
                cur2 = conn.execute("""
                    SELECT baseline_id FROM regulatory_baselines
                    WHERE user_id = ?
                    ORDER BY updated_at DESC LIMIT 1
                """, (user_id,))
                row = cur2.fetchone()
                if not row:
                    return None
            return self.get_regulatory_baseline(user_id, row["baseline_id"])

    def list_regulatory_baselines(self, user_id: str, family_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            if family_id:
                cur = conn.execute("""
                    SELECT baseline_id FROM regulatory_baselines
                    WHERE user_id = ? AND family_id = ?
                    ORDER BY version_number DESC, updated_at DESC
                """, (user_id, family_id))
            else:
                cur = conn.execute("""
                    SELECT baseline_id FROM regulatory_baselines
                    WHERE user_id = ?
                    ORDER BY updated_at DESC
                """, (user_id,))
            rows = cur.fetchall()

        return [self.get_regulatory_baseline(user_id, r["baseline_id"]) for r in rows if r]

    def set_active_regulatory_baseline(self, user_id: str, baseline_id: str) -> bool:
        base = self.get_regulatory_baseline(user_id, baseline_id)
        if not base:
            return False
        with self._connection() as conn:
            conn.execute(
                "UPDATE regulatory_baselines SET is_active = 0 WHERE user_id = ? AND family_id = ?",
                (user_id, base["family_id"])
            )
            conn.execute(
                "UPDATE regulatory_baselines SET is_active = 1, updated_at = ? WHERE user_id = ? AND baseline_id = ?",
                (time.time(), user_id, baseline_id)
            )
            conn.commit()
            return True

    # --- GRAPH SNAPSHOT / STATE MANAGEMENT ---

    @staticmethod
    def build_graph_id(user_id: str, baseline_id: str, policy_doc_id: str, policy_version_id: int) -> str:
        clean_user = re.sub(r"[^a-zA-Z0-9_]", "_", user_id)
        clean_base = re.sub(r"[^a-zA-Z0-9_]", "_", baseline_id)
        clean_pol = re.sub(r"[^a-zA-Z0-9_]", "_", policy_doc_id)
        return f"graph_{clean_user}_{clean_base}_{clean_pol}_v{policy_version_id}"

    def register_graph_snapshot(
        self,
        user_id: str,
        regulatory_baseline_id: str,
        policy_doc_id: str,
        policy_version_id: int,
        node_count: int = 0,
        edge_count: int = 0,
        status: str = "completed",
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Records a version-pair graph state in the registry."""
        now = time.time()
        graph_id = self.build_graph_id(user_id, regulatory_baseline_id, policy_doc_id, policy_version_id)
        metrics_json = json.dumps(metrics or {})
        with self._connection() as conn:
            conn.execute("""
                INSERT INTO graph_snapshots (
                    graph_id, user_id, regulatory_baseline_id, policy_doc_id, policy_version_id,
                    node_count, edge_count, status, metrics, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, regulatory_baseline_id, policy_doc_id, policy_version_id) DO UPDATE SET
                    node_count = excluded.node_count,
                    edge_count = excluded.edge_count,
                    status = excluded.status,
                    metrics = excluded.metrics,
                    updated_at = excluded.updated_at
            """, (
                graph_id, user_id, regulatory_baseline_id, policy_doc_id, policy_version_id,
                node_count, edge_count, status, metrics_json, now, now
            ))
            conn.commit()

        return self.get_graph_snapshot_by_id(user_id, graph_id)

    def get_graph_snapshot(
        self,
        user_id: str,
        regulatory_baseline_id: str,
        policy_doc_id: str,
        policy_version_id: int
    ) -> Optional[Dict[str, Any]]:
        graph_id = self.build_graph_id(user_id, regulatory_baseline_id, policy_doc_id, policy_version_id)
        return self.get_graph_snapshot_by_id(user_id, graph_id)

    def get_graph_snapshot_by_id(self, user_id: str, graph_id: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            cur = conn.execute("""
                SELECT graph_id, user_id, regulatory_baseline_id, policy_doc_id, policy_version_id,
                       node_count, edge_count, status, metrics, created_at, updated_at
                FROM graph_snapshots
                WHERE user_id = ? AND graph_id = ?
            """, (user_id, graph_id))
            row = cur.fetchone()
        if not row:
            return None
        res = dict(row)
        try:
            res["metrics"] = json.loads(res.get("metrics") or "{}")
        except Exception:
            res["metrics"] = {}
        return res

    def list_graph_snapshots(
        self,
        user_id: str,
        policy_doc_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            if policy_doc_id:
                cur = conn.execute("""
                    SELECT graph_id, user_id, regulatory_baseline_id, policy_doc_id, policy_version_id,
                           node_count, edge_count, status, metrics, created_at, updated_at
                    FROM graph_snapshots
                    WHERE user_id = ? AND policy_doc_id = ?
                    ORDER BY updated_at DESC
                """, (user_id, policy_doc_id))
            else:
                cur = conn.execute("""
                    SELECT graph_id, user_id, regulatory_baseline_id, policy_doc_id, policy_version_id,
                           node_count, edge_count, status, metrics, created_at, updated_at
                    FROM graph_snapshots
                    WHERE user_id = ?
                    ORDER BY updated_at DESC
                """, (user_id,))
            rows = cur.fetchall()

        results = []
        for r in rows:
            d = dict(r)
            try:
                d["metrics"] = json.loads(d.get("metrics") or "{}")
            except Exception:
                d["metrics"] = {}
            results.append(d)
        return results

    def update_document_version(
        self,
        user_id: str,
        doc_id: str,
        new_version: int,
        new_fingerprint: str
    ) -> bool:
        now = time.time()
        with self._connection() as conn:
            cur = conn.execute("""
                UPDATE user_documents
                SET current_version = ?, content_fingerprint = ?, updated_at = ?
                WHERE user_id = ? AND doc_id = ?
            """, (new_version, new_fingerprint, now, user_id, doc_id))
            conn.commit()
            return cur.rowcount > 0

    def delete_document(self, user_id: str, doc_id: str) -> bool:
        with self._connection() as conn:
            cur = conn.execute("""
                UPDATE user_documents SET status = 'deleted', updated_at = ?
                WHERE user_id = ? AND doc_id = ?
            """, (time.time(), user_id, doc_id))
            conn.commit()
            return cur.rowcount > 0

    def resolve_user_document_identity(
        self,
        user_id: str,
        explicit_doc_id: Optional[str] = None,
        filename: Optional[str] = None,
        document_text: Optional[str] = None,
        doc_type: str = "policy",
        allow_unconfirmed: bool = False,
    ) -> DocumentIdentity:
        """
        Resolves document identity within the user's isolated document universe.
        Builds a user-specific identity registry from their registered documents.
        """
        user_docs = self.list_user_documents(user_id)
        registry: Dict[str, DocumentIdentity] = {}
        for d in user_docs:
            d_type = DocumentType.POLICY if d["doc_type"] == "policy" else DocumentType.REGULATORY
            registry[d["doc_id"]] = DocumentIdentity(
                doc_id=d["doc_id"],
                doc_type=d_type,
                title=d["title"],
                aliases=[d["filename"]] if d.get("filename") else [],
                metadata={"current_version": d["current_version"]}
            )

        doc_type_enum = DocumentType.POLICY if doc_type == "policy" else DocumentType.REGULATORY

        return resolve_document_identity(
            explicit_doc_id=explicit_doc_id,
            document_text=document_text,
            filename=filename,
            doc_type=doc_type_enum,
            registry=registry,
            allow_unconfirmed=allow_unconfirmed,
        )


document_registry = UserDocumentRegistry()
