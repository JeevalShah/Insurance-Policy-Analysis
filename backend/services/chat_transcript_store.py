"""User-scoped permanent storage for RAG chat conversations."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
import sqlite3
import time
import uuid
from typing import Any, Dict, List, Optional


class ChatTranscriptStore:
    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            data_dir = os.path.join(backend_dir, "data")
            os.makedirs(data_dir, exist_ok=True)
            db_path = os.path.join(data_dir, "chat_transcripts.db")
        else:
            os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self.db_path = db_path
        self._init_db()

    @contextmanager
    def _connection(self):
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS chat_conversations (
                    conversation_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    title TEXT NOT NULL DEFAULT 'New conversation',
                    doc_id TEXT NOT NULL DEFAULT '',
                    policy_version INTEGER NOT NULL DEFAULT 0,
                    baseline_id TEXT,
                    selected_documents_json TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
            """)
            conv_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(chat_conversations)").fetchall()
            }
            if "selected_documents_json" not in conv_cols:
                conn.execute(
                    "ALTER TABLE chat_conversations ADD COLUMN selected_documents_json TEXT NOT NULL DEFAULT '[]'"
                )
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_chat_conversations_user_updated
                ON chat_conversations(user_id, updated_at DESC)
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS chat_messages (
                    message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    FOREIGN KEY(conversation_id) REFERENCES chat_conversations(conversation_id)
                        ON DELETE CASCADE
                )
            """)
            msg_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(chat_messages)").fetchall()
            }
            if "metadata_json" not in msg_cols:
                conn.execute(
                    "ALTER TABLE chat_messages ADD COLUMN metadata_json TEXT NOT NULL DEFAULT '{}'"
                )
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_chat_messages_conversation
                ON chat_messages(user_id, conversation_id, message_id)
            """)

    @staticmethod
    def _parse_json(raw: Optional[str], fallback: Any):
        if not raw:
            return fallback
        try:
            return json.loads(raw)
        except Exception:
            return fallback

    @classmethod
    def _conversation_dict(cls, row: sqlite3.Row) -> Dict[str, Any]:
        keys = row.keys()
        sel_docs = cls._parse_json(row["selected_documents_json"], []) if "selected_documents_json" in keys else []
        return {
            "conversation_id": row["conversation_id"],
            "title": row["title"],
            "doc_id": row["doc_id"],
            "policy_version": row["policy_version"],
            "baseline_id": row["baseline_id"],
            "selected_documents": sel_docs if isinstance(sel_docs, list) else [],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            **({"message_count": row["message_count"]} if "message_count" in keys else {}),
        }

    def create_conversation(
        self,
        user_id: str,
        doc_id: str = "",
        policy_version: int = 0,
        baseline_id: Optional[str] = None,
        selected_documents: Optional[List[Dict[str, Any]]] = None,
        title: Optional[str] = None,
    ) -> Dict[str, Any]:
        now = time.time()
        conversation_id = str(uuid.uuid4())
        clean_title = (title or "").strip()[:100] or "New conversation"
        sel_json = json.dumps(selected_documents or [], ensure_ascii=False)
        with self._connection() as conn:
            conn.execute("""
                INSERT INTO chat_conversations
                    (conversation_id, user_id, title, doc_id, policy_version, baseline_id, selected_documents_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (conversation_id, user_id, clean_title, doc_id or "", int(policy_version or 0), baseline_id, sel_json, now, now))
            row = conn.execute(
                "SELECT * FROM chat_conversations WHERE conversation_id = ? AND user_id = ?",
                (conversation_id, user_id),
            ).fetchone()
        return self._conversation_dict(row)

    def list_conversations(self, user_id: str) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute("""
                SELECT c.*, COUNT(m.message_id) AS message_count
                FROM chat_conversations c
                LEFT JOIN chat_messages m
                  ON m.conversation_id = c.conversation_id AND m.user_id = c.user_id
                WHERE c.user_id = ?
                GROUP BY c.conversation_id
                ORDER BY c.updated_at DESC
            """, (user_id,)).fetchall()
        return [self._conversation_dict(row) for row in rows]

    def get_conversation(self, user_id: str, conversation_id: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM chat_conversations WHERE conversation_id = ? AND user_id = ?",
                (conversation_id, user_id),
            ).fetchone()
            if row is None:
                return None
            conversation = self._conversation_dict(row)
            messages = conn.execute("""
                SELECT message_id, role, content, sources_json, metadata_json, created_at
                FROM chat_messages
                WHERE conversation_id = ? AND user_id = ?
                ORDER BY message_id ASC
            """, (conversation_id, user_id)).fetchall()
        conversation["messages"] = [
            {
                "message_id": message["message_id"],
                "role": message["role"],
                "content": message["content"],
                "sources": self._parse_json(message["sources_json"], []),
                "metadata": self._parse_json(message["metadata_json"] if "metadata_json" in message.keys() else "{}", {}),
                "created_at": message["created_at"],
            }
            for message in messages
        ]
        return conversation

    def begin_turn(
        self,
        user_id: str,
        conversation_id: str,
        user_message: str,
        history_limit: int,
        selected_documents: Optional[List[Dict[str, Any]]] = None,
        retry_existing: bool = False,
    ) -> Optional[tuple[Dict[str, Any], List[Dict[str, str]]]]:
        """Atomically load bounded context and persist the user's new message (idempotent on retry)."""
        now = time.time()
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM chat_conversations WHERE conversation_id = ? AND user_id = ?",
                (conversation_id, user_id),
            ).fetchone()
            if row is None:
                return None

            recent_rows = conn.execute("""
                SELECT role, content FROM chat_messages
                WHERE conversation_id = ? AND user_id = ?
                ORDER BY message_id DESC LIMIT ?
            """, (conversation_id, user_id, max(0, int(history_limit)) + 1)).fetchall()
            ordered_recent = list(reversed(recent_rows))

            skip_insert = (
                retry_existing
                and len(ordered_recent) > 0
                and ordered_recent[-1]["role"] == "user"
                and ordered_recent[-1]["content"] == user_message
            )
            if skip_insert:
                history_rows = ordered_recent[:-1]
            else:
                history_rows = ordered_recent
                conn.execute("""
                    INSERT INTO chat_messages (conversation_id, user_id, role, content, created_at)
                    VALUES (?, ?, 'user', ?, ?)
                """, (conversation_id, user_id, user_message, now))

            history = [{"role": item["role"], "content": item["content"]} for item in history_rows[-max(0, int(history_limit)):]]

            title = row["title"]
            if title == "New conversation":
                title = " ".join(user_message.split())[:100] or "New conversation"
            sel_json = (
                json.dumps(selected_documents, ensure_ascii=False)
                if selected_documents is not None
                else (row["selected_documents_json"] if "selected_documents_json" in row.keys() else "[]")
            )
            conn.execute("""
                UPDATE chat_conversations
                SET title = ?, selected_documents_json = ?, updated_at = ?
                WHERE conversation_id = ? AND user_id = ?
            """, (title, sel_json, now, conversation_id, user_id))
            updated_row = conn.execute(
                "SELECT * FROM chat_conversations WHERE conversation_id = ? AND user_id = ?",
                (conversation_id, user_id),
            ).fetchone()
        return self._conversation_dict(updated_row), history

    def add_assistant_message(
        self,
        user_id: str,
        conversation_id: str,
        content: str,
        sources: Optional[List[Dict[str, Any]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        now = time.time()
        with self._connection() as conn:
            exists = conn.execute(
                "SELECT 1 FROM chat_conversations WHERE conversation_id = ? AND user_id = ?",
                (conversation_id, user_id),
            ).fetchone()
            if exists is None:
                return False
            conn.execute("""
                INSERT INTO chat_messages
                    (conversation_id, user_id, role, content, sources_json, metadata_json, created_at)
                VALUES (?, ?, 'assistant', ?, ?, ?, ?)
            """, (
                conversation_id,
                user_id,
                content,
                json.dumps(sources or [], ensure_ascii=False),
                json.dumps(metadata or {}, ensure_ascii=False),
                now,
            ))
            conn.execute("""
                UPDATE chat_conversations SET updated_at = ?
                WHERE conversation_id = ? AND user_id = ?
            """, (now, conversation_id, user_id))
        return True

    def delete_conversation(self, user_id: str, conversation_id: str) -> bool:
        with self._connection() as conn:
            cursor = conn.execute(
                "DELETE FROM chat_conversations WHERE conversation_id = ? AND user_id = ?",
                (conversation_id, user_id),
            )
            return cursor.rowcount > 0
