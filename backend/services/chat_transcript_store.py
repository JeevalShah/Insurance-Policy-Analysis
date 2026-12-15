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
                    doc_id TEXT NOT NULL,
                    policy_version INTEGER NOT NULL,
                    baseline_id TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
            """)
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
                    created_at REAL NOT NULL,
                    FOREIGN KEY(conversation_id) REFERENCES chat_conversations(conversation_id)
                        ON DELETE CASCADE
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_chat_messages_conversation
                ON chat_messages(user_id, conversation_id, message_id)
            """)

    @staticmethod
    def _conversation_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "conversation_id": row["conversation_id"],
            "title": row["title"],
            "doc_id": row["doc_id"],
            "policy_version": row["policy_version"],
            "baseline_id": row["baseline_id"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            **({"message_count": row["message_count"]} if "message_count" in row.keys() else {}),
        }

    def create_conversation(
        self,
        user_id: str,
        doc_id: str,
        policy_version: int,
        baseline_id: Optional[str],
    ) -> Dict[str, Any]:
        now = time.time()
        conversation_id = str(uuid.uuid4())
        with self._connection() as conn:
            conn.execute("""
                INSERT INTO chat_conversations
                    (conversation_id, user_id, title, doc_id, policy_version, baseline_id, created_at, updated_at)
                VALUES (?, ?, 'New conversation', ?, ?, ?, ?, ?)
            """, (conversation_id, user_id, doc_id, int(policy_version), baseline_id, now, now))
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
                SELECT role, content, sources_json, created_at
                FROM chat_messages
                WHERE conversation_id = ? AND user_id = ?
                ORDER BY message_id ASC
            """, (conversation_id, user_id)).fetchall()
        conversation["messages"] = [
            {
                "role": message["role"],
                "content": message["content"],
                "sources": json.loads(message["sources_json"] or "[]"),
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
    ) -> Optional[tuple[Dict[str, Any], List[Dict[str, str]]]]:
        """Atomically load bounded context and persist the user's new message."""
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
            """, (conversation_id, user_id, max(0, int(history_limit)))).fetchall()
            history = [{"role": item["role"], "content": item["content"]} for item in reversed(recent_rows)]

            title = row["title"]
            if title == "New conversation":
                title = " ".join(user_message.split())[:100] or "New conversation"
            conn.execute("""
                INSERT INTO chat_messages (conversation_id, user_id, role, content, created_at)
                VALUES (?, ?, 'user', ?, ?)
            """, (conversation_id, user_id, user_message, now))
            conn.execute("""
                UPDATE chat_conversations SET title = ?, updated_at = ?
                WHERE conversation_id = ? AND user_id = ?
            """, (title, now, conversation_id, user_id))
            conversation = dict(row)
            conversation["title"] = title
        return self._conversation_dict_from_mapping(conversation), history

    def add_assistant_message(
        self,
        user_id: str,
        conversation_id: str,
        content: str,
        sources: Optional[List[Dict[str, Any]]] = None,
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
                    (conversation_id, user_id, role, content, sources_json, created_at)
                VALUES (?, ?, 'assistant', ?, ?, ?)
            """, (conversation_id, user_id, content, json.dumps(sources or [], ensure_ascii=False), now))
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

    @staticmethod
    def _conversation_dict_from_mapping(row: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "conversation_id": row["conversation_id"],
            "title": row["title"],
            "doc_id": row["doc_id"],
            "policy_version": row["policy_version"],
            "baseline_id": row["baseline_id"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
