"""
llm_cache.py

Thread-safe, persistent SQLite cache for clause-pair relationship classifications.
Keys on:
- Regulatory clause fingerprint
- Policy clause fingerprint
- Model name
- Prompt template version

Prevents duplicate LLM calls for unchanged clause pairs across versions and re-evaluations.
"""

from contextlib import contextmanager
import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from typing import Dict, List, Optional, Tuple, Any

logger = logging.getLogger(__name__)

PROMPT_VERSION = "v2_structured_json"


def compute_pair_key(
    reg_fingerprint: str,
    pol_fingerprint: str,
    model_name: str,
    prompt_version: str = PROMPT_VERSION
) -> str:
    raw = f"{reg_fingerprint}:{pol_fingerprint}:{model_name}:{prompt_version}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class LLMClassificationCache:
    """
    Persistent SQLite cache for relationship classifications.
    Stores relationship type, reasoning, and classification metadata.
    """

    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            data_dir = os.path.join(base_dir, "data")
            os.makedirs(data_dir, exist_ok=True)
            self.db_path = os.path.join(data_dir, "llm_classification_cache.db")
        else:
            self.db_path = db_path
            os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)

        self._lock = threading.Lock()
        self._init_db()

    @contextmanager
    def _connection(self):
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self):
        with self._lock:
            with self._connection() as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS classifications (
                        pair_key TEXT PRIMARY KEY,
                        reg_hash TEXT NOT NULL,
                        pol_hash TEXT NOT NULL,
                        model_name TEXT NOT NULL,
                        prompt_version TEXT NOT NULL,
                        relationship TEXT NOT NULL,
                        reasoning TEXT NOT NULL,
                        created_at REAL NOT NULL
                    )
                """)
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_class_pair ON classifications(reg_hash, pol_hash, model_name)"
                )
                conn.commit()

    def get(
        self,
        reg_fingerprint: str,
        pol_fingerprint: str,
        model_name: str,
        prompt_version: str = PROMPT_VERSION
    ) -> Optional[Dict[str, str]]:
        """Retrieves cached classification, or None."""
        pair_key = compute_pair_key(reg_fingerprint, pol_fingerprint, model_name, prompt_version)
        with self._connection() as conn:
            cur = conn.execute(
                "SELECT relationship, reasoning FROM classifications WHERE pair_key = ?",
                (pair_key,)
            )
            row = cur.fetchone()
            if row:
                return {
                    "relationship": row["relationship"],
                    "reasoning": row["reasoning"],
                    "from_cache": True
                }
        return None

    def put(
        self,
        reg_fingerprint: str,
        pol_fingerprint: str,
        model_name: str,
        relationship: str,
        reasoning: str,
        prompt_version: str = PROMPT_VERSION
    ):
        """Caches a single classification result."""
        pair_key = compute_pair_key(reg_fingerprint, pol_fingerprint, model_name, prompt_version)
        now = time.time()
        with self._lock:
            with self._connection() as conn:
                conn.execute("""
                    INSERT INTO classifications (
                        pair_key, reg_hash, pol_hash, model_name, prompt_version,
                        relationship, reasoning, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(pair_key) DO UPDATE SET
                        relationship = excluded.relationship,
                        reasoning = excluded.reasoning
                """, (
                    pair_key, reg_fingerprint, pol_fingerprint, model_name,
                    prompt_version, relationship, reasoning, now
                ))
                conn.commit()

    def put_many(
        self,
        items: List[Dict[str, Any]],
        model_name: str,
        prompt_version: str = PROMPT_VERSION
    ):
        """Batch-inserts classifications."""
        if not items:
            return
        now = time.time()
        rows = []
        for item in items:
            reg_fp = item["reg_hash"]
            pol_fp = item["pol_hash"]
            pair_key = compute_pair_key(reg_fp, pol_fp, model_name, prompt_version)
            rows.append((
                pair_key, reg_fp, pol_fp, model_name, prompt_version,
                item["relationship"], item.get("reasoning", ""), now
            ))

        with self._lock:
            with self._connection() as conn:
                conn.executemany("""
                    INSERT INTO classifications (
                        pair_key, reg_hash, pol_hash, model_name, prompt_version,
                        relationship, reasoning, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(pair_key) DO UPDATE SET
                        relationship = excluded.relationship,
                        reasoning = excluded.reasoning
                """, rows)
                conn.commit()


# Global singleton
llm_cache = LLMClassificationCache()
