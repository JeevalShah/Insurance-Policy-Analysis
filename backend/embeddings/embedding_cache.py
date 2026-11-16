"""
embedding_cache.py

Thread-safe, persistent SQLite cache for vector embeddings.
Keys on SHA-256 content fingerprint, model name, and dimensionality.
Enables instant embedding reuse across document versions, sessions, and restarts.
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


def compute_text_fingerprint(text: str) -> str:
    """Computes a canonical SHA-256 hash of normalized text."""
    normalized = " ".join(text.strip().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class EmbeddingCache:
    """
    Persistent SQLite embedding cache.
    Stores and retrieves L2-normalized float embeddings by content fingerprint and model.
    """

    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            data_dir = os.path.join(base_dir, "data")
            os.makedirs(data_dir, exist_ok=True)
            self.db_path = os.path.join(data_dir, "embedding_cache.db")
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
                    CREATE TABLE IF NOT EXISTS embeddings (
                        content_hash TEXT NOT NULL,
                        model_name TEXT NOT NULL,
                        dim INTEGER NOT NULL,
                        vector_json TEXT NOT NULL,
                        created_at REAL NOT NULL,
                        PRIMARY KEY (content_hash, model_name)
                    )
                """)
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_emb_hash ON embeddings(content_hash, model_name)"
                )
                conn.commit()

    def get(self, content_hash: str, model_name: str) -> Optional[List[float]]:
        """Retrieves a cached embedding vector, or None if not cached."""
        with self._connection() as conn:
            cur = conn.execute(
                "SELECT vector_json FROM embeddings WHERE content_hash = ? AND model_name = ?",
                (content_hash, model_name)
            )
            row = cur.fetchone()
            if row:
                try:
                    return json.loads(row["vector_json"])
                except Exception as e:
                    logger.warning(f"Failed to decode cached embedding: {e}")
                    return None
        return None

    def get_many(self, content_hashes: List[str], model_name: str) -> Dict[str, List[float]]:
        """Batch-retrieves cached embeddings for multiple hashes."""
        if not content_hashes:
            return {}

        results = {}
        # SQLite supports up to 999 parameters; chunk if large
        chunk_size = 500
        with self._connection() as conn:
            for i in range(0, len(content_hashes), chunk_size):
                chunk = content_hashes[i:i + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                query = f"""
                    SELECT content_hash, vector_json
                    FROM embeddings
                    WHERE model_name = ? AND content_hash IN ({placeholders})
                """
                cur = conn.execute(query, [model_name] + chunk)
                for row in cur.fetchall():
                    try:
                        results[row["content_hash"]] = json.loads(row["vector_json"])
                    except Exception:
                        pass
        return results

    def put(self, content_hash: str, model_name: str, vector: List[float]):
        """Caches a single embedding vector."""
        if not vector:
            return
        now = time.time()
        vector_json = json.dumps(vector)
        dim = len(vector)
        with self._lock:
            with self._connection() as conn:
                conn.execute("""
                    INSERT INTO embeddings (content_hash, model_name, dim, vector_json, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(content_hash, model_name) DO UPDATE SET
                        vector_json = excluded.vector_json,
                        dim = excluded.dim
                """, (content_hash, model_name, dim, vector_json, now))
                conn.commit()

    def put_many(self, items: List[Tuple[str, str, List[float]]]):
        """Batch-inserts multiple embeddings: items = [(content_hash, model_name, vector), ...]"""
        if not items:
            return
        now = time.time()
        rows = [
            (ch, model, len(vec), json.dumps(vec), now)
            for ch, model, vec in items
            if vec
        ]
        with self._lock:
            with self._connection() as conn:
                conn.executemany("""
                    INSERT INTO embeddings (content_hash, model_name, dim, vector_json, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(content_hash, model_name) DO UPDATE SET
                        vector_json = excluded.vector_json,
                        dim = excluded.dim
                """, rows)
                conn.commit()


# Global singleton
embedding_cache = EmbeddingCache()
