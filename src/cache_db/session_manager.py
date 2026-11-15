import json
import logging
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from src.config import REGISTRY_DB_PATH, SESSION_MAX_TURNS, SESSION_TTL_HOURS

logger = logging.getLogger("session_manager")


class SessionManager:
    """Thread-safe, SQLite-persisted multi-turn chat session manager for Eng-Guild RAG Chatbot.

    Enables stateful multi-turn dialogs even when clients only pass session_id
    without resending full history in HTTP request payloads.
    """

    _instance: Optional["SessionManager"] = None
    _singleton_lock = threading.Lock()

    def __init__(self, db_path: Path = REGISTRY_DB_PATH):
        self.db_path = Path(db_path).resolve()
        self._lock = threading.Lock()
        self._init_db()

    @classmethod
    def get_instance(cls, db_path: Path = REGISTRY_DB_PATH) -> "SessionManager":
        if cls._instance is None:
            with cls._singleton_lock:
                if cls._instance is None:
                    cls._instance = cls(db_path=db_path)
        return cls._instance

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self):
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chat_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT DEFAULT '{}',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_chat_sessions_lookup
                ON chat_sessions (session_id, created_at);
            """)
            conn.commit()

    def get_history(self, session_id: str, limit: int = SESSION_MAX_TURNS) -> List[Dict[str, str]]:
        """Retrieve recent conversation history formatted as role/content dicts."""
        if not session_id:
            return []

        # Each turn is user + assistant, so max items is limit * 2
        fetch_limit = max(1, limit * 2)

        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT role, content
                FROM chat_sessions
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, fetch_limit),
            )
            rows = cursor.fetchall()

        # Reverse to chronological order
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Append a message turn to the session history."""
        if not session_id or not content or not str(content).strip():
            return

        clean_content = str(content).strip()
        meta_json = json.dumps(metadata or {}, ensure_ascii=False)

        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO chat_sessions (session_id, role, content, metadata_json)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, role, clean_content, meta_json),
            )
            conn.commit()

    def sync_history(self, session_id: str, history: List[Dict[str, str]]) -> None:
        """Sync or merge history provided by client, preventing exact duplicate insertions."""
        if not session_id or not history:
            return

        existing = self.get_history(session_id, limit=len(history) + 5)
        existing_signatures = {(item["role"], item["content"].strip()) for item in existing}

        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            for turn in history:
                if not isinstance(turn, dict):
                    continue
                role = turn.get("role", "user")
                content = str(turn.get("content", "")).strip()
                if not content:
                    continue

                if (role, content) not in existing_signatures:
                    cursor.execute(
                        """
                        INSERT INTO chat_sessions (session_id, role, content)
                        VALUES (?, ?, ?)
                        """,
                        (session_id, role, content),
                    )
                    existing_signatures.add((role, content))
            conn.commit()

    def clear(self, session_id: str) -> None:
        """Clear all messages for a given session."""
        if not session_id:
            return
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM chat_sessions WHERE session_id = ?", (session_id,))
            conn.commit()

    clear_session = clear

    def cleanup_old_sessions(self, hours: int = SESSION_TTL_HOURS) -> int:
        """Purge sessions older than configured TTL."""
        cutoff = (datetime.utcnow() - timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM chat_sessions WHERE created_at < ?", (cutoff,))
            deleted = cursor.rowcount
            conn.commit()
            return deleted


def get_session_manager() -> SessionManager:
    return SessionManager.get_instance()
