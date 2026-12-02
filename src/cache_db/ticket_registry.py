import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from src.config import REGISTRY_DB_PATH


class TicketRegistry:
    """SQLite-backed registry for support tickets escalated by RAG Chatbot.

    Provides synchronized storage, status transitions, and query filtering
    compatible with JEA Backend's KbRagTicketItem contract.
    """

    def __init__(self, db_path: Path = REGISTRY_DB_PATH):
        self.db_path = Path(db_path).resolve()
        self._lock = threading.Lock()
        self._init_db()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            yield conn
        finally:
            conn.close()

    def _init_db(self):
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS support_tickets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    reference_id TEXT UNIQUE,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    priority TEXT DEFAULT 'MEDIUM',
                    status TEXT DEFAULT 'open',
                    department TEXT,
                    user_phone TEXT,
                    user_name TEXT,
                    session_id TEXT,
                    query TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            try:
                cursor.execute("ALTER TABLE support_tickets ADD COLUMN department TEXT;")
            except Exception:
                pass
            conn.commit()

    def create_ticket(
        self,
        title: str,
        content: str,
        reference_id: Optional[str] = None,
        priority: str = "MEDIUM",
        user_phone: Optional[str] = None,
        user_name: Optional[str] = None,
        session_id: Optional[str] = None,
        query: Optional[str] = None,
        department: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO support_tickets
                (reference_id, title, content, priority, status, department, user_phone, user_name, session_id, query)
                VALUES (?, ?, ?, ?, 'open', ?, ?, ?, ?, ?);
            """, (
                reference_id or "",
                title,
                content,
                priority,
                department,
                user_phone,
                user_name,
                session_id,
                query,
            ))
            ticket_id = cursor.lastrowid
            conn.commit()

        return self.get_ticket(ticket_id) or {"id": ticket_id, "status": "open"}

    def find_open(self, session_id: Optional[str], query: str = "", max_age_seconds: int = 300) -> Optional[Dict[str, Any]]:
        """An already-open ticket for the same session within max_age_seconds (avoids duplicates)."""
        if not session_id:
            return None
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            if query and len(query.strip()) >= 5:
                cursor.execute(
                    "SELECT * FROM support_tickets WHERE session_id = ? AND query = ? AND status = 'open' "
                    "AND datetime(created_at) >= datetime('now', ? || ' seconds') "
                    "ORDER BY id DESC LIMIT 1;",
                    (session_id, query, -max_age_seconds),
                )
            elif not query:
                cursor.execute(
                    "SELECT * FROM support_tickets WHERE session_id = ? AND status = 'open' "
                    "AND datetime(created_at) >= datetime('now', ? || ' seconds') "
                    "ORDER BY id DESC LIMIT 1;",
                    (session_id, -max_age_seconds),
                )
            else:
                return None
            row = cursor.fetchone()
            return self._format_row(dict(row)) if row else None

    def find_by_user_or_ref(
        self,
        session_id: Optional[str] = None,
        phone: Optional[str] = None,
        ref_id: Optional[str] = None,
        limit: int = 3,
    ) -> List[Dict[str, Any]]:
        """Look up tickets by reference_id, phone number, or session_id for follow-up inquiries."""
        clauses: List[str] = []
        params: List[Any] = []
        if ref_id:
            clean = str(ref_id).lstrip("#").strip()
            clauses.append("(reference_id = ? OR CAST(id AS TEXT) = ?)")
            params.extend([clean, clean])
        if phone:
            clauses.append("user_phone = ?")
            params.append(str(phone).strip())
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if not clauses:
            return []
        where = " OR ".join(clauses)
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                f"SELECT * FROM support_tickets WHERE {where} ORDER BY id DESC LIMIT ?;",
                (*params, limit),
            )
            return [self._format_row(dict(r)) for r in cursor.fetchall()]

    def update_phone(self, session_id: Optional[str], ticket_id: Any, phone: str) -> bool:
        """Attaches a valid user phone number to an existing open ticket."""
        if not phone:
            return False
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            # Clean content if it had the placeholder note
            cursor.execute(
                "UPDATE support_tickets SET user_phone = ?, updated_at = CURRENT_TIMESTAMP "
                "WHERE (id = ? OR reference_id = ?) OR (session_id = ? AND status = 'open');",
                (phone, str(ticket_id), str(ticket_id), session_id),
            )
            conn.commit()
            return cursor.rowcount > 0

    def list_tickets(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            if status:
                cursor.execute("""
                    SELECT * FROM support_tickets WHERE status = ? ORDER BY id DESC;
                """, (status,))
            else:
                cursor.execute("""
                    SELECT * FROM support_tickets ORDER BY id DESC;
                """)
            rows = cursor.fetchall()
            return [self._format_row(dict(r)) for r in rows]

    def get_ticket(self, ticket_id: int) -> Optional[Dict[str, Any]]:
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM support_tickets WHERE id = ?;", (ticket_id,))
            row = cursor.fetchone()
            return self._format_row(dict(row)) if row else None

    def find_by_user_or_ref(
        self,
        session_id: Optional[str] = None,
        phone: Optional[str] = None,
        ref_id: Optional[str] = None,
        limit: int = 3,
    ) -> List[Dict[str, Any]]:
        """Look up tickets by reference_id, phone number, or session_id for follow-up inquiries."""
        clauses: List[str] = []
        params: List[Any] = []
        if ref_id:
            clean = str(ref_id).lstrip("#").strip()
            clauses.append("(reference_id = ? OR CAST(id AS TEXT) = ?)")
            params.extend([clean, clean])
        if phone:
            clauses.append("user_phone = ?")
            params.append(str(phone).strip())
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if not clauses:
            return []
        where = " OR ".join(clauses)
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                f"SELECT * FROM support_tickets WHERE {where} ORDER BY id DESC LIMIT ?;",
                (*params, limit),
            )
            return [self._format_row(dict(r)) for r in cursor.fetchall()]

    def update_status(self, ticket_id: int, status: str) -> bool:
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE support_tickets
                SET status = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?;
            """, (status, ticket_id))
            conn.commit()
            return cursor.rowcount > 0

    @staticmethod
    def _format_row(row: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "reference_id": row.get("reference_id"),
            "title": row.get("title"),
            "content": row.get("content"),
            "priority": row.get("priority", "MEDIUM"),
            "status": row.get("status", "open"),
            "user": {
                "phone": row.get("user_phone"),
                "name": row.get("user_name"),
            },
            "session_id": row.get("session_id"),
            "query": row.get("query"),
            "created_at": str(row.get("created_at")),
            "updated_at": str(row.get("updated_at")),
        }


# Singleton instance
ticket_registry = TicketRegistry()

