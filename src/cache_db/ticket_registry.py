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
        from src.cache_db.sqlite_utils import ensure_sqlite_schema

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            ensure_sqlite_schema(conn, "support_tickets", self._create_tables)
            yield conn
        finally:
            conn.close()

    @staticmethod
    def _create_tables(conn: sqlite3.Connection) -> None:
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
        # Outbox columns: tickets recorded locally while the backend was down are re-sent later.
        for ddl in (
            "ALTER TABLE support_tickets ADD COLUMN sync_state TEXT DEFAULT 'synced';",
            "ALTER TABLE support_tickets ADD COLUMN sync_attempts INTEGER DEFAULT 0;",
            "ALTER TABLE support_tickets ADD COLUMN remote_id TEXT;",
        ):
            try:
                cursor.execute(ddl)
            except Exception:
                pass
        conn.commit()

    def _init_db(self):
        with self._lock, self._connection() as conn:
            self._create_tables(conn)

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
        sync_state: str = "synced",
    ) -> Dict[str, Any]:
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO support_tickets
                (reference_id, title, content, priority, status, department, user_phone, user_name, session_id, query, sync_state)
                VALUES (?, ?, ?, ?, 'open', ?, ?, ?, ?, ?, ?);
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
                sync_state,
            ))
            ticket_id = cursor.lastrowid
            conn.commit()

        return self.get_ticket(ticket_id) or {"id": ticket_id, "status": "open"}

    # ---- outbox (re-send tickets the backend never received) ----------------
    MAX_SYNC_ATTEMPTS = 20

    def mark_synced(self, ticket_id: int, remote_id: Any = None) -> None:
        with self._lock, self._connection() as conn:
            conn.execute(
                "UPDATE support_tickets SET sync_state = 'synced', remote_id = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?;",
                (str(remote_id) if remote_id is not None else None, ticket_id),
            )
            conn.commit()

    def record_sync_failure(self, ticket_id: int) -> None:
        with self._lock, self._connection() as conn:
            conn.execute(
                "UPDATE support_tickets SET sync_attempts = COALESCE(sync_attempts, 0) + 1, "
                "sync_state = CASE WHEN COALESCE(sync_attempts, 0) + 1 >= ? THEN 'failed' ELSE 'pending' END "
                "WHERE id = ?;",
                (self.MAX_SYNC_ATTEMPTS, ticket_id),
            )
            conn.commit()

    def list_pending_sync(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock, self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM support_tickets WHERE sync_state = 'pending' ORDER BY id ASC LIMIT ?;",
                (max(1, int(limit)),),
            ).fetchall()
            return [self._format_row(dict(r)) for r in rows]

    def count_by_sync_state(self) -> Dict[str, int]:
        with self._lock, self._connection() as conn:
            rows = conn.execute(
                "SELECT COALESCE(sync_state, 'synced') AS s, COUNT(*) AS c FROM support_tickets GROUP BY s;"
            ).fetchall()
            return {r["s"]: r["c"] for r in rows}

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
        require_owner: bool = True,
    ) -> List[Dict[str, Any]]:
        """Look up tickets owned by the caller (by session_id / verified phone), optionally narrowed by ref_id.

        When ``require_owner=True`` (default), a ``ref_id`` alone NEVER returns another user's ticket
        unless the ticket also matches ``session_id`` or ``phone`` (anti-IDOR protection).
        """
        owner_clauses: List[str] = []
        owner_params: List[Any] = []
        if phone:
            owner_clauses.append("user_phone = ?")
            owner_params.append(str(phone).strip())
        if session_id:
            owner_clauses.append("session_id = ?")
            owner_params.append(session_id)

        if ref_id:
            clean = str(ref_id).lstrip("#").strip()
            ref_clause = "(reference_id = ? OR CAST(id AS TEXT) = ?)"
            if require_owner:
                if not owner_clauses:
                    return []
                where = f"{ref_clause} AND ({' OR '.join(owner_clauses)})"
                params: List[Any] = [clean, clean, *owner_params]
            else:
                all_clauses = [ref_clause, *owner_clauses]
                where = " OR ".join(all_clauses)
                params = [clean, clean, *owner_params]
        else:
            if not owner_clauses:
                return []
            where = " OR ".join(owner_clauses)
            params = list(owner_params)

        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                f"SELECT * FROM support_tickets WHERE {where} ORDER BY id DESC LIMIT ?;",
                (*params, limit),
            )
            return [self._format_row(dict(r)) for r in cursor.fetchall()]

    def update_phone(self, session_id: Optional[str], ticket_id: Any, phone: str) -> bool:
        """Attaches a valid user phone number to an existing open ticket owned by this session."""
        if not phone:
            return False
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            if session_id:
                cursor.execute(
                    "UPDATE support_tickets SET user_phone = ?, updated_at = CURRENT_TIMESTAMP "
                    "WHERE ((id = ? OR reference_id = ?) AND (session_id = ? OR session_id IS NULL OR session_id = '')) "
                    "OR (session_id = ? AND status = 'open');",
                    (phone, str(ticket_id), str(ticket_id), session_id, session_id),
                )
            else:
                cursor.execute(
                    "UPDATE support_tickets SET user_phone = ?, updated_at = CURRENT_TIMESTAMP "
                    "WHERE (id = ? OR reference_id = ?);",
                    (phone, str(ticket_id), str(ticket_id)),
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
            "department": row.get("department"),
            "sync_state": row.get("sync_state") or "synced",
            "query": row.get("query"),
            "created_at": str(row.get("created_at")),
            "updated_at": str(row.get("updated_at")),
        }


# Singleton instance
ticket_registry = TicketRegistry()

