import json
import logging
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from src.config import REGISTRY_DB_PATH, SESSION_MAX_TURNS, SESSION_TTL_HOURS

logger = logging.getLogger("session_manager")

# GEN-08 / Guild privacy rule: never persist full payment card numbers (13-19 digits) or PIN/passwords
_CARD_NUMBER_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_SECRET_VALUE_RE = re.compile(
    r"((?:الرقم\s+السري|كلمة\s+المرور|كلمه\s+المرور|الباسوورد|باسورد|password|pin|cvv)\s*[:=\-]?\s*)\S+",
    re.IGNORECASE,
)


def scrub_stored_message(text: str) -> str:
    """Redact Luhn-valid card numbers and PINs/passwords before storing in SQLite (GEN-08)."""
    from src.core.privacy import scrub_sensitive

    return scrub_sensitive(text)[0]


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
        from src.cache_db.sqlite_utils import ensure_sqlite_schema

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            ensure_sqlite_schema(conn, "session_memory", self._create_tables)
            yield conn
        finally:
            conn.close()

    @staticmethod
    def _create_tables(conn: sqlite3.Connection) -> None:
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
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS session_memory (
                session_id TEXT PRIMARY KEY,
                memory_json TEXT NOT NULL DEFAULT '{}',
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        conn.commit()

    def _init_db(self):
        with self._lock, self._connection() as conn:
            self._create_tables(conn)

    def get_history(
        self,
        session_id: str,
        limit: int = SESSION_MAX_TURNS,
        ttl_hours: int = SESSION_TTL_HOURS,
    ) -> List[Dict[str, str]]:
        """Retrieve recent non-expired conversation history formatted as role/content dicts."""
        if not session_id:
            return []

        # Each turn is user + assistant, so max items is limit * 2
        fetch_limit = max(1, limit * 2)
        cutoff = (datetime.utcnow() - timedelta(hours=ttl_hours)).strftime("%Y-%m-%d %H:%M:%S")

        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT role, content
                FROM chat_sessions
                WHERE session_id = ? AND created_at >= ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, cutoff, fetch_limit),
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

        clean_content = scrub_stored_message(str(content).strip())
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
                content = scrub_stored_message(str(turn.get("content", "")).strip())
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
        """Clear all messages and long-term memory for a given session."""
        if not session_id:
            return
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM chat_sessions WHERE session_id = ?", (session_id,))
            cursor.execute("DELETE FROM session_memory WHERE session_id = ?", (session_id,))
            conn.commit()

    clear_session = clear

    def cleanup_old_sessions(self, hours: int = SESSION_TTL_HOURS) -> int:
        """Purge sessions and memory older than configured TTL."""
        cutoff = (datetime.utcnow() - timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM chat_sessions WHERE created_at < ?", (cutoff,))
            deleted = cursor.rowcount
            cursor.execute("DELETE FROM session_memory WHERE updated_at < ?", (cutoff,))
            conn.commit()
            return deleted

    # ------------------------------------------------------------------ #
    # Structured Long-Term Session Memory (persists across turns/restarts)
    # ------------------------------------------------------------------ #
    def get_memory(self, session_id: str) -> Dict[str, Any]:
        if not session_id:
            return {}
        with self._lock, self._connection() as conn:
            row = conn.execute(
                "SELECT memory_json FROM session_memory WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if not row:
            return {}
        try:
            data = json.loads(row["memory_json"] or "{}")
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_memory(self, session_id: str, data: Dict[str, Any]) -> None:
        if not session_id:
            return
        payload = json.dumps(data, ensure_ascii=False)
        with self._lock, self._connection() as conn:
            conn.execute(
                """
                INSERT INTO session_memory (session_id, memory_json, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(session_id) DO UPDATE SET
                    memory_json = excluded.memory_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (session_id, payload),
            )
            conn.commit()

    def update_memory(self, session_id: str, patch: Dict[str, Any]) -> Dict[str, Any]:
        if not session_id or not patch:
            return self.get_memory(session_id)
        mem = self.get_memory(session_id)
        for key, val in patch.items():
            if key in ("user_profile", "facts") and isinstance(val, dict):
                cur = dict(mem.get(key) or {})
                for k2, v2 in val.items():
                    if v2 is not None and v2 != "":
                        cur[k2] = v2
                mem[key] = cur
            elif val is None:
                mem.pop(key, None)
            else:
                mem[key] = val
        self._save_memory(session_id, mem)
        return mem

    def set_pending_offer(self, session_id: str, offer: Optional[Dict[str, Any]]) -> None:
        if not session_id:
            return
        if offer is None:
            self.update_memory(session_id, {"pending_offer": None})
        else:
            self.update_memory(session_id, {"pending_offer": {"ts": time.time(), "offer": offer}})

    def get_pending_offer(
        self, session_id: str, pop: bool = False, ttl_sec: int = 3600
    ) -> Optional[Dict[str, Any]]:
        if not session_id:
            return None
        mem = self.get_memory(session_id)
        entry = mem.get("pending_offer")
        if not isinstance(entry, dict):
            return None
        ts = float(entry.get("ts") or 0.0)
        offer = entry.get("offer")
        if pop or (time.time() - ts >= ttl_sec):
            self.update_memory(session_id, {"pending_offer": None})
        if time.time() - ts < ttl_sec and isinstance(offer, dict):
            return offer
        return None

    def set_last_ticket(self, session_id: str, ticket_id: Any, department: str) -> None:
        if not session_id or ticket_id is None:
            return
        self.update_memory(
            session_id,
            {"last_ticket": {"ts": time.time(), "ticket_id": ticket_id, "department": department}},
        )

    def get_last_ticket(
        self, session_id: str, ttl_sec: int = 3600
    ) -> Optional[Tuple[float, Any, str]]:
        if not session_id:
            return None
        mem = self.get_memory(session_id)
        entry = mem.get("last_ticket")
        if not isinstance(entry, dict):
            return None
        ts = float(entry.get("ts") or 0.0)
        if time.time() - ts < ttl_sec and entry.get("ticket_id") is not None:
            return ts, entry.get("ticket_id"), str(entry.get("department") or "")
        return None

    @staticmethod
    def extract_owner_id(user: Optional[Dict[str, Any]]) -> str:
        """Extract canonical authenticated owner identifier from a user context dict."""
        if not isinstance(user, dict):
            return ""
        for key in ("engineer_number", "p_eng_key", "national_id", "user_id"):
            val = user.get(key)
            if val is not None:
                s = str(val).strip().lstrip("#")
                if s and s.lower() not in ("none", "null", "0", "undefined", "guest", "anonymous"):
                    return s
        return ""

    def get_owner(self, session_id: Optional[str]) -> str:
        if not session_id:
            return ""
        mem = self.get_memory(session_id)
        owner = str(mem.get("owner_id") or "").strip()
        if owner:
            return owner
        return self.extract_owner_id(mem.get("user_profile"))

    def assert_session_access(
        self,
        session_id: Optional[str],
        caller_owner_id: str = "",
        *,
        is_internal: bool = False,
    ) -> bool:
        """Anti-IDOR guard: verify the caller is allowed to access/modify ``session_id``.

        - If the session has no bound owner_id, access is allowed (backward-compatible anonymous sessions).
        - If the session IS bound to an owner_id:
          * A caller with a DIFFERENT non-empty owner_id is ALWAYS denied.
          * A non-internal caller with NO owner_id is denied.
          * The matching owner (or trusted internal backend without conflicting owner) is allowed.
        """
        if not session_id:
            return True
        bound_owner = self.get_owner(session_id)
        if not bound_owner:
            return True
        caller = (caller_owner_id or "").strip().lstrip("#")
        if caller:
            return caller == bound_owner
        return bool(is_internal)

    def remember_user_context(
        self, session_id: Optional[str], user: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Merge current request user dict with persisted session user_profile (with owner binding)."""
        cur_user = dict(user or {})
        if not session_id:
            return cur_user
        mem = self.get_memory(session_id)
        bound_owner = str(mem.get("owner_id") or "").strip() or self.extract_owner_id(mem.get("user_profile"))
        caller_owner = self.extract_owner_id(cur_user)
        if bound_owner and caller_owner and caller_owner != bound_owner:
            raise PermissionError("Session belongs to a different user identity")

        stored = dict(mem.get("user_profile") or {})
        changed = False
        patch: Dict[str, Any] = {}
        if caller_owner and not bound_owner:
            patch["owner_id"] = caller_owner
            changed = True
        for k, v in cur_user.items():
            if str(k).startswith("_"):
                continue
            if v is not None and v != "" and stored.get(k) != v:
                stored[k] = v
                changed = True
        if changed:
            patch["user_profile"] = stored
            self.update_memory(session_id, patch)
        merged = {**stored, **cur_user}
        return merged

    def format_memory_context(self, session_id: Optional[str]) -> str:
        if not session_id:
            return ""
        mem = self.get_memory(session_id)
        facts = mem.get("facts") or {}
        bits = [f"{k}: {v}" for k, v in facts.items() if v]
        if mem.get("summary"):
            bits.append(f"earlier summary: {mem['summary']}")
        return "; ".join(bits)


def get_session_manager() -> SessionManager:
    return SessionManager.get_instance()
