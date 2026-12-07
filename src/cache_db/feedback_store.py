"""SQLite-backed Learning Loop store (Adaptive RAG Phase 3).

Provides three tables on top of ``REGISTRY_DB_PATH`` (WAL mode, thread-safe):
  1. ``user_feedback``: member ratings (+1 helpful / -1 unhelpful) and optional comments.
  2. ``dialect_dictionary``: learned Jordanian/colloquial -> MSA rewrites (admin-reviewed
     before active lookup, preventing unvetted automatic drift).
  3. ``review_queue``: declined (not_found / low_confidence) and low-rated questions for
     administrator review, threshold calibration, and evaluation set growth.
"""

from __future__ import annotations

import datetime as _dt
import re
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from src.config import REGISTRY_DB_PATH
from src.normalization import normalize_arabic

_PUNCT_RE = re.compile(r"[؟?!.,،؛:\"'()\[\]{}\-–—_]+")


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _norm_key(text: str) -> str:
    cleaned = _PUNCT_RE.sub(" ", normalize_arabic(text or ""))
    return " ".join(cleaned.split()).strip().lower()


class FeedbackStore:
    """Thread-safe SQLite store for user feedback, learned dialect rewrites, and admin review queue."""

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
            ensure_sqlite_schema(conn, "review_queue", self._create_tables)
            yield conn
        finally:
            conn.close()

    @staticmethod
    def _create_tables(conn: sqlite3.Connection) -> None:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS user_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT DEFAULT '',
                question TEXT NOT NULL,
                answer TEXT DEFAULT '',
                rating INTEGER NOT NULL,
                comment TEXT DEFAULT '',
                route TEXT DEFAULT '',
                action TEXT DEFAULT '',
                confidence REAL DEFAULT 0.0,
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS dialect_dictionary (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dialect_key TEXT UNIQUE NOT NULL,
                original_phrase TEXT NOT NULL,
                msa_rewrite TEXT NOT NULL,
                approved INTEGER DEFAULT 0,
                hit_count INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS review_queue (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                answer TEXT DEFAULT '',
                reason TEXT NOT NULL,
                route TEXT DEFAULT '',
                confidence REAL DEFAULT 0.0,
                session_id TEXT DEFAULT '',
                status TEXT DEFAULT 'pending',
                admin_notes TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                resolved_at TEXT DEFAULT ''
            )
        """)
        conn.commit()

    def _init_db(self) -> None:
        with self._lock, self._connection() as conn:
            self._create_tables(conn)

    # ── 1. User Feedback ──────────────────────────────────────────────────────

    def add_feedback(
        self,
        question: str,
        rating: int,
        *,
        answer: str = "",
        comment: str = "",
        session_id: str = "",
        route: str = "",
        action: str = "",
        confidence: float = 0.0,
    ) -> Dict[str, Any]:
        """Record a user rating (+1 helpful, -1 unhelpful). Negative ratings enqueue for admin review."""
        now = _utc_now()
        norm_rating = 1 if int(rating) > 0 else -1
        with self._lock, self._connection() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO user_feedback
                    (session_id, question, answer, rating, comment, route, action, confidence, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id or "", question.strip(), answer or "", norm_rating,
                 comment or "", route or "", action or "", float(confidence or 0.0), now),
            )
            feedback_id = cur.lastrowid
            review_id = None
            if norm_rating < 0:
                cur.execute(
                    """
                    INSERT INTO review_queue
                        (question, answer, reason, route, confidence, session_id, status, admin_notes, created_at)
                    VALUES (?, ?, 'low_rating', ?, ?, ?, 'pending', ?, ?)
                    """,
                    (question.strip(), answer or "", route or "", float(confidence or 0.0),
                     session_id or "", comment or "", now),
                )
                review_id = cur.lastrowid
            conn.commit()
        return {
            "id": feedback_id,
            "rating": norm_rating,
            "queued_for_review": review_id is not None,
            "review_id": review_id,
            "created_at": now,
        }

    def list_feedback(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock, self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM user_feedback ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
            return [dict(r) for r in rows]

    # ── 2. Learned Dialect Dictionary ─────────────────────────────────────────

    def lookup_dialect(self, phrase: str, *, approved_only: bool = True) -> Optional[str]:
        """Return cached MSA rewrite for a dialect phrase if present (and approved)."""
        key = _norm_key(phrase)
        if not key:
            return None
        with self._lock, self._connection() as conn:
            sql = "SELECT id, msa_rewrite FROM dialect_dictionary WHERE dialect_key = ?"
            if approved_only:
                sql += " AND approved = 1"
            row = conn.execute(sql, (key,)).fetchone()
            if not row:
                return None
            conn.execute(
                "UPDATE dialect_dictionary SET hit_count = hit_count + 1, updated_at = ? WHERE id = ?",
                (_utc_now(), row["id"]),
            )
            conn.commit()
            return str(row["msa_rewrite"])

    def record_dialect_rewrite(
        self,
        original_phrase: str,
        msa_rewrite: str,
        *,
        approved: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Store or update a dialect -> MSA rewrite pair."""
        key = _norm_key(original_phrase)
        msa_clean = (msa_rewrite or "").strip()
        if not key or not msa_clean or key == _norm_key(msa_clean):
            return None
        now = _utc_now()
        with self._lock, self._connection() as conn:
            existing = conn.execute(
                "SELECT id, approved FROM dialect_dictionary WHERE dialect_key = ?",
                (key,),
            ).fetchone()
            if existing:
                if existing["approved"] and not approved:
                    # Preserve admin-approved rewrite; never overwrite with unvetted auto-learned text
                    entry_id = existing["id"]
                    new_approved = 1
                    row_msa = conn.execute(
                        "SELECT msa_rewrite FROM dialect_dictionary WHERE id = ?", (entry_id,)
                    ).fetchone()
                    msa_clean = str(row_msa["msa_rewrite"]) if row_msa else msa_clean
                else:
                    new_approved = 1 if (approved or existing["approved"]) else 0
                    conn.execute(
                        """
                        UPDATE dialect_dictionary
                        SET msa_rewrite = ?, approved = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (msa_clean, new_approved, now, existing["id"]),
                    )
                    entry_id = existing["id"]
            else:
                new_approved = 1 if approved else 0
                cur = conn.execute(
                    """
                    INSERT INTO dialect_dictionary
                        (dialect_key, original_phrase, msa_rewrite, approved, hit_count, created_at, updated_at)
                    VALUES (?, ?, ?, ?, 0, ?, ?)
                    """,
                    (key, original_phrase.strip(), msa_clean, new_approved, now, now),
                )
                entry_id = cur.lastrowid
            conn.commit()
        return {
            "id": entry_id,
            "dialect_key": key,
            "original_phrase": original_phrase.strip(),
            "msa_rewrite": msa_clean,
            "approved": bool(new_approved),
        }

    def list_dialect_entries(self, *, approved_only: bool = False, limit: int = 200) -> List[Dict[str, Any]]:
        with self._lock, self._connection() as conn:
            sql = "SELECT * FROM dialect_dictionary"
            if approved_only:
                sql += " WHERE approved = 1"
            sql += " ORDER BY approved DESC, hit_count DESC, id DESC LIMIT ?"
            rows = conn.execute(sql, (max(1, int(limit)),)).fetchall()
            return [dict(r) for r in rows]

    def approve_dialect_entry(self, entry_id: int, approved: bool = True) -> bool:
        with self._lock, self._connection() as conn:
            cur = conn.execute(
                "UPDATE dialect_dictionary SET approved = ?, updated_at = ? WHERE id = ?",
                (1 if approved else 0, _utc_now(), int(entry_id)),
            )
            conn.commit()
            return cur.rowcount > 0

    def delete_dialect_entry(self, entry_id: int) -> bool:
        with self._lock, self._connection() as conn:
            cur = conn.execute("DELETE FROM dialect_dictionary WHERE id = ?", (int(entry_id),))
            conn.commit()
            return cur.rowcount > 0

    # ── 3. Admin Review Queue ─────────────────────────────────────────────────

    def enqueue_review(
        self,
        question: str,
        reason: str,
        *,
        answer: str = "",
        route: str = "",
        confidence: float = 0.0,
        session_id: str = "",
        admin_notes: str = "",
    ) -> int:
        now = _utc_now()
        with self._lock, self._connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO review_queue
                    (question, answer, reason, route, confidence, session_id, status, admin_notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?)
                """,
                (question.strip(), answer or "", reason or "not_found", route or "",
                 float(confidence or 0.0), session_id or "", admin_notes or "", now),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_review_queue(self, status: str = "pending", limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock, self._connection() as conn:
            if status and status != "all":
                rows = conn.execute(
                    "SELECT * FROM review_queue WHERE status = ? ORDER BY id DESC LIMIT ?",
                    (status, max(1, int(limit))),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM review_queue ORDER BY id DESC LIMIT ?",
                    (max(1, int(limit)),),
                ).fetchall()
            return [dict(r) for r in rows]

    def resolve_review_item(self, item_id: int, *, status: str = "resolved", admin_notes: str = "") -> bool:
        eff_status = status if status in ("pending", "resolved", "dismissed") else "resolved"
        with self._lock, self._connection() as conn:
            cur = conn.execute(
                """
                UPDATE review_queue
                SET status = ?, admin_notes = CASE WHEN ? != '' THEN ? ELSE admin_notes END, resolved_at = ?
                WHERE id = ?
                """,
                (eff_status, admin_notes or "", admin_notes or "", _utc_now(), int(item_id)),
            )
            conn.commit()
            return cur.rowcount > 0

    def get_stats(self) -> Dict[str, Any]:
        with self._lock, self._connection() as conn:
            fb_total = conn.execute("SELECT COUNT(*) FROM user_feedback").fetchone()[0]
            fb_pos = conn.execute("SELECT COUNT(*) FROM user_feedback WHERE rating > 0").fetchone()[0]
            fb_neg = conn.execute("SELECT COUNT(*) FROM user_feedback WHERE rating < 0").fetchone()[0]
            dialect_total = conn.execute("SELECT COUNT(*) FROM dialect_dictionary").fetchone()[0]
            dialect_approved = conn.execute("SELECT COUNT(*) FROM dialect_dictionary WHERE approved = 1").fetchone()[0]
            dialect_hits = conn.execute("SELECT COALESCE(SUM(hit_count), 0) FROM dialect_dictionary").fetchone()[0]
            rq_pending = conn.execute("SELECT COUNT(*) FROM review_queue WHERE status = 'pending'").fetchone()[0]
            rq_total = conn.execute("SELECT COUNT(*) FROM review_queue").fetchone()[0]
            return {
                "feedback": {"total": fb_total, "positive": fb_pos, "negative": fb_neg},
                "dialect_dictionary": {
                    "total": dialect_total,
                    "approved": dialect_approved,
                    "total_hits": dialect_hits,
                },
                "review_queue": {"pending": rq_pending, "total": rq_total},
            }


_store_instance: Optional[FeedbackStore] = None
_store_lock = threading.Lock()


def get_feedback_store() -> FeedbackStore:
    global _store_instance
    if _store_instance is None:
        with _store_lock:
            if _store_instance is None:
                _store_instance = FeedbackStore()
    return _store_instance
