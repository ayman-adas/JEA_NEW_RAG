"""Shared SQLite schema self-healing helpers for registry-backed stores."""

from __future__ import annotations

import sqlite3
from typing import Callable


def ensure_sqlite_schema(
    conn: sqlite3.Connection,
    required_table: str,
    create_fn: Callable[[sqlite3.Connection], None],
) -> None:
    """Create tables via ``create_fn`` if ``required_table`` is missing on ``conn``.

    Guards long-lived singletons (SessionManager, TicketRegistry, FeedbackStore,
    DocumentRegistry) against another process deleting or recreating the shared
    SQLite database while the server is running.
    """
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (required_table,),
    ).fetchone()
    if row is None:
        create_fn(conn)
        conn.commit()
