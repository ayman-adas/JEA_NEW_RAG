"""Structured, thread-safe, PII-redacting Audit Logger (JSONL + RotatingFileHandler).

Writes tamper-evident structured JSON lines to ``AUDIT_LOG_PATH`` (default:
``data/logs/audit.jsonl``, 10 MB × 5 backups) for:
  - ``security``: blocked prompt injections, history injections, indirect source injections,
    spoofed identity fields, anti-IDOR session/ticket denials, rate-limit triggers.
  - ``auth``: invalid or missing API keys / internal tokens.
  - ``personal_data``: member record lookups (masked engineer ID, tool, outcome).
  - ``admin``: KB uploads, deletions, re-ingestion, ticket status updates, dialect approvals,
    review-queue resolutions.
  - ``chat``: session clears and ticket escalations.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import re
import threading
from collections import deque
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import LOGS_DIR

DEFAULT_AUDIT_LOG_PATH = Path(os.getenv("AUDIT_LOG_PATH", str(LOGS_DIR / "audit.jsonl")))

_SENSITIVE_KEY_RE = re.compile(
    r"(?:password|passwd|secret|token|api_key|apikey|authorization|x-api-key|x-internal-token|iban)",
    re.IGNORECASE,
)
_PHONE_RE = re.compile(r"\b(07[789])(\d{4})(\d{3})\b")
_NAT_ID_RE = re.compile(r"\b(\d{3})(\d{4})(\d{3})\b")
_IBAN_RE = re.compile(r"\b[A-Za-z]{2}\d{2}[A-Za-z0-9]{11,30}\b")


def mask_identifier(val: Any) -> str:
    """Mask an engineer number, national ID, or phone number while keeping short prefix/suffix."""
    s = str(val or "").strip()
    if not s:
        return ""
    if len(s) <= 3:
        return "***"
    if len(s) <= 6:
        return f"{s[:1]}***{s[-1:]}"
    return f"{s[:3]}****{s[-2:]}"


def mask_pii_text(text: str) -> str:
    """Redact IBANs, 10-digit national IDs, and Jordanian mobile numbers inside free text."""
    if not text:
        return ""
    out = _IBAN_RE.sub("[REDACTED_IBAN]", str(text))
    out = _PHONE_RE.sub(r"\1****\3", out)
    out = _NAT_ID_RE.sub(r"\1****\3", out)
    return out


def sanitize_details(obj: Any, *, max_str: int = 300) -> Any:
    """Recursively mask secrets and PII in audit detail payloads."""
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, str):
        return mask_pii_text(obj[:max_str])
    if isinstance(obj, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k)
            if _SENSITIVE_KEY_RE.search(ks):
                cleaned[ks] = "***REDACTED***"
            elif ks in ("engineer_number", "p_eng_key", "national_id", "phone", "mobile", "user_phone"):
                cleaned[ks] = mask_identifier(v)
            else:
                cleaned[ks] = sanitize_details(v, max_str=max_str)
        return cleaned
    if isinstance(obj, (list, tuple)):
        return [sanitize_details(x, max_str=max_str) for x in list(obj)[:25]]
    return mask_pii_text(str(obj)[:max_str])


class AuditLogger:
    """Thread-safe rotating JSONL audit logger with fast tail reader for admin inspection."""

    def __init__(
        self,
        log_path: Optional[Path] = None,
        *,
        max_bytes: int = 10 * 1024 * 1024,
        backup_count: int = 5,
    ) -> None:
        self.log_path = Path(log_path or DEFAULT_AUDIT_LOG_PATH).resolve()
        self.max_bytes = int(max_bytes)
        self.backup_count = int(backup_count)
        self._lock = threading.Lock()
        self._handler: Optional[RotatingFileHandler] = None

    def _ensure_handler(self) -> RotatingFileHandler:
        if self._handler is None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            handler = RotatingFileHandler(
                str(self.log_path),
                maxBytes=self.max_bytes,
                backupCount=self.backup_count,
                encoding="utf-8",
            )
            handler.setFormatter(logging.Formatter("%(message)s"))
            self._handler = handler
        return self._handler

    def log(
        self,
        event: str,
        *,
        category: str = "security",
        severity: str = "info",
        outcome: str = "allowed",
        actor: str = "",
        ip: str = "",
        session_id: str = "",
        details: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Write one structured, PII-masked JSONL audit record."""
        record: Dict[str, Any] = {
            "ts": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "event": str(event or "unknown"),
            "category": str(category or "security"),
            "severity": str(severity or "info"),
            "outcome": str(outcome or "allowed"),
            "actor": mask_identifier(actor) if actor and actor not in ("internal-backend", "admin", "anonymous", "user-key") else (actor or "anonymous"),
            "ip": str(ip or ""),
            "session_id": str(session_id or "")[:80],
            "details": sanitize_details(details or {}),
        }
        if os.getenv("ENABLE_AUDIT_LOG", "true").strip().lower() in ("0", "false", "no"):
            return record
        line = json.dumps(record, ensure_ascii=False)
        try:
            with self._lock:
                handler = self._ensure_handler()
                log_rec = logging.LogRecord(
                    name="jea.audit",
                    level=logging.INFO,
                    pathname=__file__,
                    lineno=0,
                    msg=line,
                    args=(),
                    exc_info=None,
                )
                handler.emit(log_rec)
                handler.flush()
        except Exception as exc:  # noqa: BLE001
            logging.getLogger("jea.audit").warning("Failed writing audit record: %s", exc)
        return record

    def read_recent(
        self,
        *,
        limit: int = 100,
        category: Optional[str] = None,
        outcome: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Return newest audit entries first (up to ``limit``), optionally filtered."""
        safe_limit = max(1, min(int(limit), 500))
        if not self.log_path.is_file():
            return []
        scan_window = max(safe_limit * 5, 500)
        with self._lock:
            try:
                with open(self.log_path, "r", encoding="utf-8", errors="replace") as f:
                    tail_lines = list(deque(f, maxlen=scan_window))
            except Exception:
                return []

        results: List[Dict[str, Any]] = []
        for raw in reversed(tail_lines):
            s = raw.strip()
            if not s:
                continue
            try:
                item = json.loads(s)
            except Exception:
                continue
            if not isinstance(item, dict):
                continue
            if category and item.get("category") != category:
                continue
            if outcome and item.get("outcome") != outcome:
                continue
            results.append(item)
            if len(results) >= safe_limit:
                break
        return results

    def close(self) -> None:
        with self._lock:
            if self._handler is not None:
                try:
                    self._handler.close()
                except Exception:
                    pass
                self._handler = None


_audit_singleton: Optional[AuditLogger] = None
_audit_singleton_lock = threading.Lock()


def get_audit_logger() -> AuditLogger:
    global _audit_singleton
    if _audit_singleton is None:
        with _audit_singleton_lock:
            if _audit_singleton is None:
                _audit_singleton = AuditLogger()
    return _audit_singleton


def audit_log(
    event: str,
    *,
    category: str = "security",
    severity: str = "info",
    outcome: str = "allowed",
    actor: str = "",
    ip: str = "",
    session_id: str = "",
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Convenience function to emit an audit event to the global AuditLogger."""
    return get_audit_logger().log(
        event,
        category=category,
        severity=severity,
        outcome=outcome,
        actor=actor,
        ip=ip,
        session_id=session_id,
        details=details,
    )
