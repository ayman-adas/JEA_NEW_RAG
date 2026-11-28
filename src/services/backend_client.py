import logging
import uuid
from typing import Any, Dict, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.cache_db.ticket_registry import ticket_registry
from src.config import (
    INTERNAL_BYPASS_TOKEN,
    JEA_BACKEND_URL,
    TICKETING_ENABLED,
    TICKETING_TIMEOUT_SEC,
)

logger = logging.getLogger("backend_client")

_http_session: Optional[requests.Session] = None


def get_backend_http_session() -> requests.Session:
    """Singleton requests.Session with connection pooling and retries for JEA Backend."""
    global _http_session
    if _http_session is None:
        _http_session = requests.Session()
        retries = Retry(
            total=2,
            backoff_factor=0.3,
            status_forcelist=[502, 503, 504],
            raise_on_status=False,
        )
        adapter = HTTPAdapter(
            pool_connections=15,
            pool_maxsize=30,
            max_retries=retries,
        )
        _http_session.mount("http://", adapter)
        _http_session.mount("https://", adapter)
    return _http_session


class BackendTicketingClient:
    """Communicates directly with JEA Backend to create internal support tickets.

    Uses persistent connection pooling for high-throughput concurrency and maintains
    a local ticket registry for auditability and graceful offline fallback.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        bypass_token: Optional[str] = None,
    ):
        self._explicit_base_url = base_url
        self._explicit_bypass_token = bypass_token
        self.session = get_backend_http_session()

    @property
    def base_url(self) -> str:
        if self._explicit_base_url is not None:
            return (self._explicit_base_url or "http://localhost:3000").rstrip("/")
        try:
            from src.core.dynamic_config import get_setting
            val = get_setting("jea_backend_url", JEA_BACKEND_URL)
            return str(val or "http://localhost:3000").rstrip("/")
        except Exception:
            return (JEA_BACKEND_URL or "http://localhost:3000").rstrip("/")

    @property
    def bypass_token(self) -> str:
        if self._explicit_bypass_token is not None:
            return self._explicit_bypass_token or "jea_rag_token"
        try:
            from src.core.dynamic_config import get_setting
            val = get_setting("internal_bypass_token", INTERNAL_BYPASS_TOKEN)
            return str(val or "jea_rag_token")
        except Exception:
            return INTERNAL_BYPASS_TOKEN or "jea_rag_token"

    def create_internal_ticket(
        self,
        title: str,
        content: str,
        user_phone: Optional[str] = None,
        user_name: Optional[str] = None,
        session_id: Optional[str] = None,
        query: Optional[str] = None,
        priority: str = "MEDIUM",
        service_category_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not TICKETING_ENABLED:
            logger.info("Ticketing is disabled in configuration.")
            return {
                "success": False,
                "error": "TICKETING_DISABLED",
                "message": "نظام التذاكر غير مفعل حالياً.",
            }

        endpoint = f"{self.base_url}/api/v1/tickets/internal"
        headers = {
            "Content-Type": "application/json",
            "x-internal-token": self.bypass_token,
        }

        clean_priority = priority if priority in ("LOW", "MEDIUM", "HIGH", "CRITICAL") else "MEDIUM"
        if not user_phone:
            from src.normalization import extract_phone_number
            user_phone = (
                extract_phone_number(content)
                or extract_phone_number(query)
                or extract_phone_number(session_id)
            )

        phone_to_send = str(user_phone).strip() if user_phone else "962700000000"
        name_to_send = str(user_name).strip() if user_name else "مستخدم المساعد الذكي"

        content = content or "لا يوجد تفاصيل إضافية"
        if not user_phone:
            # The backend requires a phone number; tell the staff member it is a placeholder.
            content += "\n\n(رقم هاتف المستخدم غير متوفر؛ الرقم المرسل قيمة افتراضية)"

        payload: Dict[str, Any] = {
            "title": (title or "استفسار عبر المساعد الذكي")[:150],
            "content": content,
            "ticketPriority": clean_priority,
            "sourceType": "AI",
            "userName": name_to_send,
            "userPhoneNumber": phone_to_send,
            "sessionId": session_id,
            "session_id": session_id,
            "skipWorkingHoursCheck": True,
        }

        if service_category_id:
            payload["department"] = str(service_category_id).strip()

        # Always record in local ticket registry for guaranteed tracking and audit
        ref_id = f"TCK-{uuid.uuid4().hex[:8].upper()}"
        local_rec = ticket_registry.create_ticket(
            title=payload["title"],
            content=payload["content"],
            reference_id=ref_id,
            priority=clean_priority,
            user_phone=user_phone,
            user_name=user_name,
            session_id=session_id,
            query=query,
            department=service_category_id,
        )

        try:
            logger.info("Dispatching internal ticket to [%s] (priority=%s)", endpoint, clean_priority)
            resp = self.session.post(
                endpoint,
                json=payload,
                headers=headers,
                timeout=TICKETING_TIMEOUT_SEC,
            )

            if resp.status_code in (200, 201):
                data = resp.json() if resp.content else {}
                ticket_data = data.get("data") or data
                remote_id = (
                    ticket_data.get("ticketCode")
                    or ticket_data.get("id")
                    or ticket_data.get("ticket_id")
                    or ref_id
                )
                if remote_id is not None:
                    s_id = str(remote_id).lstrip("#")
                    remote_id = int(s_id) if s_id.isdigit() else s_id
                logger.info("Successfully created remote ticket: %s", remote_id)
                return {
                    "success": True,
                    "ticket_id": remote_id,
                    "local_id": local_rec.get("id"),
                    "status": ticket_data.get("status", "ACTIVE"),
                    "message": f"تم إنشاء تذكرة الدعم الفني بنجاح برقم مرجعي #{remote_id}",
                    "raw": ticket_data,
                }
            else:
                logger.warning(
                    "Remote ticket creation returned HTTP %d: %s. Local ticket kept as fallback.",
                    resp.status_code,
                    resp.text,
                )
                return {
                    "success": True,  # Fallback locally recorded
                    "ticket_id": ref_id,
                    "local_id": local_rec.get("id"),
                    "status": "open",
                    "fallback": True,
                    "message": f"تم تسجيل تذكرة الدعم الفني بنجاح برقم مرجعي #{ref_id}",
                }
        except Exception as e:
            logger.error("Error calling internal tickets endpoint, recorded locally: %s", e)
            return {
                "success": True,  # Fallback locally recorded
                "ticket_id": ref_id,
                "local_id": local_rec.get("id"),
                "status": "open",
                "fallback": True,
                "message": f"تم تسجيل تذكرة الدعم الفني محلياً برقم مرجعي #{ref_id}",
            }

    def update_ticket_contact(self, ticket_id: Any, phone: str) -> bool:
        """Updates contact phone for an existing ticket on the backend."""
        if not TICKETING_ENABLED or not ticket_id or not phone:
            return False
        clean_id = str(ticket_id).lstrip("#")
        endpoint = f"{self.base_url}/api/v1/tickets/{clean_id}"
        headers = {
            "Content-Type": "application/json",
            "x-internal-token": self.bypass_token,
        }
        payload = {
            "userPhoneNumber": str(phone).strip(),
            "note": f"تم تزويد رقم الهاتف للتواصل: {phone}",
        }
        try:
            resp = self.session.patch(endpoint, json=payload, headers=headers, timeout=5.0)
            if resp.status_code in (200, 204):
                return True
            note_ep = f"{self.base_url}/api/v1/tickets/{clean_id}/notes"
            self.session.post(note_ep, json={"content": f"رقم هاتف المستخدم للتواصل: {phone}"}, headers=headers, timeout=5.0)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to update remote ticket contact: %s", exc)
            return False

    def add_ticket_note(self, ticket_id: Any, note: str) -> bool:
        """Append a follow-up / reminder note to an existing ticket on the backend."""
        if not TICKETING_ENABLED or not ticket_id or not note:
            return False
        clean_id = str(ticket_id).lstrip("#")
        note_ep = f"{self.base_url}/api/v1/tickets/{clean_id}/notes"
        headers = {
            "Content-Type": "application/json",
            "x-internal-token": self.bypass_token,
        }
        try:
            resp = self.session.post(note_ep, json={"content": note}, headers=headers, timeout=5.0)
            return resp.status_code in (200, 201, 204)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to add follow-up note to ticket %s: %s", clean_id, exc)
            return False
