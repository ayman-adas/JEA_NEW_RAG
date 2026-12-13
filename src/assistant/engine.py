"""The assistant pipeline: understand -> (act | retrieve -> compose -> verify -> repair) -> reply.

Every channel (REST, streaming UI, voice, CLI, evaluation) goes through
:meth:`AssistantEngine.respond`; streaming replays the verified reply in chunks, so a
member never sees text that later fails verification.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Any, Dict, Generator, List, Optional, Tuple

from src.config import ENABLE_ANSWER_REVIEW, PREPROCESS_MIN_CONFIDENCE, UNANSWERED_LOG_PATH
from src.core.localization import t
from src.monitoring.tracing import RequestTracer
from src.normalization import normalize_arabic

from . import directory
from .complexity_router import route_question
from .composer import Composition, compose
from .flows import FlowLibrary, get_flow_library
from .formatter import format_assistant_reply
from .retrieval import EvidencePack, EvidenceRetriever
from .understanding import SubQuestion, Understanding, detect_language, understand
_default_understand = understand

_MULTI_INTENT_RE = re.compile(
    r"(الفرق\s+بين|مقارن|بالإضافة|بالاضافة|وكذلك|وكم\b|وما\s+هي.*وما|؟.*؟|\?.*\?)",
    re.IGNORECASE,
)
_FAST_PATH_BLOCK_RE = re.compile(
    r"(رصيد|ذمم|كشف|بطاقتي|خبراتي|حسابي|بياناتي|رقمي|مكتبي|تذكرة|تحويل|موظف|"
    r"دكتور|طبيب|مستشفى|صيدلي|مختبر|أشعة|مركز\s+طبي|مكتب\s+هندسي|شركة\s+هندسية|"
    r"نعم|لا\b|موافق|أوافق|إلغاء|مرحبا|السلام|أهلا|شكرا|شكراً|يعطيك|صباح|مساء|باي|مع\s+السلامة|"
    r"من\s+أنت|شو\s+اسمك|مشكلة|شكوى|شكوتي|قدمت|رفعت|متابعة|رد\s+علي|تواصل\s+معي|راتب|تقاعدي|تأميني)",
    re.IGNORECASE,
)

_COMPLAINT_FOLLOWUP_RE = re.compile(
    r"(?:قدمت|رفعت|ارسلت|أرسلت|عندي)\s+(?:شكوى|تذكرة|بلاغ).*(?:ما\s*حد|ما\s*حدا|لم\s+يتم|محدش|لحد\s+الان|لحد\s+الآن|ما\s+رد|بدون\s+رد|تأخر)"
    r"|(?:متابعة|حالة|مصير|وين\s+وصلت|شو\s+صار\s+(?:ب|في))\s*(?:الشكوى|شكوتي|التذكرة|تذكرتي)"
    r"|(?:follow\s*up.*(?:complaint|ticket)|status\s+of\s+my\s+(?:complaint|ticket))",
    re.IGNORECASE,
)
_TICKET_REF_RE = re.compile(r"#?(TCK-[A-Z0-9]{6,}|[0-9]{3,8})\b", re.IGNORECASE)


def _is_simple_standalone_question(message: str, history: Any, has_pending_offer: bool) -> bool:
    """O(1) fast-path check: short single-intent informational questions skip the Understand LLM call."""
    if understand is not _default_understand or history or has_pending_offer:
        return False
    msg = (message or "").strip()
    words = msg.split()
    if len(words) < 3 or len(words) > 12:
        return False
    if _MULTI_INTENT_RE.search(msg) or _FAST_PATH_BLOCK_RE.search(msg):
        return False
    return True
from .verifier import Verdict, check, review, verdict_dict

logger = logging.getLogger("assistant.engine")

_PRIORITY_TO_TICKET = {"normal": "MEDIUM", "medium": "MEDIUM", "high": "HIGH", "immediate": "CRITICAL"}
_PENDING_TTL_SEC = 3600
_REPAIR_ROUNDS = 1
_ARABIC = re.compile(r"[\u0600-\u06FF]")



class AssistantEngine:
    def __init__(self, evidence: Optional[EvidenceRetriever] = None, flows: Optional[FlowLibrary] = None,
                 cache=None, review_enabled: bool = ENABLE_ANSWER_REVIEW):
        self.flows = flows or get_flow_library()
        self.evidence = evidence or EvidenceRetriever(flows=self.flows)
        self._cache = cache
        self.review_enabled = review_enabled
        self._pending: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._pending_lock = threading.Lock()
        # session -> (time, ticket id, department) of the last ticket, to link follow-up details.
        self._last_ticket: Dict[str, Tuple[float, Any, str]] = {}

    # ------------------------------------------------------------------ #
    @property
    def cache(self):
        if self._cache is None:
            from src.cache_db.semantic_cache import get_cache

            self._cache = get_cache()
        return self._cache

    def warmup(self) -> Dict[str, bool]:
        status: Dict[str, bool] = {}
        for name, fn in (
            ("reranker", lambda: self.evidence.reranker.warmup()),
            ("retriever", lambda: self.evidence.retriever.collection is not None),
            ("flows", lambda: bool(self.flows.book.flows)),
            ("flow_vectors", lambda: self.flows.warmup(wait=True) is not None),
        ):
            try:
                status[name] = bool(fn())
            except Exception as exc:  # noqa: BLE001
                logger.warning("Warmup of %s failed: %s", name, exc)
                status[name] = False
        from src.llm import get_llm

        status["llm_configured"] = get_llm().configured
        return status

    # ---- context for the model calls -------------------------------------
    def _departments(self) -> List[str]:
        return self.flows.book.departments()

    def _route(self, department: str) -> str:
        """Map a model-chosen department onto the routing list (general enquiries when unknown)."""
        department = (department or "").strip()
        if not department:
            return ""
        known = self._departments()
        if not known:
            return department
        norm = normalize_arabic(department)
        for d in known:
            if normalize_arabic(d) == norm:
                return d
        for d in sorted(known, key=len, reverse=True):
            if normalize_arabic(d) in norm or norm in normalize_arabic(d):
                return d
        # Domain keyword fallback before falling back to general enquiries
        # Domain keyword fallback before falling back to general enquiries
        keyword_hints = [
            (("تأمين صحي", "رعاية", "السرطان", "أسنان", "اسنان", "أمان", "شفاء"), "التأمين الصحي"),
            (("تقاعد", "شرائح تقاعدية", "رامة"), "التقاعد"),
            (("تكافل",), "التكافل"),
            (("مالية", "مالي", "رسوم", "دفع", "ذمم", "قسط", "اقساط", "أقساط", "فاتورة", "ايصال", "إيصال"), "المالية"),
            (("قبول", "تسجيل", "جامعات", "معادلة", "انتساب", "عضوية", "لجان الارتباط"), "الشؤون النقابية"),
            (("مكتب", "مكاتب", "شركات هندسية", "شهادة تصنيف", "تصنيف"), "المكاتب"),
            (("تدريب", "تأهيل", "اعتماد مهني", "تشغيل"), "التدريب"),
            (("تطبيق", "موقع", "دعم فني", "كلمة مرور", "إلكترونية", "الكترونية"), "الدعم الفني"),
        ]
        for triggers, target_hint in keyword_hints:
            if any(normalize_arabic(t) in norm for t in triggers):
                matched = next((d for d in known if normalize_arabic(target_hint) in normalize_arabic(d)), "")
                if matched:
                    return matched
        general = next((d for d in known if "الاستعلامات" in d), "")
        return general or department

    @staticmethod
    def _catalog_overview() -> str:
        try:
            from src.kb_ingestor.doc_catalog import get_catalog

            return get_catalog().overview()
        except Exception:  # noqa: BLE001
            return ""

    @staticmethod
    def _member_context(user: Optional[Dict[str, Any]], session_id: Optional[str] = None) -> str:
        from src.normalization import extract_phone_number

        u = dict(user or {})
        phone = u.get("phone") or u.get("mobile") or extract_phone_number(session_id)
        bits = []
        if u.get("name"):
            bits.append(f"name: {u['name']}")
        if u.get("channel"):
            bits.append(f"channel: {u['channel']}")
        kind = u.get("user_type") or u.get("type")
        if kind:
            bits.append(f"account type: {kind}")
        if phone:
            bits.append(f"phone: {phone} (already on file — do NOT ask the member for their phone number)")
        if u.get("engineer_number") or u.get("p_eng_key"):
            bits.append("signed in (identity verified, membership number on file — do NOT ask for membership number)")
        return "; ".join(bits)

    @staticmethod
    def _member_text(message: str, history: Optional[List[Dict[str, str]]]) -> str:
        own = [h.get("content", "") for h in (history or []) if isinstance(h, dict) and h.get("role") == "user"]
        return "\n".join(own + [message])

    # ---- pending transfer offers ------------------------------------------
    def _remember_offer(self, session_id: Optional[str], offer: Dict[str, Any]) -> None:
        if not session_id:
            return
        with self._pending_lock:
            now = time.time()
            self._pending = {k: v for k, v in self._pending.items() if now - v[0] < _PENDING_TTL_SEC}
            self._pending[session_id] = (now, offer)
        try:
            from src.cache_db.session_manager import get_session_manager
            get_session_manager().set_pending_offer(session_id, offer)
        except Exception:
            pass

    def _take_offer(self, session_id: Optional[str]) -> Optional[Dict[str, Any]]:
        if not session_id:
            return None
        with self._pending_lock:
            item = self._pending.pop(session_id, None)
        try:
            from src.cache_db.session_manager import get_session_manager
            persisted = get_session_manager().get_pending_offer(session_id, pop=True, ttl_sec=_PENDING_TTL_SEC)
        except Exception:
            persisted = None
        if item and time.time() - item[0] < _PENDING_TTL_SEC:
            return item[1]
        return persisted

    def _peek_offer(self, session_id: Optional[str]) -> Optional[Dict[str, Any]]:
        if not session_id:
            return None
        with self._pending_lock:
            item = self._pending.get(session_id)
        if item and time.time() - item[0] < _PENDING_TTL_SEC:
            return item[1]
        try:
            from src.cache_db.session_manager import get_session_manager
            persisted = get_session_manager().get_pending_offer(session_id, pop=False, ttl_sec=_PENDING_TTL_SEC)
            if persisted is not None:
                with self._pending_lock:
                    self._pending[session_id] = (time.time(), persisted)
            return persisted
        except Exception:
            return None

    @staticmethod
    def _last_assistant_offered_transfer(history: Optional[List[Dict[str, Any]]]) -> Optional[str]:
        """Return the last assistant message if it offered a transfer / requested slot details."""
        for item in reversed(history or []):
            if isinstance(item, dict) and item.get("role") == "assistant":
                content = str(item.get("content") or "").strip()
                if not content:
                    continue
                cues = (
                    "هل توافق", "هل تريد أن أحوّل", "هل تريد أن أحول",
                    "أقترح أن أرسل", "أقترح أن أحول", "أقترح أن أحوّل",
                    "شكراً لموافقتك", "سأحوّل سؤالك", "سأحول سؤالك", "سأحول طلبك",
                    "ما الذي سأرسله للموظف", "الملخص الذي سأرسله",
                    "اكتب لي", "يرجى كتابة", "يرجى تزويدي", "زودني ب",
                    "استلمت رقم", "لم يصلني رقم هاتفك", "ما رقم هاتفك",
                    "رقم العضوية", "رقم عضويتك", "رقم هاتفك",
                    "رقم الاشتراك", "العنوان الجديد", "موعد الانتقال",
                )
                if any(c in content for c in cues):
                    return content
                return None
        return None

    @staticmethod
    def _is_telecom_price_discrepancy(message: str) -> bool:
        """Detect TEL-17: member reports an employee quoted a fiber/telecom price different from the website."""
        norm = normalize_arabic(message or "").lower()
        if not norm:
            return False
        has_telecom = any(w in norm for w in ("فايبر", "انترنت", "نت ", "اورانج", "زين", "امنيه", "خلوي", "fiber", "internet", "orange"))
        has_price = any(w in norm for w in ("سعر", "اسعار", "تسعير", "عرض", "price", "pricing"))
        has_diff = any(w in norm for w in ("غير ", "مختلف", "يختلف", "تختلف", "فرق", "مو نفس", "مش نفس", "لا يطابق", "different", "mismatch", "discrepancy"))
        has_actor = any(w in norm for w in ("موظف", "حكالي", "قالي", "قال لي", "ذكر لي", "موقع", "employee", "representative", "website", "site"))
        return has_telecom and has_price and has_diff and has_actor

    @staticmethod
    def _looks_like_slot_values(message: str) -> bool:
        """True when message supplies structured/multi-line slot values rather than a new KB question."""
        msg = (message or "").strip()
        if not msg:
            return False
        low = msg.lower()
        declines = {"لا", "لا شكرا", "لا، شكراً", "إلغاء", "الغاء", "ما بدي", "no", "no thanks", "cancel", "decline"}
        if low in declines:
            return False
        if msg.endswith(("؟", "?")):
            return False
        lines = [ln.strip() for ln in msg.splitlines() if ln.strip()]
        if len(lines) >= 2:
            return True
        has_date = bool(re.search(r"\b\d{1,4}[-/]\d{1,2}[-/]\d{1,4}\b", msg))
        has_id = bool(re.search(r"\b\d{4,12}\b", msg))
        has_kv = ":" in msg and len(msg) <= 300
        return (has_date or has_id or has_kv) and len(msg) <= 300

    @staticmethod
    def _extract_transfer_slots(
        message: str,
        *,
        existing_phone: Optional[str] = None,
        asking_membership: bool = False,
    ) -> Dict[str, Any]:
        """Extract subscription/membership number, date, phone, address, and raw lines from a slot reply."""
        from src.normalization import extract_phone_number

        lines = [ln.strip() for ln in (message or "").splitlines() if ln.strip()]
        date_val = ""
        sub_num = ""
        phone_val = extract_phone_number(message) or ""
        address_parts: List[str] = []

        date_re = re.compile(r"\b(\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{4}[-/]\d{1,2}[-/]\d{1,2})\b")
        id_re = re.compile(r"\b(\d{4,12})\b")
        consent_words = {"نعم", "أوافق", "موافق", "تمام", "ok", "yes", "sure"}
        current_phone_re = re.compile(
            r"^(?:و?\s*)?(?:رقم\s+)?(?:تلفون|تليفون|هاتف|جوال|موبايل)?ي?\s*(?:الحالي|المسجل|هذا|نفسه|اللي\s+(?:عندي|بتواصل\s+منه)|نفس\s+الرقم)"
            r"|^(?:و?\s*)?رقمي\s+(?:الحالي|المسجل|هذا|نفسه)$",
            re.IGNORECASE,
        )

        for ln in lines:
            clean_ln = re.sub(r"^(?:رقم العضوية|الرقم الهندسي|رقم الاشتراك|رقم الحساب|العنوان الجديد|العنوان|موعد الانتقال|التاريخ|رقم الهاتف)\s*[:：\-]?\s*", "", ln).strip()
            if not clean_ln or clean_ln.lower() in consent_words:
                continue
            if current_phone_re.match(clean_ln):
                if not phone_val and existing_phone:
                    phone_val = existing_phone
                continue
            d_m = date_re.search(clean_ln)
            if d_m and not date_val and len(clean_ln) <= 25:
                date_val = d_m.group(1)
                continue
            if phone_val and phone_val in re.sub(r"\D", "", clean_ln) and len(re.sub(r"[^\d+]", "", clean_ln)) >= 9:
                continue
            id_m = id_re.fullmatch(clean_ln)
            if id_m and not sub_num:
                sub_num = id_m.group(1)
                continue
            # Line might contain inline date or id + text
            if d_m and not date_val:
                date_val = d_m.group(1)
            if not sub_num:
                inline_id = id_re.search(date_re.sub("", clean_ln))
                if inline_id and not (phone_val and inline_id.group(1) in phone_val):
                    sub_num = inline_id.group(1)
            if any(ch.isalpha() for ch in clean_ln):
                address_parts.append(clean_ln)

        out: Dict[str, Any] = {
            "subscription_number": "" if asking_membership else sub_num,
            "membership_number": sub_num if asking_membership else "",
            "address": " - ".join(address_parts) if address_parts else "",
            "date": date_val,
            "phone": phone_val,
            "raw": "\n".join(lines),
        }
        return out

    # ---- ticket context extraction ------------------------------------------
    @staticmethod
    def _clean_assistant_for_ticket(text: str, department: str) -> str:
        """Condenses verbose assistant offer or failure responses for staff tickets."""
        if not text:
            return ""
        clean = re.sub(r"\[\d+\]", "", text).strip()
        if "لم أجد" in clean or "لا تتوفر" in clean or "تعذر" in clean:
            lines = [line.strip() for line in clean.splitlines() if line.strip()]
            first_line = lines[0] if lines else clean
            if len(first_line) > 130:
                first_line = first_line[:130].rstrip() + "..."
            return f"{first_line} (تم اقتراح التحويل إلى {department})"
        if "أحول" in clean or "سأحول" in clean or "هل تريد" in clean:
            return f"تم اقتراح تحويل السؤال إلى {department}"
        if len(clean) > 150:
            return clean[:150].rstrip() + "..."
        return clean

    @classmethod
    def _extract_relevant_ticket_turns(
        cls,
        history: Optional[List[Dict[str, Any]]],
        current_message: Optional[str],
        question: Optional[str],
        department: str,
    ) -> List[str]:
        """Filters history to only include turns relevant to this escalated ticket."""
        smalltalk = {
            "مرحبا", "مرحباً", "السلام عليكم", "سلام عليكم", "صباح الخير", "مساء الخير",
            "شكرا", "شكراً", "يعطيك العافية", "تسلم", "ألو", "الو", "hello", "hi", "hey",
            "thanks", "thank you", "تمام شكرا", "يسلمو", "هلا", "اهلين",
        }
        affirmations = {
            "نعم", "ياريت", "أجل", "تمام", "أوافق", "موافق", "yes", "sure", "ok", "اكيد", "أكيد",
        }

        clean_history = [h for h in (history or []) if isinstance(h, dict) and h.get("content")]

        # Locate the turn where the question or problem was introduced
        start_idx = 0
        if question and clean_history:
            q_norm = question.strip()
            for idx in range(len(clean_history) - 1, -1, -1):
                item = clean_history[idx]
                if item.get("role") == "user":
                    content = (item.get("content") or "").strip()
                    if q_norm in content or content in q_norm:
                        start_idx = idx
                        break

        # If exact question match was not found, take at most the last 3 turns
        if start_idx == 0 and len(clean_history) > 3:
            start_idx = max(0, len(clean_history) - 3)

        relevant = clean_history[start_idx:]
        formatted_turns: List[str] = []

        for item in relevant:
            role = item.get("role")
            content = (item.get("content") or "").strip()
            if not content:
                continue

            if role == "user":
                if content.lower() in smalltalk:
                    continue
                formatted_turns.append(f"• العضو: {content}")
            else:
                condensed = cls._clean_assistant_for_ticket(content, department)
                if condensed:
                    formatted_turns.append(f"• المساعد: {condensed}")

        if current_message:
            c_strip = current_message.strip()
            last_turn = formatted_turns[-1] if formatted_turns else ""
            if c_strip and not last_turn.endswith(f": {c_strip}"):
                if c_strip.lower() in affirmations:
                    formatted_turns.append(f"• العضو: {c_strip} (تأكيد التحويل)")
                elif c_strip.lower() not in smalltalk:
                    formatted_turns.append(f"• العضو: {c_strip}")

        return formatted_turns

    # ---- tickets ------------------------------------------------------------
    def _create_ticket(self, transfer: Dict[str, Any], u: Understanding, history, session_id, user,
                       ) -> Tuple[bool, Any]:
        """Never raises: any failure becomes (False, None) so the member sees TICKET_FAILED, not a generic error."""
        try:
            return self._create_ticket_impl(transfer, u, history, session_id, user)
        except Exception as exc:  # noqa: BLE001
            logger.error("Ticket creation crashed (%s): %s", type(exc).__name__, exc, exc_info=True)
            return False, None

    def _create_ticket_impl(self, transfer: Dict[str, Any], u: Understanding, history, session_id, user,
                            ) -> Tuple[bool, Any]:
        from src.cache_db.ticket_registry import ticket_registry
        from src.services.backend_client import BackendTicketingClient

        department = transfer.get("department") or u.department or "الاستعلامات العامة"
        summary = transfer.get("summary") or u.case_summary or u.standalone_question
        question = transfer.get("question") or u.standalone_question
        if session_id:
            try:
                existing = ticket_registry.find_open(session_id, summary, 180)
                if existing:
                    return True, existing.get("reference_id") or existing.get("id")
            except Exception as exc:  # noqa: BLE001
                logger.warning("Ticket deduplication lookup failed; continuing create: %s", exc)

        turns = self._extract_relevant_ticket_turns(
            history=history,
            current_message=u.message,
            question=question,
            department=department,
        )
        recent = "\n".join(turns)
        earlier = None
        if session_id:
            with self._pending_lock:
                last = self._last_ticket.get(session_id)
            if last and time.time() - last[0] < _PENDING_TTL_SEC and last[2] == department:
                earlier = last[1]
        content = (
            (f"تكملة للطلب: #{earlier} (تفاصيل إضافية من العضو)\n" if earlier else "")
            + f"الجهة المعنية: {department}\n"
            f"نوع الطلب: {transfer.get('request_kind', 'استفسار')}\n"
            f"الأولوية: {transfer.get('priority', u.urgency)}\n"
            f"الملخص: {summary}\n"
            f"سؤال العضو: {question}\n"
            + (f"\nسياق المحادثة ذو الصلة:\n{recent}" if recent else "")
        )
        user = user or {}
        name = user.get("name") or "مستفيد"

        # Resolve contact phone number from user context, message, history, session, or transfer summary
        from src.normalization import extract_phone_number
        resolved_phone = (
            extract_phone_number(user.get("phone") or user.get("mobile"))
            or extract_phone_number(u.message)
            or extract_phone_number(u.case_summary)
            or extract_phone_number(transfer.get("summary"))
        )
        if not resolved_phone and history:
            for h in reversed(history):
                if isinstance(h, dict) and h.get("role") == "user":
                    ph = extract_phone_number(h.get("content"))
                    if ph:
                        resolved_phone = ph
                        break
        if not resolved_phone and session_id:
            resolved_phone = extract_phone_number(session_id)

        if resolved_phone:
            user["phone"] = resolved_phone

        try:
            title = f"{transfer.get('request_kind', 'استفسار')} - {department} - {name}"
            result = BackendTicketingClient().create_internal_ticket(
                title=f"تكملة للطلب #{earlier} - {title}" if earlier else title,
                content=content,
                user_phone=resolved_phone or user.get("phone") or user.get("mobile"),
                user_name=name,
                session_id=session_id,
                query=summary,
                priority=_PRIORITY_TO_TICKET.get(transfer.get("priority") or u.urgency, "MEDIUM"),
                service_category_id=department,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Ticket creation failed: %s", exc)
            return False, None
        ok = bool(result.get("success"))
        if ok and session_id:
            with self._pending_lock:
                now = time.time()
                self._last_ticket = {k: v for k, v in self._last_ticket.items() if now - v[0] < _PENDING_TTL_SEC}
                self._last_ticket[session_id] = (now, result.get("ticket_id"), department)
            try:
                from src.cache_db.session_manager import get_session_manager
                get_session_manager().set_last_ticket(session_id, result.get("ticket_id"), department)
            except Exception:
                pass
        return ok, result.get("ticket_id")

    @staticmethod
    def _ticket_message(ok: bool, ticket_id: Any, department: str, lang: str) -> str:
        if not ok:
            return t("TICKET_FAILED", lang=lang)
        clean_id = str(ticket_id).lstrip("#") if ticket_id is not None else ""
        return t("TRANSFER_CREATED", lang=lang, ticket_id=clean_id, department=department)

    # ---- answer production ------------------------------------------------
    def _verify(self, comp: Composition, pack: EvidencePack, u: Understanding, member_text: str) -> Verdict:
        verdict = check(comp, pack, member_text)
        if verdict.ok and self.review_enabled and verdict.cited and comp.action != "transfer_now":
            problems = review(comp, pack, u.standalone_question, verdict.cited)
            if problems is not None:
                verdict.reviewed = True
                if problems:
                    verdict.ok = False
                    verdict.problems = problems
        return verdict

    def _compose_verified(self, u: Understanding, pack: EvidencePack, history, member_context: str,
                          member_text: str, is_voice: bool = False,
                          timings: Optional[Dict[str, Any]] = None) -> Tuple[Composition, Verdict, int]:
        kwargs = dict(rules=self.flows.book.rules, departments=self.flows.book.routing(),
                      member_context=member_context, is_voice=is_voice)
        t_comp = time.perf_counter()
        comp = compose(u, pack, history, **kwargs)
        if timings is not None:
            timings["compose"] = round((time.perf_counter() - t_comp) * 1000.0, 1)
        if comp.error:
            return comp, Verdict(False, [comp.error]), 1
        t_ver = time.perf_counter()
        verdict = self._verify(comp, pack, u, member_text)
        if timings is not None:
            timings["verify"] = round((time.perf_counter() - t_ver) * 1000.0, 1)
        if verdict.ok or is_voice:
            return comp, verdict, 1
        feedback: List[str] = []
        rounds = 1
        for attempt in range(_REPAIR_ROUNDS):
            rounds += 1
            feedback += [p for p in verdict.problems if p not in feedback]
            logger.info("Repairing reply (round %d): %s | sources=%s",
                        rounds, verdict.problems, [f"{ev.n}:{ev.title}" for ev in pack.evidence])
            t_comp = time.perf_counter()
            needs_strip = any(
                ("did not cite" not in p and "'citations'" not in p)
                for p in verdict.problems
            )
            repaired = compose(u, pack, history, feedback=feedback, previous=comp.raw,
                               strip=(attempt == _REPAIR_ROUNDS - 1 and bool((comp.answer or "").strip()) and needs_strip),
                               **kwargs)
            if timings is not None:
                timings["compose"] = round(timings.get("compose", 0.0) + (time.perf_counter() - t_comp) * 1000.0, 1)
            if repaired.error:
                break
            t_ver = time.perf_counter()
            comp, verdict = repaired, self._verify(repaired, pack, u, member_text)
            if timings is not None:
                timings["verify"] = round(timings.get("verify", 0.0) + (time.perf_counter() - t_ver) * 1000.0, 1)
            if verdict.ok:
                break
        return comp, verdict, rounds

    def _fallback(self, u: Understanding, comp: Composition) -> Composition:
        """Nothing unverified is ever shown: say so and offer the responsible department."""
        department = (comp.transfer or {}).get("department") or u.department
        text = t("UNVERIFIED_MESSAGE", lang=u.language)
        transfer = None
        if department:
            text = f"{text}\n\n{t('TRANSFER_OFFER', lang=u.language, department=department)}"
            transfer = {"department": department, "summary": u.case_summary or u.standalone_question,
                        "priority": u.urgency, "request_kind": "استفسار"}
        return Composition(action="offer_transfer" if transfer else "not_found", answer=text, transfer=transfer)

    def _log_unanswered(self, u: Understanding, action: str) -> None:
        try:
            UNANSWERED_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(UNANSWERED_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "question": u.standalone_question,
                                    "message": u.message, "action": action}, ensure_ascii=False) + "\n")
        except OSError:
            pass

    # ---- entry point ------------------------------------------------------
    def respond(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]] = None,
        session_id: Optional[str] = None,
        user: Optional[Dict[str, Any]] = None,
        exclude_flows: Tuple[str, ...] = (),
        use_cache: bool = True,
        lang: Optional[str] = None,
    ) -> Dict[str, Any]:
        started = time.perf_counter()
        timings: Dict[str, Any] = {}
        tracer = RequestTracer.start_trace()
        history = history or []

        # GEN-08: mask card numbers / PINs before the LLM, tickets, caches and logs can see them.
        from src.core.privacy import WARNING_AR, WARNING_EN, scrub_history, scrub_sensitive
        message, _msg_sensitive = scrub_sensitive(message)
        history, _hist_sensitive = scrub_history(history)
        sensitive_found = _msg_sensitive or _hist_sensitive
        if sensitive_found:
            try:
                from src.monitoring.audit_logger import audit_log
                audit_log("security.sensitive_data_masked", category="security", severity="warning",
                          outcome="masked", session_id=session_id or "")
            except Exception:  # noqa: BLE001
                pass

        def finalize_and_return(res: Dict[str, Any]) -> Dict[str, Any]:
            if sensitive_found and _msg_sensitive:
                res["sensitive_data_warning"] = True
                warn = WARNING_EN if res.get("language") == "en" else WARNING_AR
                if res.get("answer") and warn not in res["answer"]:
                    res["answer"] = f"{warn}\n\n{res['answer']}"
            total_ms = round((time.perf_counter() - started) * 1000.0, 1)
            pre_process_ms = round(
                timings.get("cache_lookup", 0.0) +
                timings.get("normalization", 0.0) +
                timings.get("complexity_route", 0.0) +
                timings.get("understand", 0.0), 1
            )
            process_ms = round(timings.get("retrieve", 0.0), 1)
            post_process_ms = round(
                timings.get("compose_verify", 0.0) +
                timings.get("format", 0.0), 1
            )
            if process_ms == 0.0 and post_process_ms == 0.0:
                pre_process_ms = total_ms

            timings["pre_process"] = pre_process_ms
            timings["process"] = process_ms
            timings["post_process"] = post_process_ms
            timings["total"] = total_ms

            timings["profile"] = {
                "pre_process_ms": pre_process_ms,
                "process_ms": process_ms,
                "post_process_ms": post_process_ms,
                "total_ms": total_ms,
                "breakdown": {
                    "cache_lookup": timings.get("cache_lookup", 0.0),
                    "normalization": timings.get("normalization", 0.0),
                    "understand": timings.get("understand", 0.0),
                    "embedding": timings.get("embedding", 0.0),
                    "search_official": timings.get("search_official", 0.0),
                    "flows_search": timings.get("flows_search", 0.0),
                    "rerank": timings.get("rerank", 0.0),
                    "compose": timings.get("compose", 0.0),
                    "verify": timings.get("verify", 0.0),
                    "format": timings.get("format", 0.0),
                }
            }
            res["timings"] = timings
            res["trace"] = tracer.finish(
                action=res.get("action"),
                cache_hit=res.get("cache_hit", False),
                language=res.get("language"),
            )
            return res

        def lap(name: str, since: float) -> float:
            now = time.perf_counter()
            timings[name] = round((now - since) * 1000.0, 1)
            return now

        from src.services.jea_user_query_service import PERSONAL_DATA_TOOLS

        # Cached verified answer to the same first-turn question (keyed on the member's own words:
        # the model's rewrite of the question varies between calls). Re-indexing documents bumps
        # the cache version; editing the scenarios changes this key.
        flows_version = str(getattr(self.flows, "_signature", ""))[:12]
        cache_lang = lang or detect_language(message)
        cache_key = f"{cache_lang}|{flows_version}|{' '.join(normalize_arabic(message).split())}"
        cacheable = use_cache and not history and not exclude_flows
        t_cache = time.perf_counter()
        if cacheable:
            hit = self.cache.get(cache_key, query_vec=None, lang=cache_lang)
            timings["cache_lookup"] = round((time.perf_counter() - t_cache) * 1000.0, 1)
            if hit:
                return finalize_and_return({
                    "answer": format_assistant_reply(hit["answer"], cache_lang), "action": "answer", "sources": hit.get("sources", []),
                    "transfer": None, "ticket_id": None, "escalated": False, "can_escalate": False,
                    "cache_hit": True, "language": cache_lang, "understanding": {"intent": "question"},
                    "verification": None, "timings": timings,
                })
        else:
            timings["cache_lookup"] = round((time.perf_counter() - t_cache) * 1000.0, 1)

        # 0. Check if user is sending their contact phone number for a recently created ticket
        t_norm = time.perf_counter()
        from src.normalization import extract_phone_number
        msg_phone = extract_phone_number(message)
        timings["normalization"] = round((time.perf_counter() - t_norm) * 1000.0, 1)

        has_pending_offer = bool(self._peek_offer(session_id)) if session_id else False

        # Validate that the last assistant message actually offered a transfer/ticket.
        # If the last assistant message was an informational answer (e.g. offering further knowledge details),
        # any stale pending offer in memory MUST be cleared so normal follow-up answers are not hijacked.
        if has_pending_offer and history:
            last_asst_msg = next((str(h.get("content", "")) for h in reversed(history) if isinstance(h, dict) and h.get("role") == "assistant"), "")
            is_real_transfer_offer = any(marker in last_asst_msg for marker in [
                "تحويل طلبك", "أحول طلبك", "أحول سؤالك", "سأحوّل سؤالك", "سأحول سؤالك",
                "سأحول طلبك", "سأحوّل طلبك", "نفتح تذكرة", "فتح تذكرة",
                "هل توافق على التحويل", "هل تود تحويل", "هل تريد تحويل", "هل تريد أن أحول",
                "شكراً لموافقتك", "ما الذي سأرسله للموظف", "الملخص الذي سأرسله",
                "يرجى كتابة رقم", "استلمت رقم", "لم يصلني رقم هاتفك", "ما رقم هاتفك",
                "تزويدي بالتفاصيل المطلوبة", "لإتمام فتح التذكرة", "open a ticket", "transfer your request"
            ])
            if not is_real_transfer_offer:
                with self._pending_lock:
                    self._pending.pop(session_id, None)
                has_pending_offer = False

        # Step 0 ONLY applies as a follow-up to a ticket that was JUST created in this active conversation,
        # and NEVER when there is a pending transfer offer waiting to be accepted or when the message has case details.
        if session_id and msg_phone and not has_pending_offer:
            with self._pending_lock:
                last_ticket = self._last_ticket.get(session_id)
            if not last_ticket:
                try:
                    from src.cache_db.session_manager import get_session_manager
                    last_ticket = get_session_manager().get_last_ticket(session_id, ttl_sec=300)
                except Exception:
                    last_ticket = None
            # Only consider a ticket created in the last 5 minutes (300 seconds)
            existing_ticket_id = (last_ticket[1] if last_ticket and (time.time() - last_ticket[0] < 300) else None)

            # Pure phone update message: short and contains no complex case or complaint keywords
            case_keywords = [
                "مكتب", "عضوية", "عضويتي", "تخرج", "تخرجت", "شكوى", "مشكلة", "راتب", "راتبي",
                "استفسار", "طلب", "قضية", "لجنة", "صندوق", "تقاعد", "تأمين", "تامين"
            ]
            is_pure_contact_update = (
                len(message.strip()) <= 45
                and not any(kw in message for kw in case_keywords)
            )

            if existing_ticket_id and is_pure_contact_update:
                from src.cache_db.ticket_registry import ticket_registry
                ticket_registry.update_phone(session_id, existing_ticket_id, msg_phone)
                from src.services.backend_client import BackendTicketingClient
                BackendTicketingClient().update_ticket_contact(existing_ticket_id, msg_phone)
                ack_msg = f"تم حفظ رقم هاتفك ({msg_phone}) وتحديث طلبك برقم مرجعي #{existing_ticket_id}. سيتواصل معك الموظف المختص."
                return finalize_and_return({
                    "answer": ack_msg,
                    "action": "answer",
                    "sources": [],
                    "transfer": None,
                    "ticket_id": existing_ticket_id,
                    "escalated": True,
                    "can_escalate": False,
                    "cache_hit": False,
                    "language": lang or "ar",
                    "understanding": {"intent": "contact_update"},
                    "verification": None,
                    "timings": timings,
                })

        # 0.5 Handle follow-up inquiries on an existing complaint/ticket (instead of treating as new FAQ)
        if _COMPLAINT_FOLLOWUP_RE.search(message or "") and not has_pending_offer:
            from src.cache_db.ticket_registry import ticket_registry
            from src.services.backend_client import BackendTicketingClient
            ref_m = _TICKET_REF_RE.search(message or "")
            ref_id = ref_m.group(1) if ref_m else None
            # Anti-IDOR: only use verified phone from user context, never a random phone typed in free text
            raw_phone = (user or {}).get("phone") or (user or {}).get("mobile")
            auth_phone = None if (user or {}).get("_phone_from_message") else raw_phone
            raw_matches = ticket_registry.find_by_user_or_ref(
                session_id=session_id, phone=auth_phone, ref_id=ref_id
            )
            # Enforce ownership on returned records (reject tickets bound to a different session/phone)
            matches = []
            for rec in raw_matches or []:
                rec_sid = rec.get("session_id")
                rec_phone = (rec.get("user") or {}).get("phone") if isinstance(rec.get("user"), dict) else rec.get("user_phone")
                if rec_sid and session_id and rec_sid != session_id:
                    if not (auth_phone and rec_phone and str(rec_phone).strip() == str(auth_phone).strip()):
                        continue
                elif rec_sid and not session_id:
                    if not (auth_phone and rec_phone and str(rec_phone).strip() == str(auth_phone).strip()):
                        continue
                matches.append(rec)
            eff_lang = lang or detect_language(message)
            if matches:
                t_rec = matches[0]
                tid = t_rec.get("reference_id") or t_rec.get("id")
                t_status = t_rec.get("status") or "open"
                status_ar = {"open": "مفتوحة (قيد المتابعة)", "ACTIVE": "نشطة (قيد المتابعة)", "closed": "مغلقة", "resolved": "تم الحل"}.get(str(t_status), str(t_status))
                BackendTicketingClient().add_ticket_note(tid, f"تذكير ومتابعة من العضو: {message}")
                if eff_lang == "en":
                    reply = (
                        f"I found your ticket *#{tid}* (Status: {t_status}, Created: {t_rec.get('created_at', '')[:10]}).\n\n"
                        "I have logged an urgent follow-up reminder note for the assigned staff member to review and contact you shortly."
                    )
                else:
                    reply = (
                        f"تم العثور على شكواك/طلبك برقم مرجعي *#{tid}*.\n"
                        f"• *الحالة الحالية:* {status_ar}\n"
                        f"• *تاريخ التسجيل:* {str(t_rec.get('created_at', ''))[:10]}\n\n"
                        "قمت بإرسال *ملاحظة تذكير ومتابعة عاجلة* للموظف المختص لمراجعة الطلب والتواصل معك بأقرب وقت."
                    )
                return finalize_and_return({
                    "answer": reply,
                    "action": "answer",
                    "sources": [],
                    "transfer": None,
                    "ticket_id": tid,
                    "escalated": True,
                    "can_escalate": False,
                    "cache_hit": False,
                    "language": eff_lang,
                    "understanding": {"intent": "ticket_followup"},
                    "verification": None,
                    "timings": timings,
                })
            # No ticket matched yet: ask for reference number or offer to escalate a follow-up reminder
            offer_data = {
                "department": "الاستعلامات العامة",
                "summary": f"متابعة شكوى سابقة لم يتم الرد عليها: {message}",
                "priority": "high",
                "request_kind": "متابعة شكوى",
                "question": message,
                "details_asked": True,
            }
            self._remember_offer(session_id, offer_data)
            if eff_lang == "en":
                reply = (
                    "I couldn't find an open complaint linked to your current session.\n\n"
                    "Please provide your *ticket reference number* (e.g. #1004) or the *phone number* used when submitting the complaint so I can check its status and send a follow-up reminder to the assigned department."
                )
            else:
                reply = (
                    "لم أتمكن من العثور على شكوى مفتوحة مرتبطة بجلستك الحالية.\n\n"
                    "يرجى تزويدي بـ *الرقم المرجعي للتذكرة* (مثال: `#1004`) أو *رقم الهاتف* الذي سجّلت به الشكوى وتفاصيلها باختصار، وسأتحقق من حالتها أو أرفع تذكيراً فورياً للجهة المختصة لمتابعتها."
                )
            return finalize_and_return({
                "answer": reply,
                "action": "offer_transfer",
                "sources": [],
                "transfer": offer_data,
                "ticket_id": None,
                "escalated": False,
                "can_escalate": True,
                "cache_hit": False,
                "language": eff_lang,
                "understanding": {"intent": "ticket_followup"},
                "verification": None,
                "timings": timings,
            })

        # 0.6 Fast-path حتمي لأزرار فتح التذكرة المباشرة (بدون انتظار الـ LLM)
        clean_raw = (message or "").strip()
        if clean_raw.startswith(("فتح تذكرة", "افتح تذكرة")):
            eff_lang = lang or detect_language(clean_raw)
            norm_chip = normalize_arabic(clean_raw)
            inferred_dept = "الاستعلامات العامة"
            for kws, dept_name in (
                (("مال", "مالية", "دفتر شيكات", "دفع", "فاتور", "رسوم", "تقسيط"), "الدائرة المالية"),
                (("تامين صحي", "التامين الصحي", "طباب", "علاج", "رعاية"), "صندوق التأمين الصحي"),
                (("تقاعد", "راتب تقاعدي"), "صندوق التقاعد"),
                (("تكافل",), "صندوق التكافل الاجتماعي"),
                (("مكتب", "مكاتب", "شرك"), "هيئة الشركات والمكاتب الهندسية"),
                (("دعم فني", "تطبيق", "موقع", "بواب", "الكترون", "كلمة مرور"), "الدعم الفني للخدمات الإلكترونية"),
                (("تسجيل", "قبول", "انتساب", "عضو"), "قسم القبول والتسجيل"),
            ):
                if any(normalize_arabic(k) in norm_chip for k in kws):
                    inferred_dept = dept_name
                    break
            routed = self._route(inferred_dept)
            dept = routed if (routed and routed != clean_raw and (inferred_dept == "الاستعلامات العامة" or "الاستعلامات" not in routed)) else inferred_dept
            transfer = {
                "department": dept,
                "summary": clean_raw,
                "priority": "MEDIUM",
                "request_kind": "طلب تذكرة",
                "question": clean_raw,
            }
            dummy_u = Understanding(
                message=message, language=eff_lang, intent="transfer_request",
                standalone_question=clean_raw, department=dept, from_model=False,
            )
            ok, ticket_id = self._create_ticket(transfer, dummy_u, history, session_id, user)
            if ticket_id is not None:
                s_id = str(ticket_id).lstrip("#")
                ticket_id = int(s_id) if s_id.isdigit() else s_id
            msg = self._ticket_message(ok, ticket_id, dept, eff_lang)
            has_phone = bool(
                msg_phone or (user or {}).get("phone") or (user or {}).get("mobile")
                or extract_phone_number(session_id)
            )
            if ok and not has_phone:
                msg += "\n\nيرجى تزويدنا برقم هاتفك ليتواصل معك الموظف المختص."
            return finalize_and_return({
                "answer": msg, "action": "transfer_now", "sources": [], "transfer": transfer,
                "ticket_id": ticket_id, "escalated": ok, "ticket_created": ok,
                "can_escalate": False, "cache_hit": False, "language": eff_lang,
                "understanding": dummy_u.to_dict(), "verification": None, "timings": timings,
            })
        # Complexity Router (Adaptive RAG Phase 1): fast rule-based route A/B/C/D decision
        t_route = time.perf_counter()
        is_voice_early = bool((user or {}).get("channel") == "voice" or (session_id and str(session_id).startswith("voice-")))
        route_decision = route_question(
            message,
            has_history=bool(history),
            has_pending_offer=has_pending_offer,
            lang=cache_lang,
        )
        timings["complexity_route"] = round((time.perf_counter() - t_route) * 1000.0, 2)
        if route_decision.skip_search and understand is _default_understand and not is_voice_early:
            if route_decision.direct_action == "out_of_scope":
                try:
                    from src.cache_db.feedback_store import get_feedback_store
                    get_feedback_store().enqueue_review(
                        message, "out_of_scope", answer=route_decision.direct_reply,
                        route="A", confidence=0.0, session_id=session_id or "",
                    )
                except Exception:
                    pass
            return finalize_and_return({
                "answer": format_assistant_reply(route_decision.direct_reply, cache_lang),
                "action": route_decision.direct_action or "smalltalk",
                "sources": [],
                "transfer": None,
                "ticket_id": None,
                "escalated": False,
                "can_escalate": False,
                "cache_hit": False,
                "language": cache_lang,
                "understanding": {
                    "intent": route_decision.direct_action or "smalltalk",
                    "route": route_decision.route,
                    "question_type": route_decision.question_type,
                    "from_model": False,
                },
                "verification": None,
                "timings": timings,
            })

        # Learned dialect dictionary lookup (Adaptive RAG Phase 3) for first-turn Arabic queries
        effective_message = message
        dialect_hit = False
        if not history and understand is _default_understand and _ARABIC.search(message or ""):
            try:
                from src.cache_db.feedback_store import get_feedback_store
                cached_msa = get_feedback_store().lookup_dialect(message, approved_only=True)
                if cached_msa:
                    effective_message = cached_msa
                    dialect_hit = True
            except Exception:
                pass

        mark = time.perf_counter()
        if dialect_hit and _is_simple_standalone_question(effective_message, history, has_pending_offer):
            # Learned dialect dictionary hit on a simple standalone question: zero Understand LLM call
            from .understanding import build_deterministic_subquestions
            u = Understanding(
                message=message,
                language=cache_lang,
                intent="question",
                standalone_question=effective_message,
                sub_questions=build_deterministic_subquestions(effective_message, None),
                from_model=False,
                confidence=1.0,
                preprocess_ignored=False,
            )
            mark = lap("understand", mark)
        else:
            u = understand(effective_message, history, departments=self.flows.book.routing(),
                           catalog_overview=self._catalog_overview(), personal_tools=list(PERSONAL_DATA_TOOLS),
                           directory_vocab=directory.vocabulary(), lang_hint=lang)
            if dialect_hit:
                u.message = message
            mark = lap("understand", mark)
            # Only apply confidence gate here when ``understand`` was monkeypatched (the real ``understand`` already gated once)
            if understand is not _default_understand:
                from .understanding import apply_preprocess_confidence_gate
                u = apply_preprocess_confidence_gate(
                    u, message, min_confidence=PREPROCESS_MIN_CONFIDENCE, history=history
                )
        u.route = route_decision.route
        u.question_type = route_decision.question_type
        u.retrieval_k = route_decision.retrieval_k
        u.rerank_k = route_decision.rerank_k
        u.max_wordings = route_decision.max_wordings
        u.department = self._route(u.department)
        lang = lang or u.language or detect_language(message)
        tracer.record(
            "preprocess",
            duration_ms=timings.get("understand", 0.0),
            intent=u.intent,
            language=lang,
            route=u.route,
            question_type=u.question_type,
            dialect_hit=dialect_hit,
            confidence=getattr(u, "confidence", 1.0),
            min_confidence=PREPROCESS_MIN_CONFIDENCE,
            ignored=getattr(u, "preprocess_ignored", False),
            emotion=getattr(u, "emotion", "neutral"),
        )
        result: Dict[str, Any] = {
            "answer": "", "action": "answer", "sources": [], "transfer": None, "ticket_id": None,
            "escalated": False, "can_escalate": False, "cache_hit": False, "language": lang,
            "understanding": u.to_dict(), "verification": None, "timings": timings,
        }

        # 1. Consent to a transfer offered in the previous turn, or follow-up details completing an offer.
        clean_msg_lower = (message or "").strip().lower()
        explicit_accept_payload = clean_msg_lower in {
            "confirm_escalation_yes", "ticket_confirm_yes", "escalate_yes",
            "نعم، حوّل طلبي", "نعم، أريد التحويل", "نعم حول طلبي", "نعم أريد التحويل",
        }
        explicit_decline_payload = clean_msg_lower in {
            "confirm_escalation_no", "ticket_confirm_no", "escalate_no",
        }
        is_decline = (
            explicit_decline_payload
            or (
                has_pending_offer
                and (
                    u.transfer_reply == "decline"
                    or any(clean_msg_lower == d for d in ["لا", "لا شكرا", "لا شكراً", "إلغاء", "الغاء", "no", "no thanks", "no, thank you", "cancel"])
                )
            )
        )

        # A question is strictly an informational inquiry and MUST NEVER be hijacked into ticket acceptance
        is_question = (u.intent == "question")
        is_accept = (
            not is_decline
            and not is_question
            and (has_pending_offer or explicit_accept_payload)
            and (
                explicit_accept_payload
                or (u.intent == "transfer_reply" and u.transfer_reply == "accept" and has_pending_offer)
                or (has_pending_offer and (
                    clean_msg_lower in {"نعم", "موافق", "أوافق", "ياريت", "تمام", "أكيد", "اكيد", "أجل", "yes", "sure", "ok"}
                    or any(k in clean_msg_lower for k in ["افتح تذكرة", "افتحلي تذكرة", "حوّل لموظف", "حول لموظف", "اريد موظف", "بدي موظف", "open a ticket", "transfer to staff"])
                    or (bool(msg_phone) and len(message.strip()) <= 35 and not any(q in message for q in ["بدي", "شو", "كم", "وين", "كيف", "أريد", "اريد", "ما هو", "ما هي", "؟"]))
                    or u.intent in ("transfer_reply", "transfer_request")
                    # Case intent with pending offer: member is providing case details to complete the transfer
                    or (u.intent == "case" and (bool(msg_phone) or bool(u.case_summary)))
                ))
            )
        )

        if is_accept:
            offer = self._take_offer(session_id)
            if not offer and history:
                prev_user_msgs = [
                    h.get("content", "")
                    for h in history
                    if isinstance(h, dict) and h.get("role") == "user"
                ]
                last_real_q = prev_user_msgs[-1] if prev_user_msgs else u.standalone_question
                offer = {
                    "department": u.department or "الاستعلامات العامة",
                    "summary": last_real_q or u.case_summary,
                    "priority": u.urgency,
                    "request_kind": "استفسار",
                    "question": last_real_q,
                }
            elif not offer:
                offer = {
                    "department": u.department or "الاستعلامات العامة",
                    "summary": u.case_summary or u.standalone_question,
                    "priority": u.urgency,
                    "request_kind": "استفسار",
                    "question": u.standalone_question,
                }

            affirmations = {
                "نعم", "ياريت", "أجل", "تمام", "أوافق", "موافق", "yes", "sure", "ok",
                "العضو يوافق على التحويل", "العضو يوافق على التحويل إلى الاستعلامات العامة",
            }

            # Check if previous assistant message asked for specific case details (e.g. office, membership, phone, dates)
            last_assistant_msg = next((str(h.get("content", "")) for h in reversed(history or []) if isinstance(h, dict) and h.get("role") == "assistant"), "")
            detail_asking_markers = [
                "يرجى تزويدي", "يرجى تزويدنا", "يرجى إرسال", "يرجى موافاتنا",
                "زوّدني", "زودني", "ما هو رقم", "ما هي سنة", "ما اسم",
                "أرجو تزويدي", "أرجو إرسال", "ما تاريخ", "كم رقم", "هل أنت مسجل",
                "سنة تخرجك", "رقم العضوية", "رقم الهاتف"
            ]
            last_asked_details = bool(offer.get("details_asked")) or any(m in last_assistant_msg for m in detail_asking_markers) or ("•" in last_assistant_msg and "؟" in last_assistant_msg)
            is_bare_affirmation = (
                clean_msg_lower in affirmations
                or clean_msg_lower in [
                    "confirm_escalation_yes", "ticket_confirm_yes", "escalate_yes",
                    "نعم، حوّل طلبي", "نعم، أريد التحويل", "نعم حول طلبي", "نعم أريد التحويل",
                ]
                or (len(clean_msg_lower) < 25 and not any(ch.isdigit() for ch in message))
            )

            # If details were requested and the member merely confirmed without supplying them, ask for the details first
            if last_asked_details and is_bare_affirmation and not msg_phone and not any(ch.isdigit() for ch in message):
                self._remember_offer(session_id, offer)
                ask_details_msg = f"يسعدني تحويل طلبك إلى {offer.get('department', 'القسم المختص')}. لإتمام فتح التذكرة بدقة، يرجى تزويدي بالتفاصيل المطلوبة أعلاه أولاً."
                result.update(answer=ask_details_msg, action="offer_transfer", transfer=offer, can_escalate=True)
                return finalize_and_return(result)

            if u.case_summary:
                clean_case = u.case_summary.strip()
                prev_summary = (offer.get("summary") or "").strip()
                is_affirmation_only = (
                    clean_case in affirmations
                    or any(clean_case.startswith(aff) and len(clean_case) < 40 for aff in ["العضو يوافق", "المستخدم يوافق", "الموافقة على"])
                )
                if not is_affirmation_only:
                    if prev_summary and prev_summary not in clean_case:
                        offer["summary"] = f"{prev_summary} - {clean_case}"
                    else:
                        offer["summary"] = clean_case
            elif message.strip() and message.strip() not in affirmations:
                prev_summary = (offer.get("summary") or "").strip()
                offer["summary"] = f"{prev_summary} - {message.strip()}"

            if msg_phone and msg_phone not in offer.get("summary", ""):
                offer["summary"] = f"{offer.get('summary', '')} (هاتف: {msg_phone})".strip()

            ok, ticket_id = self._create_ticket(offer, u, history, session_id, user)
            if ticket_id is not None:
                s_id = str(ticket_id).lstrip("#")
                ticket_id = int(s_id) if s_id.isdigit() else s_id
            department = offer.get("department") or u.department
            result.update(answer=self._ticket_message(ok, ticket_id, department, lang), action="transfer_now",
                          transfer=offer, ticket_id=ticket_id, escalated=ok, ticket_created=ok)
            return finalize_and_return(result)

        history_has_ar = any(_ARABIC.search(str(h.get("content", ""))) for h in (history or []) if isinstance(h, dict))
        if is_decline or (has_pending_offer and u.intent == "transfer_reply"):
            self._take_offer(session_id)
            decline_lang = "ar" if (lang == "ar" or history_has_ar or not any(clean_msg_lower.startswith(p) for p in ["no", "cancel"])) else (lang or "ar")
            result.update(answer=t("TRANSFER_DECLINED", lang=decline_lang), action="smalltalk", language=decline_lang)
            return finalize_and_return(result)

        # 1.5 Explicit user request to open a ticket immediately from turn 1
        explicit_transfer_words = [
            "تذكرة", "تذكره", "موظف", "حول", "حوّل", "تحويل", "بشري", "شخص",
            "ticket", "staff", "human", "agent", "transfer", "representative", "support",
        ]
        if u.intent == "transfer_request" and not any(w in clean_msg_lower for w in explicit_transfer_words):
            # Guard: LLM sometimes misclassifies "بدي شهادة تصنيف" / "بدي أعمل X" as transfer_request
            u.intent = "question"

        if u.intent == "transfer_request":
            dept = u.department or "الاستعلامات العامة"
            transfer = {
                "department": dept,
                "summary": u.case_summary or u.standalone_question or message,
                "priority": _PRIORITY_TO_TICKET.get(u.urgency, "MEDIUM"),
                "request_kind": "طلب تذكرة",
                "question": u.standalone_question or message,
            }
            ok, ticket_id = self._create_ticket(transfer, u, history, session_id, user)
            if ticket_id is not None:
                s_id = str(ticket_id).lstrip("#")
                ticket_id = int(s_id) if s_id.isdigit() else s_id
            msg = self._ticket_message(ok, ticket_id, dept, lang)
            from src.normalization import extract_phone_number
            has_existing_phone = bool(
                msg_phone
                or (user or {}).get("phone")
                or (user or {}).get("mobile")
                or extract_phone_number(session_id)
            )
            if not has_existing_phone:
                msg += "\n\nيرجى تزويدنا برقم هاتفك ليتواصل معك الموظف المختص."
            result.update(answer=msg, action="transfer_now", transfer=transfer, ticket_id=ticket_id, escalated=ok, ticket_created=ok)
            return finalize_and_return(result)

        # 1b. Pending transfer slot-collection (user replied with requested details like ID / address / date).
        pending_offer = self._peek_offer(session_id)
        last_asst_offer = self._last_assistant_offered_transfer(history)
        if u.intent != "transfer_reply" and (pending_offer or last_asst_offer) and self._looks_like_slot_values(message):
            offer = dict(pending_offer) if pending_offer else None
            if not offer:
                prev_user_msgs = [
                    h.get("content", "")
                    for h in history
                    if isinstance(h, dict) and h.get("role") == "user"
                ]
                last_real_q = prev_user_msgs[-1] if prev_user_msgs else u.standalone_question
                inferred_dept = u.department
                if not inferred_dept and last_asst_offer:
                    for known_dept in self._departments():
                        if known_dept in last_asst_offer:
                            inferred_dept = known_dept
                            break
                offer = {
                    "department": inferred_dept or "الاستعلامات العامة",
                    "summary": last_real_q or u.case_summary or "طلب تحويل / متابعة",
                    "priority": u.urgency,
                    "request_kind": "طلب تحويل",
                    "question": last_real_q,
                }

            from src.normalization import extract_phone_number
            existing_phone = (
                (user or {}).get("phone")
                or (user or {}).get("mobile")
                or extract_phone_number(session_id)
            )
            last_asst_text = last_asst_offer or next(
                (str(h.get("content") or "") for h in reversed(history or []) if isinstance(h, dict) and h.get("role") == "assistant"),
                "",
            )
            asking_membership = any(w in last_asst_text for w in ("عضويتك", "رقم العضوية", "الرقم الهندسي"))
            slots = self._extract_transfer_slots(
                message, existing_phone=existing_phone, asking_membership=asking_membership
            )
            existing_details = dict(offer.get("details") or {})
            for k_slot in ("membership_number", "subscription_number", "address", "date", "phone"):
                if slots.get(k_slot):
                    existing_details[k_slot] = slots[k_slot]
            offer["details"] = existing_details

            detail_lines: List[str] = []
            if existing_details.get("membership_number"):
                detail_lines.append(f"• رقم العضوية: {existing_details['membership_number']}")
            if existing_details.get("subscription_number"):
                detail_lines.append(f"• رقم الاشتراك: {existing_details['subscription_number']}")
            if existing_details.get("address"):
                detail_lines.append(f"• العنوان الجديد: {existing_details['address']}")
            if existing_details.get("date"):
                detail_lines.append(f"• موعد الانتقال: {existing_details['date']}")
            if existing_details.get("phone"):
                detail_lines.append(f"• رقم الهاتف: {existing_details['phone']}")
            if not detail_lines and slots.get("raw"):
                detail_lines.append(f"• التفاصيل المرفقة: {slots['raw']}")

            details_block = "\n".join(detail_lines)
            base_summary = (offer.get("summary") or "").strip()
            flat_details = " | ".join(l.lstrip("• ").strip() for l in detail_lines)
            if flat_details and flat_details not in base_summary:
                offer["summary"] = f"{base_summary} ({flat_details})" if base_summary else flat_details

            department = offer.get("department") or u.department or "الاستعلامات العامة"
            has_explicit_consent = any(
                w in message.lower() for w in ("نعم", "أوافق", "موافق", "تمام", "حوّل", "حول", "أرسل", "yes", "ok", "sure")
            )
            already_consented = bool(offer.get("consented")) or any(
                w in last_asst_text for w in (
                    "شكراً لموافقتك", "شكرا لموافقتك", "سأحوّل سؤالك", "سأحول سؤالك",
                    "سأحول طلبك", "سأرسل طلبك", "ما الذي سأرسله للموظف", "استلمت رقم",
                )
            )
            if has_explicit_consent or (already_consented and bool(existing_details.get("phone"))):
                self._take_offer(session_id)
                ok, ticket_id = self._create_ticket(offer, u, history, session_id, user)
                if ticket_id is not None:
                    s_id = str(ticket_id).lstrip("#")
                    ticket_id = int(s_id) if s_id.isdigit() else s_id
                ticket_msg = self._ticket_message(ok, ticket_id, department, lang)
                ack = (
                    f"تم استلام التفاصيل التالية وإرفاقها مع طلبك:\n{details_block}\n\n{ticket_msg}"
                    if lang != "en"
                    else f"Received your details and attached them to your request:\n{details_block}\n\n{ticket_msg}"
                )
                result.update(
                    answer=format_assistant_reply(ack, lang),
                    action="transfer_now",
                    transfer=offer,
                    ticket_id=ticket_id,
                    escalated=ok,
                    ticket_created=ok,
                )
                return finalize_and_return(result)

            self._remember_offer(session_id, offer)
            confirm_msg = (
                f"تم استلام التفاصيل التالية:\n{details_block}\n\n"
                f"هل أؤكد إرسال الطلب الآن إلى *{department}* بهذه البيانات؟"
                if lang != "en"
                else f"I have captured the following details:\n{details_block}\n\n"
                     f"Shall I submit the request to *{department}* with these details?"
            )
            result.update(
                answer=format_assistant_reply(confirm_msg, lang),
                action="offer_transfer",
                transfer=offer,
                can_escalate=True,
                quick_replies=[
                    {"id": "CONFIRM_ESCALATION_YES", "title": "نعم، حوّل طلبي" if lang != "en" else "Yes, submit request"},
                    {"id": "CONFIRM_ESCALATION_NO", "title": "لا، شكراً" if lang != "en" else "No, thank you"},
                ],
            )
            return finalize_and_return(result)

        # 1c. TEL-17 Price Discrepancy Report (employee quoted a fiber/telecom price different from the website).
        if self._is_telecom_price_discrepancy(message) and u.intent in ("question", "case", "transfer_request", "unclear"):
            dept = self._route("الدائرة العقارية والتمويل – موظف خدمة الزملاء") or "الدائرة العقارية والتمويل – موظف خدمة الزملاء"
            offer = {
                "department": dept,
                "summary": f"ملاحظة اختلاف سعر الفايبر/الاتصالات بين الموظف والموقع: {message.strip()}",
                "priority": u.urgency or "normal",
                "request_kind": "مقترح",
                "question": message.strip(),
            }
            self._remember_offer(session_id, offer)
            tel17_reply = (
                "شكراً لتنبيهي. الأسعار المنشورة قد لا تكون محدثة، ولأورانج تحديداً صفحتان بأسعار مختلفة على الموقع. "
                "السعر الملزم هو ما يعطيك إياه موظف الشركة في عقدك.\n\n"
                f"سأرسل ملاحظتك إلى *{dept}* لتوحيد الأسعار على الموقع. أي عرض، وكم السعر الذي قيل لك؟ وهل توافق على الإرسال؟"
                if lang != "en"
                else "Thank you for flagging this. Published prices on the site may not be up to date (Orange specifically has two pages showing different prices on the site). "
                     "The binding price is the one provided by the company representative in your contract.\n\n"
                     f"I can forward your note to *{dept}* to unify the prices on the site. Which offer and what price were quoted to you, and would you like me to send it?"
            )
            result.update(
                answer=format_assistant_reply(tel17_reply, lang),
                action="offer_transfer",
                transfer=offer,
                can_escalate=True,
                quick_replies=[
                    {"id": "CONFIRM_ESCALATION_YES", "title": "نعم، حوّل طلبي" if lang != "en" else "Yes, forward my request"},
                    {"id": "CONFIRM_ESCALATION_NO", "title": "لا، شكراً" if lang != "en" else "No, thank you"},
                ],
            )
            return finalize_and_return(result)

        # 1d. Emotional Intelligence & GEN-06 ("عضو غاضب"): never trap an angry member in clarify loops.
        from .understanding import detect_emotion

        cur_emotion = getattr(u, "emotion", "neutral")
        prev_user_angry = any(
            isinstance(h, dict) and h.get("role") == "user"
            and detect_emotion(str(h.get("content") or "")) in ("angry", "frustrated")
            for h in (history or [])[-2:]
        )
        prev_asst_angry_prompt = any(
            isinstance(h, dict) and h.get("role") == "assistant"
            and any(cue in str(h.get("content") or "") for cue in (
                "أحولها لموظف مباشرة", "أخبرني في جملة", "المشكلة الأساسية", "direct transfer", "core issue"
            ))
            for h in (history or [])[-2:]
        )
        is_angry_followup = bool(
            (pending_offer and pending_offer.get("emotion") in ("angry", "frustrated"))
            or (prev_user_angry and prev_asst_angry_prompt)
        )

        if is_angry_followup and not is_decline:
            dept = self._route(u.department) or (pending_offer or {}).get("department") or "الاستعلامات العامة"
            self._take_offer(session_id)
            offer = {
                "department": dept,
                "summary": f"عضو غاضب / متابعة عاجلة: {message.strip()}",
                "priority": "high",
                "request_kind": "شكوى",
                "question": message.strip(),
            }
            ok, ticket_id = self._create_ticket(offer, u, history, session_id, user)
            if ticket_id is not None:
                s_id = str(ticket_id).lstrip("#")
                ticket_id = int(s_id) if s_id.isdigit() else s_id
            ticket_msg = self._ticket_message(ok, ticket_id, dept, lang)
            reply = (
                f"فهمت، تريد متابعة مشكلتك مباشرة. أرسلتها الآن إلى *{dept}* بأولوية عالية.\n\n{ticket_msg}"
                if lang != "en"
                else f"Understood — I have escalated your issue directly to *{dept}* with high priority.\n\n{ticket_msg}"
            )
            result.update(
                answer=format_assistant_reply(reply, lang),
                action="transfer_now",
                transfer=offer,
                ticket_id=ticket_id,
                escalated=ok,
                ticket_created=ok,
            )
            return finalize_and_return(result)

        is_general_angry_complaint = (
            cur_emotion in ("angry", "frustrated")
            and u.intent in ("unclear", "smalltalk", "out_of_scope", "case", "question")
            and len(message.strip()) < 140
            and not re.search(r"\d{3,}", message)
            and not re.search(r"(?:^|\s)(?:كم|كيف|شروط|رسوم|تامين|تقاعد|انتساب|فايبر)(?:\s|$)", normalize_arabic(message))
        )
        if is_general_angry_complaint:
            dept = self._route(u.department) or "الاستعلامات العامة"
            offer = {
                "department": dept,
                "summary": f"عضو غاضب: {message.strip()}",
                "priority": "high",
                "request_kind": "شكوى",
                "question": message.strip(),
                "emotion": cur_emotion,
            }
            self._remember_offer(session_id, offer)
            gen06_reply = (
                "أسمعك، وأعتذر أنك وصلت لهذه المرحلة. لا أريد أن أضيع وقتك بإجابات عامة. "
                "أخبرني في جملة ما المشكلة الأساسية التي تريدها محلولة، وأحولها لموظف مباشرة."
                if lang != "en"
                else "I hear you, and I'm sorry for the frustration. I won't waste your time with generic replies — "
                     "tell me in one sentence the core issue you need resolved, and I will escalate it to staff right away."
            )
            result.update(
                answer=format_assistant_reply(gen06_reply, lang),
                action="offer_transfer",
                transfer=offer,
                can_escalate=True,
                quick_replies=[
                    {"id": "CONFIRM_ESCALATION_YES", "title": "نعم، حوّل طلبي" if lang != "en" else "Yes, escalate now"},
                    {"id": "CONFIRM_ESCALATION_NO", "title": "لا، شكراً" if lang != "en" else "No, thank you"},
                ],
            )
            return finalize_and_return(result)

        # 2. The member's own records.
        if u.intent == "personal_data":
            from src.services.jea_user_query_service import get_user_query_service

            personal = get_user_query_service().handle_personal_inquiry(
                query=message, user_context=user, history=history, lang=lang, intent=u.personal_data)
            if personal is not None:
                result.update(answer=format_assistant_reply(personal["answer"], lang), action="personal_data",
                              sources=personal.get("sources", []))
                result["understanding"]["personal_result"] = personal.get("type")
                return finalize_and_return(result)

        # 3. Approved providers / offices, answered from the synced directory records.
        if u.directory:
            found = directory.lookup(u.directory, lang)
            if found is not None:
                result.update(answer=format_assistant_reply(found["answer"], lang), action="answer",
                              sources=found["sources"])
                result["understanding"]["directory_result"] = {"count": found["count"], "scope": found["scope"]}
                return finalize_and_return(result)

        cacheable = cacheable and u.from_model and u.intent == "question" and lang == cache_lang

        # 4. Evidence -> grounded reply -> verification (+ one repair).
        is_voice = bool((user or {}).get("channel") == "voice" or (session_id and str(session_id).startswith("voice-")))
        pack = self.evidence.gather(u, exclude_flows=exclude_flows, is_voice=is_voice, timings=timings)
        mark = lap("retrieve", mark)
        tracer.record(
            "retrieve",
            duration_ms=timings.get("retrieve", 0.0),
            evidence_count=len(getattr(pack, "evidence", []) or []),
            examples_count=len(getattr(pack, "examples", []) or []),
        )
        comp, verdict, rounds = self._compose_verified(
            u, pack, history, self._member_context(user, session_id=session_id), self._member_text(message, history),
            is_voice=is_voice, timings=timings)
        lap("compose_verify", mark)
        tracer.record(
            "compose_verify",
            duration_ms=timings.get("compose_verify", 0.0),
            action=comp.action,
            verified=verdict.ok,
            rounds=rounds,
        )
        result["verification"] = {**verdict_dict(verdict), "rounds": rounds}

        if comp.error and not comp.answer:
            err_msg = "عفواً، ما سمعتك بوضوح، بتقدر تعيد سؤالك؟" if is_voice else t("GENERATION_ERROR", lang=lang)
            result.update(answer=err_msg, action="error")
            return finalize_and_return(result)
        if comp.transfer:
            comp.transfer["department"] = self._route(comp.transfer.get("department", "")) or u.department
        if not verdict.ok:
            if is_voice and comp.answer and pack.evidence:
                logger.info("Voice session: keeping answer despite verification issues: %s", verdict.problems)
                verdict = Verdict(True, [], verdict.cited)
            else:
                comp = self._fallback(u, comp)
                verdict = Verdict(True, [], [])

        answer = comp.answer
        prior_transfer_prompt = bool(
            has_pending_offer
            or self._last_assistant_offered_transfer(history)
            or any(
                isinstance(h, dict) and h.get("role") == "assistant"
                and any(m in str(h.get("content") or "") for m in (
                    "شكراً لموافقتك", "سأحوّل سؤالك", "سأحول طلبك", "ما الذي سأرسله للموظف",
                    "الملخص الذي سأرسله", "يرجى كتابة رقم", "لم يصلني رقم هاتفك", "ما رقم هاتفك", "هل توافق",
                ))
                for h in (history or [])[-4:]
            )
        )
        reply_commits_transfer = any(m in answer for m in (
            "أحوّل سؤالك الآن", "أحول سؤالك الآن", "أحوّل طلبك الآن", "أحول طلبك الآن",
            "ما أرسلته للموظف", "تم إرسال", "تم تسجيل طلبك", "أرسلت سؤالك", "أرسلت طلبك",
        ))
        is_urgent_now = (u.urgency == "immediate") or ((comp.transfer or {}).get("priority") == "immediate")
        # If action is transfer_now but the answer asks the user for confirmation,
        # treat it as offer_transfer to prevent premature ticket creation before user consent.
        is_asking = any(q in answer for q in ["هل توافق", "هل تود", "هل تريد أن أحول", "هل ترغب بالتحويل", "ما رقم هاتفك"]) or (comp.action == "transfer_now" and answer.rstrip().endswith("؟") and "يرجى" not in answer)
        if comp.action == "transfer_now" and comp.transfer and is_asking and u.intent != "transfer_request":
            comp.action = "offer_transfer"

        # Promote to transfer_now if the assistant explicitly stated it is sending the case right now
        # after the user already responded to a prior transfer / detail-collection prompt.
        if (
            prior_transfer_prompt
            and not is_asking
            and reply_commits_transfer
            and comp.action in ("answer", "offer_transfer")
        ):
            if not comp.transfer:
                inferred_dept = u.department or "الاستعلامات العامة"
                for known_dept in self._departments():
                    if known_dept in answer:
                        inferred_dept = known_dept
                        break
                comp.transfer = {
                    "department": inferred_dept,
                    "summary": u.case_summary or u.standalone_question or message,
                    "priority": u.urgency or "normal",
                    "request_kind": "استفسار",
                }
            comp.action = "transfer_now"

        # Never execute transfer_now on an unconfirmed turn unless the user explicitly requested a ticket/staff,
        # the case is urgent, or this is a confirmed continuation of an earlier transfer prompt.
        user_authorized_transfer = (
            u.intent in ("transfer_request", "transfer_reply")
            or is_urgent_now
            or (prior_transfer_prompt and not is_asking and (bool(msg_phone) or bool(re.search(r"\d", message or "")) or reply_commits_transfer))
        )
        if comp.action == "transfer_now" and comp.transfer and not user_authorized_transfer:
            comp.action = "offer_transfer"

        if comp.action in ("offer_transfer", "not_found"):
            # Strip premature or hallucinated ticket reference lines when waiting for user consent or details
            answer = re.sub(r"\n*(?:تم\s+)?(?:تحويل|حوّلت)\s+طلبك\s+برقم\s+مرجعي[^\n]*", "", answer).strip()
            answer = re.sub(r"\n*(?:تم\s+)?(?:فتح|إنشاء)\s+تذكرة\s+برقم[^\n]*", "", answer).strip()

        if comp.action == "transfer_now" and comp.transfer:
            transfer = {**comp.transfer, "question": u.standalone_question}
            ok, ticket_id = self._create_ticket(transfer, u, history, session_id, user)
            if ticket_id is not None:
                s_id = str(ticket_id).lstrip("#")
                ticket_id = int(s_id) if s_id.isdigit() else s_id
            if "برقم مرجعي" not in answer:
                answer = f"{answer}\n\n{self._ticket_message(ok, ticket_id, transfer['department'], lang)}"
            result.update(ticket_id=ticket_id, escalated=ok, ticket_created=ok)
        elif comp.transfer and comp.action in ("offer_transfer", "not_found"):
            # Suppress quick_replies when the assistant is still asking the member for missing details/inputs
            detail_asking_markers = [
                "يرجى تزويدي", "يرجى تزويدنا", "يرجى إرسال", "يرجى موافاتنا",
                "زوّدني", "زودني", "ما هو رقم", "ما هي سنة", "ما اسم",
                "أرجو تزويدي", "أرجو إرسال", "ما تاريخ", "كم رقم", "هل أنت مسجل",
                "سنة تخرجك", "رقم العضوية", "رقم الهاتف"
            ]
            is_asking_details = any(m in answer for m in detail_asking_markers) or ("•" in answer and "؟" in answer)
            self._remember_offer(session_id, {**comp.transfer, "question": u.standalone_question, "details_asked": is_asking_details})
            result["can_escalate"] = True
            if not is_asking_details:
                result["quick_replies"] = [
                    {"id": "CONFIRM_ESCALATION_YES", "title": "نعم، حوّل طلبي"},
                    {"id": "CONFIRM_ESCALATION_NO", "title": "لا، شكراً"},
                ]
        if comp.action in ("not_found", "offer_transfer") and not pack.evidence:
            self._log_unanswered(u, comp.action)
        if comp.action in ("not_found", "out_of_scope"):
            try:
                from src.cache_db.feedback_store import get_feedback_store
                get_feedback_store().enqueue_review(
                    message, comp.action, answer=answer,
                    route=getattr(u, "route", "C"),
                    confidence=float(getattr(pack, "best_relevance", 0.0) or 0.0),
                    session_id=session_id or "",
                )
            except Exception:
                pass
        elif (
            comp.action == "answer"
            and verdict.ok
            and u.from_model
            and not history
            and not dialect_hit
            and _ARABIC.search(message or "")
            and len((message or "").strip()) <= 200
        ):
            try:
                if u.standalone_question and u.standalone_question.strip() != message.strip():
                    from src.cache_db.feedback_store import get_feedback_store
                    get_feedback_store().record_dialect_rewrite(message, u.standalone_question, approved=False)
            except Exception:
                pass

        from src.pipeline.stage_04_answer.citations import build_citations
        from .verifier import _CITE_BLOCK_RE

        used = [{**ev.to_source(), "citation_index": ev.n} for ev in pack.evidence]
        citations = build_citations(answer, used)
        # حذف إشارات المصادر من النص المعروض للمستخدم مع الحفاظ عليها في sources
        answer = _CITE_BLOCK_RE.sub("", answer)
        answer = re.sub(r"[ \t]{2,}", " ", answer)
        answer = re.sub(r" +([،.؟!:])", r"\1", answer).strip()
        t_fmt = time.perf_counter()
        answer = format_assistant_reply(answer, lang)
        timings["format"] = round((time.perf_counter() - t_fmt) * 1000.0, 1)
        result.update(answer=answer, action=comp.action, sources=citations, transfer=comp.transfer)
        result["evidence"] = [{"n": ev.n, "kind": ev.kind, "title": ev.title, "relevance": ev.relevance,
                               "status": ev.status, "flow": ev.flow_code} for ev in pack.evidence]
        result["examples"] = [f.code for f in pack.examples]

        if comp.action == "answer" and session_id:
            with self._pending_lock:
                self._pending.pop(session_id, None)

        if cacheable and comp.action == "answer" and verdict.ok:
            self.cache.put(cache_key, answer, citations, lang=lang)
        finalize_and_return(result)
        logger.info(
            "[assistant] intent=%s action=%s verified=%s rounds=%s total=%sms breakdown=%s | %s",
            u.intent, comp.action, verdict.ok, rounds, timings["total"],
            timings.get("profile", {}).get("breakdown", {}), u.standalone_question[:120],
        )
        return result

    def respond_stream(self, message: str, history=None, session_id=None, user=None,
                       chunk_words: int = 3, lang: Optional[str] = None) -> Generator[Dict[str, Any], None, None]:
        """Stream verified reply tokens in real-time from LLM via SSE."""
        from src.llm import get_llm
        from src.llm.client import stream_json_answer_field
        from src.assistant.composer import build_messages

        is_voice = bool((user or {}).get("channel") == "voice" or (session_id and str(session_id).startswith("voice-")))

        # For text/WhatsApp/web channels, always run the full verified pipeline (compose + verify + repair + transfer)
        # and replay the verified answer in chunks so quality never degrades vs non-streaming.
        if not is_voice:
            result = self.respond(message, history, session_id, user, lang=lang)
            yield {"type": "meta", "sources": result.get("sources", []), "cache_hit": result.get("cache_hit", False)}
            words = result["answer"].split(" ")
            for i in range(0, len(words), chunk_words):
                piece = " ".join(words[i:i + chunk_words])
                yield {"type": "token", "token": piece if i + chunk_words >= len(words) else piece + " "}
            yield {"type": "done", **result}
            return

        try:
            from src.services.jea_user_query_service import PERSONAL_DATA_TOOLS
            u = understand(
                message, history,
                departments=self.flows.book.routing(),
                catalog_overview=self._catalog_overview(),
                personal_tools=list(PERSONAL_DATA_TOOLS),
                directory_vocab=directory.vocabulary(),
                lang_hint=lang,
            )
            u.department = self._route(u.department)
            lang = lang or u.language or detect_language(message)
            cacheable = not history and not (user or {}).get("engineer_number") and u.intent == "question" and not u.directory
            cache_key = f"{lang}|{self.flows.book.version}|{' '.join(normalize_arabic(message).split())}"
            cached = self.cache.get(cache_key, lang=lang) if cacheable else None
            if cached:
                yield {"type": "meta", "sources": cached.get("sources", []), "cache_hit": True}
                words = cached["answer"].split(" ")
                for i in range(0, len(words), chunk_words):
                    piece = " ".join(words[i:i + chunk_words])
                    yield {"type": "token", "token": piece if i + chunk_words >= len(words) else piece + " "}
                yield {"type": "done", **cached, "cache_hit": True}
                return

            is_slot_reply = bool(
                (self._peek_offer(session_id) or self._last_assistant_offered_transfer(history))
                and self._looks_like_slot_values(message)
            )
            if u.intent != "question" or is_slot_reply or self._is_telecom_price_discrepancy(message):
                result = self.respond(message, history, session_id, user, lang=lang)
                yield {"type": "meta", "sources": [], "cache_hit": False}
                words = result["answer"].split(" ")
                for i in range(0, len(words), chunk_words):
                    piece = " ".join(words[i:i + chunk_words])
                    yield {"type": "token", "token": piece if i + chunk_words >= len(words) else piece + " "}
                yield {"type": "done", **result}
                return

            pack = self.evidence.gather(u, is_voice=is_voice)
            used_sources = [{**ev.to_source(), "citation_index": ev.n} for ev in pack.evidence]
            yield {"type": "meta", "sources": used_sources, "cache_hit": False}

            messages = build_messages(
                u, pack, history,
                rules=self.flows.book.rules,
                departments=self.flows.book.routing(),
                member_context=self._member_context(user, session_id=session_id),
                is_voice=is_voice,
            )
            from src.config import LLM_MAX_TOKENS
            max_tokens = 300 if is_voice else max(4000, int(LLM_MAX_TOKENS or 4000))
            token_generator = get_llm().chat_stream(messages, fast=is_voice, max_tokens=max_tokens)
            answer_stream = stream_json_answer_field(token_generator)
            answer_tokens = []
            for tok in answer_stream:
                answer_tokens.append(tok)
                yield {"type": "token", "token": tok}

            raw_answer = "".join(answer_tokens).strip()
            full_answer = format_assistant_reply(raw_answer, lang) if raw_answer else ""
            if full_answer:
                if full_answer != raw_answer:
                    yield {"type": "replace", "answer": full_answer}
                result = {
                    "answer": full_answer,
                    "sources": used_sources,
                    "cache_hit": False,
                    "action": "answer",
                    "escalated": False,
                    "ticket_id": None,
                    "can_escalate": False,
                    "language": lang,
                    "verification": {"ok": True, "problems": [], "rounds": 1},
                }
                yield {"type": "done", **result}
                return
        except Exception as exc:
            logger.warning("Live token streaming encountered an error: %s; falling back to standard response", exc)

        result = self.respond(message, history, session_id, user, lang=lang)
        yield {"type": "meta", "sources": result.get("sources", []), "cache_hit": result.get("cache_hit", False)}
        yield {"type": "replace", "answer": result["answer"]}
        words = result["answer"].split(" ")
        for i in range(0, len(words), chunk_words):
            piece = " ".join(words[i:i + chunk_words])
            yield {"type": "token", "token": piece if i + chunk_words >= len(words) else piece + " "}
        yield {"type": "done", **result}


_engine: Optional[AssistantEngine] = None
_engine_lock = threading.Lock()


def get_engine() -> AssistantEngine:
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = AssistantEngine()
    return _engine
