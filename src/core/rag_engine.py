import json
import logging
import re
import threading
from typing import Any, Dict, Generator, List, Optional

from src.config import MAX_API_TOP_K
from src.core.localization import resolve_language, t
from src.core.message_moderation import message_moderator
from src.core.smalltalk import is_affirmation, is_ticket_request
from src.normalization import tokenize
from src.rag_chatbot_engine import ABSTAIN_MESSAGE, RAGChatbotEngine  # noqa: F401 (re-exported)

logger = logging.getLogger("rag_engine")


class ChatEngineHolder:
    """Process-wide singleton for the heavy :class:`RAGChatbotEngine`.

    Building an engine loads the embedding model, the cross-encoder and the
    BM25 index. Every entry point shares a single, lazily-created, thread-safe
    instance so models are loaded at most once per process.
    """

    _instance: Optional["RAGChatbotEngine"] = None
    _lock = threading.Lock()

    @classmethod
    def get(cls) -> "RAGChatbotEngine":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = RAGChatbotEngine()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Drop the cached instance (used by tests / after a config change)."""
        with cls._lock:
            cls._instance = None


def clean_formatting(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"\*+", "", text)
    cleaned = re.sub(r"^#+\s*", "", cleaned, flags=re.MULTILINE)
    return cleaned.strip()


def _normalize_source(s: Any) -> Dict[str, Any]:
    if isinstance(s, dict) and "snippet" in s:  # a citation card from the engine
        res = {**s, "text": s["snippet"], "content": s["snippet"]}
        if "filename" not in res:
            res["filename"] = s.get("file_name") or s.get("source_id") or ""
        return res
    if isinstance(s, dict):
        fn = s.get("file_name") or s.get("filename") or s.get("source_id") or ""
        cid = s.get("chunk_id") or s.get("id") or s.get("source_id") or ""
        title = s.get("doc_title") or s.get("title") or s.get("source_id") or "وثيقة نقابية"
        text = s.get("chunk_text") or s.get("text") or s.get("content", "")
        score = float(s.get("final_score") or s.get("score", 0))
        return {
            "id": cid,
            "filename": fn,
            "file_name": fn,
            "title": title,
            "text": text,
            "content": text,
            "score": score,
            "final_score": score,
            "section": s.get("section", ""),
            "page": s.get("page", 0),
        }
    return {"text": str(s), "content": str(s), "title": "وثيقة نقابية", "filename": "", "id": ""}


class KnowledgeRetriever:
    """Retrieval-only search (no LLM call): same understanding, search and
    reranking as the chat pipeline."""

    def __init__(self):
        self.engine = ChatEngineHolder.get()

    @property
    def collection(self):
        return getattr(self.engine.retriever, "collection", None)

    def search(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        query = (query or "").strip()[:4000]
        if not query:
            return []
        top_k = max(1, min(int(top_k), MAX_API_TOP_K))
        ctx = self.engine.retrieve_context(query)
        return [_normalize_source(r) for r in ctx["candidates"][:top_k]]

    def retrieve(self, query_text: str = "", query: str = "", top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        q = query_text or query
        return self.search(q, top_k=top_k)


class RAGChatbot:
    """Wrapper around RAGChatbotEngine for API & CLI with backend integration."""

    def __init__(self, provider: str = "ollama"):
        self.engine = ChatEngineHolder.get()

    @property
    def cache_agent(self):
        return self.engine.cache

    # ------------------------------------------------------------------ #
    # Support tickets: only on an explicit request, or a "yes" to our offer
    # ------------------------------------------------------------------ #
    @staticmethod
    def _offer_pending(history: List[Dict[str, str]]) -> bool:
        """True when the assistant's last message offered to open a ticket."""
        for turn in reversed(history or []):
            if isinstance(turn, dict) and turn.get("role") != "user":
                content = turn.get("content", "")
                if any(t("TICKET_OFFER", lang=lg)[:25] in content for lg in ("ar", "en")):
                    return True
                if "تذكرة دعم" in content or "support ticket" in content.lower():
                    return True
        return False

    def _ticket_flow(
        self,
        query: str,
        history: Optional[List[Dict[str, str]]],
        session_id: Optional[str],
        user: Optional[Dict[str, Any]],
        lang: str,
    ) -> Optional[Dict[str, Any]]:
        history = history or []
        offered = self._offer_pending(history)
        agreed = offered and is_affirmation(query)
        if not (agreed or is_ticket_request(query)):
            return None

        user_turns = [
            h["content"] for h in history
            if isinstance(h, dict) and h.get("role") == "user" and h.get("content")
        ]
        if agreed:
            question = user_turns[-1] if user_turns else ""
        elif user_turns:
            question = f"{user_turns[-1]}\n{query}"
        else:
            question = query

        # Detect specific department for the ticket from query and history
        from src.core.smalltalk import detect_target_department
        dept = detect_target_department(query)
        if not dept:
            for turn in reversed(history):
                dept = detect_target_department(turn.get("content", ""))
                if dept:
                    break

        # A bare "open a ticket" with nothing to say yet: ask for the question (unless transferring to a known department)
        if (not question.strip() or (not user_turns and len(tokenize(query)) <= 3)) and not dept:
            return self._ticket_reply(t("TICKET_NOTHING_TO_ESCALATE", lang=lang), lang)

        if not question.strip() and dept:
            question = f"طلب تحويل واستفسار موجه إلى {dept}"

        from src.cache_db.ticket_registry import ticket_registry
        existing = ticket_registry.find_open(session_id, question) if session_id else None
        if existing:
            ticket_id = existing.get("reference_id") or existing.get("id")
            if dept and lang == "ar":
                rep = f"تم إنشاء تذكرة دعم برقم مرجعي #{ticket_id} وتحويل طلبك إلى {dept}. سيتابع معك موظف مختص من النقابة."
            elif dept and lang == "en":
                rep = f"A support ticket has been created with reference #{ticket_id} and transferred to {dept}. A staff member will follow up with you."
            else:
                rep = t("TICKET_CREATED_REPLY", lang=lang, ticket_id=ticket_id)
            return self._ticket_reply(rep, lang, escalated=True, ticket_id=ticket_id)

        try:
            from src.services.backend_client import BackendTicketingClient

            default_user = "Beneficiary" if lang == "en" else "مستفيد"
            user_name = (user.get("name") if user else None) or default_user
            ticket_title = f"طلب تحويل إلى {dept} - {user_name}" if dept else t("TICKET_TITLE", lang=lang, user_name=user_name)
            ticket_content = f"طلب تحويل واستفسار موجه إلى {dept}:\n{question}" if dept else t("TICKET_CONTENT", lang=lang, query=question)

            result = BackendTicketingClient().create_internal_ticket(
                title=ticket_title,
                content=ticket_content,
                user_phone=user.get("phone") if user else None,
                user_name=user_name,
                session_id=session_id,
                query=question,
                priority="MEDIUM",
                service_category_id=dept,
            )
            if result.get("success"):
                ticket_id = result.get("ticket_id")
                if dept and lang == "ar":
                    rep = f"تم إنشاء تذكرة دعم برقم مرجعي #{ticket_id} وتحويل طلبك إلى {dept}. سيتابع معك موظف مختص من النقابة."
                elif dept and lang == "en":
                    rep = f"A support ticket has been created with reference #{ticket_id} and transferred to {dept}. A staff member will follow up with you."
                else:
                    rep = t("TICKET_CREATED_REPLY", lang=lang, ticket_id=ticket_id)
                return self._ticket_reply(rep, lang, escalated=True, ticket_id=ticket_id)
        except Exception as exc:  # noqa: BLE001
            logger.error("[Ticket Error] %s", exc)
        return self._ticket_reply(t("TICKET_FAILED", lang=lang), lang)

    @staticmethod
    def _ticket_reply(answer: str, lang: str, escalated: bool = False, ticket_id: Any = None) -> Dict[str, Any]:
        return {
            "answer": answer, "sources": [], "cache_hit": False, "escalated": escalated,
            "ticket_id": ticket_id, "can_escalate": False,
            "moderation": {"flagged": False, "flag_type": "none"}, "language": lang, "metadata": {},
        }

    # ------------------------------------------------------------------ #
    # Chat
    # ------------------------------------------------------------------ #
    def answer_question(
        self,
        query: str,
        history: List[Dict[str, str]] = None,
        top_k: int = 15,
        session_id: Optional[str] = None,
        user: Optional[Dict[str, Any]] = None,
        lang: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        query = (query or "").strip()[:4000]
        eff_lang = resolve_language(lang_hint=lang, text=query)
        blocked, reason = message_moderator.is_blocked(query)
        if blocked:
            return {
                "answer": message_moderator.blocked_response(lang=eff_lang),
                "sources": [],
                "cache_hit": False,
                "escalated": False,
                "ticket_id": None,
                "moderation": {"flagged": True, "flag_type": reason},
                "blocked": True,
                "is_black_message": True,
                "is_black": True,
                "black_reason": reason,
                "language": eff_lang,
            }

        ticket = self._ticket_flow(query, history, session_id, user, eff_lang)
        if ticket:
            return ticket

        # Check personal service inquiries (Financial, Health Cards, Pension, Experience)
        try:
            from src.services.jea_user_query_service import get_user_query_service

            personal_resp = get_user_query_service().handle_personal_inquiry(
                query=query,
                user_context=user,
                history=history,
                lang=eff_lang,
            )
            if personal_resp is not None:
                return {
                    "answer": personal_resp["answer"],
                    "sources": personal_resp.get("sources", []),
                    "cache_hit": False,
                    "escalated": False,
                    "ticket_id": None,
                    "can_escalate": False,
                    "moderation": {"flagged": False, "flag_type": "none"},
                    "language": eff_lang,
                    "metadata": {"inquiry_type": personal_resp.get("type", "personal_inquiry")},
                }
        except Exception as exc:  # noqa: BLE001
            logger.warning("[Personal Inquiry Handler Warning] %s", exc)

        res = self.engine.process_query(
            user_query=query, history=history, session_id=session_id, lang=eff_lang,
        )
        ans = res.get("answer", "")
        if isinstance(ans, (tuple, list)):
            ans = ans[0] if ans else ""

        top_k = max(1, min(int(top_k), MAX_API_TOP_K))
        return {
            "answer": ans,
            "sources": [_normalize_source(s) for s in res.get("sources", [])[:top_k]],
            "cache_hit": res.get("cache_hit", False),
            "escalated": False,
            "ticket_id": None,
            "can_escalate": bool(res.get("can_escalate")),
            "moderation": res.get("moderation", {"flagged": False, "flag_type": "none"}),
            "language": eff_lang,
            "metadata": res.get("profiling", {}),
        }

    def answer_question_stream(
        self,
        query: str,
        history: List[Dict[str, str]] = None,
        top_k: int = 15,
        session_id: Optional[str] = None,
        user: Optional[Dict[str, Any]] = None,
        lang: Optional[str] = None,
        **kwargs,
    ) -> Generator[str, None, None]:
        def sse(event: Dict[str, Any]) -> str:
            return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

        query = (query or "").strip()[:4000]
        eff_lang = resolve_language(lang_hint=lang, text=query)
        blocked, reason = message_moderator.is_blocked(query)
        if blocked:
            msg = message_moderator.blocked_response(lang=eff_lang)
            yield sse({"type": "token", "token": msg})
            yield sse({"type": "done", "answer": msg, "is_black_message": True, "black_reason": reason,
                       "language": eff_lang, "moderation": {"flagged": True, "flag_type": reason}})
            return

        ticket = self._ticket_flow(query, history, session_id, user, eff_lang)
        if ticket:
            yield sse({"type": "token", "token": ticket["answer"]})
            yield sse({"type": "done", "answer": ticket["answer"], "escalated": ticket["escalated"],
                       "ticket_id": ticket["ticket_id"], "language": eff_lang,
                       "moderation": ticket["moderation"]})
            return

        # Check personal service inquiries (Financial, Health Cards, Pension, Experience)
        try:
            from src.services.jea_user_query_service import get_user_query_service

            personal_resp = get_user_query_service().handle_personal_inquiry(
                query=query,
                user_context=user,
                history=history,
                lang=eff_lang,
            )
            if personal_resp is not None:
                ans = personal_resp["answer"]
                yield sse({"type": "token", "token": ans})
                yield sse({
                    "type": "done",
                    "answer": ans,
                    "sources": personal_resp.get("sources", []),
                    "escalated": False,
                    "ticket_id": None,
                    "language": eff_lang,
                    "moderation": {"flagged": False, "flag_type": "none"},
                    "metadata": {"inquiry_type": personal_resp.get("type", "personal_inquiry")},
                })
                return
        except Exception as exc:  # noqa: BLE001
            logger.warning("[Personal Inquiry Stream Warning] %s", exc)

        for event in self.engine.process_query_stream(
            user_query=query, history=history, session_id=session_id, lang=eff_lang,
        ):
            yield sse(event)
