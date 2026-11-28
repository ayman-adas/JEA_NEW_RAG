"""Entry points shared by the API, voice and CLI. The work happens in ``src.assistant``."""

import json
import logging
import re
import threading
from typing import Any, Dict, Generator, List, Optional

from src.config import MAX_API_TOP_K
from src.core.localization import resolve_language
from src.core.message_moderation import message_moderator

logger = logging.getLogger("rag_engine")

_NO_MODERATION = {"flagged": False, "flag_type": "none"}


class ChatEngineHolder:
    """Process-wide, lazily created :class:`AssistantEngine` (models load at most once)."""

    _instance = None
    _lock = threading.Lock()

    @classmethod
    def get(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    from src.assistant.engine import get_engine

                    cls._instance = get_engine()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        with cls._lock:
            cls._instance = None


def clean_formatting(text: str) -> str:
    """Plain text for voice: no Markdown emphasis/headings and no source markers."""
    if not text:
        return ""
    cleaned = re.sub(r"\s*\[\s*(?:المصدر|Source)\s*\d+\s*\]", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\*+", "", cleaned)
    cleaned = re.sub(r"^#+\s*", "", cleaned, flags=re.MULTILINE)
    return cleaned.strip()


def _normalize_source(s: Dict[str, Any]) -> Dict[str, Any]:
    text = s.get("snippet") or s.get("text") or s.get("parent_text") or ""
    fn = s.get("file") or s.get("file_name") or s.get("filename") or ""
    score = float(s.get("relevance") or s.get("final_score") or s.get("score") or 0.0)
    is_excel = bool(fn.lower().endswith((".xlsx", ".xlsm", ".xls", ".csv")) or s.get("source_type") == "excel")
    source_type = "excel" if is_excel else (s.get("source_type") or s.get("kind", "document"))
    return {
        **s,
        "id": s.get("chunk_id") or s.get("id") or "",
        "filename": fn,
        "file_name": fn,
        "title": s.get("title") or s.get("doc_title") or fn or "وثيقة نقابية",
        "text": text,
        "content": text,
        "score": score,
        "final_score": score,
        "source_type": source_type,
        "is_table": is_excel,
        "section": s.get("section", ""),
        "page": s.get("page", 0),
    }


class KnowledgeRetriever:
    """Search only (no answer model): hybrid search + cross-encoder rerank."""

    def __init__(self):
        self.engine = ChatEngineHolder.get()

    @property
    def collection(self):
        return getattr(self.engine.evidence.retriever, "collection", None)

    def search(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        query = (query or "").strip()[:4000]
        if not query:
            return []
        top_k = max(1, min(int(top_k), MAX_API_TOP_K))
        ev = self.engine.evidence
        fused = ev.retriever.retrieve_multi([query], top_k=max(30, top_k))
        ranked = ev.reranker.rerank(query, fused, top_k=top_k)
        return [_normalize_source(c) for c in ranked]

    def retrieve(self, query_text: str = "", query: str = "", top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        return self.search(query_text or query, top_k=top_k)


class RAGChatbot:
    """Chat facade with the response shape the API, voice and backend expect."""

    def __init__(self, provider: Optional[str] = None):
        self._engine = None

    @property
    def engine(self):
        if self._engine is None:
            self._engine = ChatEngineHolder.get()
        return self._engine

    @property
    def cache_agent(self):
        return self.engine.cache

    @staticmethod
    def _blocked(query: str, lang: str) -> Optional[Dict[str, Any]]:
        blocked, reason = message_moderator.is_blocked(query)
        if not blocked:
            return None
        return {
            "answer": message_moderator.blocked_response(lang=lang), "sources": [], "cache_hit": False,
            "escalated": False, "ticket_id": None, "can_escalate": False,
            "moderation": {"flagged": True, "flag_type": reason}, "blocked": True,
            "is_black_message": True, "is_black": True, "black_reason": reason, "language": lang,
        }

    @staticmethod
    def _shape(res: Dict[str, Any], top_k: int) -> Dict[str, Any]:
        return {
            "answer": res["answer"],
            "sources": [_normalize_source(s) for s in res.get("sources", [])[:top_k]],
            "cache_hit": res.get("cache_hit", False),
            "escalated": res.get("escalated", False),
            "ticket_id": res.get("ticket_id"),
            "ticket_created": res.get("ticket_created", False),
            "can_escalate": res.get("can_escalate", False),
            "quick_replies": res.get("quick_replies"),
            "moderation": _NO_MODERATION,
            "language": res.get("language"),
            "action": res.get("action"),
            "metadata": {
                "understanding": res.get("understanding"),
                "verification": res.get("verification"),
                "timings": res.get("timings"),
                "trace": res.get("trace"),
                "transfer": res.get("transfer"),
            },
        }

    def answer_question(self, query: str, history: List[Dict[str, str]] = None, top_k: int = 15,
                        session_id: Optional[str] = None, user: Optional[Dict[str, Any]] = None,
                        lang: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        query = (query or "").strip()[:4000]
        eff_lang = resolve_language(lang_hint=lang, text=query, history=history)
        blocked = self._blocked(query, eff_lang)
        if blocked:
            return blocked
        res = self.engine.respond(query, history=history or [], session_id=session_id, user=user, lang=eff_lang)
        return self._shape(res, max(1, min(int(top_k), MAX_API_TOP_K)))

    def answer_question_stream(self, query: str, history: List[Dict[str, str]] = None, top_k: int = 15,
                               session_id: Optional[str] = None, user: Optional[Dict[str, Any]] = None,
                               lang: Optional[str] = None, **kwargs) -> Generator[str, None, None]:
        def sse(event: Dict[str, Any]) -> str:
            return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

        query = (query or "").strip()[:4000]
        eff_lang = resolve_language(lang_hint=lang, text=query, history=history)
        blocked = self._blocked(query, eff_lang)
        if blocked:
            yield sse({"type": "token", "token": blocked["answer"]})
            yield sse({"type": "done", **blocked})
            return
        k = max(1, min(int(top_k), MAX_API_TOP_K))
        for event in self.engine.respond_stream(query, history=history or [], session_id=session_id, user=user, lang=eff_lang):
            if event["type"] == "done":
                yield sse({"type": "done", **self._shape(event, k)})
            else:
                yield sse(event)
