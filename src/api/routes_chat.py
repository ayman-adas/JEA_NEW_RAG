import collections
import json
import logging
import os
import threading
import time
from typing import Any, Deque, Dict, List, Optional

logger = logging.getLogger("api.routes_chat")

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict

from src.api.dependencies import INTERNAL_TOKEN, is_trusted_backend_caller, verify_user_key
from src.cache_db.session_manager import get_session_manager
from src.config import MAX_API_TOP_K
from src.core.localization import resolve_language, t
from src.core.message_moderation import message_moderator
from src.core.rag_engine import KnowledgeRetriever, RAGChatbot
from src.core.request_queue import QueueFullError, QueueTimeoutError, get_chat_queue

logger = logging.getLogger("api.routes_chat")
router = APIRouter()
chatbot = RAGChatbot()

# ── Per-client sliding-window rate limiter ───────────────────────────────────
_RATE_LIMIT_PER_MIN = int(os.getenv("CHAT_RATE_LIMIT_PER_MIN", "60") or "60")
_rate_buckets: Dict[str, Deque[float]] = {}
_rate_lock = threading.Lock()
_IDENTITY_FIELDS = ("engineer_number", "p_eng_key", "national_id", "user_id", "p_srctyp")
MAX_HISTORY_TURNS = 20
MAX_HISTORY_CHARS = 2000


def clean_history(raw: Optional[List[Any]]) -> List[Dict[str, str]]:
    """Bound client-supplied history: allow only user/assistant roles, cap length & turn count."""
    if not raw:
        return []
    out: List[Dict[str, str]] = []
    for item in raw:
        role = getattr(item, "role", None) if not isinstance(item, dict) else item.get("role")
        content = getattr(item, "content", None) if not isinstance(item, dict) else item.get("content")
        role_s = str(role or "").strip().lower()
        if role_s not in ("user", "assistant"):
            continue
        text_s = str(content or "").strip()
        if not text_s:
            continue
        out.append({"role": role_s, "content": text_s[:MAX_HISTORY_CHARS]})
    return out[-MAX_HISTORY_TURNS:]


def _check_shared_rate_limit(client_host: str, limit: int) -> Optional[bool]:
    """Check & record sliding-window rate limit in SQLite (shared across Uvicorn workers).

    Returns True if allowed, False if exceeded, or None if SQLite is unavailable.
    """
    import sqlite3
    from src.config import STORAGE_DIR

    db_path = STORAGE_DIR / "runtime_limits.db"
    now = time.time()
    cutoff = now - 60.0
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), timeout=5.0, isolation_level=None)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS chat_rate_hits ("
                "  client_host TEXT NOT NULL,"
                "  ts REAL NOT NULL"
                ")"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_rate_hits_host_ts ON chat_rate_hits(client_host, ts)")
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM chat_rate_hits WHERE ts < ?", (cutoff,))
            count = conn.execute(
                "SELECT COUNT(*) FROM chat_rate_hits WHERE client_host = ? AND ts >= ?",
                (client_host, cutoff),
            ).fetchone()[0]
            if count >= limit:
                conn.execute("COMMIT")
                return False
            conn.execute("INSERT INTO chat_rate_hits (client_host, ts) VALUES (?, ?)", (client_host, now))
            conn.execute("COMMIT")
            return True
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()
    except Exception:
        return None


def _check_rate_limit(request: Request, auth_caller: Any = "") -> None:
    """Enforce per-client sliding-window rate limit across all workers (skipped for trusted internal backend)."""
    if is_trusted_backend_caller(auth_caller):
        return
    limit = int(os.getenv("CHAT_RATE_LIMIT_PER_MIN", str(_RATE_LIMIT_PER_MIN)) or "60")
    if limit <= 0:
        return
    client_host = (request.client.host if request and request.client else "") or "unknown"

    shared_allowed = _check_shared_rate_limit(client_host, limit)
    if shared_allowed is False:
        from src.monitoring.audit_logger import audit_log
        audit_log(
            "security.rate_limit_exceeded",
            category="security",
            severity="warning",
            outcome="blocked",
            ip=client_host,
            details={"limit_per_min": limit, "backend": "sqlite"},
        )
        raise HTTPException(
            status_code=429,
            detail="تم تجاوز الحد المسموح من الطلبات، يرجى المحاولة بعد دقيقة.",
            headers={"Retry-After": "60"},
        )
    if shared_allowed is True:
        return

    # Fallback: in-memory per-worker sliding window if SQLite is unavailable
    now = time.monotonic()
    cutoff = now - 60.0
    with _rate_lock:
        bucket = _rate_buckets.setdefault(client_host, collections.deque())
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            from src.monitoring.audit_logger import audit_log
            audit_log(
                "security.rate_limit_exceeded",
                category="security",
                severity="warning",
                outcome="blocked",
                ip=client_host,
                details={"limit_per_min": limit, "backend": "memory"},
            )
            raise HTTPException(
                status_code=429,
                detail="تم تجاوز الحد المسموح من الطلبات، يرجى المحاولة بعد دقيقة.",
                headers={"Retry-After": "60"},
            )
        bucket.append(now)
        if len(_rate_buckets) > 10_000:
            for k in [k for k, v in _rate_buckets.items() if not v or v[-1] < cutoff]:
                del _rate_buckets[k]


def _sanitize_user_context(req_user: Optional["UserContext"], auth_caller: Any) -> Dict[str, Any]:
    """Build user_dict and strip spoofable identity fields unless caller is trusted backend/admin."""
    user_dict: Dict[str, Any] = req_user.model_dump(exclude_none=True) if req_user else {}
    effective_internal = os.getenv("INTERNAL_BYPASS_TOKEN", INTERNAL_TOKEN).strip()
    is_trusted = is_trusted_backend_caller(auth_caller)
    if effective_internal and not is_trusted:
        stripped = [k for k in _IDENTITY_FIELDS if k in user_dict]
        if stripped:
            logger.warning(
                "Blocked untrusted identity assertion on /chat (stripped fields: %s). "
                "Personal identity requires x-internal-token.",
                stripped,
            )
            from src.monitoring.audit_logger import audit_log
            audit_log(
                "security.identity_spoof_blocked",
                category="security",
                severity="warning",
                outcome="blocked",
                actor="user-key",
                details={"stripped_fields": stripped},
            )
            for k in stripped:
                user_dict.pop(k, None)
    return user_dict


def get_chatbot() -> RAGChatbot:
    global chatbot
    if chatbot is None:
        chatbot = RAGChatbot()
    return chatbot


def _recover_after_crash() -> None:
    """Reset potentially poisoned engine/LLM singletons after an unhandled error."""
    global chatbot
    try:
        from src.core.rag_engine import ChatEngineHolder
        ChatEngineHolder.reset()
    except Exception:
        pass
    try:
        from src.llm.client import reset_llm_client
        reset_llm_client()
    except Exception:
        pass
    chatbot = None


class UserContext(BaseModel):
    model_config = ConfigDict(extra="ignore")
    user_id: Optional[str] = None
    name: Optional[str] = None
    phone: Optional[str] = None
    mobile: Optional[str] = None
    engineer_number: Optional[str] = None
    user_type: Optional[Any] = None
    type: Optional[Any] = None
    national_id: Optional[str] = None
    p_srctyp: Optional[Any] = None
    p_eng_key: Optional[str] = None
    channel: Optional[str] = None
    lang: Optional[str] = None
    language: Optional[str] = None


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    role: str
    content: str


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    query: str
    history: Optional[List[ChatMessage]] = []
    messages: Optional[List[ChatMessage]] = None
    top_k: int = 15
    session_id: Optional[str] = None
    session: Optional[str] = None
    message_id: Optional[str] = None
    channel: Optional[str] = None
    source: Optional[str] = None
    lang: Optional[str] = None
    language: Optional[str] = None
    user: Optional[UserContext] = None


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    query: str
    top_k: int = 15
    lang: Optional[str] = None
    language: Optional[str] = None


def extract_query_and_k(
    req: Optional[BaseModel], query_param: Optional[str], top_k_param: int
):
    q = getattr(req, "query", None) if req else None
    if not q:
        q = query_param
    k = getattr(req, "top_k", top_k_param) if req else top_k_param
    k = max(1, min(int(k), MAX_API_TOP_K))  # a client cannot ask for an unbounded search
    if q:
        q = q.strip()[:4000]
    return q, k


@router.api_route(
    "/search", methods=["GET", "POST"]
)
def search_kb(
    request: Request,
    req: Optional[SearchRequest] = None,
    query: Optional[str] = Query(None),
    top_k: int = Query(15),
    lang: Optional[str] = Query(None),
    auth_caller: Any = Depends(verify_user_key),
):
    _check_rate_limit(request, auth_caller)
    q, k = extract_query_and_k(req, query, top_k)
    accept_lang = request.headers.get("accept-language")
    lang_hint = getattr(req, "lang", None) or getattr(req, "language", None) or lang
    eff_lang = resolve_language(lang_hint=lang_hint, text=q, accept_language=accept_lang)

    if not q:
        raise HTTPException(status_code=400, detail=t("QUERY_EMPTY", lang=eff_lang))

    blocked, reason = message_moderator.is_blocked(q)
    if blocked:
        return {
            "query": q,
            "results": [],
            "blocked": True,
            "is_black_message": True,
            "is_black": True,
            "black_reason": reason,
            "language": eff_lang,
            "message": message_moderator.blocked_response(lang=eff_lang),
        }
    try:
        retriever = KnowledgeRetriever()
        results = retriever.retrieve(query_text=q, top_k=k)
        return {"query": q, "results": results, "language": eff_lang}
    except Exception as e:
        logger.error("Search failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Search failed due to an internal error.")


@router.api_route(
    "/chat", methods=["GET", "POST"]
)
def chat_with_kb(
    request: Request,
    req: Optional[ChatRequest] = None,
    query: Optional[str] = Query(None),
    top_k: int = Query(15),
    lang: Optional[str] = Query(None),
    auth_caller: Any = Depends(verify_user_key),
):
    _check_rate_limit(request, auth_caller)
    q, k = extract_query_and_k(req, query, top_k)
    session_id = (req.session_id or req.session) if req else None
    session_mgr = get_session_manager()
    is_trusted = is_trusted_backend_caller(auth_caller)
    user_dict = _sanitize_user_context(req.user if req else None, auth_caller)
    caller_owner = session_mgr.extract_owner_id(user_dict)

    # Anti-IDOR: verify caller may access this session_id before reading/writing history or profile
    if session_id and not session_mgr.assert_session_access(session_id, caller_owner, is_internal=is_trusted):
        from src.monitoring.audit_logger import audit_log
        audit_log(
            "security.session_idor_denied",
            category="security",
            severity="critical",
            outcome="denied",
            actor=caller_owner or "anonymous",
            ip=(request.client.host if request and request.client else ""),
            session_id=session_id,
            details={"endpoint": "/chat"},
        )
        raise HTTPException(status_code=403, detail="Access denied: session belongs to another user")

    # Support history or messages aliases from jea_backend, or fall back to stateful session store
    hist_raw = req.history if (req and req.history) else (req.messages if req else [])
    hist_dicts = clean_history(hist_raw)

    accept_lang = request.headers.get("accept-language")
    user_lang = getattr(req.user, "lang", None) or getattr(req.user, "language", None) if (req and req.user) else None
    lang_hint = getattr(req, "lang", None) or getattr(req, "language", None) or user_lang or lang
    eff_lang = resolve_language(lang_hint=lang_hint, text=q, accept_language=accept_lang, history=hist_dicts)

    if not q:
        raise HTTPException(status_code=400, detail=t("QUERY_EMPTY", lang=eff_lang))

    blocked, reason = message_moderator.is_blocked(q)
    if not blocked and hist_dicts:
        blocked, reason = message_moderator.has_blocked_history(hist_dicts)
    if blocked:
        from src.monitoring.audit_logger import audit_log
        audit_log(
            "security.moderation_blocked",
            category="security",
            severity="warning",
            outcome="blocked",
            actor=caller_owner or ("internal-backend" if is_trusted else "user-key"),
            ip=(request.client.host if request and request.client else ""),
            session_id=session_id or "",
            details={"reason": reason, "query_preview": q[:160]},
        )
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

    if hist_dicts:
        if session_id:
            try:
                session_mgr.sync_history(session_id, hist_dicts)
            except Exception as exc:
                logger.warning("sync_history failed (continuing): %s", exc)
    elif session_id:
        try:
            hist_dicts = session_mgr.get_history(session_id)
        except Exception as exc:
            logger.warning("get_history failed (continuing): %s", exc)
            hist_dicts = []

    # Extract phone from query or session if missing in user payload
    if not user_dict.get("phone") and not user_dict.get("mobile"):
        from src.normalization import extract_phone_number
        ph = extract_phone_number(q) or extract_phone_number(session_id)
        if ph:
            user_dict["phone"] = ph
            user_dict["_phone_from_message"] = True
    try:
        user_dict = session_mgr.remember_user_context(session_id, user_dict)
    except PermissionError:
        raise HTTPException(status_code=403, detail="Access denied: session belongs to another user")
    except Exception as exc:
        logger.warning("remember_user_context failed (continuing): %s", exc)

    bot = get_chatbot()
    queue = get_chat_queue()
    try:
        with queue.slot():
            response = bot.answer_question(
                query=q,
                history=hist_dicts,
                top_k=k,
                session_id=session_id,
                user=user_dict,
                lang=eff_lang,
            )
    except QueueFullError:
        raise HTTPException(
            status_code=429,
            detail="الخادم مشغول حالياً بعدد كبير من الطلبات، يرجى المحاولة بعد لحظات." if eff_lang == "ar" else "Server busy, please retry shortly.",
            headers={"Retry-After": "3"},
        )
    except QueueTimeoutError:
        raise HTTPException(
            status_code=503,
            detail="انتهت مهلة الانتظار في قائمة الطلبات، يرجى إعادة المحاولة." if eff_lang == "ar" else "Request queue timeout, please retry.",
            headers={"Retry-After": "5"},
        )
    except Exception as exc:
        logger.error("Unhandled error in chat turn: %s", exc, exc_info=True)
        _recover_after_crash()
        fallback_msg = (
            "عذراً، حدث خطأ مؤقت أثناء معالجة استفسارك. يرجى إعادة المحاولة أو التواصل مع الدعم الفني."
            if eff_lang == "ar" else
            "Sorry, a temporary error occurred while processing your request. Please try again or contact support."
        )
        return {
            "answer": fallback_msg,
            "action": "answer",
            "sources": [],
            "transfer": None,
            "ticket_id": None,
            "escalated": False,
            "can_escalate": False,
            "cache_hit": False,
            "language": eff_lang,
            "error": "internal_error",
        }

    ans = response.get("answer", "")
    if session_id and q and ans and not response.get("error") and response.get("action") != "error":
        try:
            session_mgr.add_message(session_id, "user", q)
            session_mgr.add_message(session_id, "assistant", ans)
        except Exception as exc:
            logger.warning("Failed saving chat turn to session: %s", exc)

    return response


@router.api_route(
    "/query", methods=["GET", "POST"]
)
def query_alias(
    request: Request,
    req: Optional[ChatRequest] = None,
    query: Optional[str] = Query(None),
    top_k: int = Query(15),
    lang: Optional[str] = Query(None),
    auth_caller: Any = Depends(verify_user_key),
):
    return chat_with_kb(request=request, req=req, query=query, top_k=top_k, lang=lang, auth_caller=auth_caller)


@router.api_route(
    "/chat/stream",
    methods=["GET", "POST"],
)
def chat_with_kb_stream(
    request: Request,
    req: Optional[ChatRequest] = None,
    query: Optional[str] = Query(None),
    top_k: int = Query(15),
    lang: Optional[str] = Query(None),
    auth_caller: Any = Depends(verify_user_key),
):
    _check_rate_limit(request, auth_caller)
    q, k = extract_query_and_k(req, query, top_k)
    hist_raw = req.history if (req and req.history) else (req.messages if req else [])
    hist_dicts = clean_history(hist_raw)

    session_id = (req.session_id or req.session) if req else None
    session_mgr = get_session_manager()
    is_trusted = is_trusted_backend_caller(auth_caller)
    user_dict = _sanitize_user_context(req.user if req else None, auth_caller)
    caller_owner = session_mgr.extract_owner_id(user_dict)

    if session_id and not session_mgr.assert_session_access(session_id, caller_owner, is_internal=is_trusted):
        raise HTTPException(status_code=403, detail="Access denied: session belongs to another user")

    accept_lang = request.headers.get("accept-language")
    user_lang = getattr(req.user, "lang", None) or getattr(req.user, "language", None) if (req and req.user) else None
    lang_hint = getattr(req, "lang", None) or getattr(req, "language", None) or user_lang or lang
    eff_lang = resolve_language(lang_hint=lang_hint, text=q, accept_language=accept_lang, history=hist_dicts)

    if not q:
        raise HTTPException(status_code=400, detail=t("QUERY_EMPTY", lang=eff_lang))

    blocked, reason = message_moderator.is_blocked(q)
    if not blocked and hist_dicts:
        blocked, reason = message_moderator.has_blocked_history(hist_dicts)
    if blocked:
        from fastapi.responses import StreamingResponse

        def blocked_stream():
            msg = message_moderator.blocked_response(lang=eff_lang)
            for token in msg:
                yield f"data: {json.dumps({'type': 'token', 'token': token}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'answer': msg, 'is_black_message': True, 'black_reason': reason, 'language': eff_lang, 'moderation': {'flagged': True, 'flag_type': reason}}, ensure_ascii=False)}\n\n"

        return StreamingResponse(blocked_stream(), media_type="text/event-stream")

    if hist_dicts:
        if session_id:
            try:
                session_mgr.sync_history(session_id, hist_dicts)
            except Exception as exc:
                logger.warning("sync_history failed (continuing): %s", exc)
    elif session_id:
        try:
            hist_dicts = session_mgr.get_history(session_id)
        except Exception as exc:
            logger.warning("get_history failed (continuing): %s", exc)
            hist_dicts = []

    from fastapi.responses import StreamingResponse

    # Extract phone from query or session if missing in user payload
    if not user_dict.get("phone") and not user_dict.get("mobile"):
        from src.normalization import extract_phone_number
        ph = extract_phone_number(q) or extract_phone_number(session_id)
        if ph:
            user_dict["phone"] = ph
            user_dict["_phone_from_message"] = True
    try:
        user_dict = session_mgr.remember_user_context(session_id, user_dict)
    except PermissionError:
        raise HTTPException(status_code=403, detail="Access denied: session belongs to another user")
    except Exception as exc:
        logger.warning("remember_user_context failed (continuing): %s", exc)

    bot = get_chatbot()
    queue = get_chat_queue()
    try:
        queue.acquire()
    except QueueFullError:
        raise HTTPException(
            status_code=429,
            detail="الخادم مشغول حالياً، يرجى المحاولة بعد لحظات." if eff_lang == "ar" else "Server busy, please retry shortly.",
            headers={"Retry-After": "3"},
        )
    except QueueTimeoutError:
        raise HTTPException(
            status_code=503,
            detail="انتهت مهلة الانتظار في قائمة الطلبات، يرجى إعادة المحاولة." if eff_lang == "ar" else "Request queue timeout, please retry.",
            headers={"Retry-After": "5"},
        )

    def stream_with_session_tracking():
        accumulated_tokens = []
        final_answer = None
        try:
            for chunk in bot.answer_question_stream(
                query=q,
                history=hist_dicts,
                top_k=k,
                session_id=session_id,
                user=user_dict,
                lang=eff_lang,
            ):
                if chunk.startswith("data: "):
                    try:
                        payload = json.loads(chunk[6:].strip())
                        ev_type = payload.get("type")
                        if ev_type == "token":
                            accumulated_tokens.append(payload.get("token", ""))
                        elif ev_type in ("done", "replace") and payload.get("answer"):
                            final_answer = payload.get("answer")
                    except Exception:
                        pass
                yield chunk

            answer_to_save = final_answer or "".join(accumulated_tokens)
            if session_id and q and answer_to_save:
                try:
                    session_mgr.add_message(session_id, "user", q)
                    session_mgr.add_message(session_id, "assistant", answer_to_save)
                except Exception as exc:
                    logger.warning("Failed saving streamed turn to session: %s", exc)
        except Exception as exc:
            logger.error("Unhandled error in chat stream: %s", exc, exc_info=True)
            _recover_after_crash()
            fallback_msg = (
                "عذراً، حدث خطأ مؤقت أثناء معالجة استفسارك. يرجى إعادة المحاولة."
                if eff_lang == "ar" else
                "Sorry, a temporary error occurred while processing your request. Please try again."
            )
            yield f"data: {json.dumps({'type': 'done', 'answer': fallback_msg, 'action': 'answer', 'sources': [], 'language': eff_lang, 'error': 'internal_error'}, ensure_ascii=False)}\n\n"
        finally:
            queue.release()

    return StreamingResponse(
        stream_with_session_tracking(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/session/{session_id}")
def get_session_state(
    session_id: str,
    x_user_id: Optional[str] = Header(None, alias="X-User-Id"),
    auth_caller: Any = Depends(verify_user_key),
):
    """Inspect persisted conversation history and long-term session memory (owner-verified)."""
    mgr = get_session_manager()
    is_trusted = is_trusted_backend_caller(auth_caller)
    if not mgr.assert_session_access(session_id, x_user_id or "", is_internal=is_trusted):
        from src.monitoring.audit_logger import audit_log
        audit_log(
            "security.session_idor_denied",
            category="security",
            severity="critical",
            outcome="denied",
            actor=x_user_id or "anonymous",
            session_id=session_id,
            details={"endpoint": "/session"},
        )
        raise HTTPException(status_code=403, detail="Access denied: session belongs to another user")
    mem = mgr.get_memory(session_id)
    if not is_trusted and isinstance(mem.get("user_profile"), dict):
        redacted_profile = {k: v for k, v in mem["user_profile"].items() if k not in _IDENTITY_FIELDS}
        mem = {**mem, "user_profile": redacted_profile}
    return {
        "session_id": session_id,
        "history": mgr.get_history(session_id),
        "memory": mem,
    }


@router.delete("/session/{session_id}")
def clear_session_state(
    session_id: str,
    x_user_id: Optional[str] = Header(None, alias="X-User-Id"),
    auth_caller: Any = Depends(verify_user_key),
):
    """Clear conversation history and long-term memory for a session (owner-verified)."""
    mgr = get_session_manager()
    is_trusted = is_trusted_backend_caller(auth_caller)
    if not mgr.assert_session_access(session_id, x_user_id or "", is_internal=is_trusted):
        from src.monitoring.audit_logger import audit_log
        audit_log(
            "security.session_idor_denied",
            category="security",
            severity="critical",
            outcome="denied",
            actor=x_user_id or "anonymous",
            session_id=session_id,
            details={"endpoint": "/session"},
        )
        raise HTTPException(status_code=403, detail="Access denied: session belongs to another user")
    mgr.clear(session_id)
    return {"session_id": session_id, "cleared": True}


@router.get("/queue/status", dependencies=[Depends(verify_user_key)])
def queue_status():
    """Return live request queue & concurrency metrics."""
    return get_chat_queue().stats()


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    question: str
    rating: int  # +1 helpful, -1 unhelpful
    answer: Optional[str] = ""
    comment: Optional[str] = ""
    session_id: Optional[str] = ""
    route: Optional[str] = ""
    action: Optional[str] = ""
    confidence: Optional[float] = 0.0


@router.post("/chat/feedback", dependencies=[Depends(verify_user_key)])
def submit_chat_feedback(req: FeedbackRequest):
    """Record member rating (+1 helpful / -1 unhelpful); low ratings enter the admin review queue."""
    if not (req.question or "").strip():
        raise HTTPException(status_code=400, detail="question is required")
    from src.cache_db.feedback_store import get_feedback_store

    return get_feedback_store().add_feedback(
        question=req.question,
        rating=req.rating,
        answer=req.answer or "",
        comment=req.comment or "",
        session_id=req.session_id or "",
        route=req.route or "",
        action=req.action or "",
        confidence=float(req.confidence or 0.0),
    )
