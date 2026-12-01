import json
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger("api.routes_chat")

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict

from src.api.dependencies import verify_user_key
from src.cache_db.session_manager import get_session_manager
from src.config import MAX_API_TOP_K
from src.core.localization import resolve_language, t
from src.core.message_moderation import message_moderator
from src.core.rag_engine import KnowledgeRetriever, RAGChatbot

logger = logging.getLogger("api.routes_chat")
router = APIRouter()
chatbot = RAGChatbot()


def get_chatbot() -> RAGChatbot:
    global chatbot
    if chatbot is None:
        chatbot = RAGChatbot()
    return chatbot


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
    "/search", methods=["GET", "POST"], dependencies=[Depends(verify_user_key)]
)
def search_kb(
    request: Request,
    req: Optional[SearchRequest] = None,
    query: Optional[str] = Query(None),
    top_k: int = Query(15),
    lang: Optional[str] = Query(None),
):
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
        raise HTTPException(status_code=500, detail=str(e))


@router.api_route(
    "/chat", methods=["GET", "POST"], dependencies=[Depends(verify_user_key)]
)
def chat_with_kb(
    request: Request,
    req: Optional[ChatRequest] = None,
    query: Optional[str] = Query(None),
    top_k: int = Query(15),
    lang: Optional[str] = Query(None),
):
    q, k = extract_query_and_k(req, query, top_k)
    session_id = (req.session_id or req.session) if req else None
    session_mgr = get_session_manager()

    # Support history or messages aliases from jea_backend, or fall back to stateful session store
    hist_raw = req.history if (req and req.history) else (req.messages if req else [])
    hist_dicts = [{"role": h.role, "content": h.content} for h in (hist_raw or [])]
    if hist_dicts:
        if session_id:
            session_mgr.sync_history(session_id, hist_dicts)
    elif session_id:
        hist_dicts = session_mgr.get_history(session_id)

    accept_lang = request.headers.get("accept-language")
    user_lang = getattr(req.user, "lang", None) or getattr(req.user, "language", None) if (req and req.user) else None
    lang_hint = getattr(req, "lang", None) or getattr(req, "language", None) or user_lang or lang
    eff_lang = resolve_language(lang_hint=lang_hint, text=q, accept_language=accept_lang, history=hist_dicts)

    if not q:
        raise HTTPException(status_code=400, detail=t("QUERY_EMPTY", lang=eff_lang))

    blocked, reason = message_moderator.is_blocked(q)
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

    user_dict: Optional[Dict[str, Any]] = None
    if req and req.user:
        user_dict = req.user.model_dump(exclude_none=True)
    if user_dict is None:
        user_dict = {}

    # Extract phone from query or session if missing in user payload
    if not user_dict.get("phone") and not user_dict.get("mobile"):
        from src.normalization import extract_phone_number
        ph = extract_phone_number(q) or extract_phone_number(session_id)
        if ph:
            user_dict["phone"] = ph
    user_dict = session_mgr.remember_user_context(session_id, user_dict)

    bot = get_chatbot()
    try:
        response = bot.answer_question(
            query=q,
            history=hist_dicts,
            top_k=k,
            session_id=session_id,
            user=user_dict,
            lang=eff_lang,
        )
    except Exception as exc:
        logger.error("Unhandled error in chat turn: %s", exc, exc_info=True)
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
            "error": str(exc),
        }

    ans = response.get("answer", "")
    if session_id and q and ans:
        session_mgr.add_message(session_id, "user", q)
        session_mgr.add_message(session_id, "assistant", ans)

    return response


@router.api_route(
    "/query", methods=["GET", "POST"], dependencies=[Depends(verify_user_key)]
)
def query_alias(
    request: Request,
    req: Optional[ChatRequest] = None,
    query: Optional[str] = Query(None),
    top_k: int = Query(15),
    lang: Optional[str] = Query(None),
):
    return chat_with_kb(request=request, req=req, query=query, top_k=top_k, lang=lang)


@router.api_route(
    "/chat/stream",
    methods=["GET", "POST"],
    dependencies=[Depends(verify_user_key)],
)
def chat_with_kb_stream(
    request: Request,
    req: Optional[ChatRequest] = None,
    query: Optional[str] = Query(None),
    top_k: int = Query(15),
    lang: Optional[str] = Query(None),
):
    q, k = extract_query_and_k(req, query, top_k)
    hist_raw = req.history if (req and req.history) else (req.messages if req else [])
    hist_dicts = [{"role": h.role, "content": h.content} for h in (hist_raw or [])]

    session_id = (req.session_id or req.session) if req else None
    session_mgr = get_session_manager()
    if hist_dicts:
        if session_id:
            session_mgr.sync_history(session_id, hist_dicts)
    elif session_id:
        hist_dicts = session_mgr.get_history(session_id)

    accept_lang = request.headers.get("accept-language")
    user_lang = getattr(req.user, "lang", None) or getattr(req.user, "language", None) if (req and req.user) else None
    lang_hint = getattr(req, "lang", None) or getattr(req, "language", None) or user_lang or lang
    eff_lang = resolve_language(lang_hint=lang_hint, text=q, accept_language=accept_lang, history=hist_dicts)

    if not q:
        raise HTTPException(status_code=400, detail=t("QUERY_EMPTY", lang=eff_lang))

    blocked, reason = message_moderator.is_blocked(q)
    if blocked:
        from fastapi.responses import StreamingResponse

        def blocked_stream():
            msg = message_moderator.blocked_response(lang=eff_lang)
            for token in msg:
                yield f"data: {json.dumps({'type': 'token', 'token': token}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'answer': msg, 'is_black_message': True, 'black_reason': reason, 'language': eff_lang, 'moderation': {'flagged': True, 'flag_type': reason}}, ensure_ascii=False)}\n\n"

        return StreamingResponse(blocked_stream(), media_type="text/event-stream")

    from fastapi.responses import StreamingResponse

    user_dict: Optional[Dict[str, Any]] = None
    if req and req.user:
        user_dict = req.user.model_dump(exclude_none=True)
    if user_dict is None:
        user_dict = {}

    # Extract phone from query or session if missing in user payload
    if not user_dict.get("phone") and not user_dict.get("mobile"):
        from src.normalization import extract_phone_number
        ph = extract_phone_number(q) or extract_phone_number(session_id)
        if ph:
            user_dict["phone"] = ph
    user_dict = session_mgr.remember_user_context(session_id, user_dict)

    bot = get_chatbot()

    def stream_with_session_tracking():
        accumulated_tokens = []
        final_answer = None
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
            session_mgr.add_message(session_id, "user", q)
            session_mgr.add_message(session_id, "assistant", answer_to_save)

    return StreamingResponse(
        stream_with_session_tracking(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/session/{session_id}", dependencies=[Depends(verify_user_key)])
def get_session_state(session_id: str):
    """Inspect persisted conversation history and long-term session memory."""
    mgr = get_session_manager()
    return {
        "session_id": session_id,
        "history": mgr.get_history(session_id),
        "memory": mgr.get_memory(session_id),
    }


@router.delete("/session/{session_id}", dependencies=[Depends(verify_user_key)])
def clear_session_state(session_id: str):
    """Clear conversation history and long-term memory for a session."""
    get_session_manager().clear(session_id)
    return {"session_id": session_id, "cleared": True}
