import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict

from src.api.dependencies import verify_user_key
from src.api.rate_limit import limit_chat
from src.config import MAX_API_TOP_K
from src.core.localization import resolve_language, t
from src.core.message_moderation import message_moderator
from src.core.rag_engine import KnowledgeRetriever, RAGChatbot

router = APIRouter()
logger = logging.getLogger(__name__)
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
    engineer_number: Optional[str] = None
    channel: Optional[str] = None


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


MAX_HISTORY_TURNS = 20       # a client cannot send an unbounded conversation
MAX_HISTORY_CHARS = 2000     # per message


def clean_history(raw) -> List[Dict[str, str]]:
    """Last turns only, known roles only, each message cut to a sensible length."""
    turns = []
    for h in raw or []:
        role = (getattr(h, "role", "") or "").lower()
        content = (getattr(h, "content", "") or "").strip()
        if role in ("user", "assistant") and content:
            turns.append({"role": role, "content": content[:MAX_HISTORY_CHARS]})
    return turns[-MAX_HISTORY_TURNS:]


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
    "/search", methods=["GET", "POST"], dependencies=[Depends(verify_user_key), Depends(limit_chat)]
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
        logger.exception("Search failed: %s", e)
        raise HTTPException(status_code=500, detail="Search failed")


@router.api_route(
    "/chat", methods=["GET", "POST"], dependencies=[Depends(verify_user_key), Depends(limit_chat)]
)
def chat_with_kb(
    request: Request,
    req: Optional[ChatRequest] = None,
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

    # Support history or messages aliases from jea_backend
    hist_raw = req.history if (req and req.history) else (req.messages if req else [])
    hist_dicts = clean_history(hist_raw)

    session_id = (req.session_id or req.session) if req else None
    user_dict: Optional[Dict[str, Any]] = None
    if req and req.user:
        user_dict = req.user.model_dump(exclude_none=True)

    bot = get_chatbot()
    response = bot.answer_question(
        query=q,
        history=hist_dicts,
        top_k=k,
        session_id=session_id,
        user=user_dict,
        lang=eff_lang,
    )
    return response


@router.api_route(
    "/query", methods=["GET", "POST"], dependencies=[Depends(verify_user_key), Depends(limit_chat)]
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
    dependencies=[Depends(verify_user_key), Depends(limit_chat)],
)
def chat_with_kb_stream(
    request: Request,
    req: Optional[ChatRequest] = None,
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
        import json

        from fastapi.responses import StreamingResponse

        def blocked_stream():
            msg = message_moderator.blocked_response(lang=eff_lang)
            for token in msg:
                yield f"data: {json.dumps({'type': 'token', 'token': token}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'answer': msg, 'is_black_message': True, 'black_reason': reason, 'language': eff_lang, 'moderation': {'flagged': True, 'flag_type': reason}}, ensure_ascii=False)}\n\n"

        return StreamingResponse(blocked_stream(), media_type="text/event-stream")

    from fastapi.responses import StreamingResponse

    hist_raw = req.history if (req and req.history) else (req.messages if req else [])
    hist_dicts = clean_history(hist_raw)

    session_id = (req.session_id or req.session) if req else None
    user_dict: Optional[Dict[str, Any]] = None
    if req and req.user:
        user_dict = req.user.model_dump(exclude_none=True)

    bot = get_chatbot()
    return StreamingResponse(
        bot.answer_question_stream(
            query=q,
            history=hist_dicts,
            top_k=k,
            session_id=session_id,
            user=user_dict,
            lang=eff_lang,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
