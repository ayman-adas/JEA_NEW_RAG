import logging
import os
import sys

# Force UTF-8 encoding on Windows console stdout/stderr
if sys.platform == "win32":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response

from src.cache_db.document_registry import DocumentRegistry
from src.config import LOG_LEVEL, STRICT_STARTUP, WARMUP_ON_STARTUP
from src.core.rag_engine import KnowledgeRetriever

from .routes_admin import router as admin_router
from .routes_admin_ui import router as admin_ui_router
from .routes_chat import router as chat_router
from .routes_voice import router as voice_router

try:
    from .whatsapp_call_router import router as whatsapp_call_router
except Exception as _e:
    whatsapp_call_router = None

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ────────────────────────────────────────────────────────
    # 1. Clear the transient semantic cache so a restart never serves an
    #    answer produced from a previous (possibly deleted) corpus.
    try:
        from src.cache_db.semantic_cache import get_cache
        get_cache().clear()  # the shared instance the engine uses
        logger.info("Cleared semantic cache at startup.")
    except Exception as e:  # noqa: BLE001
        logger.warning("Could not clear semantic cache at startup: %s", e)

    # 2. Reconcile dense (Chroma) and sparse (BM25) indexes so they cannot
    #    drift after a crash mid-ingestion.
    try:
        from src.kb_ingestor.ingestion import ChromaIndexer
        report = ChromaIndexer().sync_indexes()
        logger.info("Index reconciliation: %s", report)
    except Exception as e:  # noqa: BLE001
        logger.warning("Index reconciliation skipped: %s", e)
        if STRICT_STARTUP:
            raise

    # 3. Optional warm-up: load models eagerly so request #1 is not penalised
    #    by a cold model load.
    if WARMUP_ON_STARTUP:
        try:
            from src.core.rag_engine import ChatEngineHolder
            status = ChatEngineHolder.get().warmup()
            logger.info("Model warm-up status: %s", status)
            if STRICT_STARTUP and not all(status.values()):
                raise RuntimeError(f"Strict startup: warm-up incomplete: {status}")
        except Exception as e:  # noqa: BLE001
            logger.warning("Model warm-up skipped: %s", e)
            if STRICT_STARTUP:
                raise

    # 4. Initialize Flow Library dense vectors in background / cache
    try:
        from src.assistant.flows import get_flow_library
        get_flow_library().warmup(wait=False)
        logger.info("Flow library dense vectors warm-up started.")
    except Exception as e:  # noqa: BLE001
        logger.warning("Flow library warm-up skipped: %s", e)

    # 5. Background Periodic Maintenance Cron Scheduler
    try:
        from src.core.cronjob import get_cron_scheduler
        await get_cron_scheduler().start()
        logger.info("Core cron scheduler started.")
    except Exception as e:  # noqa: BLE001
        logger.warning("Core cron scheduler startup skipped: %s", e)

    yield

    # ── Shutdown ───────────────────────────────────────────────────────
    try:
        from src.core.cronjob import get_cron_scheduler
        await get_cron_scheduler().stop()
        logger.info("Core cron scheduler stopped.")
    except Exception as e:  # noqa: BLE001
        logger.warning("Error stopping core cron scheduler: %s", e)
    try:
        from src.voice.whatsapp_webrtc import get_whatsapp_webrtc_manager
        await get_whatsapp_webrtc_manager().shutdown()
    except Exception as e:  # noqa: BLE001
        logger.warning("WhatsApp WebRTC shutdown warning: %s", e)
    try:
        from src.cache_db.semantic_cache import get_cache
        get_cache().clear()
        logger.info("Cleared semantic cache at shutdown.")
    except Exception as e:  # noqa: BLE001
        logger.warning("Could not clear semantic cache at shutdown: %s", e)


app = FastAPI(title="Guild Knowledge Base RAG Chatbot UI", version="3.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "").split(",") if os.getenv("CORS_ORIGINS") else ["*"],
    allow_methods=["POST", "GET", "DELETE"],
    allow_headers=["X-API-Key", "Content-Type", "X-Internal-Token", "X-User-Id"],
)


@app.middleware("http")
async def add_security_headers(request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response

app.include_router(chat_router, prefix="/api")
app.include_router(chat_router)
app.include_router(admin_router, prefix="/api/admin")
app.include_router(admin_ui_router)
app.include_router(voice_router)
if whatsapp_call_router is not None:
    app.include_router(whatsapp_call_router)

@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)

@app.get("/health")
@app.get("/api/health")
async def health():
    """Liveness probe.

    Reports process liveness plus (best-effort) the current chunk count so a
    caller can distinguish "up but empty index" from "up and serving". Never
    fails: a missing index reports ``chunks: null`` rather than a 5xx.
    """
    chunks = None
    try:
        collection = KnowledgeRetriever().collection
        chunks = collection.count() if collection is not None else None
    except Exception:  # noqa: BLE001
        chunks = None
    return {"status": "ok", "version": "3.0.0", "chunks": chunks}

@app.get("/api/ready")
async def ready():
    try:
        retriever = KnowledgeRetriever()
        chunk_count = retriever.collection.count()
        return {"status": "ready", "chunks": chunk_count}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Database not ready: {e}")

@app.get("/api/stats")
def get_stats():
    total_docs = 0
    total_chunks = 0
    try:
        registry = DocumentRegistry()
        total_docs = len(registry.list_documents())
    except Exception:
        pass
    try:
        retriever = KnowledgeRetriever()
        if retriever.collection:
            total_chunks = retriever.collection.count()
    except Exception:
        pass
    return {
        "total_documents": total_docs,
        "total_chunks": total_chunks,
        "total_child_chunks": total_chunks,
    }

@app.get("/", response_class=HTMLResponse)
def serve_ui():
    return HTML_CONTENT.replace("{{DEFAULT_USER_KEY}}", "")



HTML_CONTENT = r"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>نقابة المهندسين الأردنيين — المساعد الذكي (RAG Chatbot)</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Tajawal:wght@400;500;700;800&family=Outfit:wght@400;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-gradient: linear-gradient(135deg, #0b0f19 0%, #111827 50%, #0b0f19 100%);
            --header-bg: rgba(17, 24, 39, 0.95);
            --card-bg: rgba(30, 41, 59, 0.7);
            --card-border: rgba(255, 255, 255, 0.08);
            --user-msg-bg: linear-gradient(135deg, #4f46e5 0%, #6366f1 100%);
            --bot-msg-bg: rgba(30, 41, 59, 0.85);
            --accent-glow: #6366f1;
            --teal-accent: #14b8a6;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --accordion-bg: rgba(15, 23, 42, 0.6);
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Tajawal', 'Outfit', sans-serif;
        }

        body {
            background: var(--bg-gradient);
            color: var(--text-main);
            height: 100vh;
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }

        header {
            background: var(--header-bg);
            backdrop-filter: blur(16px);
            border-bottom: 1px solid var(--card-border);
            padding: 1.2rem 2rem;
            display: flex;
            justify-content: center;
            align-items: center;
            text-align: center;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
            z-index: 100;
            flex-direction: column;
        }

        .header-brand {
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 0.3rem;
        }

        .header-brand h1 {
            font-size: 1.65rem;
            font-weight: 800;
            background: linear-gradient(135deg, #ffffff 0%, #cbd5e1 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            letter-spacing: -0.5px;
            display: flex;
            align-items: center;
            gap: 0.6rem;
        }

        .header-brand h1::before {
            content: none;
        }

        .lang-btn {
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.18);
            color: #f8fafc;
            padding: 0.45rem 0.9rem;
            border-radius: 10px;
            cursor: pointer;
            font-size: 0.85rem;
            font-weight: 600;
            transition: all 0.2s ease;
        }

        .lang-btn:hover {
            background: rgba(99, 102, 241, 0.25);
            border-color: #818cf8;
        }

        header {
            display: flex;
            flex-direction: row;
            align-items: center;
            justify-content: space-between;
            padding: 0.8rem 1.2rem;
        }

        .header-brand p {
            font-size: 0.9rem;
            color: var(--text-muted);
            font-weight: 500;
        }

        main {
            flex: 1;
            display: flex;
            flex-direction: column;
            max-width: 1000px;
            width: 100%;
            margin: 0 auto;
            padding: 1rem 1.5rem;
            position: relative;
            min-height: 0;   /* the row (.app) gives it its height */
        }

        #chat-feed {
            flex: 1;
            overflow-y: auto;
            padding: 1rem 0.5rem;
            display: flex;
            flex-direction: column;
            gap: 1.5rem;
            scroll-behavior: smooth;
        }

        #chat-feed::-webkit-scrollbar {
            width: 6px;
        }
        #chat-feed::-webkit-scrollbar-thumb {
            background: rgba(255, 255, 255, 0.15);
            border-radius: 4px;
        }

        .welcome-card {
            background: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 20px;
            padding: 2.5rem 2rem;
            text-align: center;
            margin: auto 0;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
            backdrop-filter: blur(12px);
        }

        .welcome-card h2 {
            font-size: 1.6rem;
            font-weight: 700;
            color: #fff;
            margin-bottom: 0.75rem;
        }

        /* TEST_QUESTIONS_BANK */
        .welcome-card p {
            color: var(--text-muted);
            font-size: 0.98rem;
            margin-bottom: 1.5rem;
            line-height: 1.6;
        }

        .suggestions {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 0.75rem;
            text-align: right;
        }

        .chip {
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid var(--card-border);
            padding: 0.85rem 1.1rem;
            border-radius: 12px;
            cursor: pointer;
            transition: all 0.25s ease;
            font-size: 0.88rem;
            color: var(--text-main);
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        .chip:hover {
            background: rgba(99, 102, 241, 0.15);
            border-color: var(--accent-glow);
            transform: translateY(-2px);
        }

        .message-row {
            display: flex;
            flex-direction: column;
            gap: 0.4rem;
            opacity: 0;
            transform: translateY(10px);
            animation: fadeIn 0.3s forwards ease-out;
        }

        @keyframes fadeIn {
            to { opacity: 1; transform: translateY(0); }
        }

        .message-row.user {
            align-items: flex-start;
        }

        .message-row.bot {
            align-items: flex-end;
        }

        .bubble {
            max-width: 85%;
            padding: 1.1rem 1.4rem;
            border-radius: 18px;
            font-size: 0.95rem;
            line-height: 1.65;
            white-space: pre-wrap;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
            position: relative;
        }

        .message-row.user .bubble {
            background: var(--user-msg-bg);
            color: #fff;
            border-bottom-right-radius: 4px;
        }

        .message-row.bot .bubble {
            background: var(--bot-msg-bg);
            border: 1px solid var(--card-border);
            color: var(--text-main);
            border-bottom-left-radius: 4px;
            backdrop-filter: blur(8px);
        }

        .meta-container {
            margin-top: 0.6rem;
            width: 100%;
            max-width: 85%;
        }

        details.accordion {
            background: var(--accordion-bg);
            border: 1px solid var(--card-border);
            border-radius: 10px;
            font-size: 0.82rem;
            color: var(--text-muted);
            overflow: hidden;
            transition: all 0.2s;
        }

        details.accordion summary {
            padding: 0.6rem 0.9rem;
            cursor: pointer;
            user-select: none;
            font-weight: 600;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        details.accordion summary:hover {
            color: var(--text-main);
            background: rgba(255, 255, 255, 0.02);
        }

        .accordion-content {
            padding: 0.8rem 1rem;
            border-top: 1px solid var(--card-border);
            display: flex;
            flex-direction: column;
            gap: 0.6rem;
        }

        .source-item {
            background: rgba(255, 255, 255, 0.03);
            border-radius: 6px;
            padding: 0.5rem 0.75rem;
            border-right: 3px solid var(--teal-accent);
        }

        .source-item.flash { animation: source-flash 1.2s ease-out; }
        @keyframes source-flash {
            from { background: rgba(20, 184, 166, 0.35); }
            to { background: rgba(255, 255, 255, 0.03); }
        }

        .source-head {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            flex-wrap: wrap;
            margin-bottom: 0.25rem;
        }

        .source-num, .cite {
            display: inline-block;
            min-width: 1.15rem;
            padding: 0 0.3rem;
            border-radius: 6px;
            background: rgba(20, 184, 166, 0.18);
            color: var(--teal-accent);
            font-size: 0.72rem;
            font-weight: 700;
            text-align: center;
            line-height: 1.35;
        }

        .cite { margin: 0 0.1rem; cursor: pointer; }
        .cite:hover { background: rgba(20, 184, 166, 0.35); }

        .source-title {
            font-weight: 700;
            color: #fff;
        }

        .source-where {
            font-size: 0.74rem;
            color: var(--text-muted);
        }

        .source-tag {
            font-size: 0.7rem;
            padding: 0 0.4rem;
            border-radius: 6px;
            background: rgba(245, 158, 11, 0.18);
            color: #fbbf24;
        }

        .source-snippet {
            font-size: 0.78rem;
            color: #cbd5e1;
        }

        .source-snippet mark {
            background: rgba(20, 184, 166, 0.25);
            color: #fff;
            border-radius: 3px;
            padding: 0 2px;
        }

        .input-bar {
            background: var(--header-bg);
            border: 1px solid var(--card-border);
            border-radius: 16px;
            padding: 0.6rem;
            display: flex;
            align-items: center;
            gap: 0.6rem;
            margin-top: auto;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.5);
            backdrop-filter: blur(16px);
        }

        .input-bar textarea {
            flex: 1;
            background: transparent;
            border: none;
            outline: none;
            color: var(--text-main);
            font-size: 0.95rem;
            padding: 0.5rem 0.8rem;
            resize: none;
            height: 46px;
            max-height: 120px;
        }

        .input-bar button {
            background: var(--user-msg-bg);
            color: #fff;
            border: none;
            width: 44px;
            height: 44px;
            border-radius: 12px;
            cursor: pointer;
            display: flex;
            justify-content: center;
            align-items: center;
            transition: all 0.2s ease;
            flex-shrink: 0;
        }

        .input-bar button:hover {
            transform: scale(1.05);
            box-shadow: 0 0 15px rgba(99, 102, 241, 0.5);
        }

        .input-bar button:disabled {
            opacity: 0.5;
            cursor: not-allowed;
            transform: none;
        }

        .spinner {
            width: 18px;
            height: 18px;
            border: 2px solid rgba(255, 255, 255, 0.3);
            border-top-color: #fff;
            border-radius: 50%;
            animation: spin 0.8s linear infinite;
        }

        @keyframes spin {
            to { transform: rotate(360deg); }
        }

        .app {
            flex: 1;
            display: flex;
            min-height: 0;
        }

        .menu-btn {
            font-size: 1.1rem;
            padding: 0.35rem 0.7rem;
        }

        #sidebar {
            width: 270px;
            flex-shrink: 0;
            background: var(--header-bg);
            border-inline-end: 1px solid var(--card-border);
            display: flex;
            flex-direction: column;
            padding: 0.8rem;
            gap: 0.6rem;
        }

        #sidebar.collapsed { display: none; }

        .new-chat-btn {
            width: 100%;
            padding: 0.7rem;
            border-radius: 12px;
            border: 1px solid rgba(99, 102, 241, 0.5);
            background: rgba(99, 102, 241, 0.18);
            color: #fff;
            font-weight: 700;
            font-size: 0.95rem;
            cursor: pointer;
            transition: background 0.2s;
        }

        .new-chat-btn:hover { background: rgba(99, 102, 241, 0.35); }

        .sidebar-title {
            font-size: 0.75rem;
            color: var(--text-muted);
            font-weight: 700;
            padding: 0.3rem 0.4rem 0;
        }

        #chat-list {
            flex: 1;
            overflow-y: auto;
            display: flex;
            flex-direction: column;
            gap: 0.25rem;
        }

        .chat-item {
            display: flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.55rem 0.7rem;
            border-radius: 10px;
            border: 1px solid transparent;
            cursor: pointer;
            color: #cbd5e1;
            font-size: 0.88rem;
        }

        .chat-item:hover { background: rgba(255, 255, 255, 0.05); }

        .chat-item.active {
            background: rgba(20, 184, 166, 0.12);
            border-color: rgba(20, 184, 166, 0.35);
            color: #fff;
        }

        .chat-title {
            flex: 1;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }

        .chat-del {
            opacity: 0;
            background: none;
            border: none;
            color: var(--text-muted);
            cursor: pointer;
            font-size: 1.1rem;
            line-height: 1;
            padding: 0 0.2rem;
        }

        .chat-item:hover .chat-del, .chat-item.active .chat-del { opacity: 1; }
        .chat-del:hover { color: #f87171; }

        .sidebar-note, .chat-empty {
            font-size: 0.72rem;
            color: var(--text-muted);
            line-height: 1.5;
            padding: 0.3rem 0.4rem;
        }

        @media (max-width: 800px) {
            #sidebar {
                position: fixed;
                top: 0;
                bottom: 0;
                inset-inline-start: 0;
                z-index: 300;
                width: 82%;
                max-width: 300px;
                box-shadow: 0 0 40px rgba(0, 0, 0, 0.6);
            }
        }
    </style>
</head>
<body>

<header>
    <button id="menu-btn" class="lang-btn menu-btn" onclick="toggleSidebar()" aria-label="المحادثات">☰</button>
    <div class="header-brand">
        <h1 id="ui-title">نقابة المهندسين الأردنيين</h1>
        <p id="ui-subtitle">المساعد الذكي للخدمات والقوانين النقابية</p>
    </div>
    <button id="lang-btn" class="lang-btn" onclick="toggleLanguage()">English</button>
</header>

<div class="app">
<aside id="sidebar">
    <button id="new-chat-btn" class="new-chat-btn" onclick="newChat()">+ محادثة جديدة</button>
    <div id="sidebar-title" class="sidebar-title">المحادثات السابقة</div>
    <div id="chat-list"></div>
    <div id="sidebar-note" class="sidebar-note">تُحفظ المحادثات في هذا المتصفح فقط.</div>
</aside>

<main>
    <div id="chat-feed">
        <div class="welcome-card" id="welcome-box">
            <h2>أهلاً بك في المساعد الذكي لنقابة المهندسين</h2>
            <p>أنا هنا لمساعدتك في الاستفسار عن متطلبات الانتساب، رسوم الاشتراكات، أنظمة التقاعد والتأمين الصحي، والقوانين النقابية.</p>
            <div class="suggestions">
                <div class="chip" onclick="sendSuggestion('شو أوراق الانتساب للنقابة؟')">
                    <span>شو أوراق الانتساب للنقابة؟</span>
                </div>
                <div class="chip" onclick="sendSuggestion('قديش رسم الاشتراك السنوي؟')">
                    <span>قديش رسم الاشتراك السنوي؟</span>
                </div>
                <div class="chip" onclick="sendSuggestion('كيف اشترك بصندوق التقاعد؟')">
                    <span>كيف اشترك بصندوق التقاعد؟</span>
                </div>
                <div class="chip" onclick="sendSuggestion('فتح تذكرة دعم مشكلة مالية')">
                    <span>فتح تذكرة دعم (مشكلة مالية)</span>
                </div>
            </div>
        </div>
    </div>

    <div class="input-bar">
        <textarea id="user-input" dir="auto" placeholder="اكتب سؤالك هنا..." rows="1" oninput="updateInputDirection(this)" onkeydown="handleKeyDown(event)"></textarea>
        <button id="send-btn" onclick="submitQuery()">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <line x1="22" y1="2" x2="11" y2="13"></line>
                <polygon points="22 2 15 22 11 13 2 9 22 2"></polygon>
            </svg>
        </button>
    </div>
</main>
</div>

<script>
    const DEFAULT_KEY = "{{DEFAULT_USER_KEY}}";
    function getApiBase() {
        const p = (window.location.pathname || '').toLowerCase();
        if (p.startsWith('/rag')) {
            return '/rag/api';
        }
        return '/api';
    }
    let currentLang = 'ar';
    function newId() {
        return (window.crypto && crypto.randomUUID) ? crypto.randomUUID()
            : String(Date.now()) + Math.random().toString(16).slice(2);
    }
    // One id per conversation so follow-up questions and tickets belong together.
    let sessionId = newId();
    let chatHistory = [];   // [{role, content}] sent with each question (last 6 turns)

    // ── Saved conversations (kept in this browser only) ──────────────────────
    const STORE_KEY = 'jea_chats_v1';
    const MAX_CHATS = 50;
    const MAX_MESSAGES = 100;
    let chats = [];         // [{id, title, updated, messages: [{role: 'user'|'bot', text, sources}]}]
    let activeChat = null;  // stays null until the open conversation has its first answer

    function loadChats() {
        try {
            const data = JSON.parse(localStorage.getItem(STORE_KEY) || '[]');
            chats = Array.isArray(data) ? data : [];
        } catch (err) { chats = []; }
    }

    function saveChats() {
        try { localStorage.setItem(STORE_KEY, JSON.stringify(chats)); } catch (err) { /* storage blocked or full: chatting still works */ }
    }

    function requestInFlight() {
        return document.getElementById('send-btn').disabled;
    }

    function appendUserRow(text) {
        const row = document.createElement('div');
        row.className = 'message-row user';
        row.innerHTML = `<div class="bubble" dir="auto">${escapeHtml(text)}</div>`;
        document.getElementById('chat-feed').appendChild(row);
    }

    function appendStoredAnswer(m) {
        const row = document.createElement('div');
        row.className = 'message-row bot';
        const bubble = document.createElement('div');
        bubble.className = 'bubble';
        bubble.setAttribute('dir', 'auto');
        bubble.innerHTML = formatAnswer(m.text);
        const meta = document.createElement('div');
        meta.className = 'meta-container';
        row.append(bubble, meta);
        document.getElementById('chat-feed').appendChild(row);
        renderMetadata(meta, { type: 'done', sources: m.sources || [], cache_hit: false }, m.text);
    }

    // Show a saved conversation, or an empty one (chat = null) with the welcome card.
    function showChat(chat) {
        const feed = document.getElementById('chat-feed');
        feed.querySelectorAll('.message-row').forEach(r => r.remove());
        activeChat = chat;
        sessionId = chat ? chat.id : newId();
        chatHistory = chat ? chat.messages.map(m => ({ role: m.role === 'bot' ? 'assistant' : 'user', content: m.text })).slice(-6) : [];
        const welcome = document.getElementById('welcome-box');
        if (welcome) welcome.style.display = chat ? 'none' : '';
        if (chat) chat.messages.forEach(m => m.role === 'user' ? appendUserRow(m.text) : appendStoredAnswer(m));
        feed.scrollTop = feed.scrollHeight;
        renderSidebar();
    }

    function recordExchange(query, answer, sources) {
        if (!activeChat) {
            activeChat = { id: sessionId, title: query.slice(0, 48), updated: Date.now(), messages: [] };
            chats.unshift(activeChat);
            if (chats.length > MAX_CHATS) chats.length = MAX_CHATS;
        }
        activeChat.messages.push({ role: 'user', text: query }, { role: 'bot', text: answer, sources: sources });
        if (activeChat.messages.length > MAX_MESSAGES) activeChat.messages.splice(0, activeChat.messages.length - MAX_MESSAGES);
        activeChat.updated = Date.now();
        chats.sort((a, b) => b.updated - a.updated);
        saveChats();
        renderSidebar();
    }

    function closeSidebarOnPhone() {
        if (window.innerWidth <= 800) document.getElementById('sidebar').classList.add('collapsed');
    }

    function newChat() {
        if (requestInFlight()) return;   // wait for the answer that is being written
        showChat(null);
        closeSidebarOnPhone();
        document.getElementById('user-input').focus();
    }

    function openChat(id) {
        if (requestInFlight()) return;
        const chat = chats.find(c => c.id === id);
        if (!chat) return;
        showChat(chat);
        closeSidebarOnPhone();
    }

    function deleteChat(id) {
        if (requestInFlight()) return;
        if (!confirm(UI_TRANSLATIONS[currentLang].deleteConfirm)) return;
        chats = chats.filter(c => c.id !== id);
        saveChats();
        if (activeChat && activeChat.id === id) showChat(null); else renderSidebar();
    }

    function toggleSidebar() {
        document.getElementById('sidebar').classList.toggle('collapsed');
    }

    function renderSidebar() {
        const list = document.getElementById('chat-list');
        const dict = UI_TRANSLATIONS[currentLang];
        list.textContent = '';
        if (!chats.length) {
            const empty = document.createElement('div');
            empty.className = 'chat-empty';
            empty.textContent = dict.noChats;
            list.appendChild(empty);
            return;
        }
        chats.forEach(c => {
            const item = document.createElement('div');
            item.className = 'chat-item' + (activeChat && activeChat.id === c.id ? ' active' : '');
            const title = document.createElement('span');
            title.className = 'chat-title';
            title.textContent = c.title;
            title.title = c.title;
            const del = document.createElement('button');
            del.className = 'chat-del';
            del.textContent = '×';
            del.title = dict.deleteChat;
            del.addEventListener('click', (e) => { e.stopPropagation(); deleteChat(c.id); });
            item.addEventListener('click', () => openChat(c.id));
            item.append(title, del);
            list.appendChild(item);
        });
    }

    const UI_TRANSLATIONS = {
        ar: {
            title: 'نقابة المهندسين الأردنيين',
            subtitle: 'المساعد الذكي للخدمات والقوانين النقابية',
            langBtn: 'English',
            welcomeTitle: 'أهلاً بك في المساعد الذكي لنقابة المهندسين',
            welcomeDesc: 'أنا هنا لمساعدتك في الاستفسار عن متطلبات الانتساب، رسوم الاشتراكات، أنظمة التقاعد والتأمين الصحي، والقوانين النقابية.',
            placeholder: 'اكتب سؤالك هنا...',
            sug1: 'شو أوراق الانتساب للنقابة؟',
            sug2: 'قديش رسم الاشتراك السنوي؟',
            sug3: 'كيف اشترك بصندوق التقاعد؟',
            sug4: 'فتح تذكرة دعم (مشكلة مالية)',
            newChat: '+ محادثة جديدة',
            chatsTitle: 'المحادثات السابقة',
            noChats: 'لا توجد محادثات سابقة بعد.',
            deleteChat: 'حذف المحادثة',
            deleteConfirm: 'حذف هذه المحادثة؟',
            savedNote: 'تُحفظ المحادثات في هذا المتصفح فقط.'
        },
        en: {
            title: 'Jordan Engineers Association',
            subtitle: 'Smart Assistant for Guild Regulations & Services',
            langBtn: 'عربي',
            welcomeTitle: 'Welcome to the JEA Smart Assistant',
            welcomeDesc: 'I am here to help you inquire about membership requirements, subscription fees, pension, health insurance, and syndicate laws.',
            placeholder: 'Type your inquiry here...',
            sug1: 'What are the required documents for membership?',
            sug2: 'How much is the annual membership fee?',
            sug3: 'How to enroll in the retirement fund?',
            sug4: 'Open support ticket (financial inquiry)',
            newChat: '+ New chat',
            chatsTitle: 'Previous chats',
            noChats: 'No previous chats yet.',
            deleteChat: 'Delete chat',
            deleteConfirm: 'Delete this chat?',
            savedNote: 'Chats are saved in this browser only.'
        }
    };

    function toggleLanguage() {
        currentLang = currentLang === 'ar' ? 'en' : 'ar';
        applyLanguage(currentLang);
    }

    function applyLanguage(lang) {
        const dict = UI_TRANSLATIONS[lang];
        document.documentElement.lang = lang;
        document.documentElement.dir = lang === 'ar' ? 'rtl' : 'ltr';

        document.getElementById('ui-title').innerText = dict.title;
        document.getElementById('ui-subtitle').innerText = dict.subtitle;
        document.getElementById('lang-btn').innerText = dict.langBtn;
        document.getElementById('user-input').setAttribute('placeholder', dict.placeholder);
        document.getElementById('new-chat-btn').innerText = dict.newChat;
        document.getElementById('sidebar-title').innerText = dict.chatsTitle;
        document.getElementById('sidebar-note').innerText = dict.savedNote;
        renderSidebar();

        const welcome = document.getElementById('welcome-box');
        if (welcome) {
            const h2 = welcome.querySelector('h2');
            const p = welcome.querySelector('p');
            if (h2) h2.innerText = dict.welcomeTitle;
            if (p) p.innerText = dict.welcomeDesc;

            const chips = welcome.querySelectorAll('.chip span');
            if (chips.length >= 4) {
                chips[0].innerText = dict.sug1;
                chips[1].innerText = dict.sug2;
                chips[2].innerText = dict.sug3;
                chips[3].innerText = dict.sug4;
            }
        }
    }

    function updateInputDirection(el) {
        const val = el.value.trim();
        if (!val) {
            el.setAttribute('dir', 'auto');
            el.style.textAlign = 'right';
            return;
        }
        const hasArabic = /[\u0600-\u06FF]/.test(val);
        const hasLatin = /[a-zA-Z]/.test(val);
        const firstChar = val.charAt(0);
        if (/[\u0600-\u06FF]/.test(firstChar) || (hasArabic && !hasLatin)) {
            el.setAttribute('dir', 'rtl');
            el.style.textAlign = 'right';
        } else if (/[a-zA-Z]/.test(firstChar) || (hasLatin && !hasArabic)) {
            el.setAttribute('dir', 'ltr');
            el.style.textAlign = 'left';
        } else {
            el.setAttribute('dir', 'auto');
        }
    }

    function sendSuggestion(text) {
        const el = document.getElementById('user-input');
        el.value = text;
        updateInputDirection(el);
        submitQuery();
    }

    function handleKeyDown(e) {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            submitQuery();
        }
    }

    async function submitQuery() {
        const inputEl = document.getElementById('user-input');
        const query = inputEl.value.trim();
        if (!query) return;

        const welcomeBox = document.getElementById('welcome-box');
        if (welcomeBox) welcomeBox.style.display = 'none';

        const feed = document.getElementById('chat-feed');

        // Render User Message
        const userRow = document.createElement('div');
        userRow.className = 'message-row user';
        userRow.innerHTML = `<div class="bubble" dir="auto">${escapeHtml(query)}</div>`;
        feed.appendChild(userRow);

        inputEl.value = '';
        inputEl.style.height = '46px';
        updateInputDirection(inputEl);

        // Render Bot Placeholder
        const botRow = document.createElement('div');
        botRow.className = 'message-row bot';

        const bubble = document.createElement('div');
        bubble.className = 'bubble';
        bubble.setAttribute('dir', 'auto');
        bubble.innerHTML = '<div class="spinner"></div>';
        botRow.appendChild(bubble);

        const metaContainer = document.createElement('div');
        metaContainer.className = 'meta-container';
        botRow.appendChild(metaContainer);

        feed.appendChild(botRow);
        feed.scrollTop = feed.scrollHeight;

        const sendBtn = document.getElementById('send-btn');
        sendBtn.disabled = true;

        let apiKey = localStorage.getItem('user_api_key') || DEFAULT_KEY;

        try {
            let resp = await fetch(getApiBase() + '/chat/stream', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'X-API-Key': apiKey
                },
                body: JSON.stringify({ query: query, session_id: sessionId, history: chatHistory.slice(-6) })
            });

            if (resp.status === 403) {
                const userEnteredKey = prompt('يرجى إدخال مفتاح API المعتمد للوصول إلى الخدمة (X-API-Key):');
                if (userEnteredKey) {
                    localStorage.setItem('user_api_key', userEnteredKey.trim());
                    apiKey = userEnteredKey.trim();
                    resp = await fetch(getApiBase() + '/chat/stream', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                            'X-API-Key': apiKey
                        },
                        body: JSON.stringify({ query: query, session_id: sessionId, history: chatHistory.slice(-6) })
                    });
                }
            }

            if (!resp.ok) {
                if (resp.status === 403) {
                    bubble.innerText = '🔒 خطأ 403: غير مصرح لك بالوصول. يرجى إدخال مفتاح API صحيح.';
                } else {
                    bubble.innerText = 'حدث خطأ في الاتصال بالخادم.';
                }
                sendBtn.disabled = false;
                return;
            }


            const reader = resp.body.getReader();
            const decoder = new TextDecoder('utf-8');
            let accumulatedText = '';
            let finalSources = [];   // the cited sources, saved with the answer
            let isFirstToken = true;
            let buffer = '';   // an SSE frame can be split across two network chunks

            const handleFrame = (frame) => {
                if (!frame.startsWith('data: ')) return;
                let data;
                try { data = JSON.parse(frame.substring(6)); } catch (err) { return; }
                if (data.type === 'meta') {
                    renderMetadata(metaContainer, data, accumulatedText);
                } else if (data.type === 'token') {
                    if (isFirstToken) {
                        bubble.innerText = '';
                        isFirstToken = false;
                    }
                    accumulatedText += data.token;
                    bubble.innerHTML = formatAnswer(accumulatedText);
                    feed.scrollTop = feed.scrollHeight;
                } else if (data.type === 'replace') {
                    // the verified answer replaces what was streamed
                    accumulatedText = data.answer;
                    bubble.innerHTML = formatAnswer(accumulatedText);
                } else if (data.type === 'done') {
                    if (data.answer) {
                        accumulatedText = data.answer;
                        bubble.innerHTML = formatAnswer(accumulatedText);
                    }
                    // the sources are the ones the finished answer cites
                    finalSources = data.sources || [];
                    renderMetadata(metaContainer, data, accumulatedText);
                }
            };

            while (true) {
                const { value, done } = await reader.read();
                if (done) break;
                buffer += decoder.decode(value, { stream: true });
                const frames = buffer.split('\n\n');
                buffer = frames.pop();
                frames.forEach(handleFrame);
            }
            if (buffer) handleFrame(buffer);

            // Remember the exchange so follow-up questions have their context.
            chatHistory.push({ role: 'user', content: query });
            if (accumulatedText) {
                chatHistory.push({ role: 'assistant', content: accumulatedText });
                recordExchange(query, accumulatedText, finalSources);
            }
        } catch (err) {
            bubble.innerText = 'حدث خطأ غير متوقع أثناء معالجة الطلب.';
        } finally {
            sendBtn.disabled = false;
        }
    }

    // Escape the answer, then turn each [المصدر N] marker into a small numbered chip.
    function formatAnswer(text) {
        return escapeHtml(text).replace(/(?:\[\s*(?:المصدر|Source)\s*\d+\s*\]\s*)+/gi, (run) =>
            [...run.matchAll(/\d+/g)].map(m => `<span class="cite" data-n="${m[0]}">${m[0]}</span>`).join('')
        );
    }

    function renderMetadata(container, data, answerText) {
        const sources = data.sources || [];
        if (sources.length === 0) {
            if (data.type === 'done') container.innerHTML = '';
            return;
        }
        const answerNumbers = new Set((answerText || '').match(/\d+(?:[.,]\d+)?/g) || []);
        const highlight = (snippet) => escapeHtml(snippet).replace(/\d+(?:[.,]\d+)?/g,
            (m) => answerNumbers.has(m) ? `<mark>${m}</mark>` : m);

        const sourcesHtml = sources.map((s, i) => {
            const num = s.n || (i + 1);
            const pages = s.page ? `ص ${s.page}${s.page_end ? '–' + s.page_end : ''}` : '';
            const where = [pages, s.section].filter(Boolean).join(' · ');
            const tag = s.status === 'draft' ? 'مسودة' : (s.status === 'superseded' ? 'نسخة قديمة' : '');
            return `
            <div class="source-item" data-n="${num}">
                <div class="source-head">
                    <span class="source-num">${num}</span>
                    <span class="source-title">${escapeHtml(s.title || 'وثيقة')}</span>
                    ${tag ? `<span class="source-tag">${tag}</span>` : ''}
                </div>
                ${where ? `<div class="source-where">${escapeHtml(where)}</div>` : ''}
                <div class="source-snippet">${highlight(s.snippet || s.text || '')}</div>
            </div>`;
        }).join('');

        container.innerHTML = `
            <details class="accordion">
                <summary>
                    <span>المصادر (${sources.length})</span>
                    <span>${data.cache_hit ? '⚡ ذاكرة سريعة' : ''}</span>
                </summary>
                <div class="accordion-content">
                    ${sourcesHtml}
                </div>
            </details>
        `;
    }

    // Clicking a citation chip opens the sources and highlights the matching card.
    document.addEventListener('click', (e) => {
        const chip = e.target.closest && e.target.closest('.cite');
        if (!chip) return;
        const row = chip.closest('.message-row');
        const card = row && row.querySelector(`.source-item[data-n="${chip.dataset.n}"]`);
        if (!card) return;
        row.querySelector('details.accordion').open = true;
        card.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
        card.classList.remove('flash');
        void card.offsetWidth;
        card.classList.add('flash');
    });

    function escapeHtml(text) {
        const div = document.createElement('div');
        div.innerText = text;
        return div.innerHTML;
    }

    // Start with an empty chat (like a new conversation) and the saved ones in the list.
    loadChats();
    if (window.innerWidth <= 800) document.getElementById('sidebar').classList.add('collapsed');
    showChat(null);
</script>
</body>
</html>
"""
