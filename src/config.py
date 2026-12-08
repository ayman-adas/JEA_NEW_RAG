import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _flag(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes")


# ─── Paths ───
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
# Reviewed Markdown of the official documents: the ONLY source of facts.
TEXTS_DIR = DATA_DIR / "texts"
# Expected-behaviour dialogues (the member-services scenarios document). They teach
# the assistant how to act; their facts are used only when marked as published.
FLOWS_DIR = DATA_DIR / "flows"
# Official PDFs that are converted to Markdown (see tools/convert_pdfs.py).
SOURCE_PDF_DIRS = [DATA_DIR / "قواعد", DATA_DIR / "ملفات تحتوي على جداول", DATA_DIR / "pdfs"]
CONVERTED_DIR = DATA_DIR / "converted"
PDFS_DIR = DATA_DIR / "pdfs"
OUTPUT_DIR = DATA_DIR / "output_dir"
PARSED_OUTPUT_DIR = OUTPUT_DIR
MARKDOWNS_DIR = DATA_DIR / "markdowns"
CHUNKING_LOGS_DIR = DATA_DIR / "chunking_logs"
CRAWLER_CACHE_DIR = DATA_DIR / "crawler"
CRAWL_CACHE_DIR = CRAWLER_CACHE_DIR
NEW_UPLOADS_DIR = DATA_DIR / "new_uploads"
LOGS_DIR = DATA_DIR / "logs"
FILES_DIR = BASE_DIR / "files"

for p in (TEXTS_DIR, FLOWS_DIR, PDFS_DIR, CHUNKING_LOGS_DIR, CRAWLER_CACHE_DIR, LOGS_DIR):
    p.mkdir(parents=True, exist_ok=True)

EXCLUDE_DIRS = ["الإعلانات والأخبار", "large_pdfs_over_30_pages"]

# ─── Storage ───
STORAGE_DIR = DATA_DIR / "storage"
CHROMA_PERSIST_DIR = STORAGE_DIR / "chroma_db"
REGISTRY_DB_PATH = STORAGE_DIR / "registry.db"
BM25_INDEX_PATH = STORAGE_DIR / "bm25_index.pkl"
CACHE_PERSIST_PATH = STORAGE_DIR / "semantic_cache.json"
KB_VERSION_PATH = STORAGE_DIR / "kb_version.txt"
DOC_CATALOG_PATH = STORAGE_DIR / "doc_catalog.json"
FLOW_VECTORS_PATH = STORAGE_DIR / "flow_vectors.pkl"
UNANSWERED_LOG_PATH = LOGS_DIR / "unanswered.jsonl"
AUDIT_LOG_PATH = Path(os.getenv("AUDIT_LOG_PATH", str(LOGS_DIR / "audit.jsonl")))
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_COLLECTION_NAME = "guild_knowledge_base"

# ─── Answer cache (keyed on the understood, self-contained question) ───
CACHE_MAX_ENTRIES = int(os.getenv("CACHE_MAX_ENTRIES", "1000"))
CACHE_SIMILARITY_THRESHOLD = float(os.getenv("CACHE_SIMILARITY_THRESHOLD", "0.97"))

# ─── Sessions ───
SESSION_MAX_TURNS = int(os.getenv("SESSION_MAX_TURNS", "10"))
SESSION_TTL_HOURS = int(os.getenv("SESSION_TTL_HOURS", "48"))

# ─── Moderation alerts ───
ENABLE_MODERATION_ALERTS = _flag("ENABLE_MODERATION_ALERTS", "true")
MODERATION_WEBHOOK_URL = os.getenv("MODERATION_WEBHOOK_URL", "")
MODERATION_WEBHOOK_TOKEN = os.getenv("MODERATION_WEBHOOK_TOKEN", "")
MODERATION_WEBHOOK_TIMEOUT = float(os.getenv("MODERATION_WEBHOOK_TIMEOUT", "3.0"))

# ─── Language model (Anthropic, Ollama, Qwen4 Remote API, OpenAI, vLLM) ───
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "").strip().lower()
if LLM_PROVIDER in ("qwen", "qwen4-api", "remote_qwen"):
    LLM_PROVIDER = "qwen4"

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5").strip()
ANTHROPIC_FAST_MODEL = (os.getenv("ANTHROPIC_FAST_MODEL") or ANTHROPIC_MODEL).strip()
ANTHROPIC_BASE_URL = os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o").strip()

OLLAMA_BASE_URL = (os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:14b-instruct").strip()

QWEN4_BASE_URL = (os.getenv("QWEN4_BASE_URL") or "https://869f-149-200-200-134.ngrok-free.app/v1").rstrip("/")
QWEN4_API_KEY = os.getenv("QWEN4_API_KEY", "").strip()
QWEN4_MODEL = os.getenv("QWEN4_MODEL", "Qwen4-35B-A3B").strip()
QWEN4_FAST_MODEL = (os.getenv("QWEN4_FAST_MODEL") or QWEN4_MODEL).strip()

# Deduce provider if not explicitly specified
if not LLM_PROVIDER:
    if ANTHROPIC_API_KEY and not ANTHROPIC_API_KEY.startswith("your_"):
        LLM_PROVIDER = "anthropic"
    elif os.getenv("LLM_BASE_URL") or os.getenv("OLLAMA_BASE_URL"):
        url = os.getenv("LLM_BASE_URL", "") + os.getenv("OLLAMA_BASE_URL", "")
        LLM_PROVIDER = "ollama" if ("11434" in url or "ollama" in url) else "openai"
    elif OPENAI_API_KEY and not OPENAI_API_KEY.startswith("sk-proj-your"):
        LLM_PROVIDER = "openai"
    else:
        LLM_PROVIDER = "ollama"

if LLM_PROVIDER == "anthropic":
    LLM_API_KEY = ANTHROPIC_API_KEY or os.getenv("LLM_API_KEY", "")
    LLM_MODEL = os.getenv("LLM_MODEL") or ANTHROPIC_MODEL or "claude-sonnet-5-5"
    fast_env = os.getenv("LLM_FAST_MODEL") or os.getenv("ANTHROPIC_FAST_MODEL")
    if fast_env and any(x in fast_env.lower() for x in ("qwen", "llama", "mistral")):
        fast_env = None
    LLM_FAST_MODEL = fast_env or ANTHROPIC_FAST_MODEL or LLM_MODEL
    LLM_BASE_URL = ANTHROPIC_BASE_URL
elif LLM_PROVIDER == "ollama":
    env_base = os.getenv("LLM_BASE_URL", "").strip()
    if any(x in env_base.lower() for x in ("anthropic", "api.openai.com")):
        env_base = ""
    raw_base = env_base or OLLAMA_BASE_URL
    if not raw_base.endswith("/v1"):
        raw_base = f"{raw_base.rstrip('/')}/v1"
    LLM_BASE_URL = raw_base
    LLM_API_KEY = os.getenv("LLM_API_KEY") or "ollama"
    env_model = os.getenv("LLM_MODEL", "").strip()
    if any(x in env_model.lower() for x in ("claude", "gpt-")):
        env_model = ""
    LLM_MODEL = env_model or OLLAMA_CHAT_MODEL
elif LLM_PROVIDER == "qwen4":
    env_base = os.getenv("LLM_BASE_URL", "").strip()
    if any(x in env_base.lower() for x in ("anthropic", "api.openai.com", "localhost:11434", "ollama:11434")):
        env_base = ""
    raw_base = env_base or QWEN4_BASE_URL
    if not raw_base.endswith("/v1"):
        raw_base = f"{raw_base.rstrip('/')}/v1"
    LLM_BASE_URL = raw_base
    LLM_API_KEY = QWEN4_API_KEY or os.getenv("LLM_API_KEY") or "qwen4"
    env_model = os.getenv("LLM_MODEL", "").strip()
    if any(x in env_model.lower() for x in ("claude", "gpt-")):
        env_model = ""
    LLM_MODEL = env_model or QWEN4_MODEL or "Qwen4-35B-A3B"
else:  # openai or other openai-compatible endpoint
    LLM_BASE_URL = (os.getenv("LLM_BASE_URL") or OPENAI_BASE_URL).rstrip("/")
    LLM_API_KEY = os.getenv("LLM_API_KEY") or OPENAI_API_KEY
    LLM_MODEL = os.getenv("LLM_MODEL") or OPENAI_MODEL

_raw_fast = os.getenv("LLM_FAST_MODEL", "").strip()
if LLM_PROVIDER in ("ollama", "qwen4") and any(x in _raw_fast.lower() for x in ("claude", "gpt-")):
    _raw_fast = ""
if LLM_PROVIDER == "qwen4" and not _raw_fast:
    _raw_fast = QWEN4_FAST_MODEL
LLM_FAST_MODEL = _raw_fast or LLM_MODEL
OLLAMA_VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL", "").strip()
VISION_MODEL = (
    os.getenv("VISION_MODEL")
    or (OLLAMA_VISION_MODEL if LLM_PROVIDER == "ollama" and OLLAMA_VISION_MODEL else LLM_MODEL)
)
LLM_TIMEOUT_SEC = float(os.getenv("LLM_TIMEOUT_SEC", "360"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "4000"))
LLM_FALLBACK_PROVIDER = os.getenv("LLM_FALLBACK_PROVIDER", "").strip().lower()
LLM_FALLBACK_BASE_URL = os.getenv("LLM_FALLBACK_BASE_URL", "").strip().rstrip("/")
LLM_FALLBACK_API_KEY = os.getenv("LLM_FALLBACK_API_KEY", "").strip()
LLM_FALLBACK_MODEL = os.getenv("LLM_FALLBACK_MODEL", "").strip()
PREPROCESS_MIN_CONFIDENCE = float(os.getenv("PREPROCESS_MIN_CONFIDENCE", "0.45"))
ENABLE_ANSWER_REVIEW = _flag("ENABLE_ANSWER_REVIEW", "false")

# ─── Embeddings & cross-encoder ───
def _resolve_model_path(env_key: str, dir_name: str, fallback_repo: str) -> str:
    val = os.getenv(env_key, "").strip()
    if val:
        p = Path(val)
        if not p.is_absolute():
            p_base = (BASE_DIR / p).resolve()
            if (p_base / "config.json").exists():
                return str(p_base)
        if (p / "config.json").exists():
            return str(p.resolve())
    local_p = (BASE_DIR / "models" / dir_name).resolve()
    if (local_p / "config.json").exists():
        return str(local_p)
    return val or fallback_repo


BGE_M3_MODEL_NAME = _resolve_model_path("BGE_M3_MODEL_NAME", "bge-m3", "BAAI/bge-m3")
BGE_RERANKER_MODEL_NAME = _resolve_model_path("BGE_RERANKER_MODEL_NAME", "bge-reranker-v2-m3", "BAAI/bge-reranker-v2-m3")
USE_FP16 = _flag("USE_FP16", "true")
# "auto" = GPU when available, otherwise CPU.
RERANKER_DEVICE = os.getenv("RERANKER_DEVICE", "auto")
RERANK_CPU_MAX_CANDIDATES = int(os.getenv("RERANK_CPU_MAX_CANDIDATES", "30"))
RERANK_CPU_MAX_LENGTH = int(os.getenv("RERANK_CPU_MAX_LENGTH", "512"))
EMBEDDER_DEVICE = os.getenv("EMBEDDER_DEVICE", "auto")

# ─── Retrieval ───
RRF_K = int(os.getenv("RRF_K", "60"))
RRF_DENSE_WEIGHT = float(os.getenv("RRF_DENSE_WEIGHT", "1.0"))
RRF_SPARSE_WEIGHT = float(os.getenv("RRF_SPARSE_WEIGHT", "0.8"))
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "30"))   # fused candidates per question sent to the reranker
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "6"))           # passages kept per (sub-)question
MAX_API_TOP_K = int(os.getenv("MAX_API_TOP_K", "50"))
MAX_CONCURRENT_CHAT = int(os.getenv("MAX_CONCURRENT_CHAT", "4"))
MAX_QUEUE_SIZE = int(os.getenv("MAX_QUEUE_SIZE", "64"))
QUEUE_WAIT_TIMEOUT_SEC = float(os.getenv("QUEUE_WAIT_TIMEOUT_SEC", "45"))
# Cross-encoder relevance floor in [0, 1]. Kept low on purpose: the answer model
# decides whether the passages really answer the question, and every claim it
# makes is checked against them.
CROSS_ENCODER_MIN_SCORE = float(os.getenv("CROSS_ENCODER_MIN_SCORE", "0.05"))
# Characters of evidence given to the answer model.
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "10000"))
# Expected-behaviour dialogues shown to the answer model.
FLOW_EXAMPLES_K = int(os.getenv("FLOW_EXAMPLES_K", "4"))

# ─── Conversation memory given to the models ───
HISTORY_PROMPT_TURNS = int(os.getenv("HISTORY_PROMPT_TURNS", "8"))
HISTORY_PROMPT_CHARS = int(os.getenv("HISTORY_PROMPT_CHARS", "1200"))

# ─── Chunking (parent / child) ───
PARENT_CHUNK_TOKENS = 800
PARENT_OVERLAP_TOKENS = 100
CHILD_CHUNK_TOKENS = 220
CHILD_OVERLAP_TOKENS = 30

# ─── Startup ───
WARMUP_ON_STARTUP = _flag("WARMUP_ON_STARTUP", "true")
STRICT_STARTUP = _flag("STRICT_STARTUP", "false")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

# ─── JEA Backend Integration & Ticketing Configuration ───
JEA_BACKEND_URL = os.getenv("JEA_BACKEND_URL", "http://localhost:3000").rstrip("/")
INTERNAL_BYPASS_TOKEN = os.getenv("INTERNAL_BYPASS_TOKEN", "")
TICKETING_ENABLED = os.getenv("TICKETING_ENABLED", "true").lower() in ("1", "true", "yes")
TICKETING_TIMEOUT_SEC = int(os.getenv("TICKETING_TIMEOUT_SEC", "10"))

# ─── GPT-Live-1 Voice Agent Configuration (uses OPENAI_API_KEY above) ───
GPT_LIVE_MODEL = os.getenv("GPT_LIVE_MODEL", "gpt-live-1")
GPT_LIVE_VOICE = os.getenv("GPT_LIVE_VOICE", "cedar")
GPT_LIVE_DELEGATION_MODEL = os.getenv("GPT_LIVE_DELEGATION_MODEL", "gpt-6-luna")
GPT_LIVE_SAMPLE_RATE = int(os.getenv("GPT_LIVE_SAMPLE_RATE", "24000"))


def effective_live_model() -> str:
    return os.getenv("GPT_LIVE_MODEL", GPT_LIVE_MODEL).strip() or "gpt-live-1"


def effective_live_voice() -> str:
    return os.getenv("GPT_LIVE_VOICE", GPT_LIVE_VOICE).strip() or "cedar"


def effective_delegation_model() -> str:
    return os.getenv("GPT_LIVE_DELEGATION_MODEL", GPT_LIVE_DELEGATION_MODEL).strip() or "gpt-6-luna"


# ─── WhatsApp VoIP Calling Settings (Meta Cloud API + Native WebRTC / Option 3) ───
WHATSAPP_TOKEN = os.getenv("WHATSAPP_TOKEN", os.getenv("WHATSAPP_ACCESS_TOKEN", ""))
WHATSAPP_PHONE_NUMBER_ID = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "")
WHATSAPP_APP_SECRET = os.getenv("WHATSAPP_APP_SECRET", "")
WHATSAPP_WEBHOOK_VERIFY_TOKEN = os.getenv("WHATSAPP_WEBHOOK_VERIFY_TOKEN", os.getenv("WHATSAPP_VERIFY_TOKEN", ""))
WHATSAPP_GRAPH_API_VERSION = os.getenv("WHATSAPP_GRAPH_API_VERSION", "v21.0")
WHATSAPP_GRAPH_API_BASE_URL = os.getenv("WHATSAPP_GRAPH_API_BASE_URL", "https://graph.facebook.com").rstrip("/")
WHATSAPP_STUN_SERVER = os.getenv("WHATSAPP_STUN_SERVER", "stun:stun.l.google.com:19302")
WHATSAPP_TURN_SERVER = os.getenv("WHATSAPP_TURN_SERVER", "")
WHATSAPP_TURN_USERNAME = os.getenv("WHATSAPP_TURN_USERNAME", "")
WHATSAPP_TURN_CREDENTIAL = os.getenv("WHATSAPP_TURN_CREDENTIAL", "")

# ─── Core Periodic Cron Jobs / Maintenance Scheduler ──────────────────────────
CRON_ENABLED = os.getenv("CRON_ENABLED", "true").lower() in ("true", "1", "yes")
CRON_INDEX_SYNC_INTERVAL_SEC = int(os.getenv("CRON_INDEX_SYNC_INTERVAL_SEC", "3600"))
CRON_CACHE_CLEANUP_INTERVAL_SEC = int(os.getenv("CRON_CACHE_CLEANUP_INTERVAL_SEC", "1800"))
CRON_HEALTH_CHECK_INTERVAL_SEC = int(os.getenv("CRON_HEALTH_CHECK_INTERVAL_SEC", "600"))
CRON_TICKET_SYNC_INTERVAL_SEC = int(os.getenv("CRON_TICKET_SYNC_INTERVAL_SEC", "300"))
CRON_EXTERNAL_SYNC_INTERVAL_SEC = int(os.getenv("CRON_EXTERNAL_SYNC_INTERVAL_SEC", "86400"))  # 24 hours

# ─── JEA Internal API (Engineering Offices, Medical Network, Calendar) ─────────
JEA_API_BASE_URL = (os.getenv("JEA_API_BASE_URL") or os.getenv("API_JEA_INTERNAL_BASE_URL") or "http://188.247.92.205:2233").rstrip("/")
JEA_API_TOKEN = os.getenv("JEA_API_TOKEN") or os.getenv("API_JEA_INTERNAL_TOKEN") or ""
JEA_CLIENT_SECURITY = os.getenv("JEA_CLIENT_SECURITY") or os.getenv("API_JEA_CLIENT_SECURITY") or "audio/L24"
# Personal data is fetched only for the identity authenticated by the backend (the
# ``user`` object of the chat request), never for a number typed in the chat.
PERSONAL_DATA_REQUIRE_AUTH = _flag("PERSONAL_DATA_REQUIRE_AUTH", "true")
# Over HTTP, only trusted callers (x-internal-token / ADMIN_API_KEY) may supply member identity
# fields (engineer_number, national_id, p_eng_key, user_id) unless explicitly overridden.
PERSONAL_DATA_STRICT_HTTP_AUTH = _flag("PERSONAL_DATA_STRICT_HTTP_AUTH", "true")
# Per-IP sliding-window rate limit for chat/search endpoints (0 disables)
CHAT_RATE_LIMIT_PER_MIN = int(os.getenv("CHAT_RATE_LIMIT_PER_MIN", "60"))

# ─── JEA Official Contact Information & Portal Links (Configurable via .env) ──
JEA_PORTAL_URL = os.getenv("JEA_PORTAL_URL", "https://www.jeagate.org")
JEA_GENERAL_PHONE = os.getenv("JEA_GENERAL_PHONE", "065000900")
JEA_OFFICES_EXT = os.getenv("JEA_OFFICES_EXT", "923")
JEA_HEALTH_EXT = os.getenv("JEA_HEALTH_EXT", "905 / 906 / 100")
JEA_RETIREMENT_EXT = os.getenv("JEA_RETIREMENT_EXT", "100")
JEA_SUBSCRIBERS_EXT = os.getenv("JEA_SUBSCRIBERS_EXT", "100")



