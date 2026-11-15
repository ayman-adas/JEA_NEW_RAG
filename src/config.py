import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Base paths (src/ -> repo root)
BASE_DIR = Path(__file__).resolve().parent.parent
TEXTS_DIR = BASE_DIR / "data" / "texts"
MARKDOWNS_DIR = BASE_DIR / "data" / "markdowns"
PDFS_DIR = BASE_DIR / "data" / "pdfs"
OUTPUT_DIR = BASE_DIR / "data" / "output_dir"
PARSED_OUTPUT_DIR = OUTPUT_DIR  # Alias for vision parser output directory
CHUNKING_LOGS_DIR = BASE_DIR / "data" / "chunking_logs"
CRAWLER_CACHE_DIR = BASE_DIR / "data" / "crawler"
CRAWL_CACHE_DIR = CRAWLER_CACHE_DIR  # Alias for backward compatibility
NEW_UPLOADS_DIR = BASE_DIR / "data" / "new_uploads"
LOGS_DIR = BASE_DIR / "data" / "logs"
FILES_DIR = BASE_DIR / "files"


# Ensure essential data directories exist
for p in (TEXTS_DIR, MARKDOWNS_DIR, PDFS_DIR, OUTPUT_DIR, CHUNKING_LOGS_DIR, CRAWLER_CACHE_DIR, LOGS_DIR):
    p.mkdir(parents=True, exist_ok=True)

# Ingestion Exclusion Flags
IGNORE_TEXTS_DIR = False
EXCLUDE_DIRS = ["الإعلانات والأخبار", "large_pdfs_over_30_pages"]

# Storage paths
STORAGE_DIR = BASE_DIR / "data" / "storage"
CHROMA_PERSIST_DIR = STORAGE_DIR / "chroma_db"
REGISTRY_DB_PATH = STORAGE_DIR / "registry.db"
BM25_INDEX_PATH = STORAGE_DIR / "bm25_index.pkl"
CACHE_PERSIST_PATH = STORAGE_DIR / "semantic_cache.json"
KB_VERSION_PATH = STORAGE_DIR / "kb_version.txt"
UNANSWERED_LOG_PATH = BASE_DIR / "data" / "logs" / "unanswered.jsonl"

# Semantic Cache Settings
CACHE_SIMILARITY_THRESHOLD = float(os.getenv("CACHE_SIMILARITY_THRESHOLD", "0.90"))
CACHE_MAX_ENTRIES = int(os.getenv("CACHE_MAX_ENTRIES", "1000"))

# Session Management Settings
SESSION_MAX_TURNS = int(os.getenv("SESSION_MAX_TURNS", "10"))
SESSION_TTL_HOURS = int(os.getenv("SESSION_TTL_HOURS", "48"))

# Moderation & Outbound Alert Webhook Settings
ENABLE_MODERATION_ALERTS = os.getenv("ENABLE_MODERATION_ALERTS", "true").lower() in ("1", "true", "yes")
MODERATION_WEBHOOK_URL = os.getenv("MODERATION_WEBHOOK_URL", "")
MODERATION_WEBHOOK_TOKEN = os.getenv("MODERATION_WEBHOOK_TOKEN", "")
MODERATION_WEBHOOK_TIMEOUT = float(os.getenv("MODERATION_WEBHOOK_TIMEOUT", "3.0"))

# Ensure storage directories exist
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)

# Vector DB settings
CHROMA_COLLECTION_NAME = "guild_knowledge_base"

# Embedding & Neural Rewriter Model Settings
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "qwen")  # "qwen" or "bge-m3"
QWEN_EMBEDDING_MODEL_NAME = os.getenv("QWEN_EMBEDDING_MODEL_NAME", "Alibaba-NLP/gte-Qwen2-1.5B-instruct")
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
LOCAL_ARAT5_PATH = BASE_DIR / "araT5" / "models" / "arat5-dialect-msa"
# Only a fine-tuned dialect->MSA checkpoint is usable. The generic
# "UBC-NLP/AraT5-base" is NOT trained for this task and produces garbage, so
# without a local fine-tuned model the rewriter is switched off (queries are
# searched as written).
DEFAULT_ARAT5_MODEL = str(LOCAL_ARAT5_PATH) if LOCAL_ARAT5_PATH.exists() else ""
ARAT5_MODEL_NAME = os.getenv("ARAT5_MODEL_NAME", DEFAULT_ARAT5_MODEL)
ENABLE_ARAT5_REWRITER = (
    os.getenv("ENABLE_ARAT5_REWRITER", "true").lower() in ("1", "true", "yes")
    and bool(ARAT5_MODEL_NAME)
)
USE_FP16 = os.getenv("USE_FP16", "true").lower() in ("1", "true", "yes")

# Device execution controls for hybrid CPU/GPU allocation
# "auto" = use the GPU when one is available, otherwise CPU. On a small GPU
# (~4 GB, shared with Ollama) set EMBEDDER_DEVICE=cpu or RERANKER_DEVICE=cpu.
# All-on-CPU Mode: Set RERANKER_DEVICE="cpu", EMBEDDER_DEVICE="cpu", ARAT5_DEVICE="cpu"
RERANKER_DEVICE = os.getenv("RERANKER_DEVICE", "auto")
EMBEDDER_DEVICE = os.getenv("EMBEDDER_DEVICE", "auto")
ARAT5_DEVICE = os.getenv("ARAT5_DEVICE", "cpu")

# ─── Retrieval / Reranking calibration ───
# The cross-encoder returns a *normalized* relevance score in [0, 1] (sigmoid of
# the raw logit). Derived percentages are DISPLAY ONLY and must never be fed to
# the model as a confidence signal.
#
# Thresholds below are the single tuned source of truth, calibrated on the
# golden evaluation set (see evaluation/run_eval.py). They ARE enforced:
# candidates whose cross-encoder score falls below CROSS_ENCODER_MIN_SCORE are
# dropped before prompt assembly, so a weak query yields an empty context and
# the system abstains instead of hallucinating.
CROSS_ENCODER_MIN_SCORE = float(os.getenv("CROSS_ENCODER_MIN_SCORE", "0.05"))  # raw normalized score floor
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "0.05"))           # alias / minimum kept

# Similarity percentages shown to the user (display only, clamped for sanity).
RERANK_SCORE_FLOOR  = 0     # minimum % shown (real score can now reach 0)
RERANK_SCORE_CEIL   = 99    # maximum % shown (no chunk ever claims 100%)

# Hybrid retrieval weights for weighted RRF (dense vs sparse). 0.5/0.5 = classic
# equal-weight RRF. Tune on the golden set; a higher dense weight favours
# semantic paraphrase matches, a higher sparse weight favours exact legal terms.
RRF_K = int(os.getenv("RRF_K", "60"))
RRF_DENSE_WEIGHT = float(os.getenv("RRF_DENSE_WEIGHT", "0.5"))
RRF_SPARSE_WEIGHT = float(os.getenv("RRF_SPARSE_WEIGHT", "0.5"))

# Candidate pool sizes.
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "30"))    # fused candidates sent to the reranker
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "8"))           # candidates kept after reranking
MAX_API_TOP_K = int(os.getenv("MAX_API_TOP_K", "50"))        # server-side cap on request top_k

# ─── Confidence & abstention calibration ───
# The confidence score is the calibrated cross-encoder relevance of the best
# candidate, with a small agreement bonus when several strong candidates agree
# (see confidence.py). It is a *relative relevance* signal, explicitly NOT a
# probability that the answer is factually correct.
#
# HIGH   -> answer directly from the retrieved context (grounded generation).
# MEDIUM -> attempt a single query-expansion round-trip (paraphrase retrieval).
# LOW    -> abstain: return the "not found" response without calling the LLM.
CONFIDENCE_HIGH_THRESHOLD = float(os.getenv("CONFIDENCE_HIGH_THRESHOLD", "0.45"))
CONFIDENCE_MEDIUM_THRESHOLD = float(os.getenv("CONFIDENCE_MEDIUM_THRESHOLD", "0.20"))
# A topic-agreement bonus is added when >=2 candidates clear the min-score floor
# and their scores are close to the top, capped so it never inflates a single
# weak hit into a high-confidence decision.
CONFIDENCE_AGREEMENT_BONUS = float(os.getenv("CONFIDENCE_AGREEMENT_BONUS", "0.08"))
CONFIDENCE_AGREEMENT_MARGIN = float(os.getenv("CONFIDENCE_AGREEMENT_MARGIN", "0.15"))

# Document priority boosts — an authority prior applied to the cross-encoder
# score during retrieval ordering. Keys are matched as substrings against the
# document file name. The FIRST matching key wins (config order = priority
# order), which is intentional: tiers are listed highest-authority first.
DOCUMENT_PRIORITY = {
    # ─── Tier 1: Primary official laws (highest authority) ───
    "قانون_نقابة_المهندسين":                0.35,
    "النظام_الداخلي_للنقابة":              0.30,
    "نظام_التقاعد_2023":                   0.30,
    # ─── Tier 2: Core regulations ───
    "نظام_التأمين_الصحي":                  0.25,
    "نظام_ممارسة_مهنة_الهندسة":           0.25,
    "نظام_المكاتب_والشركات":              0.20,
    "نظام_التكافل":                        0.20,
    "نظام_صندوق_التأمين_الاجتماعي":       0.20,
    "نظام_الصندوق_الهندسي_للتدريب":       0.15,
    "نظام_التأهيل_والاعتماد":             0.15,
    # ─── Tier 3: Registration & financial docs ───
    "شروط-تسجيل-الاردنيين":              0.30,
    "شروط_تسجيل":                         0.25,
    "سلم_الرواتب":                         0.20,
    "تعليمات_المنفعة":                     0.15,
    "النشرة_الارشادية":                   0.10,
    "فوائد العضوية":                      0.10,
    # ─── Tier 4: Informational / generated markdown ───
    "عن النقابة":                          0.05,
    "ممارسة المهنة":                       0.05,
    "المهندسين الشباب":                   0.05,
}

# Document status. By default only "current" documents answer questions; drafts
# and superseded versions stay in the index but are filtered out of retrieval
# (unless the user asks about them, see INACTIVE_DOC_KEYWORDS). Keys are matched
# as substrings of the file name; the first match wins. CONFIRM these with the
# Association — they were inferred from the document contents.
DOCUMENT_STATUS_RULES = [
    ("مشروع_تعديل", "draft"),                 # proposed pension-system amendment (current vs proposed text)
    ("نظام_التقاعد_2023_(2)", "superseded"),  # the 1986 pension system (No. 4 of 1986)
    ("النشرة_الارشادية_2022", "superseded"),  # older yearly student guides
    ("النشرة_الارشادية_2023", "superseded"),
]
# Words in a question that mean "include drafts / old versions too".
INACTIVE_DOC_KEYWORDS = ("مشروع", "مقترح", "مسودة", "السابق", "القديم", "الملغى", "الملغي", "draft", "proposed", "previous", "old version")

# Chat history sent to the LLM (follow-up questions).
HISTORY_PROMPT_TURNS = int(os.getenv("HISTORY_PROMPT_TURNS", "4"))
HISTORY_PROMPT_CHARS = int(os.getenv("HISTORY_PROMPT_CHARS", "300"))

# Hierarchical Parent-Child Chunking settings
PARENT_CHUNK_TOKENS = 800       # Large context block for LLM answer generation
PARENT_OVERLAP_TOKENS = 100     # Parent overlap
CHILD_CHUNK_TOKENS = 150        # Small granular chunk for precise vector/BM25 retrieval
CHILD_OVERLAP_TOKENS = 25       # Child overlap
CHUNK_SIZE_TOKENS = CHILD_CHUNK_TOKENS  # Fallback backward-compatibility alias
CHUNK_OVERLAP_TOKENS = CHILD_OVERLAP_TOKENS

# Multi-Stage Ingestion Pipeline & Ollama Settings
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_URL = os.getenv("OLLAMA_URL", f"{OLLAMA_BASE_URL}/api/generate")

EXPOSE_DEBUG_METADATA = os.getenv("EXPOSE_DEBUG_METADATA", "false").lower() in ("1", "true", "yes")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "ministral-3:8b")
OLLAMA_VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL", "qwen2.5vl:7b")

RENDER_DPI = 300
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)
MIN_TABLE_AREA_FRACTION = 0.02
TABLE_UPSCALE_FACTOR = 2.0
TABLE_CROP_PADDING = 10
OLLAMA_KEEP_ALIVE = -1 if os.getenv("OLLAMA_KEEP_ALIVE", "-1") == "-1" else os.getenv("OLLAMA_KEEP_ALIVE")

REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "360"))
NUM_CTX = int(os.getenv("NUM_CTX", "8192"))
NUM_PREDICT = int(os.getenv("NUM_PREDICT", "1280"))

VLM_MODEL_NAME = "llava:latest"
ENABLE_VLM_VISUAL_REGIONS = True
MAX_VRAM_GB = 8.0

# ─── Startup warm-up & reliability ───
# When true, models are loaded eagerly at application startup (lifespan) instead
# of lazily on the first user request, so request #1 is not penalised by a cold
# model load. Set to "false" for tests / CI.
WARMUP_ON_STARTUP = os.getenv("WARMUP_ON_STARTUP", "true").lower() in ("1", "true", "yes")
# Fail application startup if a required model cannot be loaded (recommended in
# production; set to "false" to allow a degraded boot for development).
STRICT_STARTUP = os.getenv("STRICT_STARTUP", "false").lower() in ("1", "true", "yes")
# Log level for the application logger.
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

# ─── Answer grounding ───
# When true, the generated answer must cite the source markers it relies on
# (e.g. "[المصدر 2]") so a user can verify every claim against the knowledge
# base. This is the strongest practical anti-hallucination control, because an
# uncited sentence becomes visibly unsupported.
ENABLE_ANSWER_CITATIONS = os.getenv("ENABLE_ANSWER_CITATIONS", "true").lower() in ("1", "true", "yes")
# Maximum number of characters of retrieved context injected into the prompt.
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "9000"))

UNIFIED_VISION_PROMPT = """You are an expert document parser. This is a page from an Arabic document
that may contain Arabic text, English text, and tables.

Instructions:
1. Transcribe all text exactly as it appears, preserving reading order (right-to-left for Arabic).
2. If the page contains one or more tables, output them as clean HTML <table> elements
   (use <table>, <tr>, <td>, and colspan/rowspan attributes if cells are merged).
   Do NOT use Markdown tables -- HTML only, since it supports merged cells.
3. Output all non-table text as plain paragraphs, in the correct order relative to
   where they appear on the page (e.g. a heading before a paragraph before a table).
4. Do not translate anything. Keep Arabic text in Arabic and English text in English.
5. Do not add commentary, explanations, or notes of your own. Output ONLY the transcribed
   content (paragraphs + HTML tables), nothing else.
6. If a region of the page is unreadable, mark it as [UNREADABLE] rather than guessing.

IMPORTANT - Arabic tables with merged/nested headers:
Arabic tables are read right-to-left, and often have a top-level header cell that spans
multiple sub-columns below it (colspan). Do not flatten these into a single row of numbers.
Keep the header hierarchy explicit using colspan, and keep column order as it visually
appears on the page (rightmost visual column = first <td> in each row, since this is RTL).
"""

# ─── JEA Backend Integration & Ticketing Configuration ───
JEA_BACKEND_URL = os.getenv("JEA_BACKEND_URL", "http://localhost:3000").rstrip("/")
INTERNAL_BYPASS_TOKEN = os.getenv("INTERNAL_BYPASS_TOKEN", "jea_rag_token")
TICKETING_ENABLED = os.getenv("TICKETING_ENABLED", "true").lower() in ("1", "true", "yes")
TICKETING_TIMEOUT_SEC = int(os.getenv("TICKETING_TIMEOUT_SEC", "10"))

# ─── OpenAI & GPT-Live-1 Voice Agent Configuration ───
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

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
JEA_API_TOKEN = os.getenv("JEA_API_TOKEN") or os.getenv("API_JEA_INTERNAL_TOKEN") or "F2D544A52558B6BAC62C313FCCE48"
JEA_CLIENT_SECURITY = os.getenv("JEA_CLIENT_SECURITY") or os.getenv("API_JEA_CLIENT_SECURITY") or "audio/L24"

# ─── JEA Official Contact Information & Portal Links (Configurable via .env) ──
JEA_PORTAL_URL = os.getenv("JEA_PORTAL_URL", "https://www.jeagate.org")
JEA_GENERAL_PHONE = os.getenv("JEA_GENERAL_PHONE", "065000900")
JEA_OFFICES_EXT = os.getenv("JEA_OFFICES_EXT", "923")
JEA_HEALTH_EXT = os.getenv("JEA_HEALTH_EXT", "905 / 906 / 100")
JEA_RETIREMENT_EXT = os.getenv("JEA_RETIREMENT_EXT", "100")
JEA_SUBSCRIBERS_EXT = os.getenv("JEA_SUBSCRIBERS_EXT", "100")



