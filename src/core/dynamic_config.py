"""Dynamic Runtime Configuration, Localization Overrides, and Guided Wizard Store.

Provides a thread-safe, JSON-persisted configuration layer on top of ``src/config.py``
so JEA Backend URLs, internal API credentials, LLM/retrieval parameters, localization
copy, and interactive multi-step wizard workflows can be viewed and updated dynamically
via the Wizard API & UI without restarting the server.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from src import config as static_config

logger = logging.getLogger("dynamic_config")

DYNAMIC_CONFIG_PATH: Path = static_config.STORAGE_DIR / "dynamic_config.json"

_STORE_LOCK = threading.RLock()
_CACHE: Optional[Dict[str, Any]] = None
_CACHE_MTIME: float = -1.0


def _mask_secret(value: Any) -> str:
    s = str(value or "")
    if not s:
        return ""
    if len(s) <= 6:
        return "*" * len(s)
    return f"{s[:3]}{'*' * (len(s) - 6)}{s[-3:]}"


def _is_masked_placeholder(value: Any) -> bool:
    s = str(value or "")
    return "*" in s and len(s) >= 4


# ---------------------------------------------------------------------------
# Schema Definition: every dynamically configurable setting
# ---------------------------------------------------------------------------
# Each entry: key -> metadata + default_fn reading from static_config / env
CONFIG_SCHEMA: Dict[str, Dict[str, Any]] = {
    # ── JEA Backend & Internal API ──
    "jea_backend_url": {
        "section": "jea_backend",
        "type": "string",
        "secret": False,
        "label_ar": "رابط خادم النقابة (JEA Backend URL)",
        "label_en": "JEA Backend URL",
        "description_ar": "عنوان خادم الـ Backend الخاص بنقابة المهندسين (للتذاكر والتكامل)",
        "description_en": "Base URL of the JEA NestJS/Backend server for ticketing & integration",
        "default_fn": lambda: static_config.JEA_BACKEND_URL,
    },
    "internal_bypass_token": {
        "section": "jea_backend",
        "type": "string",
        "secret": True,
        "label_ar": "رمز المصادقة الداخلي (x-internal-token)",
        "label_en": "Internal Bypass Token",
        "description_ar": "التوكن المشترك للمصادقة بين خادم النقابة ومحرك المساعد الذكي",
        "description_en": "Shared service-to-service token (x-internal-token)",
        "default_fn": lambda: static_config.INTERNAL_BYPASS_TOKEN,
    },
    "jea_api_base_url": {
        "section": "jea_backend",
        "type": "string",
        "secret": False,
        "label_ar": "رابط API النقابة الداخلي (JEA Internal API)",
        "label_en": "JEA Internal API Base URL",
        "description_ar": "رابط واجهات الاستعلام الشخصي والمكاتب والشبكة الطبية",
        "description_en": "Base URL for JEA member queries, offices directory & medical network",
        "default_fn": lambda: static_config.JEA_API_BASE_URL,
    },
    "jea_api_token": {
        "section": "jea_backend",
        "type": "string",
        "secret": True,
        "label_ar": "توكن API النقابة الداخلي",
        "label_en": "JEA Internal API Token",
        "description_ar": "Bearer token المستخدم للاتصال بواجهات النقابة الداخلية",
        "description_en": "Bearer token for JEA Internal API",
        "default_fn": lambda: static_config.JEA_API_TOKEN,
    },
    "jea_client_security": {
        "section": "jea_backend",
        "type": "string",
        "secret": True,
        "label_ar": "ترويسة client_security",
        "label_en": "JEA Client Security Header",
        "description_ar": "قيمة ترويسة client_security المطلوبة لواجهات النقابة",
        "description_en": "Value for client_security header required by JEA API",
        "default_fn": lambda: static_config.JEA_CLIENT_SECURITY,
    },
    "jea_portal_url": {
        "section": "jea_backend",
        "type": "string",
        "secret": False,
        "label_ar": "رابط بوابة النقابة الرسمية",
        "label_en": "JEA Official Portal URL",
        "description_ar": "الرابط الرسمي لبوابة المهندسين الظاهر في الردود",
        "description_en": "Official JEA portal URL shown in assistant responses",
        "default_fn": lambda: static_config.JEA_PORTAL_URL,
    },
    "jea_general_phone": {
        "section": "jea_backend",
        "type": "string",
        "secret": False,
        "label_ar": "هاتف النقابة العام",
        "label_en": "JEA General Phone",
        "description_ar": "رقم الهاتف الرئيسي للنقابة",
        "description_en": "Main contact phone number for JEA",
        "default_fn": lambda: static_config.JEA_GENERAL_PHONE,
    },
    "jea_offices_ext": {
        "section": "jea_backend",
        "type": "string",
        "secret": False,
        "label_ar": "تحويلة المكاتب الهندسية",
        "label_en": "Offices Dept Extension",
        "description_ar": "رقم التحويلة لدائرة المكاتب والشركات الهندسية",
        "description_en": "Extension for Engineering Offices department",
        "default_fn": lambda: static_config.JEA_OFFICES_EXT,
    },
    "jea_health_ext": {
        "section": "jea_backend",
        "type": "string",
        "secret": False,
        "label_ar": "تحويلة التأمين الصحي",
        "label_en": "Health Insurance Extension",
        "description_ar": "أرقام التحويلات لدائرة التأمين الصحي",
        "description_en": "Extensions for Health Insurance department",
        "default_fn": lambda: static_config.JEA_HEALTH_EXT,
    },
    "jea_retirement_ext": {
        "section": "jea_backend",
        "type": "string",
        "secret": False,
        "label_ar": "تحويلة صندوق التقاعد",
        "label_en": "Pension Fund Extension",
        "description_ar": "رقم التحويلة لصندوق التقاعد",
        "description_en": "Extension for Pension Fund",
        "default_fn": lambda: static_config.JEA_RETIREMENT_EXT,
    },
    "jea_subscribers_ext": {
        "section": "jea_backend",
        "type": "string",
        "secret": False,
        "label_ar": "تحويلة شؤون المشتركين",
        "label_en": "Subscribers Extension",
        "description_ar": "رقم التحويلة لخدمات المشتركين",
        "description_en": "Extension for Subscribers Services",
        "default_fn": lambda: static_config.JEA_SUBSCRIBERS_EXT,
    },
    "ticketing_enabled": {
        "section": "jea_backend",
        "type": "boolean",
        "secret": False,
        "label_ar": "تفعيل نظام التذاكر",
        "label_en": "Enable Ticketing",
        "description_ar": "تفعيل أو إيقاف إنشاء التذاكر التلقائي مع خادم النقابة",
        "description_en": "Enable or disable ticket creation against JEA Backend",
        "default_fn": lambda: static_config.TICKETING_ENABLED,
    },
    "ticketing_timeout_sec": {
        "section": "jea_backend",
        "type": "integer",
        "secret": False,
        "label_ar": "مهلة اتصال التذاكر (ثانية)",
        "label_en": "Ticketing Timeout (sec)",
        "description_ar": "الحد الأقصى للانتظار عند إنشاء تذكرة في خادم النقابة",
        "description_en": "HTTP timeout in seconds when creating tickets",
        "default_fn": lambda: static_config.TICKETING_TIMEOUT_SEC,
    },
    "personal_data_require_auth": {
        "section": "jea_backend",
        "type": "boolean",
        "secret": False,
        "label_ar": "اشتراط المصادقة للبيانات الشخصية",
        "label_en": "Require Auth for Personal Data",
        "description_ar": "جلب البيانات الشخصية فقط للمستخدم الموثق من الـ Backend",
        "description_en": "Only query personal JEA data when authenticated user context is present",
        "default_fn": lambda: static_config.PERSONAL_DATA_REQUIRE_AUTH,
    },

    # ── LLM & Answer Generation ──
    "llm_provider": {
        "section": "llm",
        "type": "string",
        "secret": False,
        "label_ar": "مزود النموذج اللغوي (LLM Provider)",
        "label_en": "LLM Provider",
        "description_ar": "المزود الفعال: ollama أو openai أو anthropic",
        "description_en": "Active provider: ollama, openai, or anthropic",
        "default_fn": lambda: static_config.LLM_PROVIDER,
    },
    "llm_base_url": {
        "section": "llm",
        "type": "string",
        "secret": False,
        "label_ar": "رابط خادم النموذج (LLM Base URL)",
        "label_en": "LLM Base URL",
        "description_ar": "عنوان API للنموذج اللغوي",
        "description_en": "Endpoint base URL for the LLM provider",
        "default_fn": lambda: static_config.LLM_BASE_URL,
    },
    "llm_model": {
        "section": "llm",
        "type": "string",
        "secret": False,
        "label_ar": "نموذج المحادثة الرئيسي",
        "label_en": "Primary Chat Model",
        "description_ar": "اسم النموذج المستخدم في صياغة الإجابات",
        "description_en": "Model name used for answer composition",
        "default_fn": lambda: static_config.LLM_MODEL,
    },
    "llm_fast_model": {
        "section": "llm",
        "type": "string",
        "secret": False,
        "label_ar": "النموذج السريع (فهم النية)",
        "label_en": "Fast Model (Understanding)",
        "description_ar": "النموذج المستخدم لتحليل السؤال واستخلاص النية",
        "description_en": "Model name used for query understanding",
        "default_fn": lambda: static_config.LLM_FAST_MODEL,
    },
    "llm_timeout_sec": {
        "section": "llm",
        "type": "float",
        "secret": False,
        "label_ar": "مهلة النموذج (ثانية)",
        "label_en": "LLM Timeout (sec)",
        "description_ar": "الحد الأقصى لانتظار استجابة النموذج اللغوي",
        "description_en": "Request timeout in seconds for LLM calls",
        "default_fn": lambda: static_config.LLM_TIMEOUT_SEC,
    },
    "llm_max_tokens": {
        "section": "llm",
        "type": "integer",
        "secret": False,
        "label_ar": "الحد الأقصى للتوكنات",
        "label_en": "LLM Max Tokens",
        "description_ar": "الحد الأقصى لطول رد النموذج",
        "description_en": "Maximum output tokens per LLM call",
        "default_fn": lambda: static_config.LLM_MAX_TOKENS,
    },
    "enable_answer_review": {
        "section": "llm",
        "type": "boolean",
        "secret": False,
        "label_ar": "تفعيل مراجعة الإجابة (Verifier Review)",
        "label_en": "Enable Answer Review",
        "description_ar": "مراجعة آلية للإجابة قبل إرسالها للمستخدم",
        "description_en": "Run automated verification review before replying",
        "default_fn": lambda: static_config.ENABLE_ANSWER_REVIEW,
    },
    "llm_api_key": {
        "section": "llm",
        "type": "string",
        "secret": True,
        "label_ar": "مفتاح API للنموذج (LLM API Key)",
        "label_en": "LLM API Key",
        "description_ar": "مفتاح المصادقة لخادم النموذج اللغوي",
        "description_en": "Authentication key for the LLM provider",
        "default_fn": lambda: static_config.LLM_API_KEY,
    },

    # ── Retrieval & Cache ──
    "retrieval_top_k": {
        "section": "retrieval",
        "type": "integer",
        "secret": False,
        "label_ar": "عدد المرشحين للاسترجاع (Retrieval Top-K)",
        "label_en": "Retrieval Top-K",
        "description_ar": "عدد المقاطع المسترجعة قبل إعادة الترتيب",
        "description_en": "Fused candidates sent to cross-encoder reranker",
        "default_fn": lambda: static_config.RETRIEVAL_TOP_K,
    },
    "rerank_top_k": {
        "section": "retrieval",
        "type": "integer",
        "secret": False,
        "label_ar": "عدد المقاطع بعد الترتيب (Rerank Top-K)",
        "label_en": "Rerank Top-K",
        "description_ar": "عدد المقاطع الأعلى صلة المرسلة للنموذج",
        "description_en": "Top passages kept per sub-question",
        "default_fn": lambda: static_config.RERANK_TOP_K,
    },
    "cross_encoder_min_score": {
        "section": "retrieval",
        "type": "float",
        "secret": False,
        "label_ar": "الحد الأدنى لدرجة التطابق",
        "label_en": "Cross-Encoder Min Score",
        "description_ar": "عتبة القبول الدنيا للمقاطع المسترجعة (0.0 - 1.0)",
        "description_en": "Minimum relevance score floor in [0, 1]",
        "default_fn": lambda: static_config.CROSS_ENCODER_MIN_SCORE,
    },
    "flow_examples_k": {
        "section": "retrieval",
        "type": "integer",
        "secret": False,
        "label_ar": "عدد أمثلة السيناريوهات",
        "label_en": "Flow Examples K",
        "description_ar": "عدد حوارات السلوك المرجعية المرفقة للنموذج",
        "description_en": "Number of behaviour flow examples passed to composer",
        "default_fn": lambda: static_config.FLOW_EXAMPLES_K,
    },
    "max_context_chars": {
        "section": "retrieval",
        "type": "integer",
        "secret": False,
        "label_ar": "الحد الأقصى لنص السياق (حرف)",
        "label_en": "Max Context Chars",
        "description_ar": "الحد الأقصى لحجم الأدلة النصية المرسلة للنموذج",
        "description_en": "Maximum evidence characters sent to answer model",
        "default_fn": lambda: static_config.MAX_CONTEXT_CHARS,
    },
    "cache_similarity_threshold": {
        "section": "retrieval",
        "type": "float",
        "secret": False,
        "label_ar": "عتبة تشابه الكاش الدلالي",
        "label_en": "Semantic Cache Threshold",
        "description_ar": "درجة التطابق المطلوبة لإرجاع إجابة مخزنة مسبقاً",
        "description_en": "Cosine similarity threshold for semantic cache hits",
        "default_fn": lambda: static_config.CACHE_SIMILARITY_THRESHOLD,
    },

    # ── Branding & Frontend Copy ──
    "assistant_name_ar": {
        "section": "branding",
        "type": "string",
        "secret": False,
        "label_ar": "اسم المساعد (عربي)",
        "label_en": "Assistant Name (Arabic)",
        "description_ar": "الاسم الظاهر في واجهة المحادثة العربية",
        "description_en": "Display name in Arabic frontend UI",
        "default_fn": lambda: os.getenv("ASSISTANT_NAME_AR", "المساعد الذكي لنقابة المهندسين الأردنيين"),
    },
    "assistant_name_en": {
        "section": "branding",
        "type": "string",
        "secret": False,
        "label_ar": "اسم المساعد (إنجليزي)",
        "label_en": "Assistant Name (English)",
        "description_ar": "الاسم الظاهر في واجهة المحادثة الإنجليزية",
        "description_en": "Display name in English frontend UI",
        "default_fn": lambda: os.getenv("ASSISTANT_NAME_EN", "JEA Smart Assistant"),
    },
    "welcome_subtitle_ar": {
        "section": "branding",
        "type": "string",
        "secret": False,
        "label_ar": "العنوان الفرعي الترحيبي (عربي)",
        "label_en": "Welcome Subtitle (Arabic)",
        "description_ar": "النص التوضيحي أسفل العنوان في الواجهة الأمامية",
        "description_en": "Subtitle shown in Arabic frontend chat header",
        "default_fn": lambda: os.getenv("WELCOME_SUBTITLE_AR", "استفسارات الانتساب، التقاعد، التأمين الصحي، والمكاتب الهندسية"),
    },
    "welcome_subtitle_en": {
        "section": "branding",
        "type": "string",
        "secret": False,
        "label_ar": "العنوان الفرعي الترحيبي (إنجليزي)",
        "label_en": "Welcome Subtitle (English)",
        "description_ar": "النص التوضيحي أسفل العنوان بالإنجليزية",
        "description_en": "Subtitle shown in English frontend chat header",
        "default_fn": lambda: os.getenv("WELCOME_SUBTITLE_EN", "Membership, Pension, Health Insurance & Engineering Offices"),
    },
    "system_prompt_extra": {
        "section": "branding",
        "type": "string",
        "secret": False,
        "label_ar": "تعليمات إضافية للنموذج (System Prompt Extra)",
        "label_en": "Extra System Prompt Instructions",
        "description_ar": "تعليمات ديناميكية تضاف لتوجيه أسلوب المساعد دون تعديل الكود",
        "description_en": "Dynamic instructions appended to the assistant prompt",
        "default_fn": lambda: os.getenv("SYSTEM_PROMPT_EXTRA", ""),
    },

    # ── Features & Moderation ──
    "enable_moderation_alerts": {
        "section": "features",
        "type": "boolean",
        "secret": False,
        "label_ar": "تفعيل تنبيهات الإشراف (Moderation)",
        "label_en": "Enable Moderation Alerts",
        "description_ar": "إرسال تنبيهات عند حظر رسائل مخالفة",
        "description_en": "Send webhook alerts for blocked messages",
        "default_fn": lambda: static_config.ENABLE_MODERATION_ALERTS,
    },
    "cron_enabled": {
        "section": "features",
        "type": "boolean",
        "secret": False,
        "label_ar": "تفعيل المهام المجدولة (Cron)",
        "label_en": "Enable Background Cron Jobs",
        "description_ar": "تفعيل مزامنة المكاتب والشبكة الطبية وتنظيف الكاش تلقائياً",
        "description_en": "Enable periodic index sync, cache cleanup & JEA directory sync",
        "default_fn": lambda: static_config.CRON_ENABLED,
    },
    "cron_index_sync_interval_sec": {
        "section": "cron",
        "type": "integer",
        "secret": False,
        "label_ar": "فترة مزامنة الفهرس (ثانية)",
        "label_en": "Index Sync Interval (sec)",
        "description_ar": "الفترة الزمنية بين كل مزامنة للفهرس الكثيف والخفيف",
        "description_en": "Seconds between Chroma/BM25 index sync passes",
        "default_fn": lambda: static_config.CRON_INDEX_SYNC_INTERVAL_SEC,
    },
    "cron_cache_cleanup_interval_sec": {
        "section": "cron",
        "type": "integer",
        "secret": False,
        "label_ar": "فترة تنظيف الكاش (ثانية)",
        "label_en": "Cache Cleanup Interval (sec)",
        "description_ar": "الفترة الزمنية بين كل تنظيف للكاش الدلالي",
        "description_en": "Seconds between semantic cache pruning passes",
        "default_fn": lambda: static_config.CRON_CACHE_CLEANUP_INTERVAL_SEC,
    },
    "cron_health_check_interval_sec": {
        "section": "cron",
        "type": "integer",
        "secret": False,
        "label_ar": "فترة فحص الصحة (ثانية)",
        "label_en": "Health Check Interval (sec)",
        "description_ar": "الفترة الزمنية بين كل فحص لصحة نظام الاسترجاع",
        "description_en": "Seconds between retriever health heartbeats",
        "default_fn": lambda: static_config.CRON_HEALTH_CHECK_INTERVAL_SEC,
    },
    "cron_ticket_sync_interval_sec": {
        "section": "cron",
        "type": "integer",
        "secret": False,
        "label_ar": "فترة مزامنة التذاكر (ثانية)",
        "label_en": "Ticket Sync Interval (sec)",
        "description_ar": "الفترة الزمنية بين كل مزامنة لتذاكر الدعم المفتوحة",
        "description_en": "Seconds between open ticket sync passes",
        "default_fn": lambda: static_config.CRON_TICKET_SYNC_INTERVAL_SEC,
    },
    "cron_external_sync_interval_sec": {
        "section": "cron",
        "type": "integer",
        "secret": False,
        "label_ar": "فترة المزامنة الخارجية (ثانية)",
        "label_en": "External Data Sync Interval (sec)",
        "description_ar": "الفترة الزمنية بين مزامنة المكاتب الهندسية والشبكة الطبية",
        "description_en": "Seconds between JEA office/medical directory sync passes (default 86400 = 24h)",
        "default_fn": lambda: static_config.CRON_EXTERNAL_SYNC_INTERVAL_SEC,
    },
    "moderation_enabled": {
        "section": "moderation",
        "type": "boolean",
        "secret": False,
        "label_ar": "تفعيل فلتر المحتوى",
        "label_en": "Enable Content Moderation",
        "description_ar": "تفعيل فلترة الرسائل المسيئة والحقن البرمجي",
        "description_en": "Enable offensive content and prompt-injection filtering",
        "default_fn": lambda: True,
    },
    "moderation_max_message_length": {
        "section": "moderation",
        "type": "integer",
        "secret": False,
        "label_ar": "الحد الأقصى لطول الرسالة",
        "label_en": "Max Message Length (chars)",
        "description_ar": "الحد الأقصى لعدد الحروف في رسالة واحدة قبل الحجب",
        "description_en": "Maximum characters in a single message before length-block",
        "default_fn": lambda: 4000,
    },
    "moderation_extra_block_phrases": {
        "section": "moderation",
        "type": "string",
        "secret": False,
        "label_ar": "عبارات حجب إضافية (مفصولة بفاصلة)",
        "label_en": "Extra Block Phrases (comma-separated)",
        "description_ar": "عبارات إضافية يتم حجبها ديناميكياً مفصولة بفاصلة",
        "description_en": "Comma-separated extra phrases to block at runtime",
        "default_fn": lambda: "",
    },
    "dev_api_public_url": {
        "section": "features",
        "type": "string",
        "secret": False,
        "label_ar": "رابط محرك الـ RAG في التطوير/الإنتاج",
        "label_en": "RAG Engine Public/Dev Base URL",
        "description_ar": "الرابط المرجعي المعتمد لتوليد مسارات التكامل للـ Backend و Frontend",
        "description_en": "Base URL used when generating integration paths for JEA Backend & Frontend",
        "default_fn": lambda: os.getenv("DEV_API_PUBLIC_URL", "http://localhost:8000"),
    },
}


# ---------------------------------------------------------------------------
# Default Guided Interactive Wizards (for JEA Frontend & Member Self-Service)
# ---------------------------------------------------------------------------
DEFAULT_WORKFLOWS: List[Dict[str, Any]] = [
    {
        "id": "membership_registration",
        "title_ar": "معالج التسجيل والانتساب للنقابة",
        "title_en": "JEA Membership Registration Wizard",
        "description_ar": "يرشدك خطوة بخطوة لمعرفة الرسوم والأوراق المطلوبة حسب الجامعة والجنسية.",
        "description_en": "Step-by-step guide to required documents and fees by university and nationality.",
        "category": "membership",
        "completion_action": "rag_query",
        "completion_query_template": "ما هي شروط ورسوم والأوراق المطلوبة للتسجيل في نقابة المهندسين لـ {nationality} خريج {university_country} بتخصص {division}؟",
        "steps": [
            {
                "id": "nationality",
                "title_ar": "الجنسية",
                "title_en": "Nationality",
                "prompt_ar": "ما هي جنسية المهندس المتقدم للتسجيل؟",
                "prompt_en": "What is the applicant's nationality?",
                "fields": [
                    {
                        "name": "nationality",
                        "type": "select",
                        "required": True,
                        "label_ar": "اختر الجنسية",
                        "label_en": "Select Nationality",
                        "options": [
                            {"value": "مهندس أردني", "label_ar": "أردني", "label_en": "Jordanian"},
                            {"value": "مهندس عربي", "label_ar": "عربي (غير أردني)", "label_en": "Arab (Non-Jordanian)"},
                            {"value": "مهندس أجنبي", "label_ar": "أجنبي", "label_en": "Foreign"},
                        ],
                    }
                ],
            },
            {
                "id": "university_country",
                "title_ar": "بلد التخرج",
                "title_en": "Graduation Country",
                "prompt_ar": "أين تم الحصول على شهادة البكالوريوس في الهندسة؟",
                "prompt_en": "Where was the engineering bachelor's degree obtained?",
                "fields": [
                    {
                        "name": "university_country",
                        "type": "select",
                        "required": True,
                        "label_ar": "بلد الجامعة",
                        "label_en": "University Country",
                        "options": [
                            {"value": "جامعة أردنية", "label_ar": "جامعة أردنية", "label_en": "Jordanian University"},
                            {"value": "جامعة عربية أو أجنبية", "label_ar": "جامعة خارج الأردن (تحتاج معادلة)", "label_en": "Foreign / Non-Jordanian University"},
                        ],
                    }
                ],
            },
            {
                "id": "division",
                "title_ar": "الشعبة الهندسية",
                "title_en": "Engineering Division",
                "prompt_ar": "اختر الشعبة الهندسية الأقرب لتخصصك:",
                "prompt_en": "Select the engineering division for your specialization:",
                "fields": [
                    {
                        "name": "division",
                        "type": "select",
                        "required": True,
                        "label_ar": "الشعبة الهندسية",
                        "label_en": "Division",
                        "options": [
                            {"value": "الهندسة المدنية", "label_ar": "المدنية", "label_en": "Civil"},
                            {"value": "الهندسة المعمارية", "label_ar": "المعمارية", "label_en": "Architectural"},
                            {"value": "الهندسة الميكانيكية", "label_ar": "الميكانيكية", "label_en": "Mechanical"},
                            {"value": "الهندسة الكهربائية", "label_ar": "الكهربائية", "label_en": "Electrical"},
                            {"value": "الهندسة الكيماوية", "label_ar": "الكيماوية", "label_en": "Chemical"},
                            {"value": "هندسة المناجم والتعدين", "label_ar": "المناجم والتعدين والجيولوجيا والبترول", "label_en": "Mining, Geology & Petroleum"},
                        ],
                    }
                ],
            },
        ],
    },
    {
        "id": "health_insurance_finder",
        "title_ar": "معالج اختيار برنامج التأمين الصحي 2026",
        "title_en": "Health Insurance 2026 Plan Wizard",
        "description_ar": "يساعدك في تحديد البرنامج والدرجة المناسبة (أمان، شفاء، شباب) حسب العمر.",
        "description_en": "Helps determine suitable health insurance tiers (Aman, Shefa, Youth) by age.",
        "category": "health",
        "completion_action": "rag_query",
        "completion_query_template": "ما هي أقساط ومزايا التأمين الصحي 2026 لبرنامج {program} للفئة العمرية {age_band} وهل يشمل {coverage_target}؟",
        "steps": [
            {
                "id": "coverage_target",
                "title_ar": "المشمولون بالتأمين",
                "title_en": "Coverage Target",
                "prompt_ar": "لمن تود الاشتراك في التأمين الصحي؟",
                "prompt_en": "Who is the health insurance coverage for?",
                "fields": [
                    {
                        "name": "coverage_target",
                        "type": "select",
                        "required": True,
                        "label_ar": "الفئة المستفيدة",
                        "label_en": "Beneficiary",
                        "options": [
                            {"value": "المهندس نفسه", "label_ar": "المهندس فقط", "label_en": "Engineer Only"},
                            {"value": "المهندس والعائلة", "label_ar": "المهندس والزوج/ة والأبناء", "label_en": "Engineer & Family"},
                            {"value": "الوالدين", "label_ar": "بوليصة الوالدين", "label_en": "Parents Policy"},
                        ],
                    }
                ],
            },
            {
                "id": "age_and_program",
                "title_ar": "العمر والبرنامج",
                "title_en": "Age & Program",
                "prompt_ar": "حدد الفئة العمرية والبرنامج المطلوب:",
                "prompt_en": "Select age band and preferred program:",
                "fields": [
                    {
                        "name": "age_band",
                        "type": "select",
                        "required": True,
                        "label_ar": "الفئة العمرية",
                        "label_en": "Age Band",
                        "options": [
                            {"value": "22 إلى أقل من 30", "label_ar": "22 - أقل من 30 سنة", "label_en": "22 - under 30"},
                            {"value": "30 إلى أقل من 35", "label_ar": "30 - أقل من 35 سنة", "label_en": "30 - under 35"},
                            {"value": "35 إلى أقل من 40", "label_ar": "35 - أقل من 40 سنة", "label_en": "35 - under 40"},
                            {"value": "40 إلى أقل من 50", "label_ar": "40 - أقل من 50 سنة", "label_en": "40 - under 50"},
                            {"value": "50 فما فوق", "label_ar": "50 سنة فما فوق", "label_en": "50+"},
                        ],
                    },
                    {
                        "name": "program",
                        "type": "select",
                        "required": True,
                        "label_ar": "البرنامج",
                        "label_en": "Program",
                        "options": [
                            {"value": "أمان", "label_ar": "برنامج أمان (تغطية شاملة)", "label_en": "Aman (Comprehensive)"},
                            {"value": "شفاء", "label_ar": "برنامج شفاء (داخل المستشفى)", "label_en": "Shefa (In-hospital)"},
                            {"value": "شباب 1", "label_ar": "برنامج شباب 1 (للمشتركين تحت 30)", "label_en": "Youth 1 (Under 30)"},
                        ],
                    },
                ],
            },
        ],
    },
    {
        "id": "ticket_escalation",
        "title_ar": "معالج فتح تذكرة ومتابعة مع موظف النقابة",
        "title_en": "Support Ticket & Staff Handoff Wizard",
        "description_ar": "يجمع بيانات التواصل والتفاصيل الأساسية لفتح تذكرة مباشرة لدى القسم المختص.",
        "description_en": "Collects contact and case details to create a direct ticket with the right department.",
        "category": "support",
        "completion_action": "create_ticket",
        "steps": [
            {
                "id": "contact",
                "title_ar": "بيانات التواصل",
                "title_en": "Contact Details",
                "prompt_ar": "يرجى إدخال اسمك ورقم هاتفك للتواصل:",
                "prompt_en": "Please provide your name and phone number:",
                "fields": [
                    {"name": "user_name", "type": "text", "required": True, "label_ar": "الاسم الكامل", "label_en": "Full Name"},
                    {"name": "user_phone", "type": "tel", "required": True, "label_ar": "رقم الهاتف", "label_en": "Phone Number"},
                    {"name": "engineer_number", "type": "text", "required": False, "label_ar": "الرقم الهندسي (اختياري)", "label_en": "Engineer Number (Optional)"},
                ],
            },
            {
                "id": "details",
                "title_ar": "تفاصيل الطلب",
                "title_en": "Request Details",
                "prompt_ar": "اختر القسم المختص واكتب ملخص المشكلة أو الاستفسار:",
                "prompt_en": "Choose the department and describe your request:",
                "fields": [
                    {
                        "name": "department",
                        "type": "select",
                        "required": True,
                        "label_ar": "القسم المختص",
                        "label_en": "Department",
                        "options": [
                            {"value": "الاستعلامات العامة", "label_ar": "الاستعلامات العامة", "label_en": "General Inquiries"},
                            {"value": "دائرة العضوية والتسجيل", "label_ar": "العضوية والتسجيل", "label_en": "Membership & Registration"},
                            {"value": "الدائرة المالية", "label_ar": "الدائرة المالية", "label_en": "Financial Dept"},
                            {"value": "صندوق التقاعد", "label_ar": "صندوق التقاعد", "label_en": "Pension Fund"},
                            {"value": "التأمين الصحي", "label_ar": "التأمين الصحي", "label_en": "Health Insurance"},
                            {"value": "دائرة المكاتب الهندسية", "label_ar": "المكاتب الهندسية", "label_en": "Engineering Offices"},
                        ],
                    },
                    {"name": "title", "type": "text", "required": True, "label_ar": "عنوان الطلب", "label_en": "Subject"},
                    {"name": "content", "type": "textarea", "required": True, "label_ar": "التفاصيل", "label_en": "Details"},
                ],
            },
        ],
    },
]


# ---------------------------------------------------------------------------
# Persistence Helpers
# ---------------------------------------------------------------------------
def _default_document() -> Dict[str, Any]:
    return {
        "version": 1,
        "settings": {},
        "localization": {},
        "workflows": [],
        "setup_state": {
            "completed": False,
            "completed_steps": [],
            "updated_at": None,
        },
    }


def _load_raw() -> Dict[str, Any]:
    global _CACHE, _CACHE_MTIME
    with _STORE_LOCK:
        path = DYNAMIC_CONFIG_PATH
        try:
            if path.exists():
                mtime = path.stat().st_mtime
                if _CACHE is not None and mtime == _CACHE_MTIME:
                    return _CACHE
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    data = _default_document()
                base = _default_document()
                base.update({k: v for k, v in data.items() if k in base})
                _CACHE = base
                _CACHE_MTIME = mtime
                return _CACHE
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load dynamic config from %s: %s", path, exc)
        _CACHE = _default_document()
        _CACHE_MTIME = -1.0
        return _CACHE


def _save_raw(data: Dict[str, Any]) -> None:
    global _CACHE, _CACHE_MTIME
    with _STORE_LOCK:
        path = DYNAMIC_CONFIG_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
        _CACHE = deepcopy(data)
        try:
            _CACHE_MTIME = path.stat().st_mtime
        except OSError:
            _CACHE_MTIME = time.time()


def invalidate_cache() -> None:
    global _CACHE, _CACHE_MTIME
    with _STORE_LOCK:
        _CACHE = None
        _CACHE_MTIME = -1.0


def _coerce_value(key: str, value: Any) -> Any:
    meta = CONFIG_SCHEMA.get(key)
    if not meta:
        raise ValueError(f"Unknown configuration key: {key}")
    t_name = meta["type"]
    if t_name == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        s = str(value).strip().lower()
        if s in ("true", "1", "yes", "on"):
            return True
        if s in ("false", "0", "no", "off"):
            return False
        raise ValueError(f"Invalid boolean for {key}: {value!r}")
    if t_name == "integer":
        return int(value)
    if t_name == "float":
        return float(value)
    # string
    val = "" if value is None else str(value).strip()
    if key in ("jea_backend_url", "jea_api_base_url", "llm_base_url", "dev_api_public_url"):
        val = val.rstrip("/")
    return val


# ---------------------------------------------------------------------------
# Public Settings API
# ---------------------------------------------------------------------------
def get_setting(key: str, default: Any = None) -> Any:
    """Return active setting value: dynamic override if present, else static default."""
    raw = _load_raw()
    overrides = raw.get("settings", {})
    if key in overrides and overrides[key] is not None:
        return overrides[key]
    meta = CONFIG_SCHEMA.get(key)
    if meta and callable(meta.get("default_fn")):
        try:
            return meta["default_fn"]()
        except Exception:
            pass
    return default


def get_all_settings(mask_secrets: bool = True) -> Dict[str, Any]:
    """Return full structured settings, schema metadata, and setup state."""
    raw = _load_raw()
    overrides = raw.get("settings", {})
    sections: Dict[str, List[Dict[str, Any]]] = {}
    flat: Dict[str, Any] = {}

    for key, meta in CONFIG_SCHEMA.items():
        default_val = meta["default_fn"]()
        is_override = key in overrides and overrides[key] is not None
        effective_val = overrides[key] if is_override else default_val
        display_val = _mask_secret(effective_val) if (mask_secrets and meta.get("secret")) else effective_val
        display_default = _mask_secret(default_val) if (mask_secrets and meta.get("secret")) else default_val

        flat[key] = display_val
        sec = meta["section"]
        sections.setdefault(sec, []).append({
            "key": key,
            "section": sec,
            "type": meta["type"],
            "secret": bool(meta.get("secret")),
            "label_ar": meta["label_ar"],
            "label_en": meta["label_en"],
            "description_ar": meta["description_ar"],
            "description_en": meta["description_en"],
            "value": display_val,
            "default": display_default,
            "source": "override" if is_override else "default",
            "configured": bool(effective_val) if meta.get("secret") else True,
        })

    return {
        "values": flat,
        "sections": sections,
        "setup_state": raw.get("setup_state", _default_document()["setup_state"]),
        "override_count": len(overrides),
    }


def update_settings(
    updates: Dict[str, Any],
    mark_step_completed: Optional[str] = None,
    setup_completed: Optional[bool] = None,
) -> Dict[str, Any]:
    """Validate and persist partial settings updates."""
    if not isinstance(updates, dict):
        raise ValueError("updates must be a JSON object")

    with _STORE_LOCK:
        raw = deepcopy(_load_raw())
        settings = raw.setdefault("settings", {})
        applied: List[str] = []

        for key, val in updates.items():
            if key not in CONFIG_SCHEMA:
                raise ValueError(f"Unsupported config key: {key}")
            meta = CONFIG_SCHEMA[key]
            # If client echoed back a masked secret placeholder, skip overwriting the real secret
            if meta.get("secret") and _is_masked_placeholder(val):
                continue
            settings[key] = _coerce_value(key, val)
            applied.append(key)

        setup_state = raw.setdefault("setup_state", _default_document()["setup_state"])
        if mark_step_completed:
            steps = setup_state.setdefault("completed_steps", [])
            if mark_step_completed not in steps:
                steps.append(mark_step_completed)
        if setup_completed is not None:
            setup_state["completed"] = bool(setup_completed)
        setup_state["updated_at"] = datetime.now(timezone.utc).isoformat()

        _save_raw(raw)

        # Propagate relevant runtime changes to module-level attributes where safe
        _sync_runtime_globals(settings)

        # Rebuild LLM client if any LLM-affecting config changed
        _llm_keys = {"llm_base_url", "llm_api_key", "llm_model", "llm_fast_model",
                     "llm_timeout_sec", "llm_max_tokens", "llm_provider"}
        if any(k in updates for k in _llm_keys):
            try:
                from src.llm.client import reset_llm_client
                reset_llm_client()
            except Exception:
                pass

        # Update live cron task intervals without restart
        _cron_interval_map = {
            "cron_index_sync_interval_sec": "sync_indexes",
            "cron_cache_cleanup_interval_sec": "cleanup_cache",
            "cron_health_check_interval_sec": "check_health",
            "cron_ticket_sync_interval_sec": "sync_tickets",
            "cron_external_sync_interval_sec": "sync_external_data",
        }
        _cron_changed = {k: v for k, v in updates.items() if k in _cron_interval_map}
        if _cron_changed:
            try:
                from src.core.cronjob import get_cron_scheduler
                sched = get_cron_scheduler()
                for cfg_key, task_name in _cron_interval_map.items():
                    if cfg_key in _cron_changed and task_name in sched.tasks:
                        sched.tasks[task_name].interval_sec = int(_cron_changed[cfg_key])
            except Exception:
                pass

    return {"applied": applied, "settings": get_all_settings(mask_secrets=True)}


def _sync_runtime_globals(settings: Dict[str, Any]) -> None:
    """Keep static_config attributes aligned for modules that import them directly."""
    attr_map = {
        "jea_backend_url": "JEA_BACKEND_URL",
        "internal_bypass_token": "INTERNAL_BYPASS_TOKEN",
        "jea_api_base_url": "JEA_API_BASE_URL",
        "jea_api_token": "JEA_API_TOKEN",
        "jea_client_security": "JEA_CLIENT_SECURITY",
        "jea_portal_url": "JEA_PORTAL_URL",
        "jea_general_phone": "JEA_GENERAL_PHONE",
        "jea_offices_ext": "JEA_OFFICES_EXT",
        "jea_health_ext": "JEA_HEALTH_EXT",
        "jea_retirement_ext": "JEA_RETIREMENT_EXT",
        "jea_subscribers_ext": "JEA_SUBSCRIBERS_EXT",
        "ticketing_enabled": "TICKETING_ENABLED",
        "ticketing_timeout_sec": "TICKETING_TIMEOUT_SEC",
        "personal_data_require_auth": "PERSONAL_DATA_REQUIRE_AUTH",
        "enable_answer_review": "ENABLE_ANSWER_REVIEW",
        "retrieval_top_k": "RETRIEVAL_TOP_K",
        "rerank_top_k": "RERANK_TOP_K",
        "cross_encoder_min_score": "CROSS_ENCODER_MIN_SCORE",
        "flow_examples_k": "FLOW_EXAMPLES_K",
        "max_context_chars": "MAX_CONTEXT_CHARS",
        "cache_similarity_threshold": "CACHE_SIMILARITY_THRESHOLD",
        "enable_moderation_alerts": "ENABLE_MODERATION_ALERTS",
        "cron_enabled": "CRON_ENABLED",
        "llm_model": "LLM_MODEL",
        "llm_fast_model": "LLM_FAST_MODEL",
        "llm_timeout_sec": "LLM_TIMEOUT_SEC",
        "llm_max_tokens": "LLM_MAX_TOKENS",
        "llm_base_url": "LLM_BASE_URL",
    }
    for key, attr in attr_map.items():
        if key in settings and hasattr(static_config, attr):
            setattr(static_config, attr, settings[key])


def reset_settings(keys: Optional[List[str]] = None, section: Optional[str] = None) -> Dict[str, Any]:
    """Reset specific keys, an entire section, or all overrides back to defaults."""
    with _STORE_LOCK:
        raw = deepcopy(_load_raw())
        settings = raw.setdefault("settings", {})
        if keys:
            for k in keys:
                settings.pop(k, None)
        elif section:
            to_remove = [k for k, m in CONFIG_SCHEMA.items() if m["section"] == section]
            for k in to_remove:
                settings.pop(k, None)
        else:
            raw["settings"] = {}
        raw.setdefault("setup_state", {})["updated_at"] = datetime.now(timezone.utc).isoformat()
        _save_raw(raw)
    return get_all_settings(mask_secrets=True)


# ---------------------------------------------------------------------------
# Dynamic Localization Overrides
# ---------------------------------------------------------------------------
def get_localization_override(key: str, lang_code: str) -> Optional[str]:
    """Fast lookup used by localization.t()."""
    raw = _load_raw()
    loc = raw.get("localization", {})
    entry = loc.get(key)
    if isinstance(entry, dict):
        val = entry.get(lang_code)
        if isinstance(val, str) and val.strip():
            return val
    return None


def get_all_localization() -> Dict[str, Any]:
    from src.core.localization import MESSAGES

    raw = _load_raw()
    overrides = raw.get("localization", {})
    all_keys = sorted(set(MESSAGES.keys()) | set(overrides.keys()))
    items: List[Dict[str, Any]] = []
    for k in all_keys:
        base = MESSAGES.get(k, {})
        ov = overrides.get(k, {}) if isinstance(overrides.get(k), dict) else {}
        items.append({
            "key": k,
            "ar": ov.get("ar") or base.get("ar", ""),
            "en": ov.get("en") or base.get("en", ""),
            "default_ar": base.get("ar", ""),
            "default_en": base.get("en", ""),
            "overridden": bool(ov),
        })
    return {"items": items, "override_count": len(overrides)}


def update_localization(updates: Dict[str, Dict[str, str]]) -> Dict[str, Any]:
    with _STORE_LOCK:
        raw = deepcopy(_load_raw())
        loc = raw.setdefault("localization", {})
        for key, langs in updates.items():
            clean_key = str(key).strip()
            if not clean_key or not isinstance(langs, dict):
                continue
            entry = loc.setdefault(clean_key, {})
            for lang_code in ("ar", "en"):
                if lang_code in langs and langs[lang_code] is not None:
                    entry[lang_code] = str(langs[lang_code])
        _save_raw(raw)
    return get_all_localization()


def delete_localization_override(key: str) -> Dict[str, Any]:
    with _STORE_LOCK:
        raw = deepcopy(_load_raw())
        raw.setdefault("localization", {}).pop(key, None)
        _save_raw(raw)
    return get_all_localization()


# ---------------------------------------------------------------------------
# Guided Multi-Step Workflows & Interactive Sessions
# ---------------------------------------------------------------------------
def list_workflows() -> List[Dict[str, Any]]:
    raw = _load_raw()
    custom = raw.get("workflows", [])
    by_id: Dict[str, Dict[str, Any]] = {}
    for wf in DEFAULT_WORKFLOWS:
        item = deepcopy(wf)
        item["source"] = "builtin"
        by_id[item["id"]] = item
    for wf in custom:
        if isinstance(wf, dict) and wf.get("id"):
            item = deepcopy(wf)
            item["source"] = "custom"
            by_id[item["id"]] = item
    return list(by_id.values())


def get_workflow(workflow_id: str) -> Optional[Dict[str, Any]]:
    return next((w for w in list_workflows() if w["id"] == workflow_id), None)


def upsert_workflow(workflow: Dict[str, Any]) -> Dict[str, Any]:
    wf_id = str(workflow.get("id") or "").strip()
    if not wf_id:
        raise ValueError("workflow.id is required")
    if not isinstance(workflow.get("steps"), list) or not workflow["steps"]:
        raise ValueError("workflow.steps must be a non-empty list")

    with _STORE_LOCK:
        raw = deepcopy(_load_raw())
        custom: List[Dict[str, Any]] = [
            w for w in raw.get("workflows", []) if isinstance(w, dict) and w.get("id") != wf_id
        ]
        cleaned = deepcopy(workflow)
        cleaned["id"] = wf_id
        custom.append(cleaned)
        raw["workflows"] = custom
        _save_raw(raw)
    return get_workflow(wf_id) or cleaned


def delete_workflow(workflow_id: str) -> bool:
    with _STORE_LOCK:
        raw = deepcopy(_load_raw())
        before = len(raw.get("workflows", []))
        raw["workflows"] = [
            w for w in raw.get("workflows", []) if isinstance(w, dict) and w.get("id") != workflow_id
        ]
        if len(raw["workflows"]) == before:
            return False
        _save_raw(raw)
        return True


class WizardSessionStore:
    """In-memory TTL store for interactive multi-step user wizard sessions."""

    def __init__(self, ttl_sec: int = 3600):
        self.ttl_sec = ttl_sec
        self._sessions: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def _prune(self) -> None:
        now = time.time()
        expired = [sid for sid, s in self._sessions.items() if now - s["updated_at"] > self.ttl_sec]
        for sid in expired:
            self._sessions.pop(sid, None)

    def start(self, workflow_id: str, lang: str = "ar", user_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        wf = get_workflow(workflow_id)
        if not wf:
            raise KeyError(f"Workflow '{workflow_id}' not found")
        sid = f"wiz_{uuid.uuid4().hex[:12]}"
        now = time.time()
        session = {
            "session_id": sid,
            "workflow_id": workflow_id,
            "lang": "en" if str(lang).lower().startswith("en") else "ar",
            "step_index": 0,
            "total_steps": len(wf["steps"]),
            "answers": {},
            "user_context": user_context or {},
            "completed": False,
            "result": None,
            "created_at": now,
            "updated_at": now,
        }
        with self._lock:
            self._prune()
            self._sessions[sid] = session
        return self._format_state(session, wf)

    def get(self, session_id: str) -> Dict[str, Any]:
        with self._lock:
            self._prune()
            session = self._sessions.get(session_id)
            if not session:
                raise KeyError("Wizard session not found or expired")
            wf = get_workflow(session["workflow_id"])
            if not wf:
                raise KeyError("Associated workflow no longer exists")
            return self._format_state(session, wf)

    def submit_step(self, session_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self._prune()
            session = self._sessions.get(session_id)
            if not session:
                raise KeyError("Wizard session not found or expired")
            wf = get_workflow(session["workflow_id"])
            if not wf:
                raise KeyError("Associated workflow no longer exists")
            if session["completed"]:
                return self._format_state(session, wf)

            idx = session["step_index"]
            step = wf["steps"][idx]
            for field in step.get("fields", []):
                fname = field["name"]
                val = data.get(fname)
                if field.get("required") and (val is None or str(val).strip() == ""):
                    raise ValueError(f"Missing required field: {fname}")
                if val is not None:
                    session["answers"][fname] = val

            session["updated_at"] = time.time()
            if idx + 1 >= len(wf["steps"]):
                session["completed"] = True
                session["step_index"] = len(wf["steps"])
            else:
                session["step_index"] = idx + 1

            return self._format_state(session, wf)

    def set_result(self, session_id: str, result: Any) -> None:
        with self._lock:
            if session_id in self._sessions:
                self._sessions[session_id]["result"] = result
                self._sessions[session_id]["updated_at"] = time.time()

    @staticmethod
    def _format_state(session: Dict[str, Any], wf: Dict[str, Any]) -> Dict[str, Any]:
        idx = session["step_index"]
        steps = wf.get("steps", [])
        current_step = steps[idx] if (not session["completed"] and idx < len(steps)) else None
        return {
            "session_id": session["session_id"],
            "workflow_id": session["workflow_id"],
            "workflow_title_ar": wf.get("title_ar", ""),
            "workflow_title_en": wf.get("title_en", ""),
            "lang": session["lang"],
            "step_index": idx,
            "total_steps": len(steps),
            "completed": session["completed"],
            "current_step": current_step,
            "answers": deepcopy(session["answers"]),
            "completion_action": wf.get("completion_action"),
            "completion_query_template": wf.get("completion_query_template"),
            "result": session.get("result"),
        }


wizard_sessions = WizardSessionStore()
