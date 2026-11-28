"""
Comprehensive Localization (i18n) Engine for JEA Eng-Guild Chatbot.

Supports Arabic ('ar', default) and English ('en') with automatic language
detection, HTTP Accept-Language header parsing, and localized message catalogs
aligned with JEA Backend (nestjs-i18n).
"""

import re
from typing import Any, Dict, List, Optional

# Supported language codes
SUPPORTED_LANGUAGES = ("ar", "en")
DEFAULT_LANGUAGE = "ar"

_ARABIC_CHAR_PATTERN = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_LATIN_CHAR_PATTERN = re.compile(r"[a-zA-Z]")

MESSAGES: Dict[str, Dict[str, str]] = {
    "ABSTAIN_MESSAGE": {
        "ar": (
            "لم أتمكن من العثور على معلومات دقيقة بخصوص هذا الاستفسار في موارد النقابة. "
            "يمكنك التواصل مع النقابة مباشرة على بوابة نقابة المهندسين (jea.org.jo) لمزيد من التفاصيل."
        ),
        "en": (
            "I couldn't find that information in the guild resources. "
            "You can contact the Jordan Engineers Association directly via the official portal (jea.org.jo) for assistance."
        ),
    },
    "TICKET_OFFER": {
        "ar": "هل تريد إنشاء تذكرة دعم ليتابع معك موظف مختص؟ أجب بـ «نعم» وسأنشئها.",
        "en": "Would you like me to create a support ticket so a staff member can follow up? Reply \"yes\" and I will create it.",
    },
    "OFFTOPIC_MESSAGE": {
        "ar": "أنا مساعد مخصص لخدمات نقابة المهندسين الأردنيين وأنظمتها وإجراءاتها، ولا أستطيع المساعدة في هذا الموضوع. اسألني عن الانتساب أو الرسوم أو التقاعد أو التأمين الصحي أو المنافع.",
        "en": "I'm an assistant for the Jordan Engineers Association's services, regulations and procedures, so I can't help with that topic. Ask me about membership, fees, retirement, health insurance or benefits.",
    },
    "UNVERIFIED_MESSAGE": {
        "ar": "لم أتمكن من تأكيد هذه المعلومة من مصادر النقابة بشكل موثوق، ولذلك لن أذكر أرقاماً غير مؤكدة. يرجى مراجعة بوابة النقابة (jea.org.jo) أو التواصل مع موظف مختص.",
        "en": "I couldn't confirm this information reliably from the guild sources, so I won't state unverified figures. Please check the official portal (jea.org.jo) or contact a staff member.",
    },
    "SMALLTALK_GREETING": {
        "ar": "أهلاً بك. كيف أقدر أساعدك في استفساراتك عن نقابة المهندسين؟",
        "en": "Hello. How can I help with your Jordan Engineers Association inquiry?",
    },
    "SMALLTALK_THANKS": {
        "ar": "على الرحب والسعة.",
        "en": "You're welcome.",
    },
    "SMALLTALK_BYE": {
        "ar": "مع السلامة.",
        "en": "Goodbye.",
    },
    "TICKET_CREATED_REPLY": {
        "ar": "تم إنشاء تذكرة دعم برقم مرجعي #{ticket_id}. سيتابع معك موظف مختص من النقابة.",
        "en": "A support ticket has been opened with reference #{ticket_id}. A staff member will follow up with you.",
    },
    "TRANSFER_CREATED": {
        "ar": "حوّلت طلبك إلى {department} برقم مرجعي #{ticket_id}، وأرسلت معه ملخص حالتك حتى لا تضطر لإعادة الشرح. سيتواصل معك الموظف المختص.",
        "en": "I've passed your request to {department} with reference #{ticket_id}, including a summary so you won't need to explain again. A staff member will contact you.",
    },
    "TRANSFER_OFFER": {
        "ar": "هل تريد أن أحوّل سؤالك إلى {department} ليتابعه موظف مختص؟",
        "en": "Would you like me to pass your question to {department} so a staff member can follow up?",
    },
    "TRANSFER_DECLINED": {
        "ar": "حسناً، لن أقوم بتحويل الطلب. يمكنك سؤالي في أي وقت إذا احتجت أي معلومة أخرى عن خدمات النقابة.",
        "en": "Alright, I won't pass it on. Ask me anytime if you need other information about the Association's services.",
    },
    "TICKET_FAILED": {
        "ar": "تعذر إنشاء التذكرة الآن. يرجى المحاولة لاحقاً أو التواصل مع النقابة عبر البوابة (jea.org.jo).",
        "en": "I couldn't create the ticket right now. Please try again later or contact the Association via the portal (jea.org.jo).",
    },
    "TICKET_NOTHING_TO_ESCALATE": {
        "ar": "اكتب لي استفسارك أولاً وسأنشئ لك تذكرة دعم إذا لم أجد له جواباً.",
        "en": "Tell me your question first and I will create a support ticket if I can't find an answer.",
    },
    "DETERMINISTIC_MESSAGE": {
        "ar": "يرجى زيارة بوابة نقابة المهندسين (jea.org.jo) للحصول على التفاصيل والخدمات الرسمية.",
        "en": "Please visit the Jordan Engineers Association portal (jea.org.jo) for official details and services.",
    },
    "BLOCKED_RESPONSE": {
        "ar": (
            "عذراً، لا يمكنني الإجابة على هذا السؤال.\n\n"
            "يرجى الالتزام بأخلاقيات الحوار وتوجيه أسئلة نقابية لائقة."
        ),
        "en": (
            "Sorry, I cannot process this request.\n\n"
            "Please adhere to ethical dialogue standards and submit appropriate inquiries."
        ),
    },
    "TICKET_ESCALATED_SUFFIX": {
        "ar": "\n\nتم فتح تذكرة دعم فني لمتابعة استفسارك مع موظف النقابة المختص برقم مرجعي #{ticket_id}.",
        "en": "\n\nA support ticket has been created to follow up on your request with the syndicate staff. Reference ID: #{ticket_id}.",
    },
    "TICKET_TITLE": {
        "ar": "استفسار نقابي - {user_name}",
        "en": "Guild Inquiry - {user_name}",
    },
    "TICKET_CONTENT": {
        "ar": "استفسار المستفيد: {query}\n\nسياق الروبوت: لم يتم العثور على معلومات مؤكدة في قاعدة المعرفة.",
        "en": "User inquiry: {query}\n\nBot context: No verified information found in the knowledge base.",
    },
    "TICKET_CREATED_SUCCESS": {
        "ar": "تم إنشاء تذكرة الدعم الفني بنجاح برقم مرجعي #{ticket_id}",
        "en": "Support ticket created successfully with reference ID #{ticket_id}",
    },
    "TICKET_RECORDED_LOCAL": {
        "ar": "تم تسجيل تذكرة الدعم الفني محلياً برقم مرجعي #{ticket_id}",
        "en": "Support ticket recorded locally with reference ID #{ticket_id}",
    },
    "TICKET_DISABLED": {
        "ar": "نظام التذاكر غير مفعل حالياً.",
        "en": "Ticketing system is currently disabled.",
    },
    "GENERATION_ERROR": {
        "ar": "تعذر توليد الإجابة حالياً. حاول مرة ثانية بعد قليل.",
        "en": "Unable to generate an answer at this moment. Please try again shortly.",
    },
    "QUERY_EMPTY": {
        "ar": "نص السؤال لا يمكن أن يكون فارغاً.",
        "en": "Query string cannot be empty.",
    },
    "VOICE_GREETING": {
        "ar": "أهلاً، معك أحمد من نقابة المهندسين الأردنيين. كيف بقدر أساعدك اليوم؟",
        "en": "Hello, I am Ahmad from the Jordan Engineers Association. How may I help you today?",
    },
    "SOURCE_DEFAULT_TITLE": {
        "ar": "وثيقة نقابية",
        "en": "Guild Document",
    },
    "SERVICE_ACTIVE": {
        "ar": "خدمة المساعد الذكي تعمل بصورة طبيعية",
        "en": "Smart Assistant service is running normally",
    },
}


def parse_accept_language(header: Optional[str]) -> Optional[str]:
    """Extracts preferred language from HTTP Accept-Language header."""
    if not header:
        return None
    # e.g. "en-US,en;q=0.9,ar;q=0.8"
    for part in header.split(","):
        tag = part.split(";")[0].strip().lower()
        if tag.startswith("ar"):
            return "ar"
        if tag.startswith("en"):
            return "en"
    return None


SYSTEM_BUTTON_PAYLOADS = {
    "confirm_escalation_yes",
    "confirm_escalation_no",
    "ticket_confirm_yes",
    "ticket_confirm_no",
    "escalate_yes",
    "escalate_no",
    "cancel",
    "decline",
}


def detect_text_language(text: Optional[str]) -> str:
    """Fast Unicode-based language detector (Arabic vs English)."""
    if not text or not text.strip():
        return DEFAULT_LANGUAGE

    clean = text.strip().lower()
    if clean in SYSTEM_BUTTON_PAYLOADS or clean.startswith(
        ("confirm_escalation_", "ticket_confirm_", "escalate_", "kb_action_")
    ):
        return DEFAULT_LANGUAGE

    ar_matches = len(_ARABIC_CHAR_PATTERN.findall(text))
    en_matches = len(_LATIN_CHAR_PATTERN.findall(text))

    if en_matches > 0 and ar_matches == 0:
        return "en"
    if ar_matches > 0:
        return "ar"
    return DEFAULT_LANGUAGE


def resolve_language(
    lang_hint: Optional[str] = None,
    text: Optional[str] = None,
    accept_language: Optional[str] = None,
    history: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Resolves effective language ('ar' or 'en') considering hint, text, history, and header."""
    # 1. Direct explicit hint
    if lang_hint and isinstance(lang_hint, str):
        clean = lang_hint.strip().lower()
        if clean.startswith("en"):
            return "en"
        if clean.startswith("ar"):
            return "ar"

    # 2. Text-based detection if text is provided
    if text and isinstance(text, str) and text.strip():
        clean = text.strip().lower()
        # If text is an action payload or button reply, look to history or default to Arabic
        short_acknowledgments = {"ok", "yes", "no", "sure", "cancel", "decline", "thanks", "thx"}
        if (
            clean in SYSTEM_BUTTON_PAYLOADS
            or clean in short_acknowledgments
            or clean.startswith(("confirm_escalation_", "ticket_confirm_", "escalate_", "kb_action_"))
        ):
            if history:
                for h in reversed(history):
                    c = str(h.get("content", "")) if isinstance(h, dict) else ""
                    if _ARABIC_CHAR_PATTERN.search(c):
                        return "ar"
                    if len(_LATIN_CHAR_PATTERN.findall(c)) > 3 and not _ARABIC_CHAR_PATTERN.search(c):
                        return "en"
            return DEFAULT_LANGUAGE

        detected = detect_text_language(text)
        # If text is clearly English, respect the caller's text
        if detected == "en":
            return "en"
        if detected == "ar":
            return "ar"

    # 3. History-based detection if conversation was ongoing
    if history:
        for h in reversed(history):
            c = str(h.get("content", "")) if isinstance(h, dict) else ""
            if _ARABIC_CHAR_PATTERN.search(c):
                return "ar"
            if len(_LATIN_CHAR_PATTERN.findall(c)) > 3 and not _ARABIC_CHAR_PATTERN.search(c):
                return "en"

    # 4. HTTP Accept-Language header
    if accept_language:
        from_header = parse_accept_language(accept_language)
        if from_header:
            return from_header

    return DEFAULT_LANGUAGE


def t(key: str, lang: str = "ar", **kwargs: Any) -> str:
    """Translates a message key into the requested language with keyword formatting."""
    lang_code = "en" if str(lang).lower().startswith("en") else "ar"
    template: Optional[str] = None
    try:
        from src.core.dynamic_config import get_localization_override
        template = get_localization_override(key, lang_code)
    except Exception:
        template = None
    if not template:
        catalog = MESSAGES.get(key, {})
        template = catalog.get(lang_code) or catalog.get("ar") or key
    if kwargs:
        if "ticket_id" in kwargs and kwargs["ticket_id"] is not None:
            kwargs["ticket_id"] = str(kwargs["ticket_id"]).lstrip("#")
        try:
            return template.format(**kwargs)
        except Exception:
            return template
    return template

