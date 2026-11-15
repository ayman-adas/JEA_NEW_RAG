"""Tiny rule-based detectors for messages that need no knowledge-base search.

Greetings, thanks and goodbyes get a short reply (no retrieval, no ticket).
A request such as "open a ticket" or a plain "yes" after the bot offered a
ticket is recognised here too. Everything is word-list matching on the shared
normalizer, so it is predictable and easy to extend.
"""

import re
from typing import Optional

from src.normalization import normalize_arabic, tokenize

_GREETING = {
    "مرحبا", "مرحبتين", "اهلا", "اهلين", "هلا", "هلو", "السلام", "سلام", "عليكم",
    "ورحمه", "الله", "وبركاته", "صباح", "مساء", "الخير", "النور", "وعليكم",
    "hi", "hello", "hey", "good", "morning", "evening", "afternoon", "there", "salam",
}
_THANKS = {
    "شكرا", "مشكور", "مشكوره", "يعطيك", "العافيه", "يسلمو", "يسلموا", "ممنون",
    "thanks", "thank", "you", "thx", "much", "very",
}
_BYE = {"مع", "السلامه", "وداعا", "باي", "bye", "goodbye", "see", "later"}
_ALL = _GREETING | _THANKS | _BYE

_THANKS_SPECIFIC = {"شكرا", "مشكور", "مشكوره", "يعطيك", "العافيه", "يسلمو", "يسلموا", "ممنون", "thanks", "thank", "thx"}
_BYE_SPECIFIC = {"السلامه", "وداعا", "باي", "bye", "goodbye"}

_AFFIRM = {
    "نعم", "ايوه", "ايوا", "اي", "اه", "تمام", "اوكي", "اوك", "موافق", "طيب", "يلا",
    "افتح", "افتحها", "افتحلي", "انشئ", "انشئها", "انشئلي", "تفضل", "بليز",
    "yes", "yeah", "yep", "ok", "okay", "sure", "please", "do", "it", "go", "ahead", "create",
}

_TICKET_REQUEST_RE = re.compile(
    r"(?:افتح|فتح|انشئ|انشاء|إنشاء|بدي|ابي|اريد|ارفع|قدم|اقدم|سجل)\s+(?:لي\s+|لي)?(?:تذكره|تذكرة|شكوي|شكوى|طلب دعم)"
    r"|(?:حولني|حول|احول|تحويل)\s*(?:لي\s+|لي)?\s*(?:على|إلى|الى|لـ|ل)?\s*(?:موظف|القسم|قسم|التسجيل|القبول|التقاعد|التأمين|تكت|تذكرة|دعم)"
    r"|(?:بدي|اريد|ابي|حاب)\s+(?:احكي|اتكلم|اتواصل)\s+مع\s+موظف"
    r"|(?:open|create|raise|submit|file|log|transfer|escalate|connect)\s+(?:a\s+|me\s+to\s+|to\s+)?(?:support\s+)?(?:ticket|complaint|staff|agent|department)",
    re.IGNORECASE,
)

_DEPARTMENT_KEYWORDS = (
    ("قسم القبول والتسجيل", ("قبول", "تسجيل", "انتساب", "عضو جديد", "تجسير", "معادله", "معادلة", "شهاده جامعيه")),
    ("صندوق التقاعد", ("تقاعد", "شريحه تقاعديه", "راتب تقاعدي", "اعتلال", "ورثه")),
    ("صندوق التأمين الصحي", ("تأمين", "تامين", "شبكه طبيه", "مستشفي", "مستشفى", "صيدليه", "ولاده", "معالجه")),
    ("دائرة الشؤون النقابية", ("شؤون نقابيه", "شؤون نقابية", "هويه نقابيه", "بدل فاقد", "مزاوله", "تعديل اسم", "تغيير اسم", "تصديق شهاده")),
    ("الدائرة المالية", ("ماليه", "مالية", "اشتراك سنوي", "دفع موحد", "استرداد", "رسوم")),
    ("الدائرة العقارية والتمويل", ("عقاري", "عقاريه", "تمويل", "قرض", "مرابحه", "اراضي", "شقق", "مواد بناء")),
    ("وحدة الشكاوى", ("شكوي", "شكوى", "شكاوي", "سلوك مهني", "نزاع", "خلاف")),
    ("الدعم الفني", ("دعم فني", "تطبيق", "الكتروني", "بوابه", "حسابي", "كلمه سر")),
)


def detect_target_department(text: str) -> Optional[str]:
    """Identify the specific syndicate department/section from text or escalation intent."""
    if not text:
        return None
    norm = normalize_arabic(text)
    for dept_name, keywords in _DEPARTMENT_KEYWORDS:
        if any(k in norm for k in keywords):
            return dept_name
    return None

MAX_SMALLTALK_WORDS = 5


def classify_smalltalk(text: str) -> Optional[str]:
    """Return ``greeting`` / ``thanks`` / ``bye`` for pure small talk, else None."""
    tokens = tokenize(text or "")
    if not tokens or len(tokens) > MAX_SMALLTALK_WORDS:
        return None
    if not all(tok in _ALL for tok in tokens):
        return None
    if any(tok in _THANKS_SPECIFIC for tok in tokens):
        return "thanks"
    if any(tok in _BYE_SPECIFIC for tok in tokens):
        return "bye"
    return "greeting"


def is_ticket_request(text: str) -> bool:
    """True for an explicit request to open a support ticket / file a complaint."""
    return bool(_TICKET_REQUEST_RE.search(normalize_arabic(text or "")))


def is_affirmation(text: str) -> bool:
    """True for a short 'yes' style reply."""
    tokens = tokenize(text or "")
    return bool(tokens) and len(tokens) <= 4 and all(tok in _AFFIRM for tok in tokens)
