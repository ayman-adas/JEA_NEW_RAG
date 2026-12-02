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
    "افتح", "افتحها", "افتحلي", "تفضل", "بليز",
    "yes", "yeah", "yep", "ok", "okay", "sure", "please", "do", "it", "go", "ahead",
}

_TICKET_REQUEST_RE = re.compile(
    r"(افتح|فتح|بدي|ابي|اريد|ارفع|قدم|اقدم|سجل)\s+(لي\s+|لي)?(تذكره|شكوي|شكوى|طلب دعم)"
    r"|(open|create|raise|submit|file|log)\s+(a\s+|me\s+a\s+)?(support\s+)?(ticket|complaint)",
    re.IGNORECASE,
)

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
