"""Shared privacy scrubbing (GEN-08): never keep full card numbers, PINs or passwords.

Used at the engine entry (before the LLM, tickets, caches and logs ever see the text)
and again when persisting chat sessions.  Card numbers are matched only when they pass
the Luhn check, so invoice, transaction and membership numbers are left untouched.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_SECRET_VALUE_RE = re.compile(
    r"((?:الرقم\s+السري|كلمة\s+المرور|كلمه\s+المرور|الباسوورد|باسورد|password|pin|cvv)\s*[:=\-]?\s*)\S+",
    re.IGNORECASE,
)

WARNING_AR = "⚠️ لحمايتك، لا ترسل رقم بطاقتك أو رقمك السري في المحادثة. تم إخفاؤه ولن يُخزَّن."
WARNING_EN = "⚠️ For your safety, never share your card number or PIN in chat. It was masked and will not be stored."


def luhn_valid(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def scrub_sensitive(text: str) -> Tuple[str, bool]:
    """Return ``(clean_text, found)``; found is True when a card number or secret was masked."""
    if not text:
        return "", False
    found = False

    def _card(m: "re.Match[str]") -> str:
        nonlocal found
        digits = re.sub(r"\D", "", m.group(0))
        grouped = len(digits) in (15, 16) and bool(re.search(r"[ -]", m.group(0)))
        # Luhn-valid numbers, or 15/16 digits written in card-style groups (a mistyped card is still a card).
        if 13 <= len(digits) <= 19 and (luhn_valid(digits) or grouped):
            found = True
            return "[REDACTED_CARD]"
        return m.group(0)

    out = _CARD_CANDIDATE_RE.sub(_card, str(text))

    def _secret(m: "re.Match[str]") -> str:
        nonlocal found
        found = True
        return f"{m.group(1)}[REDACTED_SECRET]"

    out = _SECRET_VALUE_RE.sub(_secret, out)
    return out, found


def scrub_history(history: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], bool]:
    cleaned: List[Dict[str, Any]] = []
    any_found = False
    for h in history or []:
        if isinstance(h, dict) and h.get("content"):
            text, found = scrub_sensitive(str(h["content"]))
            any_found = any_found or found
            cleaned.append({**h, "content": text})
        else:
            cleaned.append(h)
    return cleaned, any_found
