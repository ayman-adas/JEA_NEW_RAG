"""Formatting and presentation utilities for the guild assistant.

Applies post-processing after answer composition and verification to ensure
clean, consistent, WhatsApp-optimized presentation (bullet points, bold highlights,
proper list numbering, spacing, and outbound data sanitization).
"""

from __future__ import annotations

import re

# ─── Security / DLP sanitization patterns ─────────────────────────────────
_IBAN_PATTERN = re.compile(r"\b[A-Za-z]{2}\d{2}[A-Za-z0-9]{11,30}\b")
_IBAN_PAREN = re.compile(r"\s*\(\s*(?:IBAN|iban|آيبان|ايبان)\s*\)", re.IGNORECASE)
_IBAN_WORD = re.compile(r"\bIBAN(?:\s+(?:number|code|account))?\b", re.IGNORECASE)
_IBAN_WORD_AR = re.compile(r"(?:رقم\s+)?(?:آيبان|ايبان)")

# ─── Formatting patterns ──────────────────────────────────────────────────
_HEADER_RE = re.compile(r"^\s*#{1,6}\s*(.+?)\s*#*\s*$", re.MULTILINE)
_DOUBLE_BOLD_RE = re.compile(r"\*{2,3}([^\*\n]+?)\*{2,3}")
_DASH_BULLET_RE = re.compile(r"^\s*[-+]\s+", re.MULTILINE)
_ASTERISK_BULLET_RE = re.compile(r"^\s*\*\s+", re.MULTILINE)
_ORPHAN_ASTERISK_BULLET_RE = re.compile(r"^\s*\*(?!\*|\s)([^*]+)$", re.MULTILINE)
_NUMBERED_LIST_RE = re.compile(r"^\s*(\d+)[\.\-\)]\s+", re.MULTILINE)
_SPACES_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([.,،!؟?])")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def sanitize_sensitive_data(text: str, lang: str = "ar") -> str:
    """Mask or replace IBAN patterns / words so outbound security/DLP filters do not trigger."""
    if not text:
        return text
    is_ar = (lang != "en")
    rep = "رقم الحساب البنكي" if is_ar else "bank account number"

    # Remove parenthetical like "(IBAN)" so "رقم حساب بنكي (IBAN)" -> "رقم حساب بنكي"
    text = _IBAN_PAREN.sub("", text)
    # Replace raw IBAN numbers
    text = _IBAN_PATTERN.sub(rep, text)
    # Replace remaining keyword instances
    text = _IBAN_WORD_AR.sub("رقم الحساب البنكي", text)
    text = _IBAN_WORD.sub(rep, text)
    return text


def format_assistant_reply(text: str, lang: str = "ar") -> str:
    """Post-process and format final assistant reply for messaging channels (WhatsApp / Web).

    - Converts markdown headers (#, ##, ###) to WhatsApp bold (*Header*).
    - Converts double asterisks (**bold**) to single asterisks (*bold*).
    - Standardizes bullet points to clean Unicode bullets (• ).
    - Standardizes numbered lists to clean numbers (1. , 2. ).
    - Cleans dangling whitespace before punctuation.
    - Sanitizes sensitive payment tokens (IBAN / Bank accounts).
    - Normalizes consecutive blank lines.
    """
    if not text or not isinstance(text, str):
        return ""

    # 1. First sanitize any sensitive data (IBAN / account formats)
    formatted = sanitize_sensitive_data(text, lang=lang)

    # 2. Markdown headers (#, ##, ###) -> *Bold Title* for WhatsApp
    formatted = _HEADER_RE.sub(r"*\1*", formatted)

    # 3. Double/triple asterisks (**bold**) -> single asterisk (*bold*)
    formatted = _DOUBLE_BOLD_RE.sub(r"*\1*", formatted)

    # 4. Standardize bullet points:
    # - Hyphens and pluses at line start: '- item' / '+ item' -> '• item'
    formatted = _DASH_BULLET_RE.sub("• ", formatted)
    # - Asterisk with space at line start: '* item' -> '• item'
    formatted = _ASTERISK_BULLET_RE.sub("• ", formatted)
    # - Orphan asterisk with no closing asterisk on line: '*item' -> '• item'
    formatted = _ORPHAN_ASTERISK_BULLET_RE.sub(r"• \1", formatted)

    # 5. Standardize numbered lists: '1- item', '1) item', '1.item' -> '1. item'
    formatted = _NUMBERED_LIST_RE.sub(r"\1. ", formatted)

    # 6. Clean dangling spaces before punctuation (e.g. 'كلمة .' -> 'كلمة.')
    formatted = _SPACES_BEFORE_PUNCT_RE.sub(r"\1", formatted)

    # 7. Normalize consecutive line breaks (max 2 consecutive newlines)
    formatted = _MULTI_NEWLINE_RE.sub("\n\n", formatted)

    # 8. Normalize redundant hash symbols before ticket numbers (e.g. '##1070' -> '#1070')
    formatted = re.sub(r"#{2,}(\d+)", r"#\1", formatted)

    # 9. Strip inline citation tags from user chat text (e.g. '[المصدر 1]', '[المصدر S1-1]', '[S1-1]', '[source 2]')
    formatted = re.sub(
        r"\s*\[(?:(?:المصدر|source)\s*(?:S?\d+(?:-\d+)?(?:\s*[,،]\s*S?\d+(?:-\d+)?)*)|S\d+-\d+)\]",
        "",
        formatted,
        flags=re.IGNORECASE,
    )

    # 10. Strip trailing spaces per line and overall
    lines = [line.rstrip() for line in formatted.splitlines()]
    return "\n".join(lines).strip()


def split_whatsapp_message(text: str, max_chars: int = 4096) -> list[str]:
    """Split a long reply into WhatsApp-safe chunks without cutting mid-word.

    Prefers splitting on paragraph boundaries (\\n\\n), then line boundaries (\\n),
    then whitespace, and only hard-slices if a single unbroken token exceeds max_chars.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if max_chars <= 0 or len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    remaining = cleaned
    while len(remaining) > max_chars:
        window = remaining[:max_chars]
        split_at = -1
        for sep in ("\n\n", "\n", " "):
            idx = window.rfind(sep)
            if idx > max_chars // 3:
                split_at = idx
                break
        if split_at <= 0:
            # Fallback to any whitespace in the window before hard-slicing
            for sep in ("\n\n", "\n", " "):
                idx = window.rfind(sep)
                if idx > 0:
                    split_at = idx
                    break
        if split_at <= 0:
            split_at = max_chars
        part = remaining[:split_at].strip()
        if part:
            chunks.append(part)
        remaining = remaining[split_at:].strip()

    if remaining:
        chunks.append(remaining)
    return chunks
