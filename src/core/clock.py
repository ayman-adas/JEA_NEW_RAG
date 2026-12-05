"""Single source of truth for the current date/time in Jordan (Asia/Amman).

Used by understanding, composer, verifier, complexity_router, and voice prompts
so every stage knows today's exact date consistently.
"""

from __future__ import annotations

import datetime as _dt
import re
from typing import Set

_AR_DAYS = (
    "الإثنين",
    "الثلاثاء",
    "الأربعاء",
    "الخميس",
    "الجمعة",
    "السبت",
    "الأحد",
)

_AR_MONTHS = (
    "",
    "كانون الثاني",
    "شباط",
    "آذار",
    "نيسان",
    "أيار",
    "حزيران",
    "تموز",
    "آب",
    "أيلول",
    "تشرين الأول",
    "تشرين الثاني",
    "كانون الأول",
)

_AMMAN_FALLBACK_TZ = _dt.timezone(_dt.timedelta(hours=3))


def jordan_now() -> _dt.datetime:
    """Return current timezone-aware datetime in Jordan (Asia/Amman)."""
    try:
        from zoneinfo import ZoneInfo

        return _dt.datetime.now(ZoneInfo("Asia/Amman"))
    except Exception:  # pragma: no cover - Windows without tzdata
        return _dt.datetime.now(_AMMAN_FALLBACK_TZ)


def jordan_today() -> _dt.date:
    """Return today's date in Jordan."""
    return jordan_now().date()


def format_today_context() -> str:
    """Human- and LLM-readable current date string for system prompts."""
    now = jordan_now()
    day_ar = _AR_DAYS[now.weekday()]
    month_ar = _AR_MONTHS[now.month]
    day_en = now.strftime("%A, %B %d, %Y")
    return f"{now.strftime('%Y-%m-%d')} ({day_ar} {now.day} {month_ar} {now.year} / {day_en}, Asia/Amman)"


def format_today_reply(lang: str = "ar") -> str:
    """Direct reply when a member explicitly asks for today's date."""
    now = jordan_now()
    if str(lang or "").lower().startswith("en"):
        return f"Today is *{now.strftime('%A, %B %d, %Y')}* (`{now.strftime('%Y-%m-%d')}`)."
    day_ar = _AR_DAYS[now.weekday()]
    month_ar = _AR_MONTHS[now.month]
    return f"تاريخ اليوم هو *{day_ar} {now.day} {month_ar} {now.year}* (`{now.strftime('%Y-%m-%d')}`)."


def strip_today_date_spans(text: str) -> str:
    """Remove explicit occurrences of today's date from verifier text so day/month numbers aren't misflagged."""
    if not text:
        return ""
    d = jordan_today()
    month_ar = _AR_MONTHS[d.month]
    month_en = d.strftime("%B")
    patterns = (
        rf"\b{d.year}[-/]{d.month:02d}[-/]{d.day:02d}\b",
        rf"\b{d.year}[-/]{d.month}[-/]{d.day}\b",
        rf"\b{d.day:02d}[-/]{d.month:02d}[-/]{d.year}\b",
        rf"\b{d.day}[-/]{d.month}[-/]{d.year}\b",
        rf"\b{d.day}\s+{re.escape(month_ar)}\s+{d.year}\b",
        rf"\b{re.escape(month_en)}\s+{d.day:02d},?\s+{d.year}\b",
        rf"\b{re.escape(month_en)}\s+{d.day},?\s+{d.year}\b",
    )
    out = text
    for pat in patterns:
        out = re.sub(pat, " ", out, flags=re.IGNORECASE)
    return out


def today_allowed_numbers() -> Set[str]:
    """Current year token allowed by verifier without opening day/month loopholes for arbitrary fees."""
    return {str(jordan_today().year)}
