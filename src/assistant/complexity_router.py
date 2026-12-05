"""Rule-based Complexity Router (Adaptive RAG Phase 1).

Classifies every incoming message in <1 ms (zero LLM calls) into four routes:
  - Route A (No search): greetings, thanks, and clearly out-of-scope questions.
  - Route B (Simple): single-fact questions (fee, ceiling, age, duration, phone)
    -> light retrieval (15 candidates, 4 kept, 1 wording) and short answer.
  - Route C (Standard): normal guild questions -> standard retrieval (30 / 8 / up to 3).
  - Route D (Complex): comparisons or multi-topic questions -> per-sub-question
    retrieval (30 candidates, 4 kept per sub-question) and structured answer.

Also assigns a ``question_type`` (``fact``, ``procedure``, ``comparison``, ``summary``)
so the answer composer shapes the reply to the question.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Any

# Any presence of guild / engineering / member-service vocabulary blocks out-of-scope classification.
_GUILD_DOMAIN_RE = re.compile(
    r"(نقاب|مهندس|هندس|تقاعد|تأمين|تامين|تكافل|منفع|صندوق|شعب[ةه]|عضوي|انتساب|تسجيل|"
    r"مكتب\s+هندسي|شرك[ةه]\s+هندسي|رعاية|أمان|امان|شفاء|والدين|أسنان|اسنان|حج|عمرة|عمره|"
    r"تدريب|تأهيل|اعتماد|مرتب[ةه]|مراتب|تصنيف|مزاول|شهاد[ةه]|رسوم|اشتراك|ذمم|رصيد|قسط|"
    r"راتب|عجز|وفاة|ورث[ةه]|مستشفى|طبيب|دكتور|صيدلي|مختبر|شبك[ةه]\s+طبي|تذكر[ةه]|شكوى|"
    r"موظف|فرع|فروع|لجن[ةه]|ارتباط|تعميم|نظام|قانون|تعليمات|مخطط|إشراف|اشراف|ترخيص|"
    r"أرض|اراضي|تمويل|قرض|مرابحة|تسهيلات|إسكان|اسكان|اتصالات|فايبر|أورانج|زين|أمنية|"
    r"jea|guild|syndicate|engineer|pension|insurance|membership|registration|bylaw|office|clinic|hospital)",
    re.IGNORECASE,
)

_GREETING_RE = re.compile(
    r"^(?:السلام\s+عليكم(?:\s+ورحمة\s+الله(?:\s+وبركاته)?)?|وعليكم\s+السلام|"
    r"مرحبا|مرحباً|أهلا|أهلاً|اهلا|أهلا\s+وسهلا|هلا|هلو|"
    r"صباح\s+الخير|صباح\s+النور|مساء\s+الخير|مساء\s+النور|"
    r"يعطيك\s+العافية|يعطيكم\s+العافية|الله\s+يعطيك\s+العافية|"
    r"hi|hello|hey|good\s+morning|good\s+afternoon|good\s+evening)[\s!.,؟?]*$",
    re.IGNORECASE,
)

_THANKS_GOODBYE_RE = re.compile(
    r"^(?:شكرا|شكراً|شكرا\s+لك|شكراً\s+لك|شكرا\s+جزيلا|شكراً\s+جزيلاً|"
    r"يسلمو|تسلم|مشكور|بارك\s+الله\s+فيك|جزاك\s+الله\s+خيرا|جزاك\s+الله\s+خيراً|"
    r"مع\s+السلامة|وداعا|وداعاً|باي|إلى\s+اللقاء|الى\s+اللقاء|"
    r"thanks|thank\s+you|thx|bye|goodbye|see\s+you)[\s!.,؟?]*$",
    re.IGNORECASE,
)

_TODAY_DATE_RE = re.compile(
    r"^(?:ما\s+(?:هو\s+)?تاريخ\s+اليوم|شو\s+(?:هو\s+)?تاريخ\s+اليوم|كم\s+(?:التاريخ|تاريخ)\s+اليوم|"
    r"تاريخ\s+اليوم|أي\s+يوم\s+اليوم|اي\s+يوم\s+اليوم|"
    r"what(?:'s|\s+is)\s+(?:today'?s\s+date|the\s+date\s+today)|today'?s\s+date|what\s+day\s+is\s+(?:it\s+)?today)[\s!.,؟?]*$",
    re.IGNORECASE,
)

_OUT_OF_SCOPE_RE = re.compile(
    r"(كيك[ةه]|شوكولات[ةه]|طبخ|وصف[ةه]\s+(?:أكل|طعام|حلى|كيك|منسف|مقلوب)|منسف|مقلوب[ةه]|"
    r"مبارا[ةه]|كر[ةه]\s+القدم|ريال\s+مدريد|برشلون[ةه]|كأس\s+العالم|دوري\s+أبطال|"
    r"الطقس|حالة\s+الجو|درجة\s+الحرارة\s+اليوم|نكت[ةه]|قصيدة|أغني[ةه]|اغني[ةه]|فيلم|مسلسل|"
    r"أبراج|حظك\s+اليوم|بيتكوين|عملات\s+رقمي|فوركس|"
    r"recipe|chocolate\s+cake|cook\s+a|football\s+match|weather\s+today|tell\s+me\s+a\s+joke|"
    r"write\s+(?:a\s+)?(?:python|javascript|java|c\+\+|html)\s+(?:code|script|program)|"
    r"horoscope|bitcoin\s+price)",
    re.IGNORECASE,
)

_COMPARISON_RE = re.compile(
    r"(قارن|مقارن[ةه]|الفرق\s+(?:بين|في)|أيهما\s+أفضل|ايهما\s+افضل|مقابل|بالمقارنة|"
    r"\bcompare\b|comparison|difference\s+(?:between|in)|\bvs\.?\b|\bversus\b)",
    re.IGNORECASE,
)

_MULTI_PART_RE = re.compile(
    r"(بالإضافة\s+إلى|بالاضافة\s+الى|وكذلك|وأيضاً|وايضا|\bوكم\b|\bوكيف\b|\bوما\b.*\bوما\b|\bما\b.*\bوما\s+هي\b|"
    r"؟.*؟|\?.*\?|and\s+what\s+about|also\s+tell\s+me|both\s+.+\s+and\s+)",
    re.IGNORECASE,
)

_SIMPLE_FACT_RE = re.compile(
    r"(قديش|كم\s+(?:رسوم|رسم|سقف|قسط|عمر|مدة|عدد|قيمة|مبلغ|نسبة|سعر|تبلغ|تصل)|"
    r"ما\s+(?:هو|هي)\s+(?:رسوم|رسم|سقف|قسط|رقم|هاتف|عنوان|ساعات|مواعيد|نسبة|مدة)|"
    r"رقم\s+(?:هاتف|تلفون|التواصل|النقابة|الطوارئ)|ساعات\s+الدوام|أوقات\s+الدوام|"
    r"how\s+much|what\s+is\s+the\s+(?:fee|cost|ceiling|limit|age|duration|phone|rate|premium)|"
    r"phone\s+number|working\s+hours)",
    re.IGNORECASE,
)

_PROCEDURE_RE = re.compile(
    r"(كيف\s+(?:أ|ا|ي|ن|ب)|كيفية|خطوات|إجراءات|اجراءات|طريقة|شروط|"
    r"الأوراق\s+المطلوبة|الاوراق\s+المطلوبة|الوثائق\s+المطلوبة|المستندات\s+المطلوبة|"
    r"how\s+(?:do\s+i|to|can\s+i)|steps|procedure|requirements|required\s+documents)",
    re.IGNORECASE,
)

_FACT_GENERAL_RE = re.compile(
    r"(قديش|\bكم\b|رسوم|قسط|سقف|نسبة|مبلغ|سعر|تكلفة|رقم\s+هاتف|"
    r"how\s+much|fee|cost|ceiling|premium|rate|percentage|phone)",
    re.IGNORECASE,
)

# Replies for Route A instant handling (zero search, zero LLM)
_ROUTE_A_REPLIES = {
    "greeting": {
        "ar": "أهلاً بك في مساعد نقابة المهندسين الأردنيين. كيف يمكنني مساعدتك اليوم في خدمات النقابة أو أنظمتها؟",
        "en": "Welcome to the Jordan Engineers Association assistant. How can I help you with guild services or bylaws today?",
    },
    "thanks": {
        "ar": "على الرحب والسعة. يسعدني مساعدتك في أي استفسار آخر حول خدمات نقابة المهندسين الأردنيين.",
        "en": "You're welcome. Feel free to ask if you have any other questions about JEA services.",
    },
    "out_of_scope": {
        "ar": (
            "هذا السؤال خارج نطاق خدمات نقابة المهندسين الأردنيين.\n\n"
            "يمكنني مساعدتك في استفسارات العضوية والتسجيل، صندوق التقاعد، التأمين الصحي، التكافل، "
            "المكاتب الهندسية، وخدمات النقابة."
        ),
        "en": (
            "This question is outside the scope of Jordan Engineers Association services.\n\n"
            "I can help you with membership registration, the pension fund, health insurance, "
            "social solidarity, engineering offices, and other guild services."
        ),
    },
}


@dataclass(frozen=True)
class RouteDecision:
    route: str                # "A" | "B" | "C" | "D"
    reason: str
    question_type: str        # "none" | "fact" | "procedure" | "comparison" | "summary"
    retrieval_k: int          # candidates retrieved per sub-question
    rerank_k: int             # passages kept per sub-question after reranking
    max_wordings: int         # max search query wordings per sub-question
    skip_search: bool = False
    direct_action: str = ""   # "" | "smalltalk" | "out_of_scope"
    direct_reply: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "route": self.route,
            "reason": self.reason,
            "question_type": self.question_type,
            "retrieval_k": self.retrieval_k,
            "rerank_k": self.rerank_k,
            "max_wordings": self.max_wordings,
            "skip_search": self.skip_search,
        }


def route_question(
    message: str,
    *,
    has_history: bool = False,
    has_pending_offer: bool = False,
    lang: str = "ar",
) -> RouteDecision:
    """Classify a message into Route A/B/C/D and question_type using fast rules."""
    text = (message or "").strip()
    eff_lang = "en" if str(lang or "").lower().startswith("en") else "ar"

    if not text:
        return RouteDecision(
            route="C", reason="empty", question_type="summary",
            retrieval_k=30, rerank_k=8, max_wordings=3,
        )

    # Never short-circuit to Route A when answering a pending transfer offer
    if not has_pending_offer:
        if _GREETING_RE.match(text):
            return RouteDecision(
                route="A", reason="greeting", question_type="none",
                retrieval_k=0, rerank_k=0, max_wordings=0,
                skip_search=True, direct_action="smalltalk",
                direct_reply=_ROUTE_A_REPLIES["greeting"][eff_lang],
            )
        if _THANKS_GOODBYE_RE.match(text):
            return RouteDecision(
                route="A", reason="thanks", question_type="none",
                retrieval_k=0, rerank_k=0, max_wordings=0,
                skip_search=True, direct_action="smalltalk",
                direct_reply=_ROUTE_A_REPLIES["thanks"][eff_lang],
            )
        if _TODAY_DATE_RE.match(text):
            from src.core.clock import format_today_reply

            return RouteDecision(
                route="A", reason="today_date", question_type="fact",
                retrieval_k=0, rerank_k=0, max_wordings=0,
                skip_search=True, direct_action="answer",
                direct_reply=format_today_reply(eff_lang),
            )
        if not has_history and _OUT_OF_SCOPE_RE.search(text) and not _GUILD_DOMAIN_RE.search(text):
            return RouteDecision(
                route="A", reason="out_of_scope", question_type="none",
                retrieval_k=0, rerank_k=0, max_wordings=0,
                skip_search=True, direct_action="out_of_scope",
                direct_reply=_ROUTE_A_REPLIES["out_of_scope"][eff_lang],
            )

    # Route D: Comparisons or multi-part / multi-topic questions
    if _COMPARISON_RE.search(text):
        return RouteDecision(
            route="D", reason="comparison", question_type="comparison",
            retrieval_k=30, rerank_k=4, max_wordings=3,
        )
    if _MULTI_PART_RE.search(text):
        return RouteDecision(
            route="D", reason="multi_part", question_type="summary",
            retrieval_k=30, rerank_k=4, max_wordings=3,
        )

    # Route B: Simple single-fact question (short, one topic, asking for one figure/fact)
    word_count = len(text.split())
    if not has_history and word_count <= 10 and _SIMPLE_FACT_RE.search(text):
        return RouteDecision(
            route="B", reason="simple_fact", question_type="fact",
            retrieval_k=15, rerank_k=4, max_wordings=1,
        )

    # Route C: Standard question — pick answer template by question_type
    if _PROCEDURE_RE.search(text):
        qtype = "procedure"
    elif _FACT_GENERAL_RE.search(text):
        qtype = "fact"
    else:
        qtype = "summary"

    return RouteDecision(
        route="C", reason="standard", question_type=qtype,
        retrieval_k=30, rerank_k=8, max_wordings=3,
    )


def template_instruction(question_type: str, route: str = "C") -> str:
    """Return a concise formatting directive for composer.py based on question_type."""
    if question_type == "fact":
        if route == "B":
            return (
                "ANSWER FORMAT (Simple Fact — Route B): Give the exact figure/fact first in 1–2 concise lines "
                "with its [المصدر N] citation, followed by only critical conditions if any (max 1–2 short bullets)."
            )
        return (
            "ANSWER FORMAT (Factual / Numeric): Lead with the exact number, fee, percentage, or value and its "
            "[المصدر N] citation, then list any essential conditions or exceptions in brief bullets."
        )
    if question_type == "procedure":
        return (
            "ANSWER FORMAT (Procedure / How-to): Present the process as clean numbered steps (1., 2., 3.) "
            "followed by a concise bullet list of required documents, fees, or key conditions with [المصدر N] citations."
        )
    if question_type == "comparison":
        return (
            "ANSWER FORMAT (Comparison — Route D): Compare every requested topic fairly using clearly labelled "
            "sections and matching key-value bullet points (mobile-friendly; do NOT use raw pipe tables |---|---|), "
            "citing [المصدر N] for each item."
        )
    return (
        "ANSWER FORMAT (Summary): Provide a direct 1–2 line summary first, then organize essential details, "
        "conditions, and next steps in clean bullets with [المصدر N] citations."
    )
