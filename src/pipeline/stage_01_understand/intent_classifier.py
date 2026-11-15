"""Deterministic, explainable intent classification for guild queries.

The previous implementation returned ``["GENERAL"]`` for every query, so the
intent signal carried no information and the confidence evaluator's
"has_intent" bonus was meaningless. This module performs real, keyword-anchored
multi-intent classification over the canonical (normalized) Arabic text.

Design notes
------------
* **No hardcoded *word-replacement* dictionaries.** Unlike translation tables
  (which the project deliberately avoids), an intent lexicon is not a
  translation: it is a small set of *domain trigger stems* that name the guild
  service domains. This is standard, auditable classification, not language
  rewriting.
* **Stem-tolerant matching.** Triggers are compared against light stems so that
  ``رواتب / راتب / راتبي`` all collapse to the same intent.
* The classifier returns ranked intents plus the matched triggers so a decision
  can be explained and debugged — an opaque score would just move the problem.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from src.normalization import normalize_arabic
from src.normalization import tokenize as _canonical_tokenize

# Intent -> list of domain trigger stems (already normalized Arabic).
# Keep these high-precision: a trigger should clearly indicate the domain.
INTENT_LEXICON: Dict[str, List[str]] = {
    "MEMBERSHIP": [
        "تسجيل", "انتساب", "عضويه", "اشتراك", "منتسب", "هويه نقابيه", "شهاده عضويه",
        "خريج", "تخرجت", "مصري", "عربي", "اجنبي", "الماني", "بريطاني", "تجسير", "رسوم الانتساب",
    ],
    "REGISTRATION_DOCS": [
        "اوراق", "وثائق", "مستندات", "كشف علامات", "شهاده جامعه", "تصديق", "معادله",
        "عدم محكوميه", "ثانويه", "توجيهي", "براءه ذمه",
    ],
    "RETIREMENT": [
        "تقاعد", "معاش", "صندوق التقاعد", "سن التقاعد", "استقاله", "راتب تقاعدي",
        "شريحه 150", "شريحه 350", "شريحه 500", "شرائح تقاعديه", "عائدات تقاعديه",
    ],
    "HEALTH_INSURANCE": [
        "تامين صحي", "صحي", "تامين", "علاج", "مستشفى", "امراض مزمنه", "استثناءات التامين", "تكافل صحي",
        "برنامج امان", "برنامج شفاء", "بوليصه الوالدين", "شباب 1", "شباب 2", "شباب 3",
        "شبكه طبيه", "عيادات", "موافقه طبيه", "كشفيه", "نموذج معالجه", "ولاده", "حمل",
    ],
    "BENEFITS": [
        "منفعه", "منافع", "زواج", "حج", "عمريه", "تعليم", "تدريب", "تكافل", "صندوق التكافل",
        "تعويض وفاه", "عجز دائم", "تامين رعايه",
    ],
    "FINANCE_LOANS": [
        "قرض", "قروض", "تمويل", "سلفه", "مواد بناء", "اثاث", "صندوق", "شقق", "اراضي",
        "سداد مبكر", "استعلام مالي", "دفع موحد", "خصم مزدوج",
    ],
    "SALARY": [
        "راتب", "رواتب", "سلم الرواتب", "اجور", "زياده",
    ],
    "TELECOM": [
        "فايبر", "انترنت", "نت", "خلوي", "خطوط", "امنيه", "اورانج", "زين", "سمارت",
        "ماي فاي", "راوتر", "خط النقابات", "عروض الاتصالات",
    ],
    "TRAINING": [
        "دوره", "دورات", "اكاديميه", "فيديك", "ريفيت", "بيم", "اوتوديسك", "كاد",
        "تدريب وتشغيل", "مرسم", "تعلم",
    ],
    "OFFICES": [
        "مكتب هندسي", "مكاتب", "شركه هندسيه", "هيئه المكاتب", "تصنيف مكتب",
        "تدقيق الكتروني", "استطلاع موقع",
    ],
    "BRANCHES": [
        "فرع", "فروع", "لجان ارتباط", "مركز القدس", "اربد", "زرقاء", "كرك", "عقبه",
    ],
    "COMPLAINTS": [
        "شكوى", "شكاوى", "مقترح", "اقتراح", "تاخر صرف", "معامله واقفه", "اعتراض",
    ],
    "REGULATIONS": [
        "نظام", "قانون", "تعليمات", "لائحه", "ماده", "فقره", "ميثاق", "اخلاق",
    ],
    "ACCREDITATION": [
        "تاهيل", "اعتماد", "مستشار", "محترف", "مرتبه", "تصنيف", "خبير", "مهندس راي",
    ],
    "SERVICES": [
        "خدمه", "خدمات", "دفع", "استعلام", "بوابه", "استعلام ودفع", "تطبيق", "تطبيق النقابه",
    ],
    "CONTACT": [
        "عنوان", "هاتف", "رقم", "اتصال", "دوائر", "اقسام", "موقع", "دوام", "ايميل",
    ],
    "STUDENTS": [
        "طلاب", "جامعات", "توجيهي", "ثانويه", "قبول جامعي", "نشره ارشاديه",
    ],
}

# Minimum normalized trigger length worth matching.
_MIN_TRIGGER = 3


def _light_stem(token: str) -> str:
    """Very light Arabic stem: drop common definite-article and plural suffixes.

    This is intentionally conservative — enough to match ``رواتب`` with
    ``راتب`` and ``الخدمات`` with ``خدمه``, without a full morphological
    analyser. It is applied to *both* the query tokens and the lexicon triggers.
    """
    t = token
    if t.startswith("ال") and len(t) > 4:
        t = t[2:]
    for suffix in ("ات", "ون", "ين", "ها", "هم", "ه", "ي"):
        if len(t) - len(suffix) >= 3 and t.endswith(suffix):
            t = t[: -len(suffix)]
            break
    return t


def _tokens(text: str) -> List[str]:
    return _canonical_tokenize(text)


class IntentClassifier:
    """Keyword-anchored, explainable multi-intent classifier."""

    def __init__(self, lexicon: Dict[str, List[str]] | None = None):
        self.lexicon = lexicon or INTENT_LEXICON
        # Pre-normalize + stem lexicon triggers once.
        self._compiled: Dict[str, List[str]] = {}
        for intent, triggers in self.lexicon.items():
            compiled = set()
            for trig in triggers:
                # Multi-word trigger: normalize the whole phrase and keep it,
                # plus compile each token's stem.
                norm_phrase = normalize_arabic(trig)
                compiled.add(norm_phrase)
                for tok in _tokens(trig):
                    if len(tok) >= _MIN_TRIGGER:
                        compiled.add(_light_stem(tok))
            self._compiled[intent] = sorted(compiled)

    def classify(self, text: str) -> Dict[str, Any]:
        """Return ``{intents, confidence, matched_keywords}``.

        ``intents`` is ordered by match strength (descending). When nothing
        matches, returns ``["GENERAL"]`` with low confidence — a genuine signal
        that the query is not domain-specific, not a placeholder.
        """
        if not text or not text.strip():
            return {"intents": ["GENERAL"], "confidence": 0.0, "matched_keywords": []}

        norm = normalize_arabic(text)
        token_stems = {_light_stem(t) for t in _tokens(text)}
        scores: List[Tuple[str, int, List[str]]] = []

        for intent, triggers in self._compiled.items():
            matched: List[str] = []
            for trig in triggers:
                # Phrase match on the normalized text (handles multi-word triggers).
                if " " in trig and trig in norm:
                    matched.append(trig)
                elif trig in token_stems:
                    matched.append(trig)
            if matched:
                scores.append((intent, len(matched), matched))

        if not scores:
            return {"intents": ["GENERAL"], "confidence": 0.0, "matched_keywords": []}

        scores.sort(key=lambda x: x[1], reverse=True)
        intents = [s[0] for s in scores]
        total_matches = sum(s[1] for s in scores)
        # Confidence: saturating function of match count, capped below 1.0.
        confidence = round(min(0.95, 0.4 + 0.15 * total_matches), 2)
        matched_keywords = sorted({kw for s in scores for kw in s[2]})

        return {
            "intents": intents,
            "confidence": confidence,
            "matched_keywords": matched_keywords,
        }
