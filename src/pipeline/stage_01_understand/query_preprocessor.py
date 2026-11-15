import re
from typing import Any, Dict, List

try:
    from nltk.stem.isri import ISRIStemmer
except (ImportError, ModuleNotFoundError):
    ISRIStemmer = None

from src.normalization import light_clean_arabic
from src.normalization import normalize_arabic as canonical_normalize_arabic
from src.pipeline.stage_01_understand.arat5_rewriter import AraT5DialectRewriter
from src.pipeline.stage_01_understand.intent_classifier import IntentClassifier


# Interrogative particles and filler phrases in Arabic that dilute BM25 and retrieval
_QUESTION_PREFIXES_RE = re.compile(
    r"^(?:ما\s+هي|ما\s+هو|ماهي|ماهو|شو\s+هي|شو\s+هو|ايش\s+هي|ايش\s+هو|ايش|شو|كيف\s+يمكنني|كيف\s+يمكن|كيف|كيفية|أين|اين|متى|هل\s+يمكنني|هل\s+يمكن|هل|ماذا|ما|بدي\s+اعرف|بدي\s+أسأل\s+عن|بدي\s+اسال\s+عن|بدي|اريد\s+معرفة|أريد\s+معرفة|ممكن\s+اعرف|لو\s+سمحت)\s+",
    re.IGNORECASE,
)
_QUESTION_MARK_RE = re.compile(r"[\?؟]+$")


def strip_question_particles(text: str) -> str:
    """Strip question particles / conversational lead-ins so search has the raw topic.

    e.g. 'ما هي شروط الانتساب' -> 'شروط الانتساب'
         'شو الاوراق المطلوبة للتسجيل؟' -> 'الاوراق المطلوبة للتسجيل'
    """
    if not text:
        return ""
    cleaned = _QUESTION_MARK_RE.sub("", text.strip()).strip()
    stripped = _QUESTION_PREFIXES_RE.sub("", cleaned).strip()
    return stripped if len(stripped) >= 3 else cleaned


def expand_domain_synonyms(text: str) -> List[str]:
    """Domain-specific terminology expansion for JEA.

    In the guild, users frequently ask about 'الانتساب' or 'انتساب' (joining),
    while the official bylaws and service documents use 'تسجيل المهندسين الاردنيين' or
    'شروط تسجيل الاردنيين'. Expanding these bridges the terminology gap.
    """
    if not text:
        return []
    variants: List[str] = []

    # 1. انتساب / الانتساب -> تسجيل المهندسين / التسجيل
    if re.search(r"\bالانتساب\b", text):
        variants.append(re.sub(r"\bالانتساب\b", "تسجيل المهندسين الاردنيين", text))
        variants.append(re.sub(r"\bالانتساب\b", "التسجيل", text))
    elif re.search(r"\bانتساب\b", text):
        variants.append(re.sub(r"\bانتساب\b", "تسجيل المهندسين الاردنيين", text))
        variants.append(re.sub(r"\bانتساب\b", "تسجيل", text))

    # 2. أوراق / اوراق -> الوثائق المطلوبة
    if re.search(r"\b(?:اوراق|أوراق)\b", text):
        variants.append(re.sub(r"\b(?:اوراق|أوراق)\b", "الوثائق المطلوبة", text))

    return [v.strip() for v in variants if v.strip() and v.strip() != text.strip()]


class QueryPreprocessor:
    """
    Unified Stage 1 Query Preprocessor for Eng-Guild Chatbot.

    Provides pure character normalization (delegating to the single shared
    normalizer so queries and indexed documents live in the same character
    space), language detection, AraT5 neural dialect rewriting, ISRI root
    stemming and real keyword-anchored intent classification.
    """

    def __init__(self):
        try:
            self.stemmer = ISRIStemmer()
        except Exception:
            self.stemmer = None
        self.arat5_rewriter = AraT5DialectRewriter()
        self.intent_classifier = IntentClassifier()

    def normalize_arabic(self, text: str) -> str:
        """Canonical character-level normalization.

        Delegates to ``src.normalization.normalize_arabic`` — the exact same
        function the ingestion pipeline applies to documents — so a query and a
        stored chunk are normalized identically (no train/serve skew).
        """
        return canonical_normalize_arabic(text)

    def detect_language(self, query: str) -> Dict[str, Any]:
        """Detects query language: ar (Arabic), en (English), or mixed based on Unicode bounds."""
        q = (query or "").strip()
        latin_chars = len(re.findall(r'[a-zA-Z]', q))
        arabic_chars = len(re.findall(r'[\u0600-\u06FF]', q))

        if arabic_chars > 0 and latin_chars > 0:
            lang = "mixed"
            conf = 0.90
        elif latin_chars > 0 and arabic_chars == 0:
            lang = "en"
            conf = 0.95
        else:
            lang = "ar"
            conf = 0.95

        return {"language": lang, "confidence": conf}

    def stem_isri(self, text: str) -> str:
        """Extracts Arabic root stems using ISRIStemmer for sparse BM25 retrieval."""
        if not text or not self.stemmer:
            return text or ""
        tokens = text.split()
        stemmed = [self.stemmer.stem(t) for t in tokens if len(t) > 2]
        return " ".join(stemmed)

    def classify_intent(self, text: str) -> Dict[str, Any]:
        """Real keyword-anchored multi-intent classification.

        Delegates to :class:`IntentClassifier`. Returns ``GENERAL`` only when the
        query genuinely matches no guild domain, with ``confidence == 0.0``.
        """
        return self.intent_classifier.classify(text)

    def canonicalize_query_ai(self, query: str, language: str) -> str:
        """
        Dialect -> MSA rewrite (AraT5, only when a fine-tuned model is available).

        The input keeps its original spelling (the model was trained on
        unfolded text). The rewriter validates its own output and falls back to
        the input when the result looks wrong.
        """
        cleaned = light_clean_arabic(query)
        if language in ("ar", "mixed"):
            return self.arat5_rewriter.rewrite_to_msa(cleaned) or cleaned
        return cleaned

    FOLLOWUP_MAX_WORDS = 14
    _FOLLOWUP_PRONOUNS_RE = re.compile(
        r"\b(?:هذا|هذه|ذلك|تلك|هدول|هيك|عنه|عنها|عنهم|فيه|فيها|منه|منها|له|لها|إله|إلها|إلي|لي|نفسه|نفسها|نفس الشيء|عندي|صاحبي|زميلي|والدي|أمي|ابني|زوجتي|أولادي|عائلتي|الأول|الثاني|الثالث|الرابع|الأردني|المصري|الأجنبي|البريطاني|الألماني)\b",
        re.IGNORECASE,
    )
    _FOLLOWUP_ATTRIBUTE_RE = re.compile(
        r"\b(?:رسوم|الرسوم|أوراق|الأوراق|وثائق|الوثائق|شروط|الشروط|سقف|السقف|سقوف|تكلفة|التكلفة|قسط|القسط|أقساط|الأقساط|مدة|المدة|موعد|الموعد|تغطية|التغطية|نسبة|النسبة|درجة|الدرجة|فترة|الفترة|فترات|استثناءات|الاستثناءات|خصم|الخصم|خصومات|تأجيل|تقسيط|إعفاء|إجراءات|طريقة|بدل فاقد)\b",
        re.IGNORECASE,
    )

    def is_followup_query(self, text: str, in_session: bool = False) -> bool:
        """Determines if query is an incomplete contextual follow-up to prior turns."""
        words = text.split()
        if not words:
            return False
        if len(words) > self.FOLLOWUP_MAX_WORDS and not any(text.startswith(c) for c in ("و", "ف", "طب")):
            return False

        first = words[0].lower()
        # Starts with conversational follow-up connector (e.g., 'وكم', 'شو كمان', 'طيب وبدي', 'طب')
        if any(first.startswith(c) for c in ("و", "ف", "طب", "يعني", "طيب", "ثم", "بخصوص", "بالنسبة")):
            return True
        # Contains pronouns / relational words referencing prior context
        if self._FOLLOWUP_PRONOUNS_RE.search(text):
            return True
        # If the query is short (<= 6 words) in an active session or asks about an attribute
        if len(words) <= 6 and (self._FOLLOWUP_ATTRIBUTE_RE.search(text) or in_session):
            return True
        return False

    def condense_history(self, query: str, history: List[Dict[str, str]] = None) -> str:
        """Make a follow-up question self-contained using prior conversation context."""
        q = (query or "").strip()
        if not history or not q:
            return q

        prior_turns = [
            h.get("content", "").strip()
            for h in history
            if isinstance(h, dict) and h.get("role") == "user" and h.get("content")
        ]
        if not prior_turns:
            return q

        prior = prior_turns[-1]
        in_session = len(prior_turns) > 0
        if not self.is_followup_query(q, in_session=in_session):
            return q

        cleaned_prior = _QUESTION_MARK_RE.sub("", prior).strip()
        cleaned_prior = _QUESTION_PREFIXES_RE.sub("", cleaned_prior).strip()

        # Collect overarching domain topics from full conversation history
        history_topics = []
        for turn in history:
            text_turn = turn.get("content", "")
            for top_kw in (
                "الوثائق المطلوبة", "شروط التسجيل", "تسجيل المهندسين", "الانتساب",
                "صندوق التقاعد", "التأمين الصحي", "التكافل", "القروض", "المكاتب الهندسية",
                "التدريب", "الدفع الموحد", "الاستعلام والدفع", "براءة الذمة"
            ):
                if top_kw in text_turn and top_kw not in history_topics:
                    history_topics.append(top_kw)
                    if len(history_topics) >= 2:
                        break
            if len(history_topics) >= 2:
                break

        domain_anchor = f" {' '.join(history_topics)}" if history_topics else ""

        # Check if assistant recently introduced a specific named syndicate program/entity or domain
        asst_entity = ""
        asst_turns = [
            h.get("content", "").strip()
            for h in history
            if isinstance(h, dict) and h.get("role") in ("assistant", "bot") and h.get("content")
        ]
        if asst_turns:
            last_asst = asst_turns[-1]
            for entity in (
                "تسجيل المهندسين", "الانتساب", "رسوم الانتساب", "الاشتراك السنوي",
                "برنامج شفاء", "برنامج أمان", "برنامج رعاية", "بوليصة الوالدين",
                "شباب 1", "شباب 2", "شباب 3", "صندوق التقاعد", "صندوق التكافل",
                "الدفع الموحد", "سمارت 5", "سمارت 7", "أمنية فايبر", "أورانج فايبر"
            ):
                if entity in last_asst and entity not in cleaned_prior and entity not in domain_anchor:
                    asst_entity += f" {entity}"
                    if len(asst_entity.split()) >= 4:
                        break

        # Nationality & category anchors for foreign / Arab engineer registration & fees
        nat_anchors = ""
        if any(w in q for w in ("مصري", "الماني", "ألماني", "عربي", "اجنبي", "أجنبي", "وافد")):
            if "تسجيل" not in cleaned_prior and "تسجيل" not in asst_entity and "تسجيل" not in domain_anchor:
                nat_anchors = " تسجيل المهندسين رسوم الانتساب"

        parts = []
        if cleaned_prior and cleaned_prior != q:
            parts.append(cleaned_prior)
        if domain_anchor:
            parts.append(domain_anchor.strip())
        if asst_entity:
            parts.append(asst_entity.strip())
        if nat_anchors:
            parts.append(nat_anchors.strip())
        parts.append(q)
        return " ".join([p for p in parts if p]).strip()

    def process(self, query: str, history: List[Dict[str, str]] = None) -> Dict[str, Any]:
        """
        Main Stage 1 Orchestrator: Converts raw query and optional conversation history into a Multi-Representation Query Object.
        """
        raw_text = (query or "").strip()
        standalone = self.condense_history(raw_text, history)
        lang_info = self.detect_language(standalone)
        language = lang_info["language"]

        normalized_text = self.normalize_arabic(standalone)
        canonical_msa = self.canonicalize_query_ai(standalone, language)
        isri_stemmed = self.stem_isri(canonical_msa)
        intent_info = self.classify_intent(canonical_msa)

        # Every distinct phrasing is searched and the results merged: the
        # (history-completed) question, the original wording, the MSA rewrite,
        # plus particle-stripped topics and domain-specific synonym expansions.
        search_queries: List[str] = []
        base_candidates = [canonical_msa, light_clean_arabic(standalone), light_clean_arabic(raw_text)]
        for candidate in base_candidates:
            if candidate and candidate not in search_queries:
                search_queries.append(candidate)
            stripped = strip_question_particles(candidate)
            if stripped and stripped not in search_queries:
                search_queries.append(stripped)
            for syn in expand_domain_synonyms(candidate) + expand_domain_synonyms(stripped):
                if syn and syn not in search_queries:
                    search_queries.append(syn)

        return {
            "original_query": raw_text,
            "standalone_query": standalone,
            "normalized_text": normalized_text,
            "canonical_msa": canonical_msa,
            "search_queries": search_queries,
            "isri_stemmed": isri_stemmed,
            "language": language,
            "language_confidence": lang_info["confidence"],
            "intent": intent_info["intents"],
            "intent_confidence": intent_info["confidence"],
            "matched_keywords": intent_info["matched_keywords"]
        }
