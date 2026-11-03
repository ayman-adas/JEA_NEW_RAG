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

    # A follow-up like "وقديش بتكلف؟" is short and names no guild topic by itself.
    FOLLOWUP_MAX_WORDS = 5

    def condense_history(self, query: str, history: List[Dict[str, str]] = None) -> str:
        """Make a short follow-up question self-contained.

        Simple rule, no model: when the question is short and mentions no guild
        topic of its own, prepend the previous user question. Otherwise it is
        already a standalone question and is returned unchanged. The caller also
        searches the original wording, so a wrong guess cannot hide an answer.
        """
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

        if len(q.split()) > self.FOLLOWUP_MAX_WORDS:
            return q
        if self.classify_intent(q)["intents"] != ["GENERAL"]:
            return q
        prior = prior_turns[-1]
        return q if prior == q else f"{prior} {q}"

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
        # (history-completed) question, the original wording, and the MSA rewrite.
        search_queries: List[str] = []
        for candidate in (canonical_msa, light_clean_arabic(standalone), light_clean_arabic(raw_text)):
            if candidate and candidate not in search_queries:
                search_queries.append(candidate)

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
