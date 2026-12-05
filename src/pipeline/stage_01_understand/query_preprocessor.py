import re
from typing import Any, Dict, List

try:
    from nltk.stem.isri import ISRIStemmer
except (ImportError, ModuleNotFoundError):
    ISRIStemmer = None

from src.normalization import light_clean_arabic
from src.normalization import normalize_arabic as canonical_normalize_arabic
from src.pipeline.stage_01_understand import lexicon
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
    PRIOR_TURN_MAX_CHARS = 400  # a long earlier message must not swamp the new question
    _REFERENTS = frozenset(canonical_normalize_arabic(w) for w in (
        "لها", "له", "فيها", "فيه", "منها", "منه", "عنها", "عنه", "بها", "به", "عليها", "عليه",
        "هذه", "هاي", "هذا", "هاد", "هادي", "نفسها", "نفسه", "ذلك", "تلك",
    ))

    # "الثانية شو شروطها؟": a question about one item of the list the assistant just gave.
    _ORDINALS = {
        **{canonical_normalize_arabic(w): 0 for w in ("الاولى", "الأولى", "الاول", "الأول", "first")},
        **{canonical_normalize_arabic(w): 1 for w in ("الثانية", "الثاني", "second")},
        **{canonical_normalize_arabic(w): 2 for w in ("الثالثة", "الثالث", "third")},
        **{canonical_normalize_arabic(w): 3 for w in ("الرابعة", "الرابع", "fourth")},
        **{canonical_normalize_arabic(w): -1 for w in ("الاخيرة", "الأخيرة", "الاخير", "الأخير", "last")},
    }
    _ITEM_RE = re.compile(r"^\s*(?:[-•*]|\d+[.)])\s+(.+)$")
    _CITE_STRIP_RE = re.compile(r"\[\s*(?:المصدر|Source)[^\]]*\]|\*\*")

    def _list_item(self, query_words: List[str], history: List[Dict[str, str]]) -> str:
        """The list item of the last assistant answer that the question points to, or ''."""
        index = None
        for w in query_words:
            key = canonical_normalize_arabic(w.strip("؟?،,."))
            for form in (key, key[1:] if key.startswith("و") else key):  # "والأخيرة" = "و" + "الأخيرة"
                if form in self._ORDINALS:
                    index = self._ORDINALS[form]
            if index is not None:
                break
        if index is None:
            return ""
        last = next((h.get("content", "") for h in reversed(history)
                     if isinstance(h, dict) and h.get("role") == "assistant" and h.get("content")), "")
        items = []
        for line in last.splitlines():
            m = self._ITEM_RE.match(line)
            if m:
                items.append(self._CITE_STRIP_RE.sub("", m.group(1)).strip())
        if not items:
            return ""
        try:
            return items[index][:200]
        except IndexError:
            return ""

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

        words = q.split()
        if len(words) > self.FOLLOWUP_MAX_WORDS:
            return q
        item = self._list_item(words, history)
        if item:
            return f"{item} {q}"
        # "شو الأوراق المطلوبة لها؟": a word that points back ("لها", "منها", "هذه") means the
        # question is about the previous topic even though it names a topic word of its own
        points_back = any(canonical_normalize_arabic(w.strip("؟?،,.")) in self._REFERENTS for w in words)
        if not points_back and self.classify_intent(q)["intents"] != ["GENERAL"]:
            return q
        prior = prior_turns[-1][: self.PRIOR_TURN_MAX_CHARS]
        return q if prior == q else f"{prior} {q}"

    MAX_SUB_QUESTIONS = 3
    SUB_QUESTION_MIN_WORDS = 2

    def split_questions(self, text: str) -> List[str]:
        """Parts of a message that holds several questions ("كم الرسوم؟ وبقدر حدا يقدم عني؟").

        Each part is searched on its own as well, so one question cannot hide the other.
        A message with a single question gives an empty list.
        """
        parts = [p.strip() for p in re.split(r"(?<=[؟?])\s+", (text or "").strip()) if p.strip()]
        parts = [p for p in parts if len(p.split()) >= self.SUB_QUESTION_MIN_WORDS]
        return parts[: self.MAX_SUB_QUESTIONS] if len(parts) >= 2 else []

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
        # Vocabulary tables (dialect -> standard, everyday words -> document terms).
        # The standard wording is used when no neural rewrite changed the question;
        # the expanded wording is only an extra search query.
        lexicon_terms: List[str] = []
        expanded = ""
        if language in ("ar", "mixed"):
            lex = lexicon.restate(standalone)
            lexicon_terms = list(lex["terms"])
            expanded = str(lex["expanded"])
            if canonical_msa == light_clean_arabic(standalone) and lex["standard"]:
                canonical_msa = str(lex["standard"])
        isri_stemmed = self.stem_isri(canonical_msa)
        intent_info = self.classify_intent(canonical_msa)

        # Every distinct phrasing is searched and the results merged: the
        # (history-completed) question, the document-term expansion, the original
        # wording, and the MSA rewrite.
        search_queries: List[str] = []
        sub_questions = self.split_questions(raw_text)
        for candidate in (canonical_msa, expanded, light_clean_arabic(standalone), light_clean_arabic(raw_text),
                          *[light_clean_arabic(sq) for sq in sub_questions]):
            if candidate and candidate not in search_queries:
                search_queries.append(candidate)

        return {
            "original_query": raw_text,
            "standalone_query": standalone,
            "normalized_text": normalized_text,
            "canonical_msa": canonical_msa,
            "lexicon_terms": lexicon_terms,
            "search_queries": search_queries,
            "sub_questions": sub_questions,
            "isri_stemmed": isri_stemmed,
            "language": language,
            "language_confidence": lang_info["confidence"],
            "intent": intent_info["intents"],
            "intent_confidence": intent_info["confidence"],
            "matched_keywords": intent_info["matched_keywords"]
        }
