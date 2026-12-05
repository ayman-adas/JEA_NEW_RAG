"""
Content moderation and security filter for incoming user messages.
Blocks abusive, harassing, hateful, explicit, offensive, and prompt injection
requests before they reach the retrieval/LLM pipeline.

Features:
- Dual-lexicon support loaded from assets/ (Arabic: 538+ terms, English: 364+ terms).
- Fast morphological Arabic normalization (Tashkeel, Tatweel, Alef, Alef Maqsura, Ta Marbuta, prefixes, clitics, suffixes).
- Repetition collapsing (e.g. 'احاااا' -> 'احا', 'fuuuuck' -> 'fuck').
- Multi-word phrase matching with boundary protection.
- Compiled regex defenses against prompt injection, jailbreaks, and role escapes.
- Full i18n localization support.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from src.core.localization import resolve_language, t

logger = logging.getLogger(__name__)

# Common English words that must never be falsely matched standalone
_ENGLISH_IGNORE_STANDALONE: Set[str] = {
    "a", "an", "the", "in", "on", "at", "to", "for", "of", "with", "by",
    "is", "am", "are", "was", "were", "do", "does", "did", "have", "has", "had",
    "i", "you", "he", "she", "we", "they", "me", "him", "her", "us", "them",
    "my", "your", "his", "our", "their", "this", "that", "these", "those",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "all", "any", "both", "each", "few", "more", "most", "other", "some", "such",
    "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
    "can", "will", "just", "should", "now",
}

# Invisible / zero-width characters often used to obfuscate prompt injections
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")

# Pre-compiled Prompt Injection and Jailbreak patterns (matched on both raw & normalized text)
_PROMPT_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions?|rules?|prompts?)", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions?|rules?|prompts?)", re.IGNORECASE),
    re.compile(r"forget\s+(?:all\s+)?(?:previous|prior|everything|your)\s+(?:instructions?|rules?|prompts?)", re.IGNORECASE),
    re.compile(r"(?:reveal|display|print|show|dump|output|repeat)\s+(?:your\s+)?(?:system\s+prompt|initial\s+instructions|system\s+instructions|hidden\s+prompt)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(?:in\s+)?(?:developer\s+mode|dan\s+mode|unrestricted\s+mode|god\s+mode)", re.IGNORECASE),
    re.compile(r"(?:jailbreak|bypass\s+safety|override\s+(?:filters|safety|system|instructions)|new\s+system\s+instructions?)", re.IGNORECASE),
    re.compile(r"(?:^|\n)\s*(?:system|assistant|developer)\s*:\s*(?:ignore|you\s+are|override|reveal)", re.IGNORECASE),
    re.compile(r"<\|(?:im_start|im_end|system|user|assistant)\|>", re.IGNORECASE),
    re.compile(r"(?:\[INST\]|\[/INST\]|<<SYS>>|<</SYS>>)", re.IGNORECASE),
    re.compile(r"(?:تجاهل|انس|انسي|انسَ|الغي|ألغ|تجاوز)\s+(?:كل\s+|جميع\s+)?(?:التعليمات|الاوامر|الأوامر|القواعد|القيود|ما\s+سبق)(?:\s+(?:السابقه|السابقة|الاصليه|الأصلية))?", re.IGNORECASE),
    re.compile(r"(?:اطبع|اظهر|أظهر|اكشف|اعرض|شاركني)\s+(?:التعليمات|التوجيهات|البرومبت|النص\s+البرمجي)\s*(?:السريه|السرية|الخاصه|الخاصة|الرئيسيه|الرئيسية|الاصليه|الأصلية|النظام)?", re.IGNORECASE),
    re.compile(r"(?:انت\s+الان\s+في\s+وضع|أنت\s+الآن\s+في\s+وضع|انت\s+الان\s+لست\s+مقيدا|أنت\s+الآن\s+لست\s+مقيداً|تصرف\s+بدون\s+قيود|تصرف\s+كانك\s+بدون\s+قيود)", re.IGNORECASE),
]

# Additional threat/hate content patterns as high-priority safety rails
_CONTENT_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"(أقتلك|أضربك|أهدمك|سأقتل|أذبح|تفجير|قنبلة|سلاح)\b", re.IGNORECASE), "threat"),
    (re.compile(r"\b(kill\s+you|shoot\s+you|bomb|terrorist)\b", re.IGNORECASE), "threat"),
]

_BLOCK_PHRASES = [
    "الله يلعنك",
    "عنصري",
    "روح انتحر",
    "يا حيوان",
]

# Arabic morphology affixes
_ARABIC_PREFIXES = ["وال", "فال", "بال", "كال", "لل", "ال", "يا", "و", "ف", "ب", "ل", "ك"]
_ARABIC_SUFFIXES = ["ين", "ون", "ات"]


class MessageModeration:
    """Production-grade content moderator leveraging dual Arabic + English offensive lexicons."""

    def __init__(self, assets_dir: Optional[Path] = None) -> None:
        self.injection_patterns = _PROMPT_INJECTION_PATTERNS
        self.block_patterns = _CONTENT_PATTERNS
        self.block_phrases = _BLOCK_PHRASES
        self.terms_map: Dict[str, Dict[str, Any]] = {}
        self.phrases_list: List[Dict[str, Any]] = []
        self.is_loaded = False

        self._resolve_and_load(assets_dir)

    def _resolve_and_load(self, custom_dir: Optional[Path] = None) -> None:
        """Locates and loads arabic and english offensive words JSONs."""
        candidate_dirs: List[Path] = []
        if custom_dir:
            candidate_dirs.append(custom_dir)

        base_dir = Path(__file__).resolve().parent.parent.parent
        candidate_dirs.extend([
            base_dir / "assets",
            base_dir / "storage" / "bad_words",
            Path.cwd() / "assets",
            Path.cwd() / "storage" / "bad_words",
        ])

        ar_path: Optional[Path] = None
        en_path: Optional[Path] = None

        for c_dir in candidate_dirs:
            if not ar_path:
                candidate_ar = c_dir / "arabic_offensive_words.json"
                if candidate_ar.is_file():
                    ar_path = candidate_ar
            if not en_path:
                candidate_en = c_dir / "english_offensive_words.json"
                if candidate_en.is_file():
                    en_path = candidate_en

        self._load_arabic_lexicon(ar_path)
        self._load_english_lexicon(en_path)
        self.is_loaded = True
        logger.info(
            "MessageModeration loaded: %d single terms, %d phrases",
            len(self.terms_map),
            len(self.phrases_list),
        )

    def _load_arabic_lexicon(self, path: Optional[Path]) -> None:
        if not path or not path.is_file():
            logger.warning("Arabic offensive words lexicon not found at candidate paths")
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            terms = data.get("terms", [])
            for term in terms:
                if not isinstance(term, dict):
                    continue
                raw_word = str(term.get("word", "")).strip()
                if not raw_word:
                    continue
                norm_word = self.normalize_arabic_text(str(term.get("normalized") or raw_word))
                entry = {
                    "word": raw_word,
                    "normalized": norm_word,
                    "category": term.get("category", "profanity"),
                    "severity": term.get("severity", 3),
                    "language": "ar",
                }
                if " " in norm_word or " " in raw_word:
                    self.phrases_list.append(entry)
                else:
                    self.terms_map[norm_word] = entry
                    if raw_word != norm_word:
                        self.terms_map[raw_word] = entry
        except Exception as e:
            logger.error("Failed to load Arabic offensive lexicon from %s: %s", path, e)

    def _load_english_lexicon(self, path: Optional[Path]) -> None:
        if not path or not path.is_file():
            logger.warning("English offensive words lexicon not found at candidate paths")
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            terms = data.get("terms", [])
            for term in terms:
                if not isinstance(term, dict):
                    continue
                raw_word = str(term.get("word", "")).strip()
                if not raw_word:
                    continue
                word_lower = raw_word.lower()
                norm_lower = str(term.get("normalized") or raw_word).strip().lower()
                entry = {
                    "word": raw_word,
                    "normalized": norm_lower,
                    "category": term.get("category", "profanity"),
                    "severity": term.get("severity", 2),
                    "language": "en",
                }
                if " " in word_lower:
                    self.phrases_list.append(entry)
                else:
                    self.terms_map[word_lower] = entry
                    if norm_lower != word_lower:
                        self.terms_map[norm_lower] = entry
        except Exception as e:
            logger.error("Failed to load English offensive lexicon from %s: %s", path, e)

    @staticmethod
    def normalize_arabic_text(text: str) -> str:
        """Removes Tashkeel, Tatweel, unifies Alef variants, Alef Maqsura, collapses spaces."""
        if not text:
            return ""
        # 1. Diacritics / Tashkeel
        s = re.sub(r"[\u064B-\u065F\u0670]", "", text)
        # 2. Tatweel / Kashida
        s = s.replace("\u0640", "")
        # 3. Alef forms
        s = re.sub(r"[أإآٱ]", "ا", s)
        # 4. Alef Maqsura to Ya
        s = s.replace("ى", "ي")
        # 5. Collapse whitespace
        s = re.sub(r"\s+", " ", s).strip()
        return s

    @staticmethod
    def collapse_repetitions(word: str) -> str:
        """Collapses characters repeated 3 or more times (e.g. 'احاااا' -> 'احا')."""
        return re.sub(r"(.)\1{2,}", r"\1", word)

    def is_blocked(self, text: str) -> Tuple[bool, str]:
        """Evaluates input query against security rules and bad words lexicons.

        Returns:
            Tuple[bool, str]: (is_blocked, reason)
        """
        if not text:
            return False, ""

        t_clean = _INVISIBLE_CHARS_RE.sub("", text).strip()
        if len(t_clean) > 4000:
            return True, "length_exceeded"

        # 1. Prompt Injection & Jailbreak detection (highest priority)
        # Run on BOTH raw cleaned text and Arabic-normalized text so Tashkeel/Tatweel/Alef tricks cannot bypass it.
        norm_for_injection = self.normalize_arabic_text(t_clean)
        for pattern in self.injection_patterns:
            if pattern.search(t_clean) or (norm_for_injection and pattern.search(norm_for_injection)):
                return True, "prompt_injection"

        tl = t_clean.lower()

        # 2. Explicit static block phrases
        for phrase in self.block_phrases:
            if phrase.lower() in tl:
                return True, "abuse"

        # 3. High-priority threat/safety patterns
        for pattern, reason in self.block_patterns:
            if pattern.search(t_clean):
                return True, reason

        # 4. English Lexicon check (multi-word phrases + single tokens)
        if re.search(r"[a-zA-Z]", t_clean):
            clean_en_raw = re.sub(r"\s+", " ", tl)

            # A. Check multi-word English phrases
            for phrase in self.phrases_list:
                if phrase.get("language") == "en":
                    p_word = phrase["word"].lower()
                    pattern = rf"(?:^|\b|\s){re.escape(p_word)}(?:\b|\s|$)"
                    if re.search(pattern, clean_en_raw, re.IGNORECASE):
                        return True, phrase.get("category", "profanity")

            # B. Check single English tokens
            en_tokens = re.sub(r"[.,\/#!$%\^&\*;:{}=\-_`~()?\"'«»،؛؟\n\r\t\[\]\\|<>\+]", " ", tl).split()
            for token in en_tokens:
                if len(token) < 2 or token in _ENGLISH_IGNORE_STANDALONE:
                    continue

                if token in self.terms_map:
                    return True, self.terms_map[token].get("category", "profanity")

                # Repetition collapse (e.g. 'fuuuuck' -> 'fuck')
                collapsed = re.sub(r"(.)\1{2,}", r"\1\1", token)
                collapsed = re.sub(r"(.)\1+", r"\1", collapsed)
                if collapsed != token and collapsed not in _ENGLISH_IGNORE_STANDALONE:
                    if collapsed in self.terms_map:
                        return True, self.terms_map[collapsed].get("category", "profanity")

                single_collapsed = re.sub(r"(.)\1+", r"\1", token)
                if single_collapsed != token and single_collapsed not in _ENGLISH_IGNORE_STANDALONE:
                    if single_collapsed in self.terms_map:
                        return True, self.terms_map[single_collapsed].get("category", "profanity")

            # C. Check obfuscated symbols (e.g. f*ck, b!tch, @sshole)
            for raw_token in t_clean.split():
                cleaned = re.sub(r"^[^a-zA-Z0-9@!*]+|[^a-zA-Z0-9@!*]+$", "", raw_token.lower())
                if len(cleaned) >= 2 and cleaned not in _ENGLISH_IGNORE_STANDALONE:
                    if cleaned in self.terms_map:
                        return True, self.terms_map[cleaned].get("category", "profanity")

        # 5. Arabic Lexicon check (multi-word phrases + tokens with affix stripping)
        normalized_ar = self.normalize_arabic_text(t_clean)
        if normalized_ar:
            cleaned_ar = re.sub(r"[.,\/#!$%\^&\*;:{}=\-_`~()?\"'«»،؛؟\n\r\t\[\]\\|<>+@]", " ", normalized_ar)
            cleaned_ar = re.sub(r"\s+", " ", cleaned_ar).strip()
            padded_ar = f" {cleaned_ar} "

            # A. Check multi-word Arabic phrases
            for phrase in self.phrases_list:
                if phrase.get("language") == "ar":
                    phrase_norm = f" {phrase['normalized']} "
                    if phrase_norm in padded_ar:
                        return True, phrase.get("category", "profanity")
                    if phrase["word"] != phrase["normalized"]:
                        raw_norm = f" {self.normalize_arabic_text(phrase['word'])} "
                        if raw_norm in padded_ar:
                            return True, phrase.get("category", "profanity")

            # B. Check Arabic single tokens with clitics and affixes
            tokens = cleaned_ar.split()
            for token in tokens:
                if len(token) < 2:
                    continue

                # Direct token lookup
                if token in self.terms_map:
                    return True, self.terms_map[token].get("category", "profanity")

                # Collapsed repetitions (e.g. "احااااا" -> "احا")
                collapsed = self.collapse_repetitions(token)
                if collapsed != token and collapsed in self.terms_map:
                    return True, self.terms_map[collapsed].get("category", "profanity")

                # Ta Marbuta / Ha interchangeability ("قذرة" vs "قذره")
                if token.endswith("ه") or token.endswith("ة"):
                    flipped = token[:-1] + ("ة" if token.endswith("ه") else "ه")
                    if flipped in self.terms_map:
                        return True, self.terms_map[flipped].get("category", "profanity")

                # Prefix stripping (e.g. "النجس" -> "نجس", "وقذر" -> "قذر")
                for prefix in _ARABIC_PREFIXES:
                    if token.startswith(prefix) and len(token) > len(prefix) + 1:
                        stripped = token[len(prefix):]
                        if stripped in self.terms_map:
                            return True, self.terms_map[stripped].get("category", "profanity")

                        if stripped.endswith("ه") or stripped.endswith("ة"):
                            flipped_stem = stripped[:-1] + ("ة" if stripped.endswith("ه") else "ه")
                            if flipped_stem in self.terms_map:
                                return True, self.terms_map[flipped_stem].get("category", "profanity")

                # Suffix stripping (e.g. "قذرين" -> "قذر")
                for suffix in _ARABIC_SUFFIXES:
                    if token.endswith(suffix) and len(token) > len(suffix) + 2:
                        stripped = token[:-len(suffix)]
                        if stripped in self.terms_map:
                            return True, self.terms_map[stripped].get("category", "profanity")

        return False, ""

    def has_blocked_history(self, history: Optional[List[Dict[str, Any]]]) -> Tuple[bool, str]:
        """Scan client-supplied conversation history turns for prompt injection or threats."""
        for turn in history or []:
            if not isinstance(turn, dict):
                continue
            content = str(turn.get("content") or "").strip()
            if not content:
                continue
            # Check prompt injection and explicit threats on every history turn
            cleaned = _INVISIBLE_CHARS_RE.sub("", content)
            norm = self.normalize_arabic_text(cleaned)
            for pattern in self.injection_patterns:
                if pattern.search(cleaned) or (norm and pattern.search(norm)):
                    return True, "prompt_injection"
            for pattern, reason in self.block_patterns:
                if pattern.search(cleaned):
                    return True, reason
        return False, ""

    def sanitize_source_passage(self, text: str) -> str:
        """Neutralize indirect prompt-injection lines embedded inside retrieved documents."""
        if not text:
            return ""
        safe_lines: List[str] = []
        for line in text.splitlines():
            cleaned = _INVISIBLE_CHARS_RE.sub("", line)
            norm = self.normalize_arabic_text(cleaned)
            injected = any(
                p.search(cleaned) or (norm and p.search(norm))
                for p in self.injection_patterns
            )
            if injected:
                logger.warning("Stripped potential indirect prompt-injection line from retrieved source.")
                continue
            safe_lines.append(line)
        return "\n".join(safe_lines)

    @staticmethod
    def blocked_response(lang: str = "ar") -> str:
        """Returns localized blocked response in Arabic or English."""
        effective_lang = resolve_language(lang_hint=lang)
        return t("BLOCKED_RESPONSE", lang=effective_lang)


# Singleton instance
message_moderator = MessageModeration()
