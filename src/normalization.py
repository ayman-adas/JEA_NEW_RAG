"""Single source of truth for Arabic text normalization.

The retrieval quality of the whole system depends on the *query* text and the
*indexed document* text being normalized by the exact same function. Before this
module existed, documents were embedded raw while queries were folded
(Alef/Yaa/Teh-Marbuta + tashkeel stripping), a systematic asymmetry that cost
recall for free.

Rules (deliberately conservative — we keep word boundaries and letters):
  * strip Arabic diacritics (tashkeel) and tatweel (kashida)
  * unify Alef variants  أ إ آ ٱ -> ا
  * unify Alef Maqsura     ى -> ي
  * unify Teh Marbuta      ة -> ه
  * normalize Arabic-Indic and extended Arabic-Indic digits to ASCII
  * NFC unicode normalization; collapse whitespace

We do NOT stem or remove stop words here — that is a separate concern with its
own toggle, applied only on the sparse (BM25) branch.
"""

from __future__ import annotations

import re
import unicodedata

# Arabic diacritics (harakat) + superscript alef + tatweel
_DIACRITICS_RE = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u0640]")
_ALEF_RE = re.compile(r"[أإآٱ]")
_ALEF_MAQSURA_RE = re.compile(r"ى")
_TEH_MARBUTA_RE = re.compile(r"ة")
_WHITESPACE_RE = re.compile(r"\s+")
_ARABIC_LETTER_RE = re.compile(r"[ء-ي]")
_INLINE_SPACE_RE = re.compile(r"[ \t\u00a0\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]+")
_INVISIBLE_FORMAT_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
_BLANK_RUN_RE = re.compile(r"\n{3,}")

# Arabic-Indic digits ٠-٩ and extended ۰-۹
_ARABIC_INDIC = {ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")}
_EXTENDED_ARABIC_INDIC = {ord(c): str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")}

# Word characters: Latin letters, digits, and Arabic *letters* only. Arabic
# punctuation (؟ ، ؛ ۔ ٪ etc.) lives inside the U+0600-U+06FF block, so a naive
# ``[\w\u0600-\u06FF]`` pattern wrongly glues ``؟`` onto the preceding word.
# We therefore build the letter class from the Arabic letter blocks MINUS the
# punctuation sub-ranges.
_ARABIC_PUNCT = "\u0600-\u0605\u061B-\u061F\u066A-\u066D\u06D4\u06DD\u06DE"
_TOKEN_RE = re.compile(
    r"[0-9A-Za-z_\u0621-\u063A\u0641-\u064A\u0660-\u0669\u066E-\u06D3"
    r"\u06D5\u06E5\u06E6\u06EE\u06EF\u06FA-\u06FF]+"
)


def normalize_arabic(text: str) -> str:
    """Apply the canonical Arabic normalization used by both indexing and query."""
    if not text:
        return ""
    # NFKC unpacks Arabic presentation-form glyphs/ligatures (e.g. from PDFs) before stripping/folding
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE_FORMAT_RE.sub("", text)
    text = _DIACRITICS_RE.sub("", text)
    text = _ALEF_RE.sub("ا", text)
    text = _ALEF_MAQSURA_RE.sub("ي", text)
    text = _TEH_MARBUTA_RE.sub("ه", text)
    text = text.translate(_ARABIC_INDIC).translate(_EXTENDED_ARABIC_INDIC)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def light_clean_arabic(text: str) -> str:
    """Gentle cleanup that keeps the original spelling.

    Strips diacritics/tatweel, converts Arabic-Indic digits and collapses
    whitespace, but does NOT fold letters (ة, أ, ى stay as written). Used for
    text the LLM reads and for the dense (embedding) side, where natural
    spelling matches how the embedding model was trained.

    Line breaks are preserved (runs of spaces collapse, blank lines are kept) so
    the chunker can still see paragraphs, articles and tables. ``normalize_arabic``
    flattens everything onto one line, which is fine for queries and search keys
    but destroys document structure.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = _DIACRITICS_RE.sub("", text)
    text = text.translate(_ARABIC_INDIC).translate(_EXTENDED_ARABIC_INDIC)
    text = _INLINE_SPACE_RE.sub(" ", text)
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(lines)
    text = _BLANK_RUN_RE.sub("\n\n", text)
    return text.strip()


def normalize_for_sparse(text: str) -> str:
    """Normalization used for the BM25 branch (lowercased, punctuation-split)."""
    norm = normalize_arabic(text)
    return norm.lower()


def tokenize(text: str) -> list:
    """Word tokenizer operating on the canonical normalization.

    Splits on everything that is not a Latin/Arabic letter or a digit, so Arabic
    punctuation such as ``؟`` never attaches to a word.
    """
    return _TOKEN_RE.findall(normalize_for_sparse(text))


# Light stemming for the sparse (BM25) branch. Arabic glues articles, prepositions
# and plural/possessive endings onto words, so "للمهندسين" and "مهندس" would never
# match. These affixes are matched on already-folded text (ة became ه).
_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")
_SUFFIXES = ("ات", "ون", "ين", "ها", "هم", "ه", "ي")
_MIN_STEM = 3


def light_stem(token: str) -> str:
    """Conservative light stemmer: drop one prefix and one suffix when the
    remaining stem keeps at least three letters. Non-Arabic tokens are returned
    unchanged. Applied identically at index time and query time."""
    if not token or not _ARABIC_LETTER_RE.search(token):
        return token
    for p in _PREFIXES:
        if token.startswith(p) and len(token) - len(p) >= _MIN_STEM:
            token = token[len(p):]
            break
    for s in _SUFFIXES:
        if token.endswith(s) and len(token) - len(s) >= _MIN_STEM:
            token = token[: -len(s)]
            break
    return token


def stem_tokens(text: str) -> list:
    """Tokenize then light-stem; the token stream used by the BM25 index."""
    return [light_stem(t) for t in tokenize(text)]


_JORDAN_PHONE_RE = re.compile(
    r"(?:(?:\+|00)?962[\s.-]?|0)?(7[789][\s.-]?\d[\s.-]?\d{3}[\s.-]?\d{3})\b"
)


def extract_phone_number(text: Optional[str]) -> Optional[str]:
    """Extracts a valid 10-digit Jordanian mobile number (07xxxxxxxx) from text or metadata."""
    if not text:
        return None
    # 1. Convert Arabic-Indic and extended Arabic-Indic digits to ASCII
    cleaned = str(text).translate(_ARABIC_INDIC).translate(_EXTENDED_ARABIC_INDIC)

    # 2. Match standard Jordanian mobile number patterns
    m = _JORDAN_PHONE_RE.search(cleaned)
    if m:
        raw_digits = re.sub(r"\D", "", m.group(1))
        if len(raw_digits) == 9 and raw_digits.startswith(("77", "78", "79")):
            return f"0{raw_digits}"
        if len(raw_digits) == 10 and raw_digits.startswith(("077", "078", "079")):
            return raw_digits

    # 3. Fallback: check stripped digits from structured fields (session_id, phone payloads)
    digits_only = re.sub(r"\D", "", cleaned)
    if len(digits_only) == 10 and digits_only.startswith(("077", "078", "079")):
        return digits_only
    if len(digits_only) == 12 and digits_only.startswith("9627"):
        return f"0{digits_only[3:]}"
    if len(digits_only) == 9 and digits_only.startswith(("77", "78", "79")):
        return f"0{digits_only}"

    return None

