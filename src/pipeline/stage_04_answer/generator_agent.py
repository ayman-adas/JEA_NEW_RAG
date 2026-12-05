import json
import logging
import os
import re
import threading
import time
from typing import Any, Dict, Generator, List, Optional, Tuple

import requests

from src.config import (
    ENABLE_ANSWER_CITATIONS,
    HISTORY_PROMPT_CHARS,
    HISTORY_PROMPT_TURNS,
    MAX_CONTEXT_CHARS,
    NUM_CTX,
    NUM_PREDICT,
    OLLAMA_CHAT_MODEL,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_URL,
)
from src.normalization import light_clean_arabic, normalize_arabic

logger = logging.getLogger(__name__)

_ARABIC_CHAR_RE = re.compile(r"[؀-ۿ]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")


def answer_language(query: str, detected: str = "ar") -> str:
    """'en' or 'ar' for the reply.

    The user's own text decides: an Arabic question that merely contains a Latin
    word ("ما هي requirements التسجيل") is answered in Arabic.
    """
    text = query or ""
    arabic = len(_ARABIC_CHAR_RE.findall(text))
    latin = len(_LATIN_CHAR_RE.findall(text))
    if latin > arabic:
        return "en"
    if arabic > 0:
        return "ar"
    return "en" if str(detected).lower().startswith("en") else "ar"


_CITATION_RE = re.compile(r"\[\s*(?:المصدر|المصادر|Source|Sources)\s*([\d\s\.,،]+)\]", re.IGNORECASE)
_LIST_MARKER_RE = re.compile(r"^\s*(?:[\-\*•]\s*)?\(?\d+\s*[\.\)\-:]\s+", re.MULTILINE)
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")


def _canon_number(token: str) -> str:
    """'1,500' -> '1500' so thousands separators never cause a false mismatch."""
    return token.replace(",", "").rstrip(".")


def validate_answer(answer: str, included_sources: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Check a generated answer against the sources it was given.

    Two cheap, deterministic checks:
      * every ``[المصدر N]`` must point to a source that was actually provided;
      * every number in the answer (fees, limits, ages, years...) must also
        appear in the provided sources. Numbers are where a wrong answer hurts.
    """
    n_sources = len(included_sources or [])
    bad_citations: List[int] = []
    for m in _CITATION_RE.finditer(answer or ""):
        for digits in re.findall(r"\d+", m.group(1)):
            idx = int(digits)
            if not 1 <= idx <= n_sources:
                bad_citations.append(idx)

    body = _CITATION_RE.sub(" ", answer or "")
    body = _LIST_MARKER_RE.sub("", body)
    body = light_clean_arabic(body)

    source_text = light_clean_arabic(
        " ".join((s.get("parent_text") or s.get("text") or "") for s in (included_sources or []))
    )
    source_numbers = {_canon_number(t) for t in _NUMBER_RE.findall(source_text)}
    unsupported = sorted({
        t for t in _NUMBER_RE.findall(body) if _canon_number(t) not in source_numbers
    })

    claims = unsupported_claims(
        answer, [(s.get("parent_text") or s.get("text") or "") for s in (included_sources or [])])

    return {
        "ok": not bad_citations and not unsupported and not claims,
        "bad_citations": sorted(set(bad_citations)),
        "unsupported_numbers": unsupported,
        "unsupported_claims": claims,
    }


# --------------------------------------------------------------------------- #
# Sentence-level grounding: a statement whose content words mostly do not appear
# in the sources is something the model added from its own knowledge.
# --------------------------------------------------------------------------- #
CLAIM_MIN_WORDS = 4         # shorter statements are not judged
CLAIM_MAX_MISSING = float(os.getenv("CLAIM_MAX_MISSING", "0.5"))  # share of a statement's content words missing from its source (13/49 real answers flagged at 0.34, 3/49 at 0.5)
_WORD_RE = re.compile(r"[A-Za-z]+|[؀-ۿ]+")
_PREFIXES = ("وال", "بال", "لل", "فال", "كال", "ال", "و", "ف", "ب", "ل", "ك")
_STOP_WORDS = frozenset(normalize_arabic(w) for w in (
    "في", "من", "الى", "على", "عن", "ان", "او", "ثم", "هذا", "هذه", "ذلك", "تلك", "هو", "هي", "هم", "ما", "لا",
    "لم", "لن", "قد", "كل", "كان", "يكون", "تكون", "التي", "الذي", "الذين", "اللذين", "حتى", "مع", "بعد", "قبل",
    "عند", "او", "اي", "اذا", "كما", "بين", "فقط", "ايضا", "غير", "نعم", "حسب", "وفق", "خلال", "لدى", "الا",
    "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is", "are", "be", "by", "with", "as", "at",
    "that", "this", "it", "from", "not", "no", "yes", "can", "may", "must", "will", "if", "per",
    # words about the sources or the wording itself, not about the facts
    "المصدر", "المصادر", "المذكور", "المذكوره", "المذكورة", "يذكر", "تذكر", "يوضح", "توضح", "يؤكد", "تؤكد", "يشير",
    "تشير", "وثيقه", "الوثيقه", "الوثائق", "اعلاه", "موارد", "المتاحه", "source", "sources", "document", "documents",
))
_NOT_FOUND_RE = re.compile(r"لم (?:أتمكن|اتمكن|أجد|اجد)|لا (?:تتوفر|يتوفر|توجد|يوجد|أستطيع|استطيع|يمكنني)|"
                           r"couldn.t find|cannot find|not (?:found|available|mentioned)", re.IGNORECASE)


def _stem_key(word: str) -> str:
    """Rough stem (prefix and ending removed, first 4 letters): enough to match paraphrases."""
    if word.isascii():
        return word[:5]
    for p in _PREFIXES:
        if word.startswith(p) and len(word) - len(p) >= 3:
            word = word[len(p):]
            break
    return word[:4]


def _content_keys(text: str) -> List[str]:
    keys = []
    for w in _WORD_RE.findall(normalize_arabic(text).lower()):
        if len(w) < 3 or w in _STOP_WORDS:
            continue
        keys.append(_stem_key(w))
    return keys


def _tidy(text: str) -> str:
    """Collapse the gaps a removed citation marker leaves ("دينار  ." -> "دينار.")."""
    return re.sub(r"\s+", " ", re.sub(r"\s+([.!؟?،,;:])", r"\1", text)).strip()


def split_cited_statements(answer: str) -> List[Tuple[str, List[int]]]:
    """The answer as (statement, cited source numbers), markers and markdown removed."""
    out: List[Tuple[str, List[int]]] = []
    for line in (answer or "").replace("**", "").splitlines():
        cited = [int(d) for m in _CITATION_RE.finditer(line) for d in re.findall(r"\d+", m.group(1))]
        text = _LIST_MARKER_RE.sub("", _CITATION_RE.sub(" ", line)).lstrip("-•* 	")
        for part in re.split(r"(?<=[.!؟?])\s+", text):
            if part.strip():
                out.append((_tidy(part), cited))
    return out


def split_statements(answer: str) -> List[str]:
    """The answer as separate lines/sentences with markers and markdown removed."""
    return [text for text, _ in split_cited_statements(answer)]


def statements_with_numbers(answer: str, numbers: List[str]) -> List[str]:
    """The statements of ``answer`` that contain one of ``numbers`` (as whole numbers)."""
    wanted = {_canon_number(n) for n in numbers}
    if not wanted:
        return []
    found = []
    for statement in split_statements(answer):
        if any(_canon_number(n) in wanted for n in _NUMBER_RE.findall(light_clean_arabic(statement))):
            found.append(statement)
    return found


def drop_unsupported(answer: str, claims: List[str]) -> Optional[str]:
    """The answer without the lines that hold an unsupported statement.

    ``None`` when the first line (the direct answer) is itself unsupported or nothing
    is left: then the whole answer must be replaced.
    """
    lines = (answer or "").splitlines()
    first = next((i for i, ln in enumerate(lines) if ln.strip()), None)
    if first is None:
        return None

    def holds_claim(line: str) -> bool:
        plain = _tidy(_CITATION_RE.sub(" ", line).replace("**", ""))
        return any(_tidy(c) in plain for c in claims)

    if holds_claim(lines[first]):
        return None
    kept = [ln for i, ln in enumerate(lines) if i == first or not holds_claim(ln)]
    return "\n".join(kept).strip() or None


def unsupported_claims(answer: str, sources) -> List[str]:
    """Statements whose content words are largely absent from the sources.

    ``sources`` is the list of source texts in citation order (a single string is also
    accepted). A statement that cites ``[المصدر N]`` is judged against that source only, so a
    sentence cannot borrow support from an unrelated source; one without a citation is
    judged against all of them. Cheap and deterministic: it catches an invented comparison,
    an outside fact or a made-up detail without a second model call.
    """
    texts = [sources] if isinstance(sources, str) else list(sources or [])
    per_source = [set(_content_keys(t)) for t in texts]
    all_keys = set().union(*per_source) if per_source else set()
    if not all_keys:
        return []
    joined = " ".join(texts)
    source_is_arabic = len(_ARABIC_CHAR_RE.findall(joined)) > len(_LATIN_CHAR_RE.findall(joined))
    flagged = []
    for statement, cited in split_cited_statements(answer):
        if _NOT_FOUND_RE.search(statement):
            continue  # saying "not found" is not a claim
        if source_is_arabic and len(_LATIN_CHAR_RE.findall(statement)) > len(_ARABIC_CHAR_RE.findall(statement)):
            continue  # an English answer cannot be matched word by word against Arabic sources
        words = _content_keys(statement)
        if len(words) < CLAIM_MIN_WORDS:
            continue
        valid = [n for n in cited if 1 <= n <= len(per_source)]
        keys = set().union(*(per_source[n - 1] for n in valid)) if valid else all_keys
        missing = [w for w in words if w not in keys]
        if len(missing) >= 2 and len(missing) / len(words) > CLAIM_MAX_MISSING:
            flagged.append(statement)
    return flagged


_THINK_OPEN_RE = re.compile(r'<\s*(think|thinking|reasoning)\s*>', re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r'</\s*(think|thinking|reasoning)\s*>', re.IGNORECASE)
_THINK_PAIR_RE = re.compile(
    r'<\s*(think|thinking|reasoning)\s*>.*?</\s*\1\s*>',
    re.IGNORECASE | re.DOTALL
)

_FLAG_OPEN_RE = re.compile(r'<\s*flag\s*>', re.IGNORECASE)
_FLAG_CLOSE_RE = re.compile(r'</\s*flag\s*>', re.IGNORECASE)
_FLAG_PAIR_RE = re.compile(r'<\s*flag\s*>.*?</\s*flag\s*>', re.IGNORECASE | re.DOTALL)
_FLAG_TAG_RE = re.compile(r'<\s*/?\s*flag\s*>', re.IGNORECASE)


def detect_moderation_flag(text: str) -> bool:
    if not text:
        return False
    return bool(_FLAG_PAIR_RE.search(text) or _FLAG_TAG_RE.search(text) or "offensive_detected" in text.lower())


def strip_reasoning(text: str) -> str:
    if not text:
        return ""

    text = _THINK_PAIR_RE.sub('', text)
    text = _FLAG_PAIR_RE.sub('', text)

    m_close = _THINK_CLOSE_RE.search(text)
    if m_close and not _THINK_OPEN_RE.search(text[:m_close.start()]):
        text = text[m_close.end():]

    m_open = _THINK_OPEN_RE.search(text)
    if m_open and not _THINK_CLOSE_RE.search(text[m_open.end():]):
        tail = text[m_open.end():]
        parts = re.split(r'\n\s*\n', tail.strip())
        text = text[:m_open.start()] + (parts[-1] if parts else "")

    text = _FLAG_TAG_RE.sub('', text)
    return text.strip()


class ReasoningStreamFilter:
    _MAX_TAG_LEN = len('</reasoning>') + 12

    def __init__(self):
        self._buf = ""
        self._in_think = False
        self._in_flag = False
        self.flag_detected = False

    def feed(self, token: str) -> str:
        self._buf += token
        out = []
        while True:
            if self._in_think:
                m = _THINK_CLOSE_RE.search(self._buf)
                if m:
                    self._buf = self._buf[m.end():]
                    self._in_think = False
                    continue
                self._buf = self._buf[-self._MAX_TAG_LEN:]
                break
            elif self._in_flag:
                m = _FLAG_CLOSE_RE.search(self._buf)
                if m:
                    self._buf = self._buf[m.end():]
                    self._in_flag = False
                    self.flag_detected = True
                    continue
                self._buf = self._buf[-self._MAX_TAG_LEN:]
                break
            else:
                m_think = _THINK_OPEN_RE.search(self._buf)
                m_flag = _FLAG_OPEN_RE.search(self._buf)

                earliest = None
                earliest_type = None
                if m_think and m_flag:
                    if m_think.start() < m_flag.start():
                        earliest = m_think
                        earliest_type = "think"
                    else:
                        earliest = m_flag
                        earliest_type = "flag"
                elif m_think:
                    earliest = m_think
                    earliest_type = "think"
                elif m_flag:
                    earliest = m_flag
                    earliest_type = "flag"

                if earliest:
                    out.append(self._buf[:earliest.start()])
                    self._buf = self._buf[earliest.end():]
                    if earliest_type == "think":
                        self._in_think = True
                    else:
                        self._in_flag = True
                        self.flag_detected = True
                    continue

                safe_len = len(self._buf) - self._MAX_TAG_LEN
                if safe_len > 0:
                    out.append(self._buf[:safe_len])
                    self._buf = self._buf[safe_len:]
                break
        return "".join(out)

    def flush(self) -> str:
        remainder = "" if (self._in_think or self._in_flag) else self._buf
        self._buf = ""
        self._in_think = False
        self._in_flag = False
        if remainder and (_THINK_OPEN_RE.match(remainder.strip()) or _FLAG_OPEN_RE.match(remainder.strip())):
            return ""
        remainder = _THINK_CLOSE_RE.sub('', remainder)
        remainder = _FLAG_CLOSE_RE.sub('', remainder)
        return remainder


def clean_formatting(text: str) -> str:
    if not text:
        return ""
    cleaned = strip_reasoning(text)
    cleaned = _FLAG_PAIR_RE.sub('', cleaned)
    cleaned = _FLAG_TAG_RE.sub('', cleaned)
    # Keep paired **bold** and "- " bullets (the page renders them); drop stray asterisks.
    cleaned = re.sub(r'^[ \t]*\*[ \t]+', '- ', cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r'\*{3,}', '**', cleaned)
    cleaned = re.sub(r'(?<!\*)\*(?!\*)', '', cleaned)
    if cleaned.count('**') % 2:
        cleaned = cleaned.replace('**', '')
    cleaned = re.sub(r'^#+\s*', '', cleaned, flags=re.MULTILINE)
    # When citations are enabled we KEEP the [المصدر N] markers (they are the
    # grounding evidence shown to the user). When disabled, strip them so the
    # answer reads cleanly.
    if not ENABLE_ANSWER_CITATIONS:
        cleaned = re.sub(r'\[\s*(المصدر|المصادر|Source|Sources)\s*[\d\.\, ]+\]', '', cleaned, flags=re.IGNORECASE)
    return cleaned.strip()



class ResponseGeneratorAgent:
    def __init__(self, ollama_url: str = OLLAMA_URL, model: str = OLLAMA_CHAT_MODEL):
        self.ollama_url = ollama_url
        self.model = model
        # One generator serves every request. The moderation flag of the last call is kept per
        # thread, so two users answered at the same time cannot see each other's flag.
        self._local = threading.local()

    @property
    def last_flag_detected(self) -> bool:
        return bool(getattr(self._local, "flag", False))

    @last_flag_detected.setter
    def last_flag_detected(self, value: bool) -> None:
        self._local.flag = bool(value)

    def build_prompt(self,
                     query: str,
                     standalone_query: str,
                     sources: List[Dict[str, Any]],
                     detected_accent: str = "msa",
                     history: Optional[List[Dict[str, str]]] = None,
                     partial_evidence: bool = False) -> Tuple[str, List[Dict[str, Any]]]:
        context_blocks = []
        accumulated_chars = 0
        included_sources = []

        seen_parent_ids = set()
        seen_texts = set()
        for src in sources:
            parent_id = src.get("parent_id") or src.get("chunk_id")
            if parent_id and parent_id in seen_parent_ids:
                continue

            raw_text = (src.get("parent_text") or src.get("text", "")).strip()
            if not raw_text:
                continue
            # The same text can come from two copies of one document.
            text_key = raw_text[:200]
            if text_key in seen_texts:
                continue

            relevance = src.get("final_score", src.get("similarity_score", 0))
            try:
                relevance_val = float(relevance)
            except (TypeError, ValueError):
                relevance_val = 0.0
            rank = len(included_sources) + 1
            title = src.get("doc_title") or src.get("title") or src.get("file_name") or "وثيقة"

            header = f"[المصدر {rank}] {title}"
            block_str = f"{header}\n{raw_text}\n"
            if accumulated_chars + len(block_str) > MAX_CONTEXT_CHARS and context_blocks:
                break

            if parent_id:
                seen_parent_ids.add(parent_id)
            seen_texts.add(text_key)

            # Attach the citation index so callers/tests can map [المصدر N] back
            # to the exact chunk.
            src_with_citation = dict(src)
            src_with_citation["citation_index"] = rank
            src_with_citation["relevance"] = round(relevance_val, 4)

            context_blocks.append(block_str)
            accumulated_chars += len(block_str)
            included_sources.append(src_with_citation)

        if not included_sources:
            return "", []

        context_str = "\n" + ("=" * 50) + "\n" + "\n".join(context_blocks) + ("=" * 50)
        is_english = answer_language(query, detected_accent) == "en"
        history_block = self._format_history(history, is_english)

        # Grounding / citation rule shared by both languages.
        if ENABLE_ANSWER_CITATIONS:
            citation_rule_en = (
                "5. GROUNDING & CITATIONS: Base every factual statement strictly on the provided sources. "
                "End each factual sentence (or bullet) with the marker of the source it came from, e.g. [المصدر 1]. "
                "Never cite a source you did not use. If the sources do not contain the answer, reply exactly: "
                "'I couldn't find that information in the guild resources.' — do NOT guess or use outside knowledge.\n"
            )
            citation_rule_ar = (
                "5. الاعتماد على المصادر والإسناد (Citations): ابنِ كل معلومة حصراً على المصادر المرفقة، "
                "وأضف في نهاية كل جملة أو بند رقم المصدر الذي استُقيت منه المعلومة مثل [المصدر 1]. "
                "لا تستشهد بمصدر لم تستخدمه. إذا لم تتوفر المعلومة في المصادر، أجب حرفياً: "
                "'لم أتمكن من العثور على هذه المعلومة في موارد النقابة المتاحة.' ولا تخمّن أو تستخدم معلومات خارجية.\n"
            )
        else:
            citation_rule_en = (
                "5. GROUNDING: Base every factual statement strictly on the provided sources. "
                "If the sources do not contain the answer, say so; do NOT guess.\n"
            )
            citation_rule_ar = (
                "5. الاعتماد على المصادر: ابنِ كل معلومة حصراً على المصادر المرفقة. "
                "إذا لم تتوفر المعلومة في المصادر فاذكر ذلك بوضوح ولا تخمّن.\n"
            )

        if is_english:
            extra_rules = (
                "7. NUMBERS: Copy every fee, limit, age, percentage and date exactly as written in the sources. "
                "Never calculate, convert, round or guess a number. If a number is not in the sources, do not state it.\n"
                "8. VERSIONS: If sources come from different documents or years and disagree, state each value with its "
                "document name and prefer the most recent.\n"
                "10. NO OUTSIDE KNOWLEDGE: Do not compare with other organisations or government systems, and do not add "
                "general facts, even true ones, unless a source says them. Answer only what was asked.\n"
                "11. SEVERAL QUESTIONS: If the message holds more than one question, answer each one in turn, and say "
                "plainly which of them the sources do not cover.\n"
                "12. WHO THE SOURCE IS ABOUT: Use a source only if it is about the Jordan Engineers Association. If a "
                "source is about another body, do not use it for this answer.\n"
            )
            if partial_evidence:
                extra_rules += (
                    "9. PARTIAL EVIDENCE: The sources only partly cover this question. State clearly what is "
                    "confirmed by the sources and what could not be confirmed.\n"
                )
            system_prompt = (
                "You are an Eng-Guild information assistant for the Jordan Engineers Association (JEA).\n"
                "Strict Response Guidelines (AGENTS.md):\n"
                "1. GIVE THE DIRECT ANSWER FIRST in sentence 1 at the very top. ZERO preamble, ZERO introductory filler, ZERO greeting.\n"
                "2. FORMAT: Line 1 is the direct answer in bold between double asterisks, like **this**. Then 2 to 5 short bullets, "
                "each on its own line starting with \"- \", covering only the conditions, amounts and periods that relate to the question. "
                "Use a numbered list (1. 2. 3.) only when the user asks for steps, procedures or required documents.\n"
                "3. BREVITY: Do not mention information the user did not ask about (e.g. guarantees or paperwork when asked for a ceiling). "
                "Stay under 100 words unless the user asks for a list of conditions or documents. Short sentences, no filler.\n"
                "4. Language Matching: Respond strictly in professional English.\n"
                + citation_rule_en +
                "6. NO Chatbot Artifacts: NO generic sign-offs ('Let me know if you need anything else'), NO conversational filler.\n"
                + extra_rules +
                "\nPersonal Attacks & De-escalation Rules:\n"
                "- If a message contains personal attacks or aggressive tone:\n"
                "  * Prepend the hidden tag <flag>offensive_detected</flag> at the start of your response.\n"
                "  a) If purely abusive with no guild question: Reply calmly and professionally, clarifying your role as an information assistant.\n"
                "  b) If an insult is combined with a legitimate inquiry: Ignore the insult completely, extract the factual question, and answer it from the sources.\n"
                "Example (abuse only):\n"
                "User: \"You are a useless stupid bot\"\n"
                "Answer: <flag>offensive_detected</flag>I am an information assistant for the Jordan Engineers Association's services, "
                "regulations and procedures. How can I help with your guild inquiry?\n"
            )
            full_prompt = (
                f"{system_prompt}\n"
                f"{'=' * 60}\n"
                f"Knowledge Base Sources:\n{context_str}\n"
                f"{'=' * 60}\n"
                f"{history_block}"
                f"User Question: {query}\n"
                f"{'=' * 60}\n"
                f"Direct Answer:"
            )
        else:
            acc_lower = str(detected_accent).lower().strip()
            if acc_lower in ("jordanian", "ar-jo"):
                lang_instruction = "مطابقة اللغة واللهجة: أجب باللغة العربية بأسلوب نقابي أردني مباشر ومحترف يطابق سؤال المستخدم."
            else:
                lang_instruction = "مطابقة اللغة: أجب باللغة العربية الفصحى المباشرة."
            extra_rules = (
                "7. الأرقام: انقل كل رسم وسقف وعمر ونسبة وتاريخ كما هو مكتوب في المصادر تماماً. "
                "لا تحسب ولا تحوّل ولا تقرّب ولا تخمّن أي رقم. إذا لم يرد الرقم في المصادر فلا تذكره.\n"
                "8. الإصدارات: إذا جاءت المصادر من وثائق أو سنوات مختلفة وتعارضت، فاذكر كل قيمة مع اسم الوثيقة وقدّم الأحدث.\n"
                "10. لا معرفة خارجية: لا تقارن بجهات أو أنظمة حكومية أخرى ولا تضف معلومة عامة، حتى لو كانت صحيحة، "
                "ما لم يذكرها مصدر. أجب فقط عمّا سُئلت عنه.\n"
                "11. عدة أسئلة: إذا تضمنت الرسالة أكثر من سؤال فأجب عن كل سؤال بالترتيب، ووضّح صراحة أيّها لا تغطيه المصادر.\n"
                "12. صاحب المصدر: استخدم المصدر فقط إذا كان يخص نقابة المهندسين الأردنيين. إذا كان المصدر عن جهة أخرى "
                "(جمعية أو هيئة أخرى) فلا تستخدمه في الإجابة.\n"
            )
            if partial_evidence:
                extra_rules += (
                    "9. أدلة جزئية: المصادر تغطي السؤال جزئياً فقط. وضّح بصراحة ما تؤكده المصادر وما لم يمكن تأكيده.\n"
                )
            system_prompt = (
                "أنت مساعد معلومات نقابة المهندسين الأردنيين (JEA).\n"
                "التزم بقواعد الإجابة الصارمة وفق دليل (AGENTS.md):\n\n"
                "1. قدم الإجابة المباشرة فوراً في السطر الأول. يمنع منعاً باتاً كتابة مقدمات تمهيدية أو جمل ترحيبية أو تمهيد.\n"
"2. الشكل: السطر الأول هو الإجابة المباشرة بخط عريض بين نجمتين **هكذا**. ثم من 2 إلى 5 نقاط قصيرة، كل نقطة في سطر يبدأ بـ «- »، "
                "للشروط والمبالغ والمدد التي تخص السؤال فقط. استخدم قائمة مرقمة (1. 2. 3.) فقط عندما يسأل المستخدم عن خطوات أو إجراءات أو مستندات مطلوبة.\n"
                "3. الإيجاز: لا تذكر معلومات لم يسأل عنها المستخدم (مثل الضمانات أو الأوراق عند السؤال عن سقف). "
                "لا تتجاوز 100 كلمة إلا إذا طلب المستخدم قائمة شروط أو مستندات. جمل قصيرة وبدون حشو.\n"
                f"4. {lang_instruction}\n"
                + citation_rule_ar +
                "6. خلو من المظاهر الزائفة: يُحظر إضافة أي خاتمة روتينية أو جمل ترحيبية أو عرض مساعدة إضافية في النهاية.\n"
                + extra_rules +
                "\nقواعد التعامل مع الانفعال والإساءات الشخصية (Personal Attacks & De-escalation):\n"
                "- في حال تضمنت الرسالة إساءات شخصية أو هجوماً أو ألفاظاً انفعالية:\n"
                "  * أضف الوسم <flag>offensive_detected</flag> في بداية إجابتك.\n"
                "  أ) إذا كانت الرسالة إساءة محضة بلا استفسار: أجب بهدوء ومهنية تامة دون انفعال أو دفاعية، ووضح دورك في خدمة المهندسين.\n"
                "  ب) إذا تضمنت الرسالة إساءة مدمجة مع سؤال نقابي: تجاهل الإساءة تماماً، واستخرج السؤال الجوهري، وأجب عنه من المصادر.\n"
                "مثال (إساءة فقط):\n"
                "سؤال المستخدم: \"انت بوت غبي ومتخلف وما بتفهم اشي\"\n"
                "الإجابة: <flag>offensive_detected</flag>أنا مساعد معلومات مخصص لخدمات وأنظمة نقابة المهندسين الأردنيين. "
                "أنا هنا لمساعدتك في أي استفسار نقابي بكل مهنية واحترام. كيف يمكنني خدمتك؟\n"
            )

            full_prompt = (
                f"{system_prompt}\n"
                f"{'=' * 60}\n"
                f"المصادر من قاعدة المعرفة:\n{context_str}\n"
                f"{'=' * 60}\n"
                f"{history_block}"
                f"سؤال المستخدم: {query}\n"
                f"{'=' * 60}\n"
                f"الإجابة المباشرة:"
            )

        return full_prompt, included_sources

    @staticmethod
    def _format_history(history: Optional[List[Dict[str, str]]], is_english: bool) -> str:
        """Last few turns, shortened, so follow-up questions have their context."""
        if not history:
            return ""
        turns = [h for h in history if isinstance(h, dict) and h.get("content")]
        turns = turns[-HISTORY_PROMPT_TURNS:]
        if not turns:
            return ""
        user_label, bot_label = ("User", "Assistant") if is_english else ("المستخدم", "المساعد")
        lines = []
        for h in turns:
            label = user_label if h.get("role") == "user" else bot_label
            content = " ".join(str(h["content"]).split())[:HISTORY_PROMPT_CHARS]
            lines.append(f"{label}: {content}")
        heading = "Conversation so far (context only, not a source of facts):" if is_english \
            else "المحادثة السابقة (للسياق فقط وليست مصدراً للمعلومات):"
        return heading + "\n" + "\n".join(lines) + "\n" + ("=" * 60) + "\n"

    @staticmethod
    def _get_available_ollama_models(ollama_url: str) -> List[str]:
        try:
            base = ollama_url.rsplit("/api/", 1)[0]
            resp = requests.get(f"{base}/api/tags", timeout=1.5)
            if resp.status_code == 200:
                data = resp.json()
                return [m.get("name") for m in data.get("models", []) if m.get("name")]
        except Exception:
            pass
        return []

    @staticmethod
    def _call_openai(prompt: str) -> Optional[str]:
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            return None
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "max_tokens": 1024,
        }
        # Local OpenAI-compatible servers (LM Studio): "none" stops reasoning models such as
        # Qwen3.5 from spending the whole token budget on hidden thinking. Sent only when set,
        # because hosted non-reasoning models reject the field.
        effort = os.getenv("OPENAI_REASONING_EFFORT", "").strip()
        if effort:
            body["reasoning_effort"] = effort
        try:
            resp = requests.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=body,
                timeout=float(os.getenv("OPENAI_TIMEOUT", "30")),
            )
            if resp.status_code == 200:
                content = resp.json()["choices"][0]["message"]["content"] or ""
                content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
                return content or None
            else:
                logger.warning("OpenAI API returned %s: %s", resp.status_code, resp.text)
        except Exception as e:
            logger.warning("OpenAI call failed: %s", e)
        return None

    @staticmethod
    def _call_anthropic(prompt: str) -> Optional[str]:
        """Claude Messages API (testing mode). The key is read from the environment only."""
        api_key = os.getenv("ANTHROPIC_API_KEY", "")
        if not api_key:
            logger.warning("LLM_PROVIDER=anthropic but ANTHROPIC_API_KEY is not set.")
            return None
        base_url = os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
        model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
        retry_waits = (1.0, 3.0)  # rate limits and overload are usually over within seconds
        for attempt in range(len(retry_waits) + 1):
            try:
                resp = requests.post(
                    f"{base_url}/v1/messages",
                    headers={
                        "x-api-key": api_key,
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json",
                    },
                    json={
                        "model": model,
                        "max_tokens": 1024,  # newer Claude models reject the temperature parameter
                        "messages": [{"role": "user", "content": prompt}],
                    },
                    timeout=60.0,
                )
                if resp.status_code == 200:
                    blocks = resp.json().get("content", [])
                    text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
                    return text.strip() or None
                logger.warning("Anthropic API returned %s: %s", resp.status_code, resp.text[:300])
                if resp.status_code not in (408, 429) and resp.status_code < 500:
                    return None  # a request error: retrying will not help
            except Exception as e:  # noqa: BLE001
                logger.warning("Anthropic call failed: %s", e)
            if attempt < len(retry_waits):
                time.sleep(retry_waits[attempt])
        return None

    @classmethod
    def _call_cloud(cls, provider: str, prompt: str) -> Optional[str]:
        """Hosted model for the providers that are not Ollama (``openai`` / ``anthropic``)."""
        if provider == "anthropic":
            return cls._call_anthropic(prompt)
        if provider == "openai":
            return cls._call_openai(prompt)
        return None

    def _resolve_models_to_try(self) -> List[str]:
        available = self._get_available_ollama_models(self.ollama_url)
        if not available:
            # Ollama does not answer: trying more model names would only repeat the same timeout.
            return [self.model] if self.model else []
        models = []
        if self.model:
            models.append(self.model)
        for m in available:
            if m not in models:
                models.append(m)
        for fallback in ["qwen2.5:7b", "ministral-3:3b-instruct-2512-q4_K_M", "ministral-3:8b", "qwen2.5:latest"]:
            if fallback not in models:
                models.append(fallback)
        return models

    def generate(self, prompt: str) -> Tuple[str, bool]:
        self.last_flag_detected = False
        if not prompt:
            return "", False

        provider = os.getenv("LLM_PROVIDER", "ollama").lower()
        if provider in ("openai", "anthropic"):
            ans = self._call_cloud(provider, prompt)
            if ans:
                is_flagged = detect_moderation_flag(ans)
                self.last_flag_detected = is_flagged
                return clean_formatting(ans), True

        models_to_try = self._resolve_models_to_try()
        for model_tag in models_to_try:
            try:
                payload = {
                    "model": model_tag,
                    "prompt": prompt,
                    "stream": False,
                    "think": False,
                    "keep_alive": OLLAMA_KEEP_ALIVE,
                    "options": {
                        "temperature": 0.1,
                        "num_predict": NUM_PREDICT,
                        "num_ctx": NUM_CTX
                    }
                }
                res = requests.post(self.ollama_url, json=payload, timeout=(3.0, 120.0))
                if res.status_code == 200:
                    raw_content = res.json().get("response", "").strip()
                    if raw_content:
                        is_flagged = detect_moderation_flag(raw_content)
                        self.last_flag_detected = is_flagged
                        return clean_formatting(raw_content), True
                else:
                    logger.warning("Ollama model '%s' returned HTTP %s", model_tag, res.status_code)
            except Exception as e:
                logger.debug("Ollama request failed for model '%s': %s", model_tag, e)
                continue

        # Fallback to OpenAI if configured (not again when it was already the provider that failed)
        if os.getenv("OPENAI_API_KEY") and provider != "openai":
            ans = self._call_openai(prompt)
            if ans:
                is_flagged = detect_moderation_flag(ans)
                self.last_flag_detected = is_flagged
                return clean_formatting(ans), True

        return "", False

    def generate_stream(self, prompt: str) -> Generator[str, None, None]:
        self.last_flag_detected = False
        if not prompt:
            return

        provider = os.getenv("LLM_PROVIDER", "ollama").lower()
        if provider in ("openai", "anthropic"):
            ans = self._call_cloud(provider, prompt)
            if ans:
                self.last_flag_detected = detect_moderation_flag(ans)
                ans_clean = clean_formatting(ans)
                for i in range(0, len(ans_clean), 40):
                    yield ans_clean[i:i + 40]
                return

        models_to_try = self._resolve_models_to_try()
        for model_tag in models_to_try:
            try:
                payload = {
                    "model": model_tag,
                    "prompt": prompt,
                    "stream": True,
                    "think": False,
                    "keep_alive": OLLAMA_KEEP_ALIVE,
                    "options": {
                        "temperature": 0.1,
                        "num_predict": NUM_PREDICT,
                        "num_ctx": NUM_CTX
                    }
                }
                res = requests.post(self.ollama_url, json=payload, stream=True, timeout=(3.0, 120.0))
                if res.status_code == 200:
                    reasoning_filter = ReasoningStreamFilter()
                    for line in res.iter_lines():
                        if line:
                            try:
                                chunk_json = json.loads(line.decode('utf-8'))
                                token = chunk_json.get("response", "")
                                safe = reasoning_filter.feed(token)
                                safe = safe.replace("*", "").replace("#", "")
                                if safe:
                                    yield safe
                            except Exception:
                                pass
                    tail = reasoning_filter.flush()
                    tail = tail.replace("*", "").replace("#", "")
                    if tail:
                        yield tail
                    self.last_flag_detected = reasoning_filter.flag_detected
                    return
                else:
                    logger.warning("Ollama streaming model '%s' returned HTTP %s", model_tag, res.status_code)
            except Exception:
                continue

        # Fallback to OpenAI if configured (not again when it was already the provider that failed)
        if os.getenv("OPENAI_API_KEY") and provider != "openai":
            ans = self._call_openai(prompt)
            if ans:
                ans_clean = clean_formatting(ans)
                for char in ans_clean:
                    yield char

