import json
import logging
import os
import re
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
    REQUEST_TIMEOUT,
)
from src.normalization import light_clean_arabic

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


_MEMBERSHIP_QUERY_RE = re.compile(
    r"\b(?:انتساب|الانتساب|تسجيل|التسجيل|انضمام|عضوية جديدة|خريج|خريجين)\b",
    re.IGNORECASE,
)
_CONTRADICTORY_MEMBERSHIP_RE = re.compile(
    r"(?:عضوية\s+سارية(?:\s+المفعول)?|مسدداً\s+اشتراكاته|مسددا\s+اشتراكاته|المرتبة\s+المطلوبة|مرتبة\s+مهندس)",
    re.IGNORECASE,
)


def validate_answer(
    answer: str, included_sources: List[Dict[str, Any]], query: Optional[str] = None
) -> Dict[str, Any]:
    """Check a generated answer against the sources it was given.

    Deterministic checks:
      * every ``[المصدر N]`` must point to a source that was actually provided;
      * every number in the answer (fees, limits, ages, years...) must also
        appear in the provided sources. Numbers are where a wrong answer hurts;
      * no logical contradictions (e.g. requiring active membership or ranks to join/register).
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

    contradictions: List[str] = []
    if query and _MEMBERSHIP_QUERY_RE.search(query):
        # Allow home-country syndicate membership reference for Arab/foreign engineers
        is_home_country_syndicate = bool(re.search(
            r"عضوية(?:\s+سارية(?:\s+المفعول)?)?\s+(?:في\s+)?(?:نقابة(?:\s+المهندسين)?\s+في\s+)?بلد",
            answer or "",
            re.IGNORECASE
        ))
        if _CONTRADICTORY_MEMBERSHIP_RE.search(answer or "") and not is_home_country_syndicate:
            contradictions.append("membership_prerequisite_contradiction")

    # Strict Entity-Fee Binding check:
    ans_text = answer or ""
    q_text = query or ""

    is_jordanian_q = bool(re.search(r"\b(?:أردني|اردني|أردنيين|اردنيين)\b", q_text))
    is_foreign_q = bool(re.search(r"\b(?:أجنبي|اجنبي|أجانب|اجانب|غير عربي|وافد|وافدين)\b", q_text))
    if not is_jordanian_q and re.search(r"\b(?:ألماني|الماني|أمريكي|امريكي|بريطاني|فرنسي|تركي)\b", q_text):
        is_foreign_q = True

    is_arab_q = bool(re.search(r"\b(?:عربي|عرب)\b", q_text))
    if not is_jordanian_q and re.search(r"\b(?:مصري|سوري|لبناني|عراقي|فلسطيني)\b", q_text):
        is_arab_q = True

    if is_foreign_q and not is_jordanian_q and not is_arab_q:
        if re.search(r"\b136\b|\b75\b", ans_text):
            contradictions.append("foreign_engineer_assigned_jordanian_fee")
        if re.search(r"\b200\b", ans_text) and not re.search(r"\b600\b", ans_text):
            contradictions.append("foreign_engineer_assigned_arab_fee")
    elif is_arab_q and not is_jordanian_q and not is_foreign_q:
        if re.search(r"\b136\b|\b75\b", ans_text):
            contradictions.append("arab_engineer_assigned_jordanian_fee")
        if re.search(r"\b600\b|\b300\b", ans_text) and not re.search(r"\b200\b", ans_text):
            contradictions.append("arab_engineer_assigned_foreign_fee")
    elif is_jordanian_q and not is_foreign_q and not is_arab_q:
        if re.search(r"\b600\b|\b200\b", ans_text):
            contradictions.append("jordanian_assigned_foreign_or_arab_fee")

    return {
        "ok": not bad_citations and not unsupported and not contradictions,
        "bad_citations": sorted(set(bad_citations)),
        "unsupported_numbers": unsupported,
        "contradictions": contradictions,
    }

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


_INTERNAL_SCENARIO_CODE_RE = re.compile(
    r"(?:حسب\s+وثيقة\s+|وفق\s+وثيقة\s+|في\s+وثيقة\s+|وثيقة\s+)?\b[A-Z]{3}-\d{2}\b(?:\s*:\s*)?",
    re.IGNORECASE,
)
_STATUS_TAG_RE = re.compile(
    r"\[\s*(?:تحويل\s+لموظف|منشور\s+على\s+الموقع|يلزم\s+تأكيد\s+النقابة|يحتاج\s+توضيحاً)\s*\]",
    re.IGNORECASE,
)
_ESCALATION_METADATA_RE = re.compile(
    r"(?:⇢\s*)?التحويل\s+(?:إلى|الى)\s*:[^\n]*",
    re.IGNORECASE,
)
_ESCALATION_STAFF_PAYLOAD_RE = re.compile(
    r"ما\s*(?:يُرسَل|يرسل)\s*للموظف\s*:[^\n]*",
    re.IGNORECASE,
)


def clean_formatting(text: str) -> str:
    if not text:
        return ""
    cleaned = strip_reasoning(text)
    cleaned = _FLAG_PAIR_RE.sub('', cleaned)
    cleaned = _FLAG_TAG_RE.sub('', cleaned)
    cleaned = _STATUS_TAG_RE.sub('', cleaned)
    cleaned = _INTERNAL_SCENARIO_CODE_RE.sub('', cleaned)
    cleaned = _ESCALATION_METADATA_RE.sub('', cleaned)
    cleaned = _ESCALATION_STAFF_PAYLOAD_RE.sub('', cleaned)
    cleaned = re.sub(r'\*+', '', cleaned)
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
        self.last_flag_detected: bool = False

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
                "7. NUMBERS & FINANCIAL DATA: Copy every fee, limit, age, percentage, duration and date exactly as written in the provided sources. "
                "Never calculate, convert, round or guess a number. Never cross-contaminate figures between categories.\n"
                "8. VERSIONS: If sources come from different documents or years and disagree, state each value with its "
                "document name and prefer the most recent.\n"
                "10. MULTI-ENTITY DISAMBIGUATION & CONTEXT BINDING:\n"
                "   - Carefully identify the exact category or categories inquired about (Jordanian, Arab, Egyptian, Foreign, German, trainee, consultant, etc.).\n"
                "   - Bind each category strictly to its matching document in the sources and extract its conditions and fees solely from that document.\n"
                "   - If multiple categories are compared (e.g. 'one is Egyptian, the other German'), address each category distinctly in its own section with its specific requirements and fees.\n"
                "   - NEVER state that membership or registration is 'restricted to Jordanians only' when official regulations exist in the sources for non-Jordanians.\n"
                "   - For follow-up questions (e.g. 'how much are the fees?' or 'can someone apply for me?'), resolve them using the entity established in the conversation context.\n"
                "   - Joining/Registration is for new graduates; NEVER require prior active membership or dues payment for new applicants. Ranks and active membership belong to promotions.\n"
                "11. PROXY SUBMISSION: When asked if someone can apply on their behalf ('can someone submit for me?'), state that submission can be made directly by the applicant or via a valid legal power of attorney (وكالة عدلية) or syndicate liaison offices according to syndicate guidelines.\n"
                "12. MEMBER SERVICES GUIDELINES:\n"
                "   - Unified App First: If a service is available on the JEA Mobile App, direct the member to it.\n"
                "   - Staff Escalation: When a personal financial status, pending claim, or unlisted policy requires human action, offer escalation to the designated syndicate department.\n"
                "   - Security & Privacy: Never request passwords or full credit card numbers.\n"
                "   - Emergencies: Medical emergencies are prioritized immediately; bereavement cases are addressed with compassionate brevity.\n"
                "13. PROHIBITED ARTIFACTS: Never mention internal scenario codes (like MEM-01, HLT-02) or administrative tags like '[تحويل لموظف]'. "
                "Never output administrative routing metadata lines such as '⇢ التحويل إلى: ...' or 'ما يرسل للموظف: ...' in the user-facing text. "
                "When an inquiry requires staff follow-up, state naturally that you can transfer the request to the designated department/employee for review, and the system will automatically handle the escalation ticket.\n"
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
                "2. Mandatory Structure: Direct Answer -> Essential Details -> Actionable Next Steps.\n"
                "3. Short Sentences & Maximum Density: Write using short, concise sentences. Retain maximum factual detail while eliminating fluff.\n"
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
                "7. الأرقام والبيانات المالية: انقل كل رسم وسقف وعمر ونسبة ومدة وتاريخ كما هو مكتوب في المصادر المرفقة تماماً وحصراً. "
                "لا تحسب ولا تحوّل ولا تقرّب ولا تخمّن أي رقم، ولا تخلط أرقام أو شروط فئة بفئة أخرى إطلاقاً.\n"
                "8. الإصدارات والتعارض: إذا جاءت المصادر من وثائق أو سنوات مختلفة وتعارضت، فاذكر كل قيمة مع اسم الوثيقة وقدّم الأحدث.\n"
                "10. التمييز الذكي بين الكيانات والفئات ومطابقة السياق (Entity Disambiguation & Context Binding):\n"
                "   - حلل السؤال والمحادثة بدقة لتحديد الفئة أو الفئات المقصودة (أردني، عربي مثل المصري/السوري، أجنبي مثل الألماني/الأمريكي، خريج جامعة أردنية، خريج جامعة أجنبية، متدرب، استشاري، إلخ).\n"
                "   - طابق كل فئة مع الوثيقة الخاصة بها في نصوص المصادر، واستخرج شروطها ورسومها وإجراءاتها من وثيقتها حصراً.\n"
                "   - إذا سأل المستخدم عن فئات متعددة أو قارن بينها (مثال: 'وصاحبي مصري وصاحبي الثاني ألماني'):\n"
                "     * فصّل الإجابة لكل فئة في بند مستقل ومحدد، مستخرجاً الشروط والرسوم الخاصة بها من وثيقتها.\n"
                "     * يُحظر تماماً الادعاء بأن الخدمة أو الانتساب 'محصور بالأردنيين فقط' إذا كانت المصادر تتضمن وثائق أو شروطاً لغير الأردنيين.\n"
                "   - في الأسئلة التابعة (مثل: 'كم الرسوم؟' أو 'يقدر حدا يقدم عني؟')، التزم بالفئة موضوع الحديث في المحادثة السابقة واستخرج رسومها وطريقة تقديمها من وثيقتها.\n"
                "   - 'الانتساب أو التسجيل': يقصد به دائماً انضمام المهندس كعضو جديد للنقابة. يُحظر تماماً اشتراط العضوية المسبقة أو تسديد الاشتراكات السنوية للانتساب الجديد، فشروط 'عضوية سارية ومسدداً لاشتراكاته' تخص فقط ترقية المراتب الهندسية للأعضاء القدامى.\n"
                "11. آلية التقديم والإنابة: عند السؤال عن إمكانية تقديم شخص آخر للمعاملة ('يقدر حدا يقدم عني؟' أو 'هل الحضور شخصي؟')، بيّن أن التقديم يتم من صاحب الطلب مباشرة أو بموجب وكالة عدلية سارية المفعول وحسب الأصول (أو بتفويض عبر مكاتب ارتباط النقابة) وفق تعليمات النقابة.\n"
                "12. قواعد سيناريوهات خدمات الأعضاء (دليل 2026):\n"
                "   - التوجيه للتطبيق أولاً: إذا كانت الخدمة متاحة في تطبيق النقابة الموحد (JEA)، وجّه العضو إليها واذكر اسمها ومكانها.\n"
                "   - التحويل للموظف: عند الحاجة لمتابعة معاملة شخصية، أو مبالغ معلقة، أو استثناءات، أو وفاة/عجز، أو غياب المعلومة في المصادر، اعرض تحويل الطلب للقسم المعني.\n"
                "   - أمان البيانات: لا تطلب ولا تخزن كلمات المرور أو أرقام البطاقات المصرفية.\n"
                "   - الحالات الطارئة والحساسة: الطوارئ الطبية تُعامل بفورية وتوجيه للمستشفى؛ وحالات الوفاة بلغة مواسية وبأقل عدد من الأسئلة.\n"
                "13. يُحظر تماماً ذكر رموز السيناريوهات الداخلية مثل (MEM-01, HLT-02, APP-03) أو تصنيفاتها مثل (تحويل لموظف, منشور على الموقع) أو قول 'حسب وثيقة كذا'، "
                "كما يُحظر تماماً نقل أسطر التوجيه الإداري مثل (⇢ التحويل إلى: ...) أو (ما يرسل للموظف: ...) في نص الإجابة للمستخدم. "
                "إذا تطلبت الحالة متابعة موظف، وضّح بمهنية أنك تستطيع تحويل ملفه أو طلبه إلى القسم المعني ليدرسه، وسيقوم النظام بعرض تذكرة الدعم للمتابعة.\n"
            )
            if partial_evidence:
                extra_rules += (
                    "9. أدلة جزئية: المصادر تغطي السؤال جزئياً فقط. وضّح بصراحة ما تؤكده المصادر وما لم يمكن تأكيده.\n"
                )
            system_prompt = (
                "أنت مساعد معلومات نقابة المهندسين الأردنيين (JEA).\n"
                "التزم بقواعد الإجابة الصارمة وفق دليل (AGENTS.md):\n\n"
                "1. قدم الإجابة المباشرة فوراً في السطر الأول. يمنع منعاً باتاً كتابة مقدمات تمهيدية أو جمل ترحيبية أو تمهيد.\n"
                "2. الهيكل الإجباري للإجابة: [الإجابة المباشرة] ← [التفاصيل الجوهرية والنقاط الأساسية] ← [الخطوات أو الإجراءات العملية التالية].\n"
                "3. الجمل القصيرة والكثافة العالية: اكتب في جمل قصيرة ومباشرة، وحافظ على جميع التفاصيل والمعلومات الدقيقة مع إلغاء الكلمات الزائدة الحشو.\n"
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
        try:
            resp = requests.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                    "max_tokens": 1024,
                },
                timeout=30.0,
            )
            if resp.status_code == 200:
                content = resp.json()["choices"][0]["message"]["content"]
                return content.strip()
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
        logger.info("LLM inference starting. Provider: %s | Models to try: %s", provider, models_to_try)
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
                t0 = time.time()
                logger.info("Calling Ollama model '%s' at %s...", model_tag, self.ollama_url)
                res = requests.post(self.ollama_url, json=payload, timeout=(5.0, float(REQUEST_TIMEOUT or 300.0)))
                elapsed = time.time() - t0
                if res.status_code == 200:
                    raw_content = res.json().get("response", "").strip()
                    if raw_content:
                        logger.info("Ollama model '%s' succeeded in %.2fs (Length: %d chars)", model_tag, elapsed, len(raw_content))
                        is_flagged = detect_moderation_flag(raw_content)
                        self.last_flag_detected = is_flagged
                        return clean_formatting(raw_content), True
                else:
                    logger.warning("Ollama model '%s' returned HTTP %s (took %.2fs): %s", model_tag, res.status_code, elapsed, res.text[:200])
            except Exception as e:
                logger.warning("Ollama request failed for model '%s': %s", model_tag, e)
                continue

        # Fallback to OpenAI if configured
        if os.getenv("OPENAI_API_KEY"):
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
                res = requests.post(self.ollama_url, json=payload, stream=True, timeout=(5.0, float(REQUEST_TIMEOUT or 300.0)))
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

        # Fallback to OpenAI if configured
        if os.getenv("OPENAI_API_KEY"):
            ans = self._call_openai(prompt)
            if ans:
                ans_clean = clean_formatting(ans)
                for char in ans_clean:
                    yield char

