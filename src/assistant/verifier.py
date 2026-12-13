from __future__ import annotations

"""Answer verification: mechanical quote/number checks, then an optional model review.

Mechanical checks (no model):
  * every claim cites an existing source and its quote really occurs in that source;
  * every number in the answer occurs in a cited source or in the member's own words;
  * every ``[المصدر N]`` marker points at a supplied source;
  * a factual answer ("answer") carries at least one verified claim.

Model review (``ENABLE_ANSWER_REVIEW``): a second call checks that each statement is
supported by the cited text *and applies to the case asked about* (the mistake the
mechanical check cannot see: a correct number from the wrong category).
"""

try:
    import ahocorasick
    _HAS_AHOCORASICK = True
except ImportError:
    _HAS_AHOCORASICK = False

try:
    from rapidfuzz import fuzz
    _HAS_RAPIDFUZZ = True
except ImportError:
    _HAS_RAPIDFUZZ = False

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from src.normalization import normalize_arabic, tokenize

from .composer import Composition
from .retrieval import EvidencePack

logger = logging.getLogger("assistant.verifier")

_CITE_RE = re.compile(r"\[\s*(?:(?:المصدر|Source)\s*S?(\d+)|S(\d+))(?:\s*-\s*\d+)?\s*\]", re.IGNORECASE)
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
_LIST_NUM_RE = re.compile(
    r"^\s*(?:[•\-\*]\s*)?\*{0,2}\(?\d{1,2}\)?\s*[.):\-]?\*{0,2}(?=\s)",
    re.MULTILINE,
)
_QUOTE_COVERAGE = 0.85
_CITE_BLOCK_RE = re.compile(
    r"(?:\[[^\]]*(?:المصدر|Source|S\d+)[^\]]*\]|\([^)]*(?:المصدر|Source|\bS\d+\s*-\s*\d+)[^)]*\)|\bS\d+\s*-\s*\d+\b)",
    re.IGNORECASE,
)# Distinct guild funds: if a member asks specifically about one fund, a reply
# that substitutes a different fund without addressing the requested one is rejected.
_FUND_TOPICS = (
    ("صندوق التقاعد", ("تقاعد", "تقاعدي", "تقاعدية")),
    ("صندوق التكافل الاجتماعي", ("تكافل", "تكافلي", "تكافلية")),
    ("صندوق التأمين الصحي", ("التامين الصحي", "تامين صحي")),
    ("صندوق التأمين الاجتماعي", ("التامين الاجتماعي", "تامين اجتماعي")),
    ("صندوق المسؤولية الاجتماعية", ("المسؤوليه الاجتماعيه", "مسؤوليه اجتماعيه")),
)


def _canon_number(raw: str) -> str:
    s = raw
    # "34,136" -> thousands separator; "21,5" -> decimal comma
    s = re.sub(r",(?=\d{3}(?:\D|$))", "", s).replace(",", ".")
    if "." in s:
        head, _, tail = s.partition(".")
        tail = tail.replace(".", "").rstrip("0")
        s = f"{head}.{tail}" if tail else head
    return s.lstrip("0") or "0"


def numbers_in(text: str) -> Set[str]:
    text = normalize_arabic(text or "").replace("٫", ".").replace("٬", ",")
    return {_canon_number(n) for n in _NUM_RE.findall(text)}


def _number_words() -> Dict[str, int]:
    """Normalised Arabic number words (cardinal and ordinal forms) -> value."""
    units = {
        1: "واحد واحده احد احدي الاول الاولي الحادي الحاديه",
        2: "اثنان اثنين اثنتان اثنتين اثني اثنا اثنتا اثنتي الثاني الثانيه",
        3: "ثلاث ثلاثه الثالث الثالثه", 4: "اربع اربعه الرابع الرابعه",
        5: "خمس خمسه الخامس الخامسه", 6: "ست سته السادس السادسه",
        7: "سبع سبعه السابع السابعه", 8: "ثمان ثماني ثمانيه الثامن الثامنه",
        9: "تسع تسعه التاسع التاسعه", 10: "عشر عشره العاشر العاشره",
    }
    words: Dict[str, int] = {}
    for value, forms in units.items():
        for w in forms.split():
            words[w] = value
            words[w[2:] if w.startswith("ال") else w] = value
    for value, stem in ((20, "عشر"), (30, "ثلاث"), (40, "اربع"), (50, "خمس"),
                        (60, "ست"), (70, "سبع"), (80, "ثمان"), (90, "تسع")):
        words[stem + "ون"] = words[stem + "ين"] = value
    for value, stem in ((3, "ثلاث"), (4, "اربع"), (5, "خمس"), (6, "ست"),
                        (7, "سبع"), (8, "ثمان"), (9, "تسع")):
        words[stem + "مائه"] = words[stem + "مئه"] = value * 100
    for w in ("مائه", "مئه", "مايه"):
        words[w] = 100
    for w in ("مائتان", "مائتين", "مائتي", "مئتان", "مئتين", "مئتي"):
        words[w] = 200
    words["الفان"] = words["الفين"] = 2000
    return words


_NUMBER_WORDS = _number_words()
_THOUSAND_WORDS = {"الف", "الاف"}


def _word_value(token: str):
    """(value, joined_with_waw) for a number word, else None."""
    for waw in (False, True):
        if waw:
            if not token.startswith("و"):
                break
            token = token[1:]
        for prefix in ("", "ال", "بال", "لل"):
            if prefix and not token.startswith(prefix):
                continue
            word = token[len(prefix):]
            if word in _NUMBER_WORDS:
                return _NUMBER_WORDS[word], waw
            if word in _THOUSAND_WORDS:
                return 1000, waw
    return None


def word_numbers(text: str) -> Set[str]:
    """Numbers written in Arabic words ("اثنين وستين" -> 62, "الثامنة عشرة" -> 18)."""
    found: Set[str] = set()
    total = current = 0
    prev_unit = False
    in_run = False

    def flush():
        if in_run and total + current:
            found.add(str(total + current))

    for token in tokenize(text or ""):
        hit = _word_value(token)
        if hit is None:
            flush()
            total = current = 0
            in_run = prev_unit = False
            continue
        value, waw = hit
        found.add(str(value))
        in_run = True
        if value == 1000:
            total += (current or 1) * 1000
            current = 0
        elif value == 10 and prev_unit and not waw:
            current += 10
        else:
            current += value
        prev_unit = 1 <= value <= 9
    flush()
    return found


def source_numbers(text: str) -> Set[str]:
    return numbers_in(text) | word_numbers(text)


def _squash(text: str) -> str:
    return " ".join(tokenize(text or ""))


def quote_supported(quote: str, source_text: str, s: Optional[str] = None, s_tokens: Optional[Set[str]] = None) -> bool:
    q = _squash(quote)
    if not q:
        return False
    if s is None:
        s = _squash(source_text)
    if q in s:
        return True
    if _HAS_RAPIDFUZZ:
        if fuzz.partial_ratio(q, s) >= 88 and numbers_in(quote) <= numbers_in(source_text):
            return True
    q_tokens = q.split()
    if len(q_tokens) < 3:
        return False
    if s_tokens is None:
        s_tokens = set(s.split())
    coverage = sum(1 for t in q_tokens if t in s_tokens) / len(q_tokens)
    return coverage >= _QUOTE_COVERAGE and numbers_in(quote) <= numbers_in(source_text)


@dataclass
class Verdict:
    ok: bool
    problems: List[str] = field(default_factory=list)
    cited: List[int] = field(default_factory=list)
    reviewed: bool = False


def check(comp: Composition, pack: EvidencePack, member_text: str) -> Verdict:
    problems: List[str] = []
    answer = comp.answer or ""
    if not answer.strip():
        return Verdict(False, ["The reply is empty."])

    valid_claims = 0
    cited: List[int] = []
    squashed_cache: Dict[int, str] = {}
    tokens_cache: Dict[int, Set[str]] = {}
    cited_sentence_nums: Set[str] = set()

    # Fast O(1) Sentence-ID grounding (ALCE-style) when LLM returns "citations": ["S1-1", ...]
    if getattr(comp, "citations", None):
        from .composer import build_sentence_map
        _, sentence_map = build_sentence_map(pack)
        missing_ids: List[str] = []
        for sid in comp.citations:
            entry = sentence_map.get(sid)
            if entry is None:
                missing_ids.append(sid)
                continue
            src_num, sent_text = entry
            valid_claims += 1
            if src_num not in cited:
                cited.append(src_num)
            cited_sentence_nums |= source_numbers(sent_text)
        # Weak models sometimes pad 'citations' with invented IDs. If at least one ID is real the claim is
        # grounded, so ignore the invented ones; otherwise report them in ONE short problem.
        if missing_ids and valid_claims == 0:
            shown = ", ".join(missing_ids[:5]) + (f" (+{len(missing_ids) - 5} more)" if len(missing_ids) > 5 else "")
            problems.append(f"Citations [{shown}] do not exist in SOURCES: use only sentence IDs listed in SOURCES.")

    # Fast multi-pattern search with Aho-Corasick for O(L_passage) multi-quote lookup (legacy "claims")
    exact_hits: Set[int] = set()
    if _HAS_AHOCORASICK and len(comp.claims) > 1:
        automaton = ahocorasick.Automaton()
        for c_idx, claim in enumerate(comp.claims):
            sq = _squash(claim.get("quote", ""))
            if sq and len(sq) >= 5:
                automaton.add_word(sq, (c_idx, claim.get("source")))
        if len(automaton) > 0:
            try:
                automaton.make_automaton()
                for ev in pack.evidence:
                    if ev.n not in squashed_cache:
                        squashed_cache[ev.n] = _squash(ev.text)
                        tokens_cache[ev.n] = set(squashed_cache[ev.n].split())
                    for _, (c_idx, c_source) in automaton.iter(squashed_cache[ev.n]):
                        if c_source == ev.n:
                            exact_hits.add(c_idx)
            except Exception:
                pass

    for c_idx, claim in enumerate(comp.claims):
        ev = pack.by_number(claim["source"])
        if ev is None:
            problems.append(f"Claim cites [المصدر {claim['source']}], which does not exist.")
            continue
        if ev.n not in squashed_cache:
            squashed_cache[ev.n] = _squash(ev.text)
            tokens_cache[ev.n] = set(squashed_cache[ev.n].split())
        if c_idx not in exact_hits and not quote_supported(claim["quote"], ev.text, s=squashed_cache[ev.n], s_tokens=tokens_cache[ev.n]):
            problems.append(f"The quote «{claim['quote'][:120]}» is not in [المصدر {ev.n}]; copy it exactly.")
            continue
        valid_claims += 1
        if ev.n not in cited:
            cited.append(ev.n)

    missing_inline: List[int] = []
    for m in _CITE_RE.finditer(answer):
        n = int(m.group(1) or m.group(2))
        if pack.by_number(n) is None:
            if n not in missing_inline:
                missing_inline.append(n)
        elif n not in cited:
            cited.append(n)

    # If the model cited valid [المصدر N] inline in the answer, treat those as valid source links
    # even when it omitted the structured "citations" / "claims" array.
    if valid_claims == 0 and cited and comp.action == "answer":
        valid_claims = len(cited)

    if missing_inline and valid_claims == 0:
        shown = ", ".join(f"[المصدر {n}]" for n in missing_inline[:5]) + (
            f" (+{len(missing_inline) - 5} more)" if len(missing_inline) > 5 else ""
        )
        problems.append(
            f"The reply cites {shown}, which does not exist in SOURCES: use ONLY the source number N "
            f"before '-' (e.g. [المصدر 1] for [S1-23]), never the sentence index."
        )

    if comp.action == "answer" and pack.evidence and valid_claims == 0:
        problems.append("A factual answer must include valid sentence IDs in 'citations' (e.g. ['S1-1']) and cite [المصدر N] inline in 'answer'.")
    if comp.action == "answer" and not pack.evidence:
        problems.append("There are no sources, so the reply cannot state facts: use not_found.")

    # Fund-confusion guard (e.g. answering صندوق التكافل الاجتماعي when asked about صندوق التقاعد)
    if comp.action == "answer" and member_text and answer:
        norm_q = normalize_arabic(member_text).lower()
        norm_a = normalize_arabic(answer).lower()
        asked_funds = [name for name, kws in _FUND_TOPICS if any(k in norm_q for k in kws)]
        if len(asked_funds) == 1:
            target_fund = asked_funds[0]
            target_kws = next(kws for name, kws in _FUND_TOPICS if name == target_fund)
            if not any(k in norm_a for k in target_kws):
                wrong_funds = [
                    name for name, kws in _FUND_TOPICS
                    if name != target_fund and any(k in norm_a for k in kws)
                ]
                if wrong_funds:
                    problems.append(
                        f"Your reply is about {wrong_funds[0]}, but the member asked about {target_fund}. "
                        f"Cite only sources about {target_fund}, or use not_found if not present."
                    )

    # Foundational Guild baseline numbers (Law No. 15 of 1972, 6 divisions) + live Jordan current year
    from src.core.clock import strip_today_date_spans, today_allowed_numbers

    _FOUNDATIONAL_NUMS = {"6", "15", "1972"} | today_allowed_numbers()
    allowed = numbers_in(member_text) | cited_sentence_nums | _FOUNDATIONAL_NUMS
    for n in cited:
        ev = pack.by_number(n)
        if ev:
            allowed |= source_numbers(ev.text) | source_numbers(f"{ev.title} {ev.section}")
    for f in getattr(pack, "examples", []) or []:
        if getattr(f, "citable", False):
            allowed |= source_numbers(f.assistant_text())
    body = strip_today_date_spans(_LIST_NUM_RE.sub(" ", _CITE_BLOCK_RE.sub(" ", answer)))    
    unsupported = sorted(numbers_in(body) - allowed)
    if unsupported:
        logger.info("Unsupported numbers %s in answer snippet: %r", unsupported, body[:500])
        for num in unsupported:
            # إذا الرقم موجود فعلاً بأحد المصادر المسترجعة، اربط المصدر تلقائياً بدل فشل الجولة!
            matched_ev = next(
                (ev for ev in pack.evidence
                 if num in (source_numbers(ev.text) | source_numbers(f"{ev.title} {ev.section}"))),
                None,
            )
            if matched_ev is not None:
                if matched_ev.n not in cited:
                    cited.append(matched_ev.n)
            else:
                problems.append(f"The number {num} is not in any source: remove it.")
    return Verdict(not problems, problems, cited)

_REVIEW_SYSTEM = """You check a reply written by the member-services assistant of the Jordan Engineers Association.
You get the member's request, the reply and the sources it cites. Find statements in the reply that are:
(a) not supported by the cited source text, or
(b) taken from a passage about a DIFFERENT case than the one asked (another nationality, membership type, program, fund, year, age band ...), or
(c) presented as current although the source is marked old/superseded or draft, or
(d) contradicted by another of the given sources (except: published website content takes precedence over official documents, so following a website source against an older document is correct).
Report ONLY problems that would give this member wrong or misleading information for their case.
Do NOT report: paraphrases that keep the meaning, small wording differences, shortened lists, missing
caveats that do not change the answer, or a generalisation that is harmless for the member's case.
Ignore style. Ignore statements that only say information was not found, offers to transfer, and questions to the member.
Return ONLY JSON: {"ok": true|false, "problems": ["short description of each problem, quoting the wrong statement"]}"""


def review(comp: Composition, pack: EvidencePack, request: str, cited: List[int]) -> Optional[List[str]]:
    """Model review; returns the problems found, ``[]`` when fine, ``None`` when unavailable."""
    from src.llm import LLMError, get_llm

    if not cited:
        return []
    sources = "\n\n".join(
        f"[المصدر {ev.n}] {ev.header()}\n{ev.text}" for ev in pack.evidence if ev.n in cited
    )
    from src.core.clock import format_today_context

    user = f"TODAY'S DATE: {format_today_context()}\n\nMEMBER REQUEST:\n{request}\n\nREPLY:\n{comp.answer}\n\nCITED SOURCES:\n{sources}"
    try:
        data = get_llm().chat_json(
            [{"role": "system", "content": _REVIEW_SYSTEM}, {"role": "user", "content": user}],
            fast=True, max_tokens=2000,
        )
    except LLMError as exc:
        logger.warning("Answer review unavailable: %s", exc)
        return None
    problems = [str(p) for p in (data.get("problems") or []) if str(p).strip()]
    if data.get("ok") is True and not problems:
        return []
    return problems or ([] if data.get("ok") is not False else ["The reviewer rejected the reply."])


def verdict_dict(v: Verdict) -> Dict[str, object]:
    return {"ok": v.ok, "problems": list(v.problems), "cited": list(v.cited), "reviewed": v.reviewed}
