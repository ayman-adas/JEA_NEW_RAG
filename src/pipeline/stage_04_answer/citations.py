"""Turn the sources a model used into the citation list the user sees.

Only the sources the answer actually cites are returned, each with the same
number as its ``[المصدر N]`` marker, the page and section it came from, and the
line of the document that supports the answer.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

from src.normalization import normalize_arabic

_CITE_RE = re.compile(r"\[\s*(?:المصدر|Source)\s*(\d+)\s*\]", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
_MARKUP_RE = re.compile(r"^[\s#>*\-|]+|[|*]+|\s+$")
# A list letter such as «ج‌–» that starts a clause of a regulation.
_LIST_LABEL_RE = re.compile(r"^[ء-ي][​-‏]*\s*[–—-]\s*")
_MAX_SNIPPET_CHARS = 240


def cited_numbers(answer: str) -> List[int]:
    """Source numbers named in the answer, in order of first use."""
    seen: List[int] = []
    for m in _CITE_RE.finditer(answer or ""):
        n = int(m.group(1))
        if n not in seen:
            seen.append(n)
    return seen


def _numbers(text: str) -> set:
    return {n.replace(",", "") for n in _NUMBER_RE.findall(normalize_arabic(text or ""))}


def _words(text: str) -> set:
    return {w for w in re.findall(r"\w+", normalize_arabic(text or "")) if len(w) > 2}


def best_snippet(text: str, answer: str) -> str:
    """The line of ``text`` that shares the most numbers and words with the answer."""
    answer_numbers, answer_words = _numbers(answer), _words(answer)
    best, best_score = "", -1.0
    for raw in (text or "").splitlines():
        line = _LIST_LABEL_RE.sub("", _MARKUP_RE.sub("", raw).strip()).strip()
        if len(line) < 8:
            continue
        shared_numbers = len(_numbers(line) & answer_numbers)
        words = _words(line)
        overlap = len(words & answer_words) / max(1, len(words))
        score = shared_numbers * 3 + overlap
        if score > best_score:
            best, best_score = line, score
    snippet = best or " ".join((text or "").split())
    return snippet if len(snippet) <= _MAX_SNIPPET_CHARS else snippet[:_MAX_SNIPPET_CHARS].rstrip() + "…"


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _claims_citing(answer: str, n: int) -> str:
    """The lines of the answer that cite source ``n`` (the whole answer if none do)."""
    own = re.compile(rf"\[\s*(?:المصدر|Source)\s*{n}\s*\]", re.IGNORECASE)
    lines = [_CITE_RE.sub("", ln) for ln in (answer or "").splitlines() if own.search(ln)]
    return "\n".join(lines) or answer


def build_citations(answer: str, sources_used: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Citation cards for ``answer``; ``sources_used`` come from ``build_prompt``.

    Only sources the answer cites are returned, so an answer that says the
    information was not found shows no sources.
    """
    by_number = {s.get("citation_index"): s for s in sources_used or []}
    numbers = [n for n in cited_numbers(answer) if n in by_number]

    citations = []
    for n in numbers:
        s = by_number[n]
        page = _int(s.get("page"))
        citations.append({
            "n": n,
            "title": s.get("doc_title") or s.get("title") or s.get("file_name") or "وثيقة",
            "file": s.get("file_name") or "",
            "page": page or None,
            "page_end": _int(s.get("page_end")) if _int(s.get("page_end")) > page else None,
            "section": s.get("section") or "",
            # The model read the whole parent passage, so the supporting line may be outside the child chunk.
            "snippet": best_snippet(s.get("parent_text") or s.get("text") or "", _claims_citing(answer, n)),
            "status": s.get("status") or "current",
        })
    return citations
