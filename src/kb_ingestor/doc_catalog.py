"""Catalog of the knowledge-base documents, profiled by the language model at ingestion.

Each document gets a profile (official title, summary, type, series, year, draft flag,
audience, topics). The status used at answer time is derived from the whole catalog:

  * ``draft``       - the document says it is a draft / proposal;
  * ``superseded``  - another document of the same series has a later year;
  * ``current``     - everything else.

Status lives here (not in the vector index), so adding a newer edition updates the
older one's status without re-indexing it.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import DOC_CATALOG_PATH
from src.normalization import normalize_arabic

logger = logging.getLogger(__name__)

DOC_TYPES = ("law", "regulation", "instructions", "guide", "directory", "form", "announcement", "charter", "other")

_PROFILE_PROMPT = """You catalog documents of the Jordan Engineers Association (نقابة المهندسين الأردنيين).
Read the document excerpt and return ONLY a JSON object:
{
  "title": "the official title as written in the document (Arabic if the document is Arabic). If that heading alone is generic (e.g. 'فوائد العضوية', 'الشروط'), add the body or subject it belongs to, e.g. 'فوائد العضوية في جمعية مهندسي سلامة العمليات الكيماوية الأردنية'",
  "summary": "2-3 sentences: what the document covers and who it is for, in the document's language",
  "document_type": one of %s,
  "series": "a short generic name for the document family WITHOUT year/edition (e.g. 'النشرة الإرشادية للطلاب', 'نظام التقاعد'), so different editions share the same series",
  "year": the year the document was issued or applies to (integer) or null,
  "is_draft": true only if the document explicitly says it is a draft/proposal/مسودة/مقترح,
  "audience": ["who it applies to, e.g. 'طلاب الهندسة', 'المهندسون العرب', 'جميع الأعضاء'"],
  "topics": ["5-12 short topic keywords a member might search for"]
}
Use only what the excerpt says. Do not invent a year."""


def make_doc_title(file_name: str) -> str:
    """Readable title from a file name: ``منفعة_الحج.pdf`` -> ``منفعة الحج``."""
    name = Path(file_name or "").name
    for suffix in (".pdf", ".md", ".txt"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
    if name.endswith("_parsed"):
        name = name[: -len("_parsed")]
    return re.sub(r"[_\-]+", " ", name).strip()


def _excerpt(text: str, limit: int = 9000) -> str:
    text = re.sub(r"<!--.*?-->", "", text or "", flags=re.S)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) <= limit:
        return text
    head = text[: int(limit * 0.75)]
    tail = text[-int(limit * 0.25):]
    return f"{head}\n...\n{tail}"


def _year_from_name(file_name: str) -> Optional[int]:
    m = re.search(r"(19|20)\d{2}", file_name or "")
    return int(m.group(0)) if m else None


def fallback_profile(file_name: str, text: str = "") -> Dict[str, Any]:
    title = make_doc_title(file_name)
    return {
        "title": title,
        "summary": "",
        "document_type": "other",
        "series": re.sub(r"\s*(19|20)\d{2}\s*", " ", title).strip(),
        "year": _year_from_name(file_name),
        "is_draft": False,
        "audience": [],
        "topics": [],
        "profiled_by": "file_name",
    }


def profile_document(file_name: str, text: str) -> Dict[str, Any]:
    """Ask the language model for the document profile; fall back to the file name."""
    from src.llm import LLMError, get_llm

    base = fallback_profile(file_name, text)
    llm = get_llm()
    if not llm.configured:
        return base
    try:
        data = llm.chat_json(
            [
                {"role": "system", "content": _PROFILE_PROMPT % (list(DOC_TYPES),)},
                {"role": "user", "content": f"File name: {file_name}\n\n{_excerpt(text)}"},
            ],
            fast=True,
            max_tokens=2000,
        )
    except LLMError as exc:
        logger.warning("Document profiling failed for %s: %s", file_name, exc)
        return base

    profile = dict(base)
    for key in ("title", "summary", "series"):
        if isinstance(data.get(key), str) and data[key].strip():
            profile[key] = data[key].strip()
    if data.get("document_type") in DOC_TYPES:
        profile["document_type"] = data["document_type"]
    year = data.get("year")
    if isinstance(year, (int, float)) and 1950 <= int(year) <= 2100:
        profile["year"] = int(year)
    elif isinstance(year, str) and year.strip().isdigit():
        profile["year"] = int(year.strip())
    profile["is_draft"] = bool(data.get("is_draft"))
    for key in ("audience", "topics"):
        if isinstance(data.get(key), list):
            profile[key] = [str(v).strip() for v in data[key] if str(v).strip()][:12]
    profile["profiled_by"] = "llm"
    return profile


class DocCatalog:
    """JSON-backed ``source_id -> profile`` map with derived document status."""

    _lock = threading.RLock()

    def __init__(self, path: Path = DOC_CATALOG_PATH):
        self.path = Path(path)
        self._docs: Dict[str, Dict[str, Any]] = {}
        self._mtime = None
        self._load()

    def _load(self) -> None:
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            self._docs, self._mtime = {}, None
            return
        if mtime == self._mtime:
            return
        try:
            self._docs = json.loads(self.path.read_text(encoding="utf-8"))
            self._mtime = mtime
        except (OSError, ValueError) as exc:
            logger.warning("Could not read the document catalog: %s", exc)
            self._docs = {}

    def refresh(self) -> None:
        with self._lock:
            self._load()

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._docs, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.path)
            self._mtime = self.path.stat().st_mtime

    def get(self, source_id: str) -> Optional[Dict[str, Any]]:
        self.refresh()
        doc = self._docs.get(source_id)
        if doc is None:
            return None
        return {**doc, "status": self.status(source_id)}

    def all(self) -> Dict[str, Dict[str, Any]]:
        self.refresh()
        return {sid: {**doc, "status": self.status(sid)} for sid, doc in self._docs.items()}

    def cached_profile(self, source_id: str, content_hash: str) -> Optional[Dict[str, Any]]:
        self.refresh()
        doc = self._docs.get(source_id)
        if doc and doc.get("content_hash") == content_hash and doc.get("profiled_by") == "llm":
            return doc
        return None

    def upsert(self, source_id: str, profile: Dict[str, Any], *, file_name: str, content_hash: str,
               kind: str = "official") -> None:
        with self._lock:
            self.refresh()
            self._docs[source_id] = {**profile, "file_name": file_name, "content_hash": content_hash, "kind": kind}
            self.save()

    def remove(self, source_id: str) -> None:
        with self._lock:
            self.refresh()
            if self._docs.pop(source_id, None) is not None:
                self.save()

    def status(self, source_id: str) -> str:
        doc = self._docs.get(source_id) or {}
        if doc.get("status_override") in ("current", "draft", "superseded"):
            return doc["status_override"]
        if doc.get("is_draft"):
            return "draft"
        series, year = normalize_arabic(doc.get("series") or ""), doc.get("year")
        if series and isinstance(year, int):
            for other_id, other in self._docs.items():
                if other_id == source_id or other.get("is_draft"):
                    continue
                if normalize_arabic(other.get("series") or "") == series \
                        and isinstance(other.get("year"), int) and other["year"] > year:
                    return "superseded"
        return "current"

    def newer_edition(self, source_id: str) -> Optional[Dict[str, Any]]:
        """The latest document of the same series, when ``source_id`` is superseded."""
        doc = self._docs.get(source_id) or {}
        series = normalize_arabic(doc.get("series") or "")
        best = None
        for other_id, other in self._docs.items():
            if other_id == source_id or not series or other.get("is_draft"):
                continue
            if normalize_arabic(other.get("series") or "") == series and isinstance(other.get("year"), int):
                if best is None or other["year"] > best["year"]:
                    best = {**other, "source_id": other_id}
        return best

    def overview(self, limit_chars: int = 6000) -> str:
        """Compact list of what the knowledge base covers (for the understanding step)."""
        lines: List[str] = []
        for sid, doc in sorted(self.all().items(), key=lambda kv: kv[1].get("title", "")):
            if doc.get("kind") != "official":
                continue
            topics = "، ".join(doc.get("topics", [])[:8])
            flag = "" if doc["status"] == "current" else f" ({doc['status']})"
            lines.append(f"- {doc.get('title', '')}{flag}: {topics}")
        text = "\n".join(lines)
        return text[:limit_chars]


_catalog: Optional[DocCatalog] = None
_catalog_lock = threading.Lock()


def get_catalog() -> DocCatalog:
    global _catalog
    if _catalog is None:
        with _catalog_lock:
            if _catalog is None:
                _catalog = DocCatalog()
    return _catalog
