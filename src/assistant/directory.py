"""Lookups in the directories synced from the JEA API (medical network, engineering offices).

The knowledge base only holds a summary of these directories; the full records live in
``data/storage/external_sync/*.json`` (refreshed by the sync cron job). A request to find
providers or offices is answered straight from those records.
"""
from __future__ import annotations

import datetime as _dt
import difflib
import json
import logging
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.config import STORAGE_DIR
from src.normalization import normalize_arabic

logger = logging.getLogger(__name__)

SYNC_DIR = STORAGE_DIR / "external_sync"
MEDICAL_FILE = SYNC_DIR / "medical_network.json"
OFFICES_FILE = SYNC_DIR / "engineering_offices.json"
MAX_LISTED = 8

DOCTOR_TYPES = ("طبيب خاص", "طبيب عام", "طبيب اسنان")
_PLURAL_TYPES = {"طبيب خاص": "الأطباء الأخصائيين", "طبيب عام": "أطباء الطب العام", "طبيب اسنان": "أطباء الأسنان",
                 "مختبر": "المختبرات"}
_FILLER = {"في", "و", "منطقه", "منطقة", "حي", "شارع", "دوار", "عند", "قرب", "مدينه", "محافظه"}

_cache: Dict[Path, Tuple[float, List[Dict[str, Any]]]] = {}
_lock = threading.Lock()


def _load(path: Path) -> List[Dict[str, Any]]:
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return []
    with _lock:
        hit = _cache.get(path)
        if hit and hit[0] == mtime:
            return hit[1]
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Directory %s unreadable: %s", path.name, exc)
            return []
        records = data if isinstance(data, list) else []
        _cache[path] = (mtime, records)
        return records


def _updated(path: Path) -> str:
    try:
        return _dt.date.fromtimestamp(path.stat().st_mtime).isoformat()
    except OSError:
        return ""


def _key(text: Any) -> str:
    text = normalize_arabic(str(text or "")).lower()
    text = re.sub(r"\bه\.", "", text)
    text = text.replace("ء", "").replace("ؤ", "و").replace("ئ", "ي")
    text = re.sub(r"[/\\,،.\-–—()|:]+", " ", text)
    return re.sub(r"\b(عبد|ابو|بو) (?=\S)", r"\1", text)


def _close(a: str, b: str) -> bool:
    """Spelling variants of one word (typos, transliteration)."""
    if min(len(a), len(b)) < 3:
        return False
    return difflib.SequenceMatcher(None, a, b).ratio() >= (0.8 if min(len(a), len(b)) < 6 else 0.75)


def _words(text: Any) -> List[str]:
    out = []
    for w in _key(text).split():
        if w in _FILLER:
            continue
        if w.startswith("ال") and len(w) > 4:
            w = w[2:]
        if len(w) > 2 and w.endswith("ا"):
            w = w[:-1] + "ه"
        out.append(w)
    return out


def _word_matches(w: str, h: str, fuzzy: bool) -> bool:
    return (
        h.startswith(w)
        or (len(h) >= 3 and w.startswith(h))
        or (len(w) >= 4 and (h.startswith("و" + w) or h.startswith("وال" + w)))
        or (len(h) >= 4 and (w.startswith("و" + h) or w.startswith("وال" + h)))
        or (fuzzy and _close(w, h))
    )


def _matches(query: str, *fields: Any, fuzzy: bool = False) -> bool:
    """Every meaningful word of ``query`` occurs (as a word prefix, or a close spelling) in the fields."""
    wanted = _words(query)
    if not wanted:
        return True
    have = _words(" ".join(str(f or "") for f in fields))
    return all(any(_word_matches(w, h, fuzzy) for h in have) for w in wanted)


def _snap(value: str, options: List[str]) -> str:
    """The directory's own name for a category the model wrote slightly differently."""
    if not value or not options:
        return value
    k = _key(value)
    for o in options:
        if _key(o) == k:
            return o
    contained = [o for o in options if _matches(value, o)]
    if contained:
        return min(contained, key=len)
    try:
        from rapidfuzz import fuzz, process
        opt_keys = [_key(o) for o in options]
        res = process.extractOne(k, opt_keys, scorer=fuzz.ratio, score_cutoff=75.0)
        if res is not None:
            return options[res[2]]
    except ImportError:
        scored = [(difflib.SequenceMatcher(None, k, _key(o)).ratio(), o) for o in options]
        best = max(scored)
        if best[0] >= 0.75:
            return best[1]
    return value


_vocab_cache: Dict[str, Any] = {"mtimes": None, "vocab": None}


def vocabulary() -> Dict[str, List[str]]:
    """The category names used in the directories (cached by file mtime)."""
    m1 = MEDICAL_FILE.stat().st_mtime if MEDICAL_FILE.exists() else 0
    m2 = OFFICES_FILE.stat().st_mtime if OFFICES_FILE.exists() else 0
    if _vocab_cache["vocab"] is not None and _vocab_cache["mtimes"] == (m1, m2):
        return _vocab_cache["vocab"]
    medical, offices = _load(MEDICAL_FILE), _load(OFFICES_FILE)
    vocab = {
        "provider_types": sorted({r.get("type_name", "") for r in medical} - {""}),
        "specialties": sorted({r.get("specialty", "") for r in medical} - {"", "عام"}),
        "office_classifications": sorted({r.get("classification", "") for r in offices} - {""}),
    }
    _vocab_cache["mtimes"] = (m1, m2)
    _vocab_cache["vocab"] = vocab
    return vocab


# --------------------------------------------------------------------------- #
# Search
# --------------------------------------------------------------------------- #
def _filter_medical(records, req: Dict[str, str], area: str = "", governorate: str = "", loose: bool = False,
                    fuzzy: bool = False):
    ptype, spec, name = req.get("provider_type", ""), req.get("specialty", ""), req.get("name", "")
    out = []
    for r in records:
        if ptype and _key(r.get("type_name")) != _key(ptype) and not _matches(ptype, r.get("type_name")):
            continue
        if spec and not _matches(spec, r.get("specialty"), r.get("sub_specialty"), fuzzy=fuzzy):
            continue
        if name and not _matches(name, r.get("name"), fuzzy=fuzzy):
            continue
        if area and not (_matches(area, r.get("area"), r.get("governorate"), fuzzy=fuzzy)
                         or loose and _matches(area, r.get("address"), fuzzy=fuzzy)):
            continue
        if governorate and _key(r.get("governorate")) != _key(governorate):
            continue
        out.append(r)
    return out


def _filter_offices(records, req: Dict[str, str], area: str = "", governorate: str = "", loose: bool = False,
                    fuzzy: bool = False):
    cls, spec, name = req.get("classification", ""), req.get("specialty", ""), req.get("name", "")
    out = []
    for r in records:
        if cls and _key(r.get("classification")) != _key(cls) and not _matches(cls, r.get("classification")):
            continue
        if spec and not _matches(spec, r.get("specializations"), fuzzy=fuzzy):
            continue
        if name and not (_matches(name, r.get("name"), fuzzy=fuzzy) or str(r.get("bur_ser")) == name.strip()):
            continue
        if area and not (_matches(area, r.get("governorate"), fuzzy=fuzzy)
                         or loose and _matches(area, r.get("address"), fuzzy=fuzzy)):
            continue
        if governorate and _key(r.get("governorate")) != _key(governorate):
            continue
        out.append(r)
    return out


def _snap_area(area: str, records, kind: str) -> str:
    """The directory's spelling of a place typed with a typo (kept as typed when it already matches)."""
    if not area:
        return area
    fields = ("area", "governorate") if kind == "medical" else ("governorate",)
    places = sorted({str(r.get(f) or "").strip() for r in records for f in fields} - {""})
    if any(_matches(area, p) for p in places):
        return area
    want = " ".join(_words(area))
    try:
        from rapidfuzz import fuzz, process
        place_keys = [" ".join(_words(p)) for p in places]
        res = process.extractOne(want, place_keys, scorer=fuzz.ratio, score_cutoff=75.0)
        if res is not None:
            return places[res[2]]
    except ImportError:
        scored = [(difflib.SequenceMatcher(None, want, " ".join(_words(p))).ratio(), p) for p in places]
        best = max(scored, default=(0, ""))
        if best[0] >= 0.75:
            return best[1]
    return area


def search(req: Dict[str, str]) -> Optional[Dict[str, Any]]:
    """Records matching the request, widening the place when the exact area has none.

    Returns None when the directory is not available (the caller falls back to the documents).
    """
    kind = req.get("kind")
    path, filt = (MEDICAL_FILE, _filter_medical) if kind == "medical" else (OFFICES_FILE, _filter_offices)
    if kind not in ("medical", "office"):
        return None
    records = _load(path)
    if not records:
        return None
    vocab = vocabulary()
    req = dict(req)
    if kind == "medical":
        req["provider_type"] = _snap(req.get("provider_type", ""), vocab["provider_types"])
        req["specialty"] = _snap(req.get("specialty", ""), vocab["specialties"])
    else:
        req["classification"] = _snap(req.get("classification", ""), vocab["office_classifications"])
    area = _snap_area((req.get("area") or "").strip(), records, kind)
    req["area"] = area
    # Registered area first; a match only in the address (e.g. a second clinic) when there is none;
    # then the same with spelling tolerance (typos, transliterated names).
    found = filt(records, req, area=area) or filt(records, req, area=area, loose=True)
    fuzzy = False
    if not found:
        found = filt(records, req, area=area, fuzzy=True) or filt(records, req, area=area, loose=True, fuzzy=True)
        fuzzy = bool(found)
    scope = "area" if area else "all"
    if not found and area:
        # The area may have no match for this request: offer the same request in its governorate.
        places = (filt(records, {}, area=area) or filt(records, {}, area=area, loose=True)
                  or filt(records, {}, area=area, fuzzy=True))
        govs = sorted({r.get("governorate", "") for r in places} - {""}, key=lambda g: -sum(
            1 for r in places if r.get("governorate") == g))
        if govs:
            found, scope = filt(records, req, governorate=govs[0]), "governorate"
            req = {**req, "governorate": govs[0]}
        if not found:
            found, scope = filt(records, req), "all"
    return {"kind": kind, "request": req, "records": found, "scope": scope, "fuzzy": fuzzy,
            "updated": _updated(path)}


# --------------------------------------------------------------------------- #
# Reply
# --------------------------------------------------------------------------- #
def _clean(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip(" -–")


def _medical_line(r: Dict[str, Any]) -> str:
    name = _clean(r.get("name"))
    if r.get("type_name") in DOCTOR_TYPES:
        name = f"د. {name}"
    spec = _clean(r.get("specialty"))
    detail = [spec] if spec and spec != "عام" else []
    detail.append(_clean(r.get("address")) or _clean(r.get("area")))
    phone = _clean(r.get("phone"))
    return f"{name} — {' — '.join(d for d in detail if d)}" + (f" — ☎ {phone}" if phone else "")


def _office_line(r: Dict[str, Any]) -> str:
    phones = " / ".join(p for p in (_clean(r.get("mob_no")), _clean(r.get("tel_no"))) if p)
    parts = [_clean(r.get("name")), _clean(r.get("classification")), _clean(r.get("address"))]
    return " — ".join(p for p in parts if p) + (f" — ☎ {phones}" if phones else "")


def _subject(res: Dict[str, Any], lang: str) -> str:
    req = res["request"]
    if res["kind"] == "medical":
        spec, ptype = req.get("specialty", ""), req.get("provider_type", "")
        if req.get("name") and not spec:
            return req["name"]
        if spec and (not ptype or ptype in DOCTOR_TYPES):
            what = f"{spec} doctors" if lang == "en" else f"أطباء {re.sub(r'^طب ', '', spec)}"
        elif ptype:
            what = ptype if lang == "en" else _PLURAL_TYPES.get(ptype, re.sub(r"^مركز ", "مراكز ", ptype))
        else:
            what = "medical providers" if lang == "en" else "الجهات الطبية"
    else:
        what = req.get("classification") or ("engineering offices" if lang == "en" else "المكاتب الهندسية")
        if req.get("specialty"):
            what = f"{what} ({req['specialty']})"
    if req.get("name"):
        what = f"{what}: {req['name']}"
    return what


def format_reply(res: Dict[str, Any], lang: str = "ar") -> str:
    req, records, scope = res["request"], res["records"], res["scope"]
    total, area, gov = len(records), (req.get("area") or "").strip(), req.get("governorate", "")
    subject = _subject(res, lang)
    line = _medical_line if res["kind"] == "medical" else _office_line
    directory = ("دليل الشبكة الطبية المعتمدة" if res["kind"] == "medical" else "دليل المكاتب والشركات الهندسية المعتمدة")
    if lang == "en":
        directory = "approved medical network directory" if res["kind"] == "medical" else "approved engineering offices directory"

    if req.get("count_only") and total:
        if lang == "en":
            where = f" in {area}" if scope == "area" and area else ""
            return (f"There are *{total}* {subject}{where} in the {directory}"
                    + (f" (updated {res['updated']})" if res.get("updated") else "")
                    + ". Would you like me to list them, or narrow them by area or specialty?")
        where = f" في {area}" if scope == "area" and area else ""
        return (f"عدد {subject}{where} في {directory}: *{total}*"
                + (f" (آخر تحديث {res['updated']})" if res.get("updated") else "")
                + ". هل تريد أن أعرض لك القائمة، أو أحددها بمنطقة أو تخصص؟")

    if not total:
        place = f" in {area}" if lang == "en" and area else (f" في {area}" if area else "")
        if lang == "en":
            return (f"I couldn't find {subject}{place} in the {directory}. "
                    "Try another area or a different spelling of the name or specialty.")
        return (f"لم أجد *{subject}*{place} في {directory}. "
                "جرّب منطقة أخرى أو صيغة أخرى للاسم أو التخصص.")

    if lang == "en":
        where = {"area": f" in *{area}*", "governorate": f" in *{gov}* (none listed in {area} itself)",
                 "all": f" (none listed in {area}; showing all areas)" if area else ""}[scope]
        head = f"*{subject}*{where} in the {directory} — {total} result{'s' if total != 1 else ''}:"
        if res.get("fuzzy"):
            head = "Closest matches to the spelling you sent — " + head
        more = f"\n\n{total - MAX_LISTED} more — send a name or a more specific area to narrow the list." \
            if total > MAX_LISTED else ""
        foot = f"\n\n_Directory updated {res['updated']}._" if res.get("updated") else ""
    else:
        where = {"area": f" في *{area}*", "governorate": f" في *{gov}* (لا يوجد في {area} نفسها)",
                 "all": f" (لا يوجد في {area}؛ هذه النتائج من كل المناطق)" if area else ""}[scope]
        total_label = f"{total} نتائج" if 3 <= total <= 10 else ("نتيجتان" if total == 2 else f"{total} نتيجة")
        head = f"*{subject}*{where} ضمن {directory} — {total_label}:"
        if res.get("fuzzy"):
            head = "أقرب النتائج للاسم كما كتبته — " + head
        rem = total - MAX_LISTED
        rem_label = f"{rem} نتائج أخرى" if 3 <= rem <= 10 else f"{rem} نتيجة أخرى"
        more = f"\n\nوهناك {rem_label}؛ أرسل اسماً أو منطقة أدق لتضييق القائمة." \
            if total > MAX_LISTED else ""
        foot = f"\n\n_آخر تحديث للدليل: {res['updated']}._" if res.get("updated") else ""
    items = "\n".join(f"{i}. {line(r)}" for i, r in enumerate(records[:MAX_LISTED], 1))
    return f"{head}\n{items}{more}{foot}"


def lookup(req: Dict[str, str], lang: str = "ar") -> Optional[Dict[str, Any]]:
    """The reply for a directory request, or None when the directory is unavailable."""
    res = search(req)
    if res is None:
        return None
    title = "دليل الشبكة الطبية المعتمدة" if res["kind"] == "medical" else "دليل المكاتب والشركات الهندسية المعتمدة"
    return {"answer": format_reply(res, lang), "count": len(res["records"]), "scope": res["scope"],
            "sources": [{"n": 1, "title": title, "kind": "directory", "updated": res.get("updated", "")}]}
