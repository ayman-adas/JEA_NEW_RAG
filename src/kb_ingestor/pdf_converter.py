"""Convert PDF pages to Markdown by reading the page *image* with a vision model.

The text layer of many guild PDFs is unreliable (swapped Arabic letters, reversed
digits, scans), so each page is rendered and transcribed by a vision model.

Numbers are protected by reading every page twice with differently worded prompts
and comparing the readings, and by comparing the numbers with the PDF text layer.
Pages that disagree are listed in ``<name>.review.json`` for a human to check.

Providers
  * ``openai``    - any OpenAI-compatible ``/chat/completions`` endpoint with image input
                    (OpenAI, or a local vLLM / Ollama vision model).
  * ``anthropic`` - Claude ``/v1/messages``.
"""

from __future__ import annotations

import base64
import difflib
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import requests

from src.normalization import normalize_arabic

SIMILARITY_FLOOR = 0.97
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
_RETRY_STATUS = (408, 409, 429, 500, 502, 503, 504, 529)

_RULES = """Rules:
- Transcribe ALL text on the page exactly as printed, in reading order (Arabic is right-to-left).
- Copy every number digit by digit exactly as printed. Never convert, round, reorder or correct numbers.
- Do not translate, summarise, correct spelling or add commentary.
- Use Markdown: '#' headings for titles, bullet or numbered lists as printed, and Markdown tables
  (with a header row) for tables. Keep every table row on one line; for merged header cells repeat
  the parent header in each sub-column name (e.g. "رسوم الانتساب - مهندس").
- Skip page numbers, repeated page headers/footers and decorative elements; keep letterheads that state
  the document title.
- If a word or number is unreadable write [غير واضح] instead of guessing.
- If the page has no text (only a picture) output exactly: [صفحة بلا نص]
Output only the transcribed content."""

PROMPT_A = "You are transcribing one page of an Arabic official document (a law, regulation, form or guide).\n" + _RULES
PROMPT_B = (
    "Read this page of an Arabic official document and write out its content as Markdown. "
    "Be extremely careful with every digit, date, amount and percentage: check each one twice.\n" + _RULES
)
# Third reading, only for pages whose first two readings disagree.
PROMPT_C = (
    "Transcribe this page of an Arabic official document as Markdown. Go slowly: for every number, date, "
    "article number and percentage, look at the digits one by one before writing them.\n" + _RULES
)


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def render_pages(pdf_path: Path, max_pages: Optional[int] = None) -> Iterator[Tuple[int, bytes, str, str]]:
    """Yield ``(page_number, image_bytes, media_type, native_text)`` for each page."""
    import fitz  # PyMuPDF

    doc = fitz.open(pdf_path)
    try:
        for index in range(len(doc)):
            if max_pages is not None and index >= max_pages:
                break
            page = doc[index]
            rect = page.rect
            zoom = max(1.0, min(4.0, 1800.0 / max(rect.width, rect.height)))
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
            data, media = pix.tobytes("png"), "image/png"
            if len(data) > 4_500_000:
                data, media = pix.tobytes("jpeg", jpg_quality=85), "image/jpeg"
            yield index + 1, data, media, page.get_text("text") or ""
    finally:
        doc.close()


def count_pages(pdf_path: Path) -> int:
    import fitz

    with fitz.open(pdf_path) as doc:
        return len(doc)


# --------------------------------------------------------------------------- #
# Vision API calls
# --------------------------------------------------------------------------- #
def _post_with_retries(url: str, headers: Dict[str, str], payload: Dict[str, Any], retries: int) -> Dict[str, Any]:
    last_error = ""
    for attempt in range(retries):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=240)
        except requests.RequestException as exc:
            last_error = str(exc)
            time.sleep(2 ** attempt * 2)
            continue
        if resp.status_code == 200:
            return resp.json()
        last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
        if resp.status_code not in _RETRY_STATUS:
            break
        retry_after = resp.headers.get("retry-after")
        time.sleep(float(retry_after) if retry_after and retry_after.isdigit() else 2 ** attempt * 2)
    raise RuntimeError(f"Vision API call failed: {last_error}")


def call_vision(
    image: bytes,
    media_type: str,
    prompt: str,
    *,
    api_key: str,
    model: str,
    provider: str = "openai",
    base_url: str = "https://api.openai.com/v1",
    max_tokens: int = 8000,
    retries: int = 5,
) -> Dict[str, Any]:
    """Send one page image; returns ``{text, stop_reason, input_tokens, output_tokens}``.

    ``stop_reason`` is ``"max_tokens"`` when the reply was cut off, for either provider.
    """
    b64 = base64.b64encode(image).decode("ascii")
    if provider == "anthropic":
        body = _post_with_retries(
            f"{base_url.rstrip('/')}/v1/messages",
            {"x-api-key": api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            {
                "model": model,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": b64}},
                    {"type": "text", "text": prompt},
                ]}],
            },
            retries,
        )
        usage = body.get("usage", {})
        return {
            "text": "".join(b.get("text", "") for b in body.get("content", []) if b.get("type") == "text").strip(),
            "stop_reason": body.get("stop_reason"),
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
        }

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload: Dict[str, Any] = {
        "model": model,
        "max_completion_tokens": max_tokens,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{b64}", "detail": "high"}},
            {"type": "text", "text": prompt},
        ]}],
    }
    try:
        body = _post_with_retries(f"{base_url.rstrip('/')}/chat/completions", headers, payload, retries)
    except RuntimeError as exc:
        # Older OpenAI-compatible servers only know ``max_tokens``.
        if "max_completion_tokens" not in str(exc):
            raise
        payload["max_tokens"] = payload.pop("max_completion_tokens")
        body = _post_with_retries(f"{base_url.rstrip('/')}/chat/completions", headers, payload, retries)
    choice = (body.get("choices") or [{}])[0]
    usage = body.get("usage", {})
    return {
        "text": ((choice.get("message") or {}).get("content") or "").strip(),
        "stop_reason": "max_tokens" if choice.get("finish_reason") == "length" else choice.get("finish_reason"),
        "input_tokens": usage.get("prompt_tokens", 0),
        "output_tokens": usage.get("completion_tokens", 0),
    }


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #
def numbers_in(text: str) -> Counter:
    return Counter(n.replace(",", "") for n in _NUMBER_RE.findall(normalize_arabic(text)))


def _squash(text: str) -> str:
    return re.sub(r"[\s|#*\-_>`]+", " ", normalize_arabic(text)).strip()


def text_similarity(text_a: str, text_b: str) -> float:
    """Similarity of two readings; a line placed elsewhere (e.g. a letterhead) does not count as a difference."""
    seq = difflib.SequenceMatcher(None, _squash(text_a), _squash(text_b), autojunk=False).ratio()
    if seq >= SIMILARITY_FLOOR:
        return seq

    def lines(text: str) -> str:
        return "\n".join(sorted(s for s in (_squash(x) for x in text.splitlines()) if s))

    return max(seq, difflib.SequenceMatcher(None, lines(text_a), lines(text_b), autojunk=False).ratio())


def compare_pages(
    text_a: str,
    text_b: Optional[str],
    native: str,
    stop_reason: Optional[str] = None,
    ignore_numbers: Iterable[str] = (),
) -> Dict[str, Any]:
    """Cross-check two readings of a page and the PDF's text layer.

    ``ignore_numbers`` (the page number and page count) are left out of the text-layer
    comparison: headers such as "Page 3 of 27" are in the text layer but not transcribed.
    """
    nums_a = numbers_in(text_a)
    result: Dict[str, Any] = {"reasons": [], "similarity": None}

    if text_b is not None:
        similarity = text_similarity(text_a, text_b)
        result["similarity"] = round(similarity, 4)
        nums_b = numbers_in(text_b)
        only_a, only_b = sorted((nums_a - nums_b).elements()), sorted((nums_b - nums_a).elements())
        result["numbers_only_first_reading"] = only_a
        result["numbers_only_second_reading"] = only_b
        if similarity < SIMILARITY_FLOOR:
            result["reasons"].append(f"the two readings differ (similarity {similarity:.2f})")
        if only_a or only_b:
            result["reasons"].append("the two readings disagree on numbers")

    if stop_reason == "max_tokens":
        result["reasons"].append("output was cut off (max_tokens)")
    if "[غير واضح]" in text_a:
        result["reasons"].append("contains unreadable parts")

    native_nums = numbers_in(native)
    transcribed_nums = Counter(nums_a)
    for ignored in ignore_numbers:
        native_nums.pop(str(ignored), None)
        transcribed_nums.pop(str(ignored), None)
    if sum(native_nums.values()) >= 3:  # only meaningful when the text layer has numbers
        result["numbers_not_in_text_layer"] = sorted((transcribed_nums - native_nums).elements())
        result["numbers_only_in_text_layer"] = sorted((native_nums - transcribed_nums).elements())
    result["flagged"] = bool(result["reasons"])
    return result


# --------------------------------------------------------------------------- #
# Conversion
# --------------------------------------------------------------------------- #
def convert_pdf(
    pdf_path: Path,
    out_dir: Path,
    *,
    api_key: str,
    model: str,
    provider: str = "openai",
    base_url: str = "https://api.openai.com/v1",
    second_pass: bool = True,
    max_pages: Optional[int] = None,
    force: bool = False,
    third_reading: bool = False,
) -> Dict[str, Any]:
    """Write ``<out_dir>/<stem>.md`` and ``<stem>.review.json``; returns the review dict.

    Finished pages are cached in ``<out_dir>/.cache/<stem>`` so an interrupted run
    resumes without paying twice. With ``third_reading`` a page whose two readings
    disagree is read once more; it is accepted when two of the three readings agree.
    """
    pdf_path, out_dir = Path(pdf_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{pdf_path.stem}.md"
    review_path = out_dir / f"{pdf_path.stem}.review.json"
    if md_path.exists() and not (force or third_reading):
        return {"file": pdf_path.name, "skipped": True}

    cache_dir = out_dir / ".cache" / pdf_path.stem
    cache_dir.mkdir(parents=True, exist_ok=True)
    call = dict(api_key=api_key, model=model, provider=provider, base_url=base_url)
    sections: List[str] = []
    flagged: List[Dict[str, Any]] = []
    tokens_in = tokens_out = n_pages = 0
    total_pages = count_pages(pdf_path)

    for page_no, image, media, native in render_pages(pdf_path, max_pages):
        cache_file = cache_dir / f"page_{page_no:03d}.json"
        if cache_file.exists() and not force:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
        else:
            first = call_vision(image, media, PROMPT_A, **call)
            second = call_vision(image, media, PROMPT_B, **call) if second_pass else None
            cached = {
                "first": first["text"], "second": second["text"] if second else None,
                "stop_reason": first["stop_reason"],
                "tokens_in": first["input_tokens"] + (second["input_tokens"] if second else 0),
                "tokens_out": first["output_tokens"] + (second["output_tokens"] if second else 0),
            }
            cache_file.write_text(json.dumps(cached, ensure_ascii=False), encoding="utf-8")

        ignore = (page_no, total_pages)
        text = cached["first"]
        check = compare_pages(cached["first"], cached["second"], native, cached["stop_reason"],
                              ignore_numbers=ignore)
        if check["flagged"] and third_reading and cached["second"] is not None:
            if cached.get("third") is None:
                third = call_vision(image, media, PROMPT_C, **call)
                cached["third"] = third["text"]
                cached["tokens_in"] += third["input_tokens"]
                cached["tokens_out"] += third["output_tokens"]
                cache_file.write_text(json.dumps(cached, ensure_ascii=False), encoding="utf-8")
            for a, b in (("first", "third"), ("second", "third")):
                pair = compare_pages(cached[a], cached[b], native, cached["stop_reason"], ignore_numbers=ignore)
                if not pair["flagged"]:
                    text, check = cached[a], {**pair, "resolved_by": f"{a}+{b} readings agree"}
                    break
        if check["flagged"]:
            flagged.append({"page": page_no, **check})
        elif check.get("numbers_not_in_text_layer") or check.get("numbers_only_in_text_layer"):
            # Not an error by itself (the text layer is often the wrong one) - listed for the reviewer.
            flagged.append({"page": page_no, **check, "advisory": True,
                            "reasons": ["numbers differ from the PDF text layer (check against the page)"]})
        sections.append(f"<!-- ===== Page {page_no} ===== -->\n\n{text}")
        tokens_in += cached["tokens_in"]
        tokens_out += cached["tokens_out"]
        n_pages += 1
        print(f"  page {page_no}: {'REVIEW' if check['flagged'] else 'ok'}", flush=True)

    md_path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    review = {"file": pdf_path.name, "pages": n_pages, "model": model, "provider": provider,
              "second_pass": second_pass, "pages_to_review": flagged,
              "tokens_in": tokens_in, "tokens_out": tokens_out}
    review_path.write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")
    return review


def blocking_pages(review: Dict[str, Any]) -> List[int]:
    """Pages whose readings disagree (advisory text-layer differences and resolved pages excluded)."""
    def advisory(entry: Dict[str, Any]) -> bool:
        return (entry.get("advisory") or entry.get("resolved_by")
                or all("text layer" in r for r in entry.get("reasons", [])))

    return [p["page"] for p in review.get("pages_to_review", []) if not advisory(p)]
