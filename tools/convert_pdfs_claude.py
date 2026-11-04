"""Convert PDFs to clean Markdown by reading each page image with a Claude vision model.

Why: the text layer of many guild PDFs is unreliable (swapped Arabic letters, reversed
or wrong digits, unreadable fonts, scans). Reading the page image avoids all of that.

How it keeps the numbers right
  * every page is read TWICE (two differently worded prompts); if the readings differ,
    or the number lists differ, the page is flagged for human review;
  * numbers in the result are also compared with the PDF's own text layer and the
    differences are listed (a text-layer number can be the wrong one; a human decides);
  * output goes to a REVIEW folder (default ``data/converted``), never straight into
    the knowledge base. Move the checked ``.md`` files to ``data/texts`` and run
    ``python main.py ingest-texts``.

Usage
-----
    set ANTHROPIC_API_KEY=...            (PowerShell: $env:ANTHROPIC_API_KEY="...")
    python tools/convert_pdfs_claude.py --dry-run                 # count pages, no API call
    python tools/convert_pdfs_claude.py --limit 3                 # try the first 3 PDFs
    python tools/convert_pdfs_claude.py                           # everything under data/
    python tools/convert_pdfs_claude.py --single-pass             # half the cost, no cross-check

The key is read from the environment (or a local .env) and is never printed or stored.
Finished pages are cached in ``<out>/.cache`` so an interrupted run resumes without
paying twice.
"""

from __future__ import annotations

import argparse
import base64
import difflib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.normalization import normalize_arabic  # noqa: E402

DEFAULT_MODEL = "claude-sonnet-5-5"
API_VERSION = "2023-06-01"
SIMILARITY_FLOOR = 0.97
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")

_RULES = """Rules:
- Transcribe ALL text on the page exactly as printed, in reading order (Arabic is right-to-left).
- Copy every number digit by digit exactly as printed. Never convert, round, reorder or correct numbers.
- Do not translate, summarise, correct spelling or add commentary.
- Use Markdown: '#' headings for titles, bullet or numbered lists as printed, and Markdown tables
  (with a header row) for tables.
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
            if len(data) > 4_500_000:  # the API limit is 5 MB per image
                data, media = pix.tobytes("jpeg", jpg_quality=85), "image/jpeg"
            yield index + 1, data, media, page.get_text("text") or ""
    finally:
        doc.close()


def count_pages(pdf_path: Path) -> int:
    import fitz

    with fitz.open(pdf_path) as doc:
        return len(doc)


# --------------------------------------------------------------------------- #
# API call
# --------------------------------------------------------------------------- #
def call_claude(
    image: bytes,
    media_type: str,
    prompt: str,
    *,
    api_key: str,
    model: str = DEFAULT_MODEL,
    base_url: str = "https://api.anthropic.com",
    max_tokens: int = 8000,
    retries: int = 5,
) -> Dict[str, Any]:
    """Send one page image; returns ``{text, stop_reason, input_tokens, output_tokens}``."""
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": media_type,
                                              "data": base64.b64encode(image).decode("ascii")}},
                {"type": "text", "text": prompt},
            ],
        }],
    }
    headers = {"x-api-key": api_key, "anthropic-version": API_VERSION, "content-type": "application/json"}
    last_error = ""
    for attempt in range(retries):
        try:
            resp = requests.post(f"{base_url.rstrip('/')}/v1/messages", headers=headers, json=payload, timeout=180)
        except requests.RequestException as exc:
            last_error = str(exc)
        else:
            if resp.status_code == 200:
                body = resp.json()
                text = "".join(b.get("text", "") for b in body.get("content", []) if b.get("type") == "text")
                usage = body.get("usage", {})
                return {"text": text.strip(), "stop_reason": body.get("stop_reason"),
                        "input_tokens": usage.get("input_tokens", 0), "output_tokens": usage.get("output_tokens", 0)}
            last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
            if resp.status_code not in (408, 429, 500, 502, 503, 529):
                break  # a request error will not fix itself
            retry_after = resp.headers.get("retry-after")
            time.sleep(float(retry_after) if retry_after and retry_after.isdigit() else 2 ** attempt * 2)
            continue
        time.sleep(2 ** attempt * 2)
    raise RuntimeError(f"Claude API call failed: {last_error}")


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #
def numbers_in(text: str) -> Counter:
    return Counter(n.replace(",", "") for n in _NUMBER_RE.findall(normalize_arabic(text)))


def _squash(text: str) -> str:
    return re.sub(r"[\s|#*\-_>`]+", " ", normalize_arabic(text)).strip()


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
        similarity = difflib.SequenceMatcher(None, _squash(text_a), _squash(text_b), autojunk=False).ratio()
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
    for ignored in ignore_numbers:  # page number / page count: layout noise, not content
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
def _cache_path(cache_dir: Path, page_no: int) -> Path:
    return cache_dir / f"page_{page_no:03d}.json"


def convert_pdf(
    pdf_path: Path,
    out_dir: Path,
    *,
    api_key: str,
    model: str = DEFAULT_MODEL,
    base_url: str = "https://api.anthropic.com",
    second_pass: bool = True,
    max_pages: Optional[int] = None,
    force: bool = False,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{pdf_path.stem}.md"
    review_path = out_dir / f"{pdf_path.stem}.review.json"
    if md_path.exists() and not force:
        return {"file": pdf_path.name, "skipped": True}

    cache_dir = out_dir / ".cache" / pdf_path.stem
    cache_dir.mkdir(parents=True, exist_ok=True)
    sections: List[str] = []
    flagged: List[Dict[str, Any]] = []
    tokens_in = tokens_out = n_pages = 0
    total_pages = count_pages(pdf_path)

    for page_no, image, media, native in render_pages(pdf_path, max_pages):
        cache_file = _cache_path(cache_dir, page_no)
        if cache_file.exists() and not force:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
        else:
            first = call_claude(image, media, PROMPT_A, api_key=api_key, model=model, base_url=base_url)
            second = call_claude(image, media, PROMPT_B, api_key=api_key, model=model, base_url=base_url) \
                if second_pass else None
            cached = {
                "first": first["text"], "second": second["text"] if second else None,
                "stop_reason": first["stop_reason"],
                "tokens_in": first["input_tokens"] + (second["input_tokens"] if second else 0),
                "tokens_out": first["output_tokens"] + (second["output_tokens"] if second else 0),
            }
            cache_file.write_text(json.dumps(cached, ensure_ascii=False), encoding="utf-8")

        check = compare_pages(cached["first"], cached["second"], native, cached["stop_reason"],
                              ignore_numbers=(page_no, total_pages))
        if check["flagged"]:
            flagged.append({"page": page_no, **check})
        elif check.get("numbers_not_in_text_layer") or check.get("numbers_only_in_text_layer"):
            # not an error by itself (the text layer is often the wrong one) - listed for the reviewer
            flagged.append({"page": page_no, **check,
                            "reasons": ["numbers differ from the PDF text layer (check against the page)"]})
        sections.append(f"<!-- ===== Page {page_no} ===== -->\n\n{cached['first']}")
        tokens_in += cached["tokens_in"]
        tokens_out += cached["tokens_out"]
        n_pages += 1
        print(f"  page {page_no}: {'REVIEW' if check['flagged'] else 'ok'}", flush=True)

    md_path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    review = {"file": pdf_path.name, "pages": n_pages, "model": model, "second_pass": second_pass,
              "pages_to_review": flagged, "tokens_in": tokens_in, "tokens_out": tokens_out}
    review_path.write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")
    return review


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _load_key() -> str:
    key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not key:
        try:
            from dotenv import load_dotenv

            load_dotenv(ROOT / ".env")
            key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        except ImportError:
            pass
    return key


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Convert PDFs to Markdown with a Claude vision model.")
    parser.add_argument("--pdf-dir", default=str(ROOT / "data"), help="folder searched recursively for PDFs")
    parser.add_argument("--out-dir", default=str(ROOT / "data" / "converted"), help="review folder for the .md output")
    parser.add_argument("--model", default=os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL))
    parser.add_argument("--limit", type=int, default=None, help="convert only the first N PDFs")
    parser.add_argument("--only", nargs="+", default=None, metavar="TEXT",
                        help="convert only PDFs whose file name contains any of these texts")
    parser.add_argument("--max-pages", type=int, default=None, help="convert only the first N pages of each PDF")
    parser.add_argument("--single-pass", action="store_true", help="read each page once (cheaper, no cross-check)")
    parser.add_argument("--force", action="store_true", help="redo files and pages that are already converted")
    parser.add_argument("--dry-run", action="store_true", help="list PDFs and page counts; no API calls")
    args = parser.parse_args(argv)

    pdf_dir, out_dir = Path(args.pdf_dir), Path(args.out_dir)
    pdfs = sorted(p for p in pdf_dir.rglob("*.pdf") if out_dir not in p.parents)
    if args.only:
        pdfs = [p for p in pdfs if any(text in p.name for text in args.only)]
    if args.limit:
        pdfs = pdfs[: args.limit]
    if not pdfs:
        print(f"No PDFs found under {pdf_dir}")
        return 1

    passes = 1 if args.single_pass else 2
    if args.dry_run:
        total = 0
        for pdf in pdfs:
            pages = min(count_pages(pdf), args.max_pages) if args.max_pages else count_pages(pdf)
            total += pages
            print(f"{pages:>4} pages  {pdf.relative_to(pdf_dir)}")
        print(f"\n{len(pdfs)} PDFs, {total} pages -> {total * passes} API calls ({passes} per page). No calls were made.")
        return 0

    api_key = _load_key()
    if not api_key:
        print("ANTHROPIC_API_KEY is not set. Set it in your environment (never paste it into a chat or commit it).")
        return 2

    summaries = []
    for number, pdf in enumerate(pdfs, start=1):
        print(f"[{number}/{len(pdfs)}] {pdf.name}", flush=True)
        try:
            summaries.append(convert_pdf(
                pdf, out_dir, api_key=api_key, model=args.model, second_pass=not args.single_pass,
                max_pages=args.max_pages, force=args.force,
            ))
        except Exception as exc:  # noqa: BLE001 - keep going; finished pages are cached
            print(f"  FAILED: {exc}")
            summaries.append({"file": pdf.name, "error": str(exc)})

    to_review = sum(len(s.get("pages_to_review", [])) for s in summaries)
    failed = [s["file"] for s in summaries if s.get("error")]
    print(f"\nDone. Output: {out_dir}")
    print(f"Pages needing review: {to_review} (see the .review.json next to each file)")
    if failed:
        print(f"Failed files (run again to resume): {failed}")
    print("Next: check the flagged pages against the PDFs, then copy the .md files to data/texts "
          "and run: python main.py ingest-texts")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
