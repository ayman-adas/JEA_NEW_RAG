"""Convert the official PDFs to Markdown with a vision model, then promote checked files.

Output goes to a REVIEW folder (default ``data/converted``), never straight into the
knowledge base. Each page is read twice and compared; disagreeing pages are listed in
``<name>.review.json``.

Usage
-----
    python tools/convert_pdfs.py --dry-run                # list PDFs and page counts, no API calls
    python tools/convert_pdfs.py --limit 3                # try the first 3 PDFs
    python tools/convert_pdfs.py                          # all official PDFs
    python tools/convert_pdfs.py --single-pass            # half the cost, no cross-check
    python tools/convert_pdfs.py --third-reading          # re-read only the disputed pages of held files
    python tools/convert_pdfs.py --promote                # copy files without open issues to data/texts
    python tools/convert_pdfs.py --promote --include-flagged   # after checking the flagged pages by hand

Provider and model come from the environment (.env):
    VISION_PROVIDER=openai (default) | anthropic
    VISION_MODEL / LLM_MODEL, LLM_BASE_URL, LLM_API_KEY / OPENAI_API_KEY
    (anthropic: ANTHROPIC_API_KEY, ANTHROPIC_MODEL)
Keys are read from the environment only and never printed or stored.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.kb_ingestor.pdf_converter import blocking_pages, convert_pdf, count_pages  # noqa: E402


def _settings(provider: str) -> Tuple[str, str, str]:
    """(api_key, model, base_url) for the provider, from the environment."""
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    if provider == "anthropic":
        return (os.getenv("ANTHROPIC_API_KEY", "").strip(),
                os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
                os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com"))
    from src import config

    if provider == "ollama":
        base = (os.getenv("OLLAMA_BASE_URL") or config.OLLAMA_BASE_URL or "http://localhost:11434").rstrip("/")
        if not base.endswith("/v1"):
            base = f"{base}/v1"
        model = (
            os.getenv("VISION_MODEL")
            or os.getenv("OLLAMA_VISION_MODEL")
            or config.OLLAMA_VISION_MODEL
            or config.OLLAMA_CHAT_MODEL
            or "qwen2.5vl:7b"
        )
        return os.getenv("LLM_API_KEY") or "ollama", model, base

    if config.LLM_PROVIDER == "anthropic":
        return config.OPENAI_API_KEY.strip(), os.getenv("VISION_MODEL") or config.OPENAI_MODEL, config.OPENAI_BASE_URL
    return config.LLM_API_KEY.strip(), config.VISION_MODEL, config.LLM_BASE_URL


def _official_pdfs(pdf_dirs: List[Path], out_dir: Path) -> List[Path]:
    seen, pdfs = set(), []
    for d in pdf_dirs:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*.pdf")):
            if out_dir in p.parents or p.stem in seen:
                continue
            seen.add(p.stem)
            pdfs.append(p)
    return pdfs


def _words(path: Path) -> set:
    from src.normalization import normalize_arabic

    return set(normalize_arabic(path.read_text(encoding="utf-8")).split())


def duplicate_of(md: Path, texts_dir: Path, threshold: float = 0.9) -> Optional[str]:
    """Name of a knowledge-base file that already contains ``threshold`` of this file's words."""
    words = _words(md)
    for other in texts_dir.glob("*.md"):
        if other.name != md.name and len(words & _words(other)) >= threshold * max(1, len(words)):
            return other.name
    return None


def promote(out_dir: Path, texts_dir: Path, include_flagged: bool = False) -> int:
    """Copy converted ``.md`` files into the knowledge base. Returns how many were held back."""
    held = 0
    for md in sorted(out_dir.glob("*.md")):
        if not (texts_dir / md.name).exists():
            original = duplicate_of(md, texts_dir)
            if original:
                held += 1
                print(f"  SKIP   {md.name}: same content as {original}")
                continue
        review_path = md.with_suffix(".review.json")
        pages = []
        if review_path.exists():
            pages = blocking_pages(json.loads(review_path.read_text(encoding="utf-8")))
        if pages and not include_flagged:
            held += 1
            print(f"  HELD   {md.name}: pages {pages} need checking")
            continue
        target = texts_dir / md.name
        if target.exists() and target.read_bytes() == md.read_bytes():
            continue
        shutil.copy2(md, target)
        print(f"  COPIED {md.name}")
    return held


def main(argv: Optional[List[str]] = None) -> int:
    from src import config

    parser = argparse.ArgumentParser(description="Convert official PDFs to Markdown with a vision model.")
    parser.add_argument("--pdf-dir", action="append", default=None,
                        help="folder searched recursively for PDFs (repeatable; default: the official folders)")
    parser.add_argument("--out-dir", default=str(config.CONVERTED_DIR), help="review folder for the .md output")
    parser.add_argument("--provider", default=os.getenv("VISION_PROVIDER", "openai"),
                        choices=["openai", "anthropic", "ollama"])
    parser.add_argument("--model", default=None, help="override the vision model")
    parser.add_argument("--limit", type=int, default=None, help="convert only the first N PDFs")
    parser.add_argument("--only", nargs="+", default=None, metavar="TEXT",
                        help="convert only PDFs whose file name contains any of these texts")
    parser.add_argument("--max-pages", type=int, default=None, help="convert only the first N pages of each PDF")
    parser.add_argument("--single-pass", action="store_true", help="read each page once (cheaper, no cross-check)")
    parser.add_argument("--force", action="store_true", help="redo files and pages that are already converted")
    parser.add_argument("--third-reading", action="store_true",
                        help="read the disputed pages of held-back files a third time (2 of 3 must agree)")
    parser.add_argument("--dry-run", action="store_true", help="list PDFs and page counts; no API calls")
    parser.add_argument("--promote", action="store_true", help="copy converted files into data/texts and stop")
    parser.add_argument("--include-flagged", action="store_true", help="with --promote: also copy flagged files")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    if args.promote:
        held = promote(out_dir, config.TEXTS_DIR, args.include_flagged)
        print(f"\nDone. {held} file(s) held back for review. Next: python main.py ingest-texts")
        return 0

    pdf_dirs = [Path(d) for d in args.pdf_dir] if args.pdf_dir else list(config.SOURCE_PDF_DIRS)
    pdfs = _official_pdfs(pdf_dirs, out_dir)
    if args.only:
        pdfs = [p for p in pdfs if any(text in p.name for text in args.only)]
    if args.third_reading:
        def held_back(pdf: Path) -> bool:
            review = out_dir / f"{pdf.stem}.review.json"
            return review.exists() and bool(blocking_pages(json.loads(review.read_text(encoding="utf-8"))))

        pdfs = [p for p in pdfs if held_back(p)]
    if args.limit:
        pdfs = pdfs[: args.limit]
    if not pdfs:
        print(f"No PDFs found under {[str(d) for d in pdf_dirs]}")
        return 1

    passes = 1 if args.single_pass else 2
    if args.dry_run:
        total = 0
        for pdf in pdfs:
            pages = min(count_pages(pdf), args.max_pages) if args.max_pages else count_pages(pdf)
            total += pages
            print(f"{pages:>4} pages  {pdf.name}")
        print(f"\n{len(pdfs)} PDFs, {total} pages -> {total * passes} API calls ({passes} per page). No calls were made.")
        return 0

    api_key, model, base_url = _settings(args.provider)
    model = args.model or model
    hosted = args.provider == "anthropic" or "api.openai.com" in base_url
    if hosted and not api_key:
        name = "ANTHROPIC_API_KEY" if args.provider == "anthropic" else "OPENAI_API_KEY (or LLM_API_KEY)"
        print(f"{name} is not set. Put it in your environment or .env (never paste it into a chat or commit it).")
        return 2

    summaries = []
    for number, pdf in enumerate(pdfs, start=1):
        print(f"[{number}/{len(pdfs)}] {pdf.name}", flush=True)
        try:
            summaries.append(convert_pdf(
                pdf, out_dir, api_key=api_key, model=model, provider=args.provider, base_url=base_url,
                second_pass=not args.single_pass, max_pages=args.max_pages, force=args.force,
                third_reading=args.third_reading,
            ))
        except Exception as exc:  # noqa: BLE001 - keep going; finished pages are cached
            print(f"  FAILED: {exc}")
            summaries.append({"file": pdf.name, "error": str(exc)})

    to_review = sum(len(blocking_pages(s)) for s in summaries if not s.get("error"))
    failed = [s["file"] for s in summaries if s.get("error")]
    print(f"\nDone. Output: {out_dir}")
    print(f"Pages needing review: {to_review} (see the .review.json next to each file)")
    if failed:
        print(f"Failed files (run again to resume): {failed}")
    print("Next: check the flagged pages, then run: python tools/convert_pdfs.py --promote "
          "&& python main.py ingest-texts")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
