"""Build the improved-code deliverable zip.

Includes: all source, tests, evaluation harness, docs (MD + PDF), CI, config
templates, Docker files, license.
Excludes: caches, virtual envs, local storage/indexes, model weights, the
baseline backup, and any generated eval reports.

Usage:
    python tools/make_zip.py <project_root> <output_zip>
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

EXCLUDE_DIR_NAMES = {
    "__pycache__", ".pytest_cache", ".ruff_cache", ".git", ".github_backup",
    "venv", ".venv", "env", "storage", "output_dir", "markdowns",
    "node_modules", "_BASELINE_ORIGINAL", "_baseline_original",
}
EXCLUDE_DIR_PREFIXES = ("data/storage", "data/output_dir", "data/markdowns",
                        "data/pdfs", "data/texts", "data/documents",
                        "araT5/models", "araT5/tuning", "araT5/data_msa",
                        "araT5/Dataset", "araT5/data", "araT5/dataset",
                        "data/logs", "data/chunking_logs", "data/crawler",
                        "data/new_uploads", "files/new_uploads")
EXCLUDE_FILE_SUFFIXES = (".pyc", ".pyo", ".pkl", ".db", ".log", ".tmp", ".zip")
EXCLUDE_FILE_NAMES = {
    ".env", "semantic_cache.json", "eval_report.json", "eval_fusion_only.json",
    "query.json", "response.json",
}
# Keep PDFs and the CI workflow despite directory rules.
FORCE_INCLUDE_SUFFIXES = (".pdf",)


def should_skip(rel: Path) -> bool:
    posix = rel.as_posix()
    if any(part in EXCLUDE_DIR_NAMES for part in rel.parts):
        return True
    if any(posix.startswith(p) for p in EXCLUDE_DIR_PREFIXES):
        return True
    if rel.name in EXCLUDE_FILE_NAMES:
        return True
    if rel.suffix in EXCLUDE_FILE_SUFFIXES and rel.suffix not in FORCE_INCLUDE_SUFFIXES:
        return True
    return False


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: make_zip.py <project_root> <output_zip>")
        return 2
    root = Path(sys.argv[1]).resolve()
    out_zip = Path(sys.argv[2]).resolve()
    if not root.is_dir():
        print("not a directory:", root)
        return 1

    files: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if should_skip(rel):
            continue
        files.append(rel)

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in files:
            # Force UTF-8 filename flags so non-ASCII names extract correctly on
            # Windows and every other platform.
            name = (Path(root.name) / rel).as_posix()
            zf.write(root / rel, arcname=name)
            total += 1
    print(f"zipped {total} files -> {out_zip} ({out_zip.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
