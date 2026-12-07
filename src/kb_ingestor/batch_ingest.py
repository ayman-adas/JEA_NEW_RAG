"""Index the official knowledge base (``data/texts``) into Chroma + BM25.

PDFs are converted first with ``python tools/convert_pdfs.py`` (review, then
``--promote``); only reviewed Markdown in ``data/texts`` is indexed.

Usage:
  python -m src.kb_ingestor.batch_ingest              # reset storage, index data/texts
  python -m src.kb_ingestor.batch_ingest --no-reset   # incremental (unchanged files are skipped)
  python -m src.kb_ingestor.batch_ingest --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path

if sys.platform == "win32":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import (  # noqa: E402
    BM25_INDEX_PATH,
    CHROMA_PERSIST_DIR,
    REGISTRY_DB_PATH,
    STORAGE_DIR,
    TEXTS_DIR,
)


def reset_storage_db():
    """Remove the dense store, the sparse store and processed document rows together.

    Only ``processed_documents`` is cleared inside ``REGISTRY_DB_PATH`` so live
    chat sessions, tickets, and feedback stored in the same SQLite database survive
    full re-indexing without downtime.
    """
    print("[reset] Removing vector store, BM25 index and document registry rows ...")
    if CHROMA_PERSIST_DIR.exists():
        shutil.rmtree(CHROMA_PERSIST_DIR, ignore_errors=True)
    try:
        os.remove(BM25_INDEX_PATH)
    except FileNotFoundError:
        pass
    if REGISTRY_DB_PATH.exists():
        import sqlite3
        conn = sqlite3.connect(str(REGISTRY_DB_PATH), timeout=10.0)
        try:
            if conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='processed_documents'"
            ).fetchone():
                conn.execute("DELETE FROM processed_documents;")
                conn.commit()
        finally:
            conn.close()
    CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)


def index_texts_directory(texts_dir: Path, pipeline, registry, dry_run: bool = False) -> int:
    """Index every ``.md`` / ``.txt`` under ``texts_dir``; returns the number of files indexed."""
    from src.kb_ingestor.ingestion import source_id_for

    texts_dir = Path(texts_dir)
    files = sorted(list(texts_dir.rglob("*.md")) + list(texts_dir.rglob("*.txt")))
    print(f"[index] {len(files)} files in {texts_dir}")
    indexed = 0
    present = set()
    for idx, path in enumerate(files, start=1):
        rel = path.relative_to(texts_dir)
        present.add(source_id_for(path))
        if dry_run:
            print(f"  [dry-run {idx}/{len(files)}] {rel}")
            continue
        raw = path.read_text(encoding="utf-8", errors="replace")
        if not raw.strip():
            print(f"  [{idx}/{len(files)}] {rel}: empty, skipped")
            continue
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        existing = registry.get_by_content_hash(sha)
        if (existing and existing.get("status") == "active" and pipeline.indexer.bm25_indexer.corpus
                and existing.get("source_id") == source_id_for(path)):
            print(f"  [{idx}/{len(files)}] {rel}: unchanged, skipped")
            continue
        try:
            res = pipeline.ingest_text(path, raw, file_sha=sha)
            registry.register_document(res["document"], path, status="active")
            indexed += 1
            print(f"  [{idx}/{len(files)}] {rel}: {res['indexed_count']} chunks "
                  f"(title: {res['document']['doc_title']})")
        except Exception as exc:  # noqa: BLE001 - report and continue with the next file
            print(f"  [{idx}/{len(files)}] {rel}: FAILED - {exc}")

    if not dry_run:
        # Documents whose file was removed from data/texts leave the index too.
        for source_id in set(pipeline.indexer.bm25_indexer.source_ids()) - present:
            pipeline.indexer.delete_document_chunks(source_id)
            pipeline.catalog.remove(source_id)
            print(f"  removed from index: {source_id}")
        for doc in registry.list_documents():
            if doc.get("source_id") not in present:
                registry.delete_document(doc["source_id"])
        pipeline.flush_memory()
    print(f"[index] done: {indexed} files indexed")
    return indexed


def main(argv=None):
    parser = argparse.ArgumentParser(description="Index the official knowledge base (data/texts).")
    parser.add_argument("--texts-dir", default=str(TEXTS_DIR))
    parser.add_argument("--no-reset", "--no-reset-db", dest="no_reset", action="store_true",
                        help="incremental: keep the index, skip unchanged files")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    from src.cache_db.document_registry import DocumentRegistry
    from src.kb_ingestor.ingestion import IngestionPipeline

    if not args.no_reset and not args.dry_run:
        reset_storage_db()
    index_texts_directory(Path(args.texts_dir), IngestionPipeline(), DocumentRegistry(), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
