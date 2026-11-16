"""Check that every knowledge-base document is fully indexed (Chroma + BM25). No models are loaded.

    python tools/check_index.py

For each file in data/texts: chunks in Chroma, chunks in BM25, and the share of the file's
words that appear in its chunks (low coverage = text lost during cleaning or chunking).
Exit code 1 when a document is missing from an index or poorly covered.
"""

from __future__ import annotations

import pickle
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.kb_ingestor.ingestion import source_id_for  # noqa: E402
from src.normalization import normalize_arabic  # noqa: E402

MIN_COVERAGE = 0.95
_WORD = re.compile(r"[\w\u0600-\u06FF]+")
_MARKUP = re.compile(r"<!--.*?-->|<[^>]+>", re.DOTALL)


def _words(text: str) -> set:
    return {w for w in _WORD.findall(normalize_arabic(_MARKUP.sub(" ", text or ""))) if len(w) > 1}


def main() -> int:
    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(path=str(config.CHROMA_PERSIST_DIR), settings=Settings(anonymized_telemetry=False))
    data = client.get_collection(config.CHROMA_COLLECTION_NAME).get(include=["metadatas", "documents"])
    chroma_n, chroma_text = defaultdict(int), defaultdict(list)
    for meta, doc in zip(data["metadatas"], data["documents"]):
        sid = (meta or {}).get("source_id", "")
        chroma_n[sid] += 1
        chroma_text[sid].append(doc or "")

    bm25_n = defaultdict(int)
    if config.BM25_INDEX_PATH.exists():
        with open(config.BM25_INDEX_PATH, "rb") as f:
            for c in pickle.load(f).get("corpus", []):
                bm25_n[c.get("source_id", "")] += 1

    files = sorted(p for p in config.TEXTS_DIR.iterdir() if p.suffix.lower() in (".md", ".txt"))
    problems = 0
    print(f"{'chroma':>6} {'bm25':>5} {'cover':>6}  document")
    for path in files:
        sid = source_id_for(path)
        words = _words(path.read_text(encoding="utf-8"))
        covered = _words(" ".join(chroma_text[sid]))
        coverage = len(words & covered) / len(words) if words else 1.0
        bad = not chroma_n[sid] or not bm25_n[sid] or chroma_n[sid] != bm25_n[sid] or coverage < MIN_COVERAGE
        problems += bad
        print(f"{chroma_n[sid]:>6} {bm25_n[sid]:>5} {coverage:>6.0%}  {path.name}{'   <-- PROBLEM' if bad else ''}")

    known = {source_id_for(p) for p in files}
    orphans = sorted(s for s in set(chroma_n) | set(bm25_n) if s not in known)
    print(f"\n{len(files)} documents, {problems} with problems; "
          f"{sum(chroma_n.values())} Chroma chunks, {sum(bm25_n.values())} BM25 chunks")
    if orphans:
        print("Indexed but no longer in data/texts (stale):", ", ".join(orphans))
    return 1 if problems or orphans else 0


if __name__ == "__main__":
    raise SystemExit(main())
