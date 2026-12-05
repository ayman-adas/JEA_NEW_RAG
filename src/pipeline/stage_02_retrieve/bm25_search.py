import logging
import math
import pickle
import threading
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.config import BM25_INDEX_PATH
from src.normalization import normalize_arabic, stem_tokens

logger = logging.getLogger(__name__)


def normalize_arabic_text(text: str) -> str:
    """Backward-compatible alias for the shared canonical normalizer.

    Kept so existing imports keep working, but the implementation delegates to
    the single source of truth in ``kb_ingestor.normalization``.
    """
    return normalize_arabic(text)

def tokenize_arabic(text: str) -> List[str]:
    """Tokenize + light-stem so "للمهندسين" and "مهندس" match.

    The same function is used at index time and query time. Changing it requires
    re-ingesting (the persisted BM25 index stores stemmed terms).
    """
    return stem_tokens(text)

class BM25Indexer:
    def __init__(self, index_path: Path = BM25_INDEX_PATH, k1: float = 1.5, b: float = 0.75):
        self.index_path = Path(index_path)
        self.k1 = k1
        self.b = b
        self.corpus: List[Dict[str, Any]] = []
        self.doc_tokens: List[List[str]] = []
        self.doc_len: List[int] = []
        self.avgdl: float = 0.0
        self.doc_freqs: List[Dict[str, int]] = []
        self.idf: Dict[str, float] = {}
        self.inverted_index: Dict[str, List[int]] = {}
        # Background ingestions can overlap; serialize writes to the index.
        self._lock = threading.RLock()
        self.load()

    def clear(self):
        """Reset the index in memory and delete the persisted pickle.

        Used when the embedding model or corpus changes so the sparse index can
        never drift out of sync with the dense (Chroma) index.
        """
        self.corpus = []
        self.doc_tokens = []
        self.doc_len = []
        self.avgdl = 0.0
        self.doc_freqs = []
        self.idf = {}
        self.inverted_index = {}
        try:
            if self.index_path.exists():
                self.index_path.unlink()
        except OSError:
            pass

    def add_chunks(self, chunks: List[Dict[str, Any]], save: bool = True):
        with self._lock:
            self._add_chunks(chunks, save)

    def _add_chunks(self, chunks: List[Dict[str, Any]], save: bool = True):
        """Add or *replace* chunks, keeping the sparse index consistent.

        Chroma uses ``upsert``, so re-ingesting a document replaces its chunks
        there. To match that semantics — and to avoid the old bug where every
        re-ingest appended duplicate rows to the BM25 corpus while Chroma
        replaced them — we first drop any existing chunks whose ``chunk_id``
        matches an incoming one, then append. Indices are rebuilt and the index
        is persisted so it survives a process restart.
        """
        if not chunks:
            return
        incoming_ids = {c.get("chunk_id") for c in chunks if c.get("chunk_id")}
        if incoming_ids:
            keep = [
                i for i, c in enumerate(self.corpus)
                if c.get("chunk_id") not in incoming_ids
            ]
            if len(keep) != len(self.corpus):
                self.corpus = [self.corpus[i] for i in keep]
                self.doc_len = [self.doc_len[i] for i in keep]
                self.doc_freqs = [self.doc_freqs[i] for i in keep]

        for chunk in chunks:
            # The document title is searchable too, so "منفعة الحج" finds a chunk
            # whose body never repeats the title.
            text = f"{chunk.get('doc_title', '')} {chunk.get('text', '')}"
            tokens = tokenize_arabic(text)
            self.corpus.append(chunk)
            self.doc_len.append(len(tokens))
            freqs = {}
            for t in tokens:
                freqs[t] = freqs.get(t, 0) + 1
            self.doc_freqs.append(freqs)
        self._recalc_index()
        if save:
            self.save()

    def remove_document(self, source_id: str, save: bool = True) -> int:
        with self._lock:
            return self._remove_document(source_id, save)

    def _remove_document(self, source_id: str, save: bool = True) -> int:
        """Drop every chunk belonging to ``source_id`` and rebuild the index.

        Mirrors :meth:`ChromaIndexer.delete_document_chunks` so the dense and
        sparse indexes cannot silently diverge when a document is excluded.
        Returns the number of removed chunks.
        """
        if not source_id:
            return 0
        keep = [i for i, c in enumerate(self.corpus) if c.get("source_id") != source_id]
        removed = len(self.corpus) - len(keep)
        if removed:
            self.corpus = [self.corpus[i] for i in keep]
            self.doc_len = [self.doc_len[i] for i in keep]
            self.doc_freqs = [self.doc_freqs[i] for i in keep]
            self._recalc_index()
            if save:
                self.save()
        return removed

    def source_ids(self) -> List[str]:
        """Distinct ``source_id`` values currently present in the sparse index."""
        return sorted({c.get("source_id", "") for c in self.corpus if c.get("source_id")})

    def _recalc_index(self):
        N = len(self.corpus)
        if N == 0:
            self.avgdl = 0.0
            self.idf = {}
            self.inverted_index = {}
            return
        self.avgdl = sum(self.doc_len) / float(N)
        df: Dict[str, int] = {}
        self.inverted_index = {}
        for idx, freqs in enumerate(self.doc_freqs):
            for term in freqs.keys():
                df[term] = df.get(term, 0) + 1
                if term not in self.inverted_index:
                    self.inverted_index[term] = []
                self.inverted_index[term].append(idx)

        self.idf = {}
        for term, freq in df.items():
            idf_val = math.log((N - freq + 0.5) / (freq + 0.5) + 1.0)
            self.idf[term] = max(0.1, idf_val)

    def search(self, query: str, top_k: int = 15) -> List[Tuple[Dict[str, Any], float]]:
        # Ingestion rewrites the index structures; a search in the middle of that would read
        # half-built data, so searches take the same lock.
        with self._lock:
            return self._search(query, top_k)

    def _search(self, query: str, top_k: int = 15) -> List[Tuple[Dict[str, Any], float]]:
        # Auto-reload if disk index has changed or if in-memory corpus is empty
        try:
            if self.index_path.exists():
                mtime = self.index_path.stat().st_mtime
                if getattr(self, "_last_mtime", 0) != mtime or not self.corpus:
                    self.load()
                    self._last_mtime = mtime
        except Exception:
            pass

        q_tokens = tokenize_arabic(query)
        if not q_tokens or not self.corpus:
            return []

        # Find matching document indices via inverted index
        matching_indices = set()
        for t in q_tokens:
            if t in self.inverted_index:
                matching_indices.update(self.inverted_index[t])

        if not matching_indices:
            return []

        scores: Dict[int, float] = {idx: 0.0 for idx in matching_indices}
        for t in q_tokens:
            if t not in self.idf or t not in self.inverted_index:
                continue
            idf_val = self.idf[t]
            for idx in self.inverted_index[t]:
                freqs = self.doc_freqs[idx]
                tf = freqs[t]
                dl = self.doc_len[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / (self.avgdl or 1.0)))
                score = idf_val * (tf * (self.k1 + 1.0)) / denom
                scores[idx] += score

        results = [(self.corpus[i], score) for i, score in scores.items() if score > 0]
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def save(self):
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        # ``doc_tokens`` is never read at query time (only doc_freqs/doc_len are),
        # so it is dropped from the pickle to roughly halve index size/memory.
        data = {
            "corpus": self.corpus,
            "doc_len": self.doc_len,
            "avgdl": self.avgdl,
            "doc_freqs": self.doc_freqs,
            "idf": self.idf,
            "inverted_index": self.inverted_index
        }
        # write to a temporary file and replace, so a crash cannot leave a half-written index
        tmp_path = self.index_path.with_suffix(self.index_path.suffix + ".tmp")
        with open(tmp_path, "wb") as f:
            pickle.dump(data, f)
        tmp_path.replace(self.index_path)

    def load(self):
        with self._lock:
            self._load()

    def _load(self):
        if self.index_path.exists():
            try:
                with open(self.index_path, "rb") as f:
                    data = pickle.load(f)
                    self.corpus = data.get("corpus", [])
                    self.doc_len = data.get("doc_len", [])
                    self.doc_freqs = data.get("doc_freqs", [])
                    self.avgdl = data.get("avgdl", 0.0)
                    self.idf = data.get("idf", {})
                    self.inverted_index = data.get("inverted_index", {})
                    # doc_tokens is optional now (legacy indexes may still carry it).
                    self.doc_tokens = data.get("doc_tokens", [])
                    if not self.inverted_index and self.doc_freqs:
                        self._recalc_index()
            except Exception as exc:  # noqa: BLE001
                # An unreadable index means every keyword search returns nothing: say so loudly.
                logger.error("Could not load the BM25 index %s: %s", self.index_path, exc)
