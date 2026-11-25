try:
    import hnswlib
    import numpy as np
    _HAS_HNSW = True
except ImportError:
    try:
        import chroma_hnswlib as hnswlib
        import numpy as np
        _HAS_HNSW = True
    except ImportError:
        _HAS_HNSW = False

import json
import logging
import math
import re
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.cache_db.kb_version import get_kb_version
from src.config import CACHE_MAX_ENTRIES, CACHE_PERSIST_PATH, CACHE_SIMILARITY_THRESHOLD

logger = logging.getLogger("semantic_cache")

# Phrases that mark an answer as a refusal / failure: these are never cached.
_NOT_CACHED_PHRASES = [
    "لم أتمكن من العثور على معلومات دقيقة",
    "لم أتمكن من العثور على هذه المعلومة",
    "لم أتمكن من تأكيد",
    "I couldn't find that information",
    "I could not find verified information",
    "I couldn't confirm",
    "لا تتوفر تفاصيل دقيقة",
    "غير مذكور في المصادر",
    "عذراً، لا يمكنني إجابة",
    "no relevant information found",
]

_PUNCT_RE = re.compile(r"[\s\?\؟\!\.\,\،\;\:\-_\'\"\(\)\[\]]+", re.UNICODE)


def _clean_cache_query(q: str) -> str:
    from src.normalization import normalize_arabic
    norm = normalize_arabic(q or "").lower()
    return _PUNCT_RE.sub(" ", norm).strip()


def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    return dot / (norm1 * norm2)


def _slim_sources(sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep only what the UI needs from a source (the cache file stays small)."""
    slim = []
    for s in sources or []:
        if not isinstance(s, dict):
            continue
        if "snippet" in s:  # already a citation card
            slim.append({k: s.get(k) for k in ("n", "title", "file", "page", "page_end", "section",
                                               "snippet", "status")})
            continue
        slim.append({
            "title": s.get("title") or s.get("file_name") or s.get("source_id"),
            "text": (s.get("text") or s.get("chunk_text") or "")[:300],
            "final_score": s.get("final_score"),
        })
    return slim


class SemanticCache:
    """Thread-safe answer cache.

    An entry matches only when ALL of these agree: the (normalized) question,
    the language, the session scope, and the knowledge-base version. Bumping the
    KB version (done when ingestion finishes) therefore invalidates everything
    built from the old corpus, even in a different process.

    Use :func:`get_cache` so the engine, the admin routes and start-up share ONE
    instance; separate instances each keep their own in-memory copy.
    """

    def __init__(
        self,
        persist_path: Path = CACHE_PERSIST_PATH,
        version_fn: Callable[[], int] = get_kb_version,
    ):
        self.persist_path = Path(persist_path)
        self.version_fn = version_fn
        self.entries: List[Dict[str, Any]] = []
        self._exact_index: Dict[Tuple[int, Optional[str], Optional[str], str], Dict[str, Any]] = {}
        self._hnsw_index: Optional[Any] = None
        self._hnsw_meta: List[Dict[str, Any]] = []
        self._lock = threading.RLock()
        self._load()

    def _rebuild_exact_index(self):
        self._exact_index = {}
        for e in self.entries:
            key = (
                e.get("kb_version", 0),
                e.get("lang"),
                e.get("session_id"),
                _clean_cache_query(e.get("query_normalized", "")),
            )
            self._exact_index[key] = e

        # Rebuild HNSW vector tier index if available
        self._hnsw_index = None
        self._hnsw_meta = []
        if _HAS_HNSW:
            vec_entries = [e for e in self.entries if e.get("query_vec")]
            if vec_entries:
                try:
                    dim = len(vec_entries[0]["query_vec"])
                    idx = hnswlib.Index(space="cosine", dim=dim)
                    idx.init_index(max_elements=max(CACHE_MAX_ENTRIES, 1000), ef_construction=100, M=16)
                    idx.set_ef(40)
                    vecs = np.array([e["query_vec"] for e in vec_entries], dtype=np.float32)
                    idx.add_items(vecs, np.arange(len(vec_entries)))
                    self._hnsw_index = idx
                    self._hnsw_meta = vec_entries
                except Exception as exc:
                    logger.debug("HNSW build skipped: %s", exc)

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def _load(self):
        with self._lock:
            if self.persist_path.exists():
                try:
                    with open(self.persist_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    self.entries = data if isinstance(data, list) else []
                    self._rebuild_exact_index()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Could not load cache from %s: %s", self.persist_path, exc)
                    self.entries = []
                    self._exact_index = {}

    def _save(self):
        # Caller holds the lock.
        try:
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)
            # Atomic write: write to a temp file then replace, so a crash cannot
            # leave a truncated cache file behind.
            tmp_path = self.persist_path.with_suffix(self.persist_path.suffix + ".tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self.entries, f, ensure_ascii=False)
            tmp_path.replace(self.persist_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not persist cache to %s: %s", self.persist_path, exc)

    # ------------------------------------------------------------------ #
    # Reads / writes
    # ------------------------------------------------------------------ #
    def get(
        self,
        query: str,
        query_vec: Optional[List[float]] = None,
        threshold: float = CACHE_SIMILARITY_THRESHOLD,
        session_id: Optional[str] = None,
        lang: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        q_norm = query.strip().lower()
        q_clean = _clean_cache_query(query)
        words = q_norm.split()
        version = self.version_fn()
        exact_key = (version, lang, session_id if session_id else None, q_clean)

        with self._lock:
            # 1. Instant O(1) exact hash match.
            if exact_key in self._exact_index:
                return self._exact_index[exact_key]

            # Same corpus version, same language, same session scope only.
            candidate_entries = [
                e for e in self.entries
                if e.get("kb_version", 0) == version
                and e.get("lang") == lang
                and (e.get("session_id") == session_id if session_id else not e.get("session_id"))
            ]
            if not candidate_entries:
                return None

            # Fallback exact string match if index didn't hit.
            for entry in candidate_entries:
                if _clean_cache_query(entry.get("query_normalized", "")) == q_clean:
                    return entry

            # Vector similarity requires >=2 words to avoid single-token matches.
            if len(words) < 2:
                return None

            if query_vec and len(query_vec) > 0:
                # 2. O(d log N) ANN search using HNSW if available
                if self._hnsw_index is not None and len(self._hnsw_meta) > 10:
                    try:
                        labels, dists = self._hnsw_index.knn_query(np.array(query_vec, dtype=np.float32), k=1)
                        best_idx = int(labels[0][0])
                        sim = 1.0 - float(dists[0][0])
                        if sim >= threshold and 0 <= best_idx < len(self._hnsw_meta):
                            e = self._hnsw_meta[best_idx]
                            if (e.get("kb_version", 0) == version and e.get("lang") == lang
                                    and (e.get("session_id") == session_id if session_id else not e.get("session_id"))):
                                return e
                    except Exception as exc:
                        logger.debug("HNSW query fallback: %s", exc)

                # Linear fallback scan
                best_entry = None
                best_sim = 0.0
                for entry in candidate_entries:
                    cached_vec = entry.get("query_vec")
                    if cached_vec:
                        sim = cosine_similarity(query_vec, cached_vec)
                        if sim > best_sim:
                            best_sim = sim
                            best_entry = entry
                if best_entry and best_sim >= threshold:
                    return best_entry

        return None

    def put(
        self,
        query: str,
        answer: str,
        sources: List[Dict[str, Any]],
        query_vec: Optional[List[float]] = None,
        session_id: Optional[str] = None,
        lang: Optional[str] = None,
    ):
        if not answer or not answer.strip():
            return  # Do not cache empty answers.

        # Never cache failure / abstention / uncertainty phrases.
        ans_lower = answer.lower()
        if any(phrase.lower() in ans_lower for phrase in _NOT_CACHED_PHRASES):
            return

        q_norm = query.strip().lower()
        entry = {
            "query_normalized": q_norm,
            "answer": answer,
            "sources": _slim_sources(sources),
            "lang": lang,
            "kb_version": self.version_fn(),
        }
        if session_id:
            entry["session_id"] = session_id
        if query_vec:
            entry["query_vec"] = [round(x, 5) for x in query_vec]

        with self._lock:
            version = entry["kb_version"]
            # Drop entries built from an older corpus.
            self.entries = [e for e in self.entries if e.get("kb_version", 0) == version]
            self.entries.insert(0, entry)
            self.entries = self.entries[:CACHE_MAX_ENTRIES]
            self._rebuild_exact_index()
            self._save()

    # ------------------------------------------------------------------ #
    # Invalidation
    # ------------------------------------------------------------------ #
    def clear(self):
        """Clear the entire cache (e.g. at startup)."""
        with self._lock:
            self.entries = []
            self._exact_index = {}
            self._hnsw_index = None
            self._hnsw_meta = []
            self._save()

    def invalidate_all(self):
        """Alias for :meth:`clear`."""
        self.clear()

    def invalidate_session(self, session_id: str):
        with self._lock:
            self.entries = [e for e in self.entries if e.get("session_id") != session_id]
            self._rebuild_exact_index()
            self._save()

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            n = len(self.entries)
            n_with_vec = sum(1 for e in self.entries if e.get("query_vec"))
            sessions = {e.get("session_id") for e in self.entries}
            sessions.discard(None)
        return {"entries": n, "with_vector": n_with_vec, "sessions": len(sessions)}


_shared_cache: Optional[SemanticCache] = None
_shared_lock = threading.Lock()


def get_cache() -> SemanticCache:
    """The single process-wide cache (engine, admin routes and start-up share it)."""
    global _shared_cache
    if _shared_cache is None:
        with _shared_lock:
            if _shared_cache is None:
                _shared_cache = SemanticCache()
    return _shared_cache
