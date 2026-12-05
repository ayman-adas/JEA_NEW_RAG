import json
import logging
import math
import os
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

try:
    import numpy as np
except ImportError:  # the cache still works, only the similarity scan is slower
    np = None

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
        save_delay: float = 0.0,
    ):
        self.persist_path = Path(persist_path)
        self.version_fn = version_fn
        # >0: writes are grouped and the file is rewritten at most once per delay (the file holds a
        # vector per entry, so rewriting it on every answer is slow). 0: write at once.
        self.save_delay = float(save_delay)
        self._save_timer: Optional[threading.Timer] = None
        self._matrix = None  # cached (n, d) matrix of normalised query vectors, rebuilt after a change
        self._matrix_rows: List[int] = []
        self.entries: List[Dict[str, Any]] = []
        self._lock = threading.RLock()
        self._load()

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
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Could not load cache from %s: %s", self.persist_path, exc)
                    self.entries = []

    def _save(self):
        # Caller holds the lock.
        self._matrix = None  # every change to the entries goes through here
        if self.save_delay > 0:
            if self._save_timer is None:
                self._save_timer = threading.Timer(self.save_delay, self.flush)
                self._save_timer.daemon = True
                self._save_timer.start()
            return
        self._write()

    def flush(self):
        """Write pending changes to disk now."""
        with self._lock:
            if self._save_timer is not None:
                self._save_timer.cancel()
                self._save_timer = None
            self._write()

    def _write(self):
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
        words = q_norm.split()
        version = self.version_fn()

        with self._lock:
            # Same corpus version, same language, same session scope only.
            candidate_entries = [
                e for e in self.entries
                if e.get("kb_version", 0) == version
                and e.get("lang") == lang
                and (e.get("session_id") == session_id if session_id else not e.get("session_id"))
            ]
            if not candidate_entries:
                return None

            # 1. Exact string match.
            for entry in candidate_entries:
                if entry.get("query_normalized") == q_norm:
                    return entry

            # Vector similarity requires >=2 words to avoid single-token matches.
            if len(words) < 2:
                return None

            if query_vec and len(query_vec) > 0:
                best_entry, best_sim = self._best_match(query_vec, candidate_entries)
                if best_entry and best_sim >= threshold:
                    return best_entry

        return None

    def _best_match(self, query_vec: List[float], candidates: List[Dict[str, Any]]):
        """The candidate whose stored vector is most similar to ``query_vec``."""
        if np is None:
            best_entry, best_sim = None, 0.0
            for entry in candidates:
                cached = entry.get("query_vec")
                sim = cosine_similarity(query_vec, cached) if cached else 0.0
                if sim > best_sim:
                    best_entry, best_sim = entry, sim
            return best_entry, best_sim
        if self._matrix is None:  # rebuilt only after the entries changed
            rows = [i for i, e in enumerate(self.entries) if e.get("query_vec")]
            dims = {len(self.entries[i]["query_vec"]) for i in rows}
            if len(dims) == 1:
                m = np.asarray([self.entries[i]["query_vec"] for i in rows], dtype=np.float32)
                norms = np.linalg.norm(m, axis=1, keepdims=True)
                self._matrix = m / np.where(norms == 0, 1, norms)
                self._matrix_rows = rows
            else:
                self._matrix, self._matrix_rows = np.zeros((0, 1), dtype=np.float32), []
        if not self._matrix_rows or self._matrix.shape[1] != len(query_vec):
            return None, 0.0
        q = np.asarray(query_vec, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0.0:
            return None, 0.0
        sims = self._matrix @ (q / q_norm)
        allowed = {id(e) for e in candidates}
        best_entry, best_sim = None, 0.0
        for k in np.argsort(-sims):
            entry = self.entries[self._matrix_rows[int(k)]]
            if id(entry) in allowed:
                best_entry, best_sim = entry, float(sims[int(k)])
                break
        return best_entry, best_sim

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
            self._save()

    # ------------------------------------------------------------------ #
    # Invalidation
    # ------------------------------------------------------------------ #
    def clear(self):
        """Clear the entire cache (e.g. at startup)."""
        with self._lock:
            self.entries = []
            self._save()
            self.flush()  # clearing must reach the file at once, whatever the save delay

    def invalidate_all(self):
        """Alias for :meth:`clear`."""
        self.clear()

    def invalidate_session(self, session_id: str):
        with self._lock:
            self.entries = [e for e in self.entries if e.get("session_id") != session_id]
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
                _shared_cache = SemanticCache(save_delay=float(os.getenv("CACHE_SAVE_DELAY", "2.0")))
    return _shared_cache
