"""Knowledge-base version counter.

Cached answers are only valid for the corpus they were built from. Ingestion and
deletion bump this number when they FINISH; the cache stores the version with
every entry and ignores entries from an older version. Because it lives in a
small file, a separate ingestion process (CLI) invalidates a running server's
cache too.
"""

import logging
import threading
from pathlib import Path
from typing import Optional

from src.config import KB_VERSION_PATH

logger = logging.getLogger("kb_version")
_lock = threading.Lock()


def get_kb_version(path: Optional[Path] = None) -> int:
    p = Path(path or KB_VERSION_PATH)
    try:
        return int(p.read_text(encoding="utf-8").strip() or 0)
    except (OSError, ValueError):
        return 0


def bump_kb_version(path: Optional[Path] = None) -> int:
    p = Path(path or KB_VERSION_PATH)
    with _lock:
        new_version = get_kb_version(p) + 1
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(str(new_version), encoding="utf-8")
        except OSError as exc:
            logger.warning("Could not write KB version file %s: %s", p, exc)
        return new_version
