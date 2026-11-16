"""Stage 03: cross-encoder reranking. The model loads lazily on first use."""

from typing import Any

__all__ = ["CrossEncoderReranker"]


def __getattr__(name: str) -> Any:
    if name != "CrossEncoderReranker":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from .reranker import CrossEncoderReranker

    return CrossEncoderReranker
