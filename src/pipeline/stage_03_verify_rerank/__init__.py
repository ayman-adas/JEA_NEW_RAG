"""Stage 03: Reranking & CRAG Confidence Evaluation.

Lazy attribute access (PEP 562): importing this subpackage must not require the
heavy DL stack. ``PriorityReranker`` (which pulls in torch/FlagEmbedding) loads
only when actually accessed; ``DeterministicConfidenceEvaluator`` is pure Python.
"""
from typing import Any

_LAZY_IMPORTS = {
    "DeterministicConfidenceEvaluator": ".confidence",
    "PriorityReranker": ".reranker",
}

__all__ = list(_LAZY_IMPORTS.keys())


def __getattr__(name: str) -> Any:
    module_path = _LAZY_IMPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(module_path, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(list(globals().keys()) + list(_LAZY_IMPORTS.keys()))
