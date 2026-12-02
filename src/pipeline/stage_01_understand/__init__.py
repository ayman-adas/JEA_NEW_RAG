# Stage 01: Language Understanding, Normalization, Neural Rewriting & Intent Classification
#
# Lazy attribute access (PEP 562): importing this subpackage must NOT pull in
# torch / transformers. Heavy symbols (AraT5, QueryPreprocessor) load only when
# accessed, so lightweight helpers like IntentClassifier import instantly.
from typing import Any

_LAZY_IMPORTS = {
    "AraT5DialectRewriter": ".arat5_rewriter",
    "QueryPreprocessor": ".query_preprocessor",
    "IntentClassifier": ".intent_classifier",
}

__all__ = ["AraT5DialectRewriter", "QueryPreprocessor", "IntentClassifier"]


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
