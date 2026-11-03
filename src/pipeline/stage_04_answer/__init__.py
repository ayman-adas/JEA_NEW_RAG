"""Stage 04: Answer Routing & Dynamic RAG LLM Generation.

Lazy attribute access (PEP 562) so lightweight helpers (``AnswerRouter``) import
without pulling in ``requests`` / the generator's heavier imports.
"""
from typing import Any

_LAZY_IMPORTS = {
    "AnswerRouter": ".answer_router",
    "ResponseGeneratorAgent": ".generator_agent",
    "strip_reasoning": ".generator_agent",
    "clean_formatting": ".generator_agent",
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
