# Stage 02: Hybrid Knowledge Base Retrieval & Search
#
# Lazy attribute access (PEP 562): importing this subpackage must NOT pull in
# chromadb / embedding models. Heavy symbols load only when accessed.
from typing import Any

_LAZY_IMPORTS = {
    "BM25Retriever": ".bm25_retriever",
    "BM25Indexer": ".bm25_search",
    "RetrieverAgent": ".retriever_agent",
    "RRFFusion": ".rrf_fusion",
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
