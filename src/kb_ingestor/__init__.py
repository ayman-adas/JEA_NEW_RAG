# Knowledge Base Ingestor Package
#
# PEP 562 lazy attribute access: importing ``src.kb_ingestor`` must not pull in
# torch / chromadb / FlagEmbedding. Heavy modules load only when a symbol is used.

from typing import Any

_LAZY_IMPORTS = {
    "index_texts_directory": ".batch_ingest",
    "reset_storage_db": ".batch_ingest",
    "BGEM3Embedder": ".ingestion",
    "IngestionPipeline": ".ingestion",
    "TextChunker": ".ingestion",
    "ChromaIndexer": ".ingestion",
    "clean_document_text": ".ingestion",
    "source_id_for": ".ingestion",
    "DocCatalog": ".doc_catalog",
    "get_catalog": ".doc_catalog",
    "inspect_file_chunking": ".inspect_chunking",
    "interactive_menu": ".inspect_chunking",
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
