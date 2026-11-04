# Knowledge Base Ingestor Package
#
# This package intentionally uses PEP 562 lazy attribute access instead of
# eager top-level imports. Importing ``src.kb_ingestor`` used to pull in torch,
# chromadb, FlagEmbedding and the whole ingestion stack as a side effect, which
# made test collection and any lightweight utility import extremely heavy.
# Now the heavy modules load only when a symbol is actually accessed.
#
# Lightweight code (e.g. ``src.normalization``, BM25) should import the concrete
# module directly (``from src.kb_ingestor.ingestion import TextChunker``) rather
# than importing the package root.

from typing import Any

_LAZY_IMPORTS = {
    # from .batch_ingest
    "index_preparsed_markdown_files": ".batch_ingest",
    "index_texts_directory": ".batch_ingest",
    "parse_remaining_pdfs_gpu": ".batch_ingest",
    "reset_storage_db": ".batch_ingest",
    # from .ingestion
    "BGEM3Embedder": ".ingestion",
    "IngestionPipeline": ".ingestion",
    "TextChunker": ".ingestion",
    "ChromaIndexer": ".ingestion",
    "clean_document_text": ".ingestion",
    "lookup_doc_authority": ".ingestion",
    # from .inspect_chunking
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
    globals()[name] = value  # cache for subsequent accesses
    return value


def __dir__():
    return sorted(list(globals().keys()) + list(_LAZY_IMPORTS.keys()))
