# Core package lazy exports to prevent circular imports
def __getattr__(name):
    if name in ("KnowledgeRetriever", "RAGChatbot"):
        from .rag_engine import KnowledgeRetriever, RAGChatbot
        return {"KnowledgeRetriever": KnowledgeRetriever, "RAGChatbot": RAGChatbot}[name]
    raise AttributeError(f"module {__name__} has no attribute {name}")

__all__ = ["KnowledgeRetriever", "RAGChatbot"]
