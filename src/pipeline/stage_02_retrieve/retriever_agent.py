import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from src.config import CHROMA_COLLECTION_NAME, CHROMA_PERSIST_DIR, RRF_DENSE_WEIGHT, RRF_K, RRF_SPARSE_WEIGHT

from .rrf_fusion import RRFFusion

logger = logging.getLogger("retriever")


def _candidate(chunk_id: str, text: str, meta: Dict[str, Any], **scores: Any) -> Dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "text": text,
        "source_id": meta.get("source_id", ""),
        "file_name": meta.get("file_name", ""),
        "doc_title": meta.get("doc_title", ""),
        "section": meta.get("section", ""),
        "page": meta.get("page", 0),
        "page_end": meta.get("page_end", 0),
        "parent_id": meta.get("parent_id", ""),
        "parent_text": meta.get("parent_text") or text,
        **scores,
    }


class RetrieverAgent:
    """Hybrid retrieval: BGE-M3 dense search (Chroma) + Arabic BM25, merged with weighted RRF.

    Draft and superseded documents (per the document catalog) are left out unless
    ``include_inactive`` is set.
    """

    def __init__(self, rrf_k: int = RRF_K, dense_weight: float = RRF_DENSE_WEIGHT,
                 sparse_weight: float = RRF_SPARSE_WEIGHT):
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        from src.kb_ingestor.doc_catalog import get_catalog
        from src.kb_ingestor.ingestion import BGEM3Embedder

        from .bm25_search import BM25Indexer

        self.client = chromadb.PersistentClient(path=str(CHROMA_PERSIST_DIR),
                                                settings=ChromaSettings(anonymized_telemetry=False))
        self.collection = self.client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine", "description": "Guild Knowledge Base BGE-M3 Embeddings"},
        )
        self.embedder = BGEM3Embedder()
        self.bm25 = BM25Indexer()
        self.catalog = get_catalog()
        self.fusion = RRFFusion(k=rrf_k)
        self.dense_weight = float(dense_weight)
        self.sparse_weight = float(sparse_weight)

    def embed(self, texts: List[str]) -> List[Optional[List[float]]]:
        if not texts or not self.embedder.is_available():
            return [None] * len(texts)
        dense, _ = self.embedder.embed_texts(texts)
        return dense if dense and len(dense) == len(texts) else [None] * len(texts)

    def _dense_search(self, query: str, top_k: int, query_vec: Optional[List[float]]) -> List[Dict[str, Any]]:
        try:
            qv = query_vec if query_vec is not None and len(query_vec) else self.embed([query])[0]
            if qv is None:
                return []
            res = self.collection.query(query_embeddings=[qv], n_results=max(top_k, 1),
                                        include=["documents", "metadatas", "distances"])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Dense search failed: %s", exc)
            return []
        if not res or not res.get("documents") or not res["documents"][0]:
            return []
        return [
            _candidate(res["ids"][0][i], doc, res["metadatas"][0][i] or {}, distance=res["distances"][0][i])
            for i, doc in enumerate(res["documents"][0])
        ]

    def _sparse_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        try:
            hits = self.bm25.search(query, top_k=top_k)
        except Exception as exc:  # noqa: BLE001
            logger.warning("BM25 search failed: %s", exc)
            return []
        return [_candidate(c.get("chunk_id", ""), c.get("text", ""), c, bm25_score=score) for c, score in hits]

    def _with_status(self, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        self.catalog.refresh()
        for c in candidates:
            c["status"] = self.catalog.status(c["source_id"]) if c.get("source_id") else "current"
        return candidates

    def retrieve_hybrid(self, query: str, top_k: int = 20, query_vec: Optional[List[float]] = None,
                        include_inactive: bool = False) -> List[Dict[str, Any]]:
        if not query or not query.strip():
            return []
        branch_k = top_k * 2
        with ThreadPoolExecutor(max_workers=2) as pool:
            dense_f = pool.submit(self._dense_search, query, branch_k, query_vec)
            sparse_f = pool.submit(self._sparse_search, query, branch_k)
            dense, sparse = self._with_status(dense_f.result()), self._with_status(sparse_f.result())
        if not include_inactive:
            dense = [c for c in dense if c["status"] == "current"]
            sparse = [c for c in sparse if c["status"] == "current"]
        return self.fusion.combine([dense, sparse], top_k=top_k, weights=[self.dense_weight, self.sparse_weight])

    def retrieve_multi(self, queries: List[str], top_k: int = 30, include_inactive: bool = False,
                       query_vecs: Optional[List[Optional[List[float]]]] = None) -> List[Dict[str, Any]]:
        """Search several wordings of one question and merge the rankings."""
        unique = []
        for i, q in enumerate(queries):
            q = (q or "").strip()
            if q and q not in [u for u, _ in unique]:
                unique.append((q, query_vecs[i] if query_vecs and i < len(query_vecs) else None))
        if not unique:
            return []
        if not getattr(self, "embedder", None) or not getattr(self.embedder, "is_available", lambda: True)():
            lists = [self.retrieve_hybrid(q, top_k=top_k, query_vec=None, include_inactive=include_inactive)
                     for q, _ in unique]
            return lists[0] if len(lists) == 1 else self.fusion.combine(lists, top_k=top_k)
        if any(v is None for _, v in unique):
            vecs = self.embed([q for q, _ in unique])
            unique = [(q, v if v is not None else vecs[i]) for i, (q, v) in enumerate(unique)]
        lists = [self.retrieve_hybrid(q, top_k=top_k, query_vec=v, include_inactive=include_inactive)
                 for q, v in unique]
        return lists[0] if len(lists) == 1 else self.fusion.combine(lists, top_k=top_k)
