from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from src.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_PERSIST_DIR,
    RRF_DENSE_WEIGHT,
    RRF_K,
    RRF_SPARSE_WEIGHT,
)

from .rrf_fusion import RRFFusion


class RetrieverAgent:
    """
    Hybrid Knowledge Retriever Agent combining:
    1. Dense Vector Search via ChromaDB & BGE-M3.
    2. Sparse Keyword Search via BM25 (Arabic Normalized).
    3. Weighted Reciprocal Rank Fusion (RRF) score merging.

    Dense and sparse branches run concurrently (dense is GPU-bound, BM25 is
    CPU-bound). Fusion is delegated to :class:`RRFFusion` so the weights and the
    ``k`` constant come from a single tuned place (``src.config``).
    """

    def __init__(
        self,
        rrf_k: int = RRF_K,
        dense_weight: float = RRF_DENSE_WEIGHT,
        sparse_weight: float = RRF_SPARSE_WEIGHT,
    ):
        from src.kb_ingestor.ingestion import BGEM3Embedder
        self.client = chromadb.PersistentClient(
            path=str(CHROMA_PERSIST_DIR),
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine", "description": "Guild Knowledge Base BGE-M3 Embeddings"}
        )
        self.embedder = BGEM3Embedder()
        # Imported lazily inside the module graph; see BM25Indexer.
        from .bm25_search import BM25Indexer
        self.bm25 = BM25Indexer()
        self.fusion = RRFFusion(k=rrf_k)
        self.dense_weight = float(dense_weight)
        self.sparse_weight = float(sparse_weight)

    def _dense_search(
        self, query: str, top_k: int, query_vec: Optional[List[float]]
    ) -> List[Dict[str, Any]]:
        dense_candidates: List[Dict[str, Any]] = []
        try:
            if not getattr(self.embedder, "is_available", lambda: True)():
                return []
            if query_vec and len(query_vec) > 0:
                qv = query_vec
            else:
                dense_vecs, _ = self.embedder.embed_texts([query])
                qv = dense_vecs[0] if (dense_vecs and len(dense_vecs[0]) > 0) else None
            if qv and len(qv) > 0:
                results = self.collection.query(
                    query_embeddings=[qv],
                    n_results=max(top_k, 1),
                    include=["documents", "metadatas", "distances"]
                )
                if results and results.get("documents") and results["documents"][0]:
                    docs = results["documents"][0]
                    metas = results["metadatas"][0]
                    dists = results["distances"][0]
                    ids = results["ids"][0] if "ids" in results else [f"dense_{i}" for i in range(len(docs))]

                    for i in range(len(docs)):
                        meta = metas[i] if i < len(metas) else {}
                        dense_candidates.append({
                            "chunk_id": ids[i],
                            "text": docs[i],
                            "title": meta.get("file_name", "وثيقة"),
                            "file_name": meta.get("file_name", ""),
                            "doc_title": meta.get("doc_title", ""),
                            "status": meta.get("status", "current"),
                            "doc_authority": meta.get("doc_authority"),
                            "section_title": f"جزء {meta.get('chunk_index', 1)}",
                            "page": meta.get("page", 0),
                            "page_end": meta.get("page_end", 0),
                            "section": meta.get("section", ""),
                            "distance": dists[i],
                            "parent_id": meta.get("parent_id", ""),
                            "parent_text": meta.get("parent_text", docs[i]),
                            "metadata": meta
                        })
        except Exception as e:  # noqa: BLE001
            print(f"[Retriever Warning] Dense search failed: {e}")
        return dense_candidates

    def _sparse_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        bm25_candidates: List[Dict[str, Any]] = []
        try:
            if not self.bm25.corpus and self.bm25.index_path.exists():
                self.bm25.load()
            bm25_raw_results = self.bm25.search(query, top_k=top_k)
            for chunk_item, score in bm25_raw_results:
                meta = chunk_item.get("metadata", {})
                bm25_candidates.append({
                    "chunk_id": chunk_item.get("chunk_id", f"bm25_{len(bm25_candidates)}"),
                    "text": chunk_item.get("text", ""),
                    "title": meta.get("file_name", chunk_item.get("file_name", "وثيقة")),
                    "file_name": meta.get("file_name", chunk_item.get("file_name", "")),
                    "doc_title": chunk_item.get("doc_title", ""),
                    "status": chunk_item.get("status", "current"),
                    "doc_authority": chunk_item.get("doc_authority"),
                    "section_title": f"جزء {chunk_item.get('chunk_index', 1)}",
                    "page": chunk_item.get("page", 0),
                    "page_end": chunk_item.get("page_end", 0),
                    "section": chunk_item.get("section", ""),
                    "bm25_score": score,
                    "parent_id": chunk_item.get("parent_id", ""),
                    "parent_text": chunk_item.get("parent_text", chunk_item.get("text", "")),
                    "metadata": meta
                })
        except Exception as e:  # noqa: BLE001
            print(f"[Retriever Warning] BM25 search failed: {e}")
        return bm25_candidates

    def retrieve_hybrid(
        self,
        query: str,
        top_k: int = 20,
        rrf_k: Optional[int] = None,
        query_vec: Optional[List[float]] = None,
        include_inactive: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Execute hybrid retrieval.

        - Fetch up to ``top_k`` candidates from each branch.
        - Run dense (GPU) and BM25 (CPU) concurrently.
        - Fuse the two rankings with weighted RRF and return the top ``top_k``.

        ``query_vec`` may be a precomputed BGE-M3 vector (e.g. reused from the
        semantic cache lookup) to avoid re-embedding the query.

        Draft and superseded documents are dropped (before fusion, so they cannot
        crowd out current ones) unless ``include_inactive`` is true.
        """
        if not query or not query.strip():
            return []

        # Pull a slightly larger per-branch pool so fusion has room to reorder.
        branch_k = max(top_k, top_k * 2)

        with ThreadPoolExecutor(max_workers=2) as pool:
            dense_future = pool.submit(self._dense_search, query, branch_k, query_vec)
            sparse_future = pool.submit(self._sparse_search, query, branch_k)
            dense_candidates = dense_future.result()
            bm25_candidates = sparse_future.result()

        if not include_inactive:
            dense_candidates = [c for c in dense_candidates if c.get("status", "current") == "current"]
            bm25_candidates = [c for c in bm25_candidates if c.get("status", "current") == "current"]

        if rrf_k is not None and rrf_k != self.fusion.k:
            self.fusion.k = rrf_k

        return self.fusion.combine(
            [dense_candidates, bm25_candidates],
            top_k=top_k,
            weights=[self.dense_weight, self.sparse_weight],
        )

    def retrieve_multi(
        self,
        queries: List[Dict[str, Any]],
        top_k: int = 30,
        include_inactive: bool = False,
    ) -> List[Dict[str, Any]]:
        """Retrieve for several phrasings of the same question and merge them.

        ``queries`` is a list of ``{"text": str, "vec": optional precomputed vector}``.
        The original wording and the MSA rewrite are both searched, so a bad
        rewrite cannot lose a match the original wording would have found.
        """
        ranked_lists = []
        seen = set()
        for q in queries:
            text = (q.get("text") or "").strip()
            if not text or text in seen:
                continue
            seen.add(text)
            ranked_lists.append(
                self.retrieve_hybrid(
                    text, top_k=top_k, query_vec=q.get("vec"), include_inactive=include_inactive
                )
            )
        if not ranked_lists:
            return []
        if len(ranked_lists) == 1:
            return ranked_lists[0]
        return self.fusion.combine(ranked_lists, top_k=top_k)
