import hashlib
from typing import Any, Dict, List, Optional, Sequence


class RRFFusion:
    """Reciprocal Rank Fusion (RRF).

    Classic RRF assigns each document ``1 / (k + rank)`` per ranked list and
    sums across lists. This implementation additionally supports *weighted* RRF
    (``weight / (k + rank)``), which lets the dense and sparse branches be tuned
    independently on the evaluation set without changing the fusion algorithm.

    RRF is deliberately scale-free: it uses only rank positions, never the raw
    retriever scores (which are not comparable across dense/sparse branches).
    The fused ``rrf_score`` must therefore be used for *ordering only* — never
    surfaced as, or converted into, a confidence/percentage.
    """

    def __init__(self, k: int = 60):
        self.k = k

    def combine(
        self,
        ranked_lists: Sequence[Sequence[Dict[str, Any]]],
        top_k: int = 15,
        weights: Optional[Sequence[float]] = None,
    ) -> List[Dict[str, Any]]:
        """Fuse ranked lists.

        Args:
            ranked_lists: one ordered candidate list per retriever branch.
            top_k: number of fused results to return.
            weights: optional per-branch weights (same length as ranked_lists).
                ``None`` reproduces classic equal-weight RRF.
        """
        if top_k <= 0 or not ranked_lists:
            return []
        if weights is None:
            weights = [1.0] * len(ranked_lists)

        scores: Dict[str, float] = {}
        doc_map: Dict[str, Dict[str, Any]] = {}
        rank_details: Dict[str, Dict[str, int]] = {}

        for list_idx, rank_list in enumerate(ranked_lists):
            list_name = f"branch_{list_idx}"
            weight = weights[list_idx] if list_idx < len(weights) else 1.0
            for rank, doc in enumerate(rank_list, start=1):
                doc_id = doc.get("chunk_id") or doc.get("id") or hashlib.md5((doc.get("text") or "").encode("utf-8")).hexdigest()
                if doc_id not in doc_map:
                    doc_map[doc_id] = doc
                    scores[doc_id] = 0.0
                    rank_details[doc_id] = {}

                rrf_score = weight / (self.k + rank)
                scores[doc_id] += rrf_score
                rank_details[doc_id][list_name] = rank

        combined_docs = []
        for doc_id, score in scores.items():
            doc = dict(doc_map[doc_id])
            doc["rrf_score"] = round(score, 6)
            doc["ranks"] = rank_details[doc_id]
            combined_docs.append(doc)

        import heapq
        return heapq.nlargest(top_k, combined_docs, key=lambda x: x["rrf_score"])
