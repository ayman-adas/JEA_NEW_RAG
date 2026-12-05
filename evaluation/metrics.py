"""Pure, dependency-free information-retrieval metrics.

All functions operate on plain Python lists and are unit-testable without any
model, GPU or vector database. They are intentionally free of project imports
so they can be reused by the CLI, tests and notebooks.

Conventions
-----------
* A "ranking" is an ordered list of retrieved item identifiers (best first).
* A "relevant set" is the set of gold identifiers for a single query.
* Identifiers are matched with a normalizer callback so that e.g. a chunk id
  ``pdf_النظام_الداخلي_c12`` can be matched against a gold ``parent_id``.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

Identifier = str


def _default_key(item: Identifier) -> Identifier:
    return item


def _unique(ranking: Sequence[Identifier]) -> List[Identifier]:
    """The ranking with each document counted once, at its first position.

    Retrieval returns chunks, and several chunks can belong to the same document. Counting
    the document at every one of those positions made nDCG and MAP exceed 1.
    """
    seen = set()
    out = []
    for item in ranking:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def recall_at_k(ranking: Sequence[Identifier], relevant: Iterable[Identifier], k: int) -> float:
    """Fraction of relevant items found in the top-k of the ranking.

    Returns 0.0 when ``relevant`` is empty (nothing to recall).
    """
    rel = set(relevant)
    if not rel:
        return 0.0
    top_k = set(ranking[:k])
    return len(top_k & rel) / float(len(rel))


def precision_at_k(ranking: Sequence[Identifier], relevant: Iterable[Identifier], k: int) -> float:
    """Fraction of the top-k results that are relevant."""
    rel = set(relevant)
    if k <= 0:
        return 0.0
    top_k = ranking[:k]
    if not top_k:
        return 0.0
    return sum(1 for item in top_k if item in rel) / float(len(top_k))


def reciprocal_rank(ranking: Sequence[Identifier], relevant: Iterable[Identifier]) -> float:
    """Reciprocal of the rank position of the first relevant item (0 if none)."""
    rel = set(relevant)
    for idx, item in enumerate(ranking, start=1):
        if item in rel:
            return 1.0 / idx
    return 0.0


def average_precision(ranking: Sequence[Identifier], relevant: Iterable[Identifier]) -> float:
    """Mean of precision@i over all positions where a relevant item is found."""
    rel = set(relevant)
    if not rel:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for idx, item in enumerate(_unique(ranking), start=1):
        if item in rel:
            hits += 1
            precision_sum += hits / idx
    if hits == 0:
        return 0.0
    return precision_sum / float(len(rel))


def ndcg_at_k(ranking: Sequence[Identifier], relevant: Iterable[Identifier], k: int) -> float:
    """Normalized Discounted Cumulative Gain at k with binary relevance."""
    rel = set(relevant)
    if not rel:
        return 0.0
    dcg = 0.0
    for idx, item in enumerate(_unique(ranking[:k]), start=1):
        if item in rel:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(rel), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def hit_rate_at_k(ranking: Sequence[Identifier], relevant: Iterable[Identifier], k: int) -> float:
    """1.0 if at least one relevant item appears in the top-k, else 0.0."""
    rel = set(relevant)
    if not rel:
        return 0.0
    return 1.0 if set(ranking[:k]) & rel else 0.0


def aggregate_metrics(
    per_query_rankings: Sequence[Tuple[Sequence[Identifier], Set[Identifier]]],
    k_values: Sequence[int] = (5, 10, 20),
) -> Dict[str, float]:
    """Average all metrics across queries.

    ``per_query_rankings`` is a list of ``(ranking, relevant_set)`` pairs.
    Queries with an empty relevant set are skipped for recall/MRR/nDCG so that
    unanswerable questions do not silently deflate the score; they are still
    counted in ``n_queries``.
    """
    n = len(per_query_rankings)
    if n == 0:
        return {"n_queries": 0}

    scored = [(r, rel) for (r, rel) in per_query_rankings if rel]
    n_scored = len(scored)
    out: Dict[str, float] = {"n_queries": float(n), "n_scored": float(n_scored)}
    if n_scored == 0:
        return out

    for k in k_values:
        out[f"recall@{k}"] = sum(recall_at_k(r, rel, k) for r, rel in scored) / n_scored
        out[f"precision@{k}"] = sum(precision_at_k(r, rel, k) for r, rel in scored) / n_scored
        out[f"ndcg@{k}"] = sum(ndcg_at_k(r, rel, k) for r, rel in scored) / n_scored
        out[f"hit_rate@{k}"] = sum(hit_rate_at_k(r, rel, k) for r, rel in scored) / n_scored

    out["mrr"] = sum(reciprocal_rank(r, rel) for r, rel in scored) / n_scored
    out["map"] = sum(average_precision(r, rel) for r, rel in scored) / n_scored
    return out


def match_ranking_to_gold(
    retrieved_ids: Sequence[Identifier],
    gold_ids: Iterable[Identifier],
    normalize: Optional[Callable[[Identifier], str]] = None,
) -> Tuple[List[Identifier], Set[Identifier]]:
    """Project retrieved ids onto gold ids using a normalization callback.

    Gold ids may refer to a *parent* document while retrieved ids refer to a
    *child* chunk. Passing a ``normalize`` function that maps both onto a common
    key (e.g. the parent_id) makes recall measure "did we retrieve any chunk
    belonging to the correct source".
    """
    key = normalize or _default_key
    gold_norm = {key(g) for g in gold_ids}
    projected = [key(r) for r in retrieved_ids]
    return projected, gold_norm
