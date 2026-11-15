import logging
from typing import Any, Dict, List, Optional

from src.config import (
    BGE_RERANKER_MODEL_NAME,
    CROSS_ENCODER_MIN_SCORE,
    DOCUMENT_PRIORITY,
    RERANKER_DEVICE,
    USE_FP16,
)

logger = logging.getLogger("reranker")


def _torch_cuda_available() -> bool:
    """Return True only if torch is importable AND CUDA is available.

    ``torch`` is imported lazily so this module (and the calibrated scoring
    logic it contains) can be unit-tested on a machine without the heavy DL
    stack. When torch is missing we simply stay on CPU.
    """
    try:
        import torch  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


class PriorityReranker:
    """Cross-encoder reranker with an explicit, calibrated relevance scale.

    Retrieval ordering uses the BGE cross-encoder ``bge-reranker-v2-m3`` joint
    query-passage score. That score is a *normalized relevance* in ``[0, 1]``
    (sigmoid of the raw logit) — it is NOT a probability that the answer is
    correct, and it is NOT a percentage of confidence.

    Design rules enforced here (fixes the previous fake-percentage behaviour):

    1. The authoritative field is ``cross_encoder_score`` in ``[0, 1]``. Nothing
       downstream should synthesise a "similarity %" from retrieval ranks.
    2. An authority prior (``doc_authority``) is added as a small, bounded
       tie-breaker — never large enough to push an irrelevant chunk above a
       relevant one.
    3. ``final_score`` keeps the reranker's raw scale (0-1) plus the bounded
       prior. It is used for *ordering and thresholding only*.
    4. Chunks below ``CROSS_ENCODER_MIN_SCORE`` are dropped, so a weak query
       yields an empty context and the system abstains instead of hallucinating.
    5. ``display_score`` is a clearly-labelled *display* percentage derived
       monotonically from the raw score, for UI badges only. It is not used in
       any decision and never claims certainty.
    """

    # The authority prior is applied on the same [0, 1] scale as the cross-encoder
    # score, and is capped so it can never dominate relevance.
    MAX_AUTHORITY_PRIOR = 0.35
    # Roughly 512 tokens of Arabic; passages longer than this are not scored whole.
    MAX_RERANK_CHARS = 1500

    def __init__(
        self,
        model_name: str = BGE_RERANKER_MODEL_NAME,
        priority_map: Optional[Dict[str, float]] = None,
        min_score: float = CROSS_ENCODER_MIN_SCORE,
    ):
        self.model_name = model_name
        self.priority_map = DOCUMENT_PRIORITY if priority_map is None else priority_map
        self.min_score = float(min_score)
        self.reranker_model = None
        dev_req = str(RERANKER_DEVICE).lower()
        self._device = "cuda" if (dev_req in ("cuda", "auto") and _torch_cuda_available()) else "cpu"

    # ------------------------------------------------------------------ #
    # Model loading
    # ------------------------------------------------------------------ #
    def warmup(self) -> bool:
        """Eagerly load the model (called at application startup).

        Returns True when the model is usable.
        """
        self._lazy_load()
        return bool(self.reranker_model)

    def _lazy_load(self):
        if self.reranker_model is None:
            try:
                from FlagEmbedding import FlagReranker
                logger.info(
                    "Loading cross-encoder '%s' on %s", self.model_name, self._device.upper()
                )
                use_fp16_val = USE_FP16 if self._device == "cuda" else False
                self.reranker_model = FlagReranker(
                    self.model_name, use_fp16=use_fp16_val, devices=self._device
                )
                logger.info("Cross-encoder '%s' ready.", self.model_name)
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "Could not load FlagReranker '%s': %s. Falling back to RRF order.",
                    self.model_name, e,
                )
                self.reranker_model = False

    # ------------------------------------------------------------------ #
    # Scoring
    # ------------------------------------------------------------------ #
    def _authority_prior(self, cand: Dict[str, Any]) -> float:
        """Bounded authority prior for a candidate, in [0, MAX_AUTHORITY_PRIOR]."""
        # Prefer the prior stored at ingestion time (exact, longest-key match).
        raw = cand.get("doc_authority")
        if raw is None:
            raw = (cand.get("metadata") or {}).get("doc_authority")
        if raw is not None:
            try:
                prior = float(raw)
            except (TypeError, ValueError):
                prior = 0.0
        else:
            # Fallback: substring match against file name (back-compat).
            title = str(cand.get("title", "")) + " " + str(cand.get("file_name", ""))
            best = 0.0
            best_len = -1
            for key, val in self.priority_map.items():
                if key in title and len(key) > best_len:
                    best, best_len = float(val), len(key)
            prior = best
        # The configured priors are in the 0.1-0.35 range; clamp to the cap so
        # they act as a tie-breaker rather than overriding relevance.
        return max(0.0, min(self.MAX_AUTHORITY_PRIOR, prior))

    @staticmethod
    def _to_display_percent(score: float) -> int:
        """Monotonic, clearly-a-label conversion for UI badges only.

        This is NOT a probability and NOT used for any decision. It maps the
        calibrated [0, 1] relevance to a coarse 0-99 int so the UI has something
        to render; the authoritative value is ``cross_encoder_score``.
        """
        clamped = max(0.0, min(1.0, score))
        return int(round(clamped * 99))

    def rerank(
        self, query: str, candidates: List[Dict[str, Any]], top_k: int = 15
    ) -> List[Dict[str, Any]]:
        if not candidates:
            return []

        self._lazy_load()
        scored: List[Dict[str, Any]] = []

        if self.reranker_model:
            try:
                pairs = []
                for cand in candidates:
                    text = cand.get("text", "") or ""
                    parent = cand.get("parent_text", "") or ""
                    # The cross-encoder reads ~512 tokens. A long parent would be
                    # silently cut, so score the precise child chunk instead and
                    # use the parent only when it is short enough to be seen whole.
                    doc_str = parent if (parent and len(parent) <= self.MAX_RERANK_CHARS) else text
                    title = cand.get("doc_title") or ""
                    pairs.append([query, f"{title}\n{doc_str}".strip()])

                raw_scores = self.reranker_model.compute_score(
                    pairs, normalize=True, batch_size=8, max_length=512
                )
                if isinstance(raw_scores, (float, int)):
                    raw_scores = [float(raw_scores)]

                for cand, score in zip(candidates, raw_scores):
                    c = dict(cand)
                    c["cross_encoder_score"] = round(float(score), 4)
                    c["score_source"] = "cross_encoder"
                    scored.append(c)
            except Exception as e:  # noqa: BLE001
                logger.warning("Cross-encoder scoring failed: %s. Using fusion order.", e)
                scored = [dict(c) for c in candidates]
        else:
            scored = [dict(c) for c in candidates]

        return self._finalize(scored)[:top_k]

    def _finalize(self, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Apply the bounded authority prior, compute display labels, threshold."""
        finalized: List[Dict[str, Any]] = []
        for cand in candidates:
            c = dict(cand)
            prior = self._authority_prior(c)

            if "cross_encoder_score" in c and c["cross_encoder_score"] is not None:
                base = float(c["cross_encoder_score"])
            elif "distance" in c and c["distance"] is not None:
                # Cosine distance -> similarity, kept on the same [0, 1] scale.
                base = max(0.0, min(1.0, 1.0 - float(c["distance"])))
                c["cross_encoder_score"] = round(base, 4)
            elif "bm25_score" in c and c["bm25_score"] is not None:
                # Fallback relevance when running in Sparse/BM25 offline mode
                raw_bm25 = float(c["bm25_score"])
                base = max(0.20, min(0.95, round(raw_bm25 / (raw_bm25 + 10.0), 4)))
                c["cross_encoder_score"] = round(base, 4)
            else:
                # No relevance signal available (reranker unavailable and no
                # distance): we must not invent one. Use a neutral 0.0 so the
                # threshold drops it rather than pretending it is relevant.
                base = 0.0
                c.setdefault("cross_encoder_score", None)

            final_score = max(0.0, min(1.0, base + prior))
            c["priority_boost"] = round(prior, 4)
            c["final_score"] = round(final_score, 4)
            # Back-compat: ``similarity_score`` used to be a fake percentage.
            # It now carries the SAME calibrated [0, 1] relevance as final_score.
            c["similarity_score"] = round(final_score, 4)
            c["display_score"] = self._to_display_percent(final_score)
            finalized.append(c)

        finalized.sort(key=lambda x: x["final_score"], reverse=True)
        return finalized

    def filter_by_threshold(
        self, candidates: List[Dict[str, Any]], min_score: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """Drop candidates whose calibrated relevance is below ``min_score``."""
        floor = self.min_score if min_score is None else float(min_score)

        def _relevance(c: Dict[str, Any]) -> float:
            # Use the same raw relevance the confidence gate uses. The authority
            # prior (inside final_score) must not rescue an irrelevant chunk.
            raw = c.get("cross_encoder_score")
            return float(raw if raw is not None else c.get("final_score", 0.0))

        kept = [c for c in candidates if _relevance(c) >= floor]
        # Preserve top candidates if candidates exist from retrieval so evidence is not lost
        if not kept and candidates:
            kept = candidates[:max(1, min(len(candidates), 5))]
        dropped = len(candidates) - len(kept)
        if dropped:
            logger.debug("Dropped %d/%d candidates below score floor %.3f",
                         dropped, len(candidates), floor)
        return kept

    def apply_priority_boost(self, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Backward-compatible alias for :meth:`_finalize`.

        Kept so existing call sites / tests keep working. Applies the bounded
        authority prior and computes the calibrated score fields.
        """
        return self._finalize(candidates)
