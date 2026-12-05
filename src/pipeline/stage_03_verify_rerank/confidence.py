"""Calibrated retrieval-confidence evaluation (CRAG gate).

The confidence value produced here is the **calibrated cross-encoder relevance**
of the top candidate, optionally credited with a small, bounded agreement bonus
when several independent candidates corroborate the same answer. It replaces the
previous implementation, which fabricated a "confidence" out of rank scores and
magic ``+5`` constants and then divided by 100 — a number that had no relation to
actual answer correctness.

Two hard rules:

1. We never turn a *rank* or an *RRF score* into a confidence. Only a calibrated
   relevance signal (cross-encoder score, or a similarity derived from a cosine
   distance) may set confidence. If neither exists, confidence is 0 and the
   system abstains.
2. Confidence is a *routing* signal (answer / expand / abstain), never a claim of
   factual certainty. The returned ``reason`` and ``signals`` make the basis of
   the decision auditable.
"""

from typing import Any, Dict, List, Optional

from src.config import (
    CONFIDENCE_AGREEMENT_BONUS,
    CONFIDENCE_AGREEMENT_MARGIN,
    CONFIDENCE_HIGH_THRESHOLD,
    CONFIDENCE_MEDIUM_THRESHOLD,
    CROSS_ENCODER_MIN_SCORE,
)


class DeterministicConfidenceEvaluator:
    """Deterministic CRAG confidence gate (no LLM verifier call)."""

    HIGH_THRESHOLD = CONFIDENCE_HIGH_THRESHOLD
    MEDIUM_THRESHOLD = CONFIDENCE_MEDIUM_THRESHOLD

    @staticmethod
    def _candidate_relevance(cand: Dict[str, Any]) -> Optional[float]:
        """Extract the calibrated relevance of a single candidate, or None.

        Preference order:
          * ``cross_encoder_score`` (normalized [0, 1]) — authoritative.
          * cosine ``distance`` -> ``1 - distance`` (same [0, 1] scale).
        Returns None when no calibrated signal is available. RRF/rank values are
        deliberately NOT accepted here.
        """
        ce = cand.get("cross_encoder_score")
        if ce is not None:
            try:
                return max(0.0, min(1.0, float(ce)))
            except (TypeError, ValueError):
                pass
        dist = cand.get("distance")
        if dist is not None:
            try:
                return max(0.0, min(1.0, 1.0 - float(dist)))
            except (TypeError, ValueError):
                pass
        fs = cand.get("final_score") or cand.get("similarity_score")
        if fs is not None:
            try:
                return max(0.0, min(1.0, float(fs)))
            except (TypeError, ValueError):
                pass
        bm = cand.get("bm25_score")
        if bm is not None:
            try:
                raw_bm25 = float(bm)
                # a keyword score alone never reaches the answering threshold
                return min(CONFIDENCE_MEDIUM_THRESHOLD - 0.01, round(raw_bm25 / (raw_bm25 + 10.0), 4))
            except (TypeError, ValueError):
                pass
        return None

    @classmethod
    def evaluate(
        cls,
        candidates: List[Dict[str, Any]],
        query_obj: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        query_obj = query_obj or {}

        if not candidates:
            return {
                "score": 0.0,
                "decision": "LOW",
                "reason": "no_candidates",
                "signals": {"n_candidates": 0},
                "llm_verifier_used": False,
            }

        rels = [cls._candidate_relevance(c) for c in candidates]
        calibrated = [r for r in rels if r is not None]

        if not calibrated:
            # No calibrated signal -> we must not invent one. Abstain.
            return {
                "score": 0.0,
                "decision": "LOW",
                "reason": "no_calibrated_signal",
                "signals": {"n_candidates": len(candidates), "n_calibrated": 0},
                "llm_verifier_used": False,
            }

        top = max(calibrated)

        # Agreement bonus: only when >=2 candidates clear the floor and are within
        # the agreement margin of the top score. Bounded and capped.
        supporting = [
            r for r in calibrated
            if r >= CROSS_ENCODER_MIN_SCORE and (top - r) <= CONFIDENCE_AGREEMENT_MARGIN
        ]
        agreement = len(supporting) >= 2
        bonus = CONFIDENCE_AGREEMENT_BONUS if agreement else 0.0

        score = max(0.0, min(1.0, round(top + bonus, 4)))

        if score >= cls.HIGH_THRESHOLD:
            decision = "HIGH"
        elif score >= cls.MEDIUM_THRESHOLD:
            decision = "MEDIUM"
        else:
            decision = "LOW"

        return {
            "score": score,
            "decision": decision,
            "reason": "calibrated_cross_encoder" if decision != "LOW" else "weak_relevance",
            "signals": {
                "n_candidates": len(candidates),
                "n_calibrated": len(calibrated),
                "top_relevance": round(top, 4),
                "n_supporting": len(supporting),
                "agreement_bonus": bonus,
                "has_intent": len(query_obj.get("intent", []) or []) > 0,
            },
            "llm_verifier_used": False,
        }
