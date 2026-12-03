"""Threshold calibration script (Adaptive RAG Phase 3).

Sweeps candidate confidence / CRAG gate thresholds over evaluation results
(from ``python -m evaluation.run_eval``) to find the optimal low/high thresholds
that minimize wrong abstentions while preserving abstention accuracy on
out-of-scope / unanswerable questions.

Usage:
    python -m evaluation.calibrate --input evaluation/last_report.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


@dataclass(frozen=True)
class CalibrationResult:
    low_threshold: float
    high_threshold: float
    numeric_high_threshold: float
    wrong_abstention_rate: float
    abstention_accuracy: float
    answer_coverage: float
    objective_score: float
    sample_count: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "low_threshold": round(self.low_threshold, 3),
            "high_threshold": round(self.high_threshold, 3),
            "numeric_high_threshold": round(self.numeric_high_threshold, 3),
            "wrong_abstention_rate": round(self.wrong_abstention_rate, 4),
            "abstention_accuracy": round(self.abstention_accuracy, 4),
            "answer_coverage": round(self.answer_coverage, 4),
            "objective_score": round(self.objective_score, 4),
            "sample_count": self.sample_count,
        }


def extract_samples(report: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Normalize rows from run_eval report JSON or a raw list of sample dicts."""
    rows = report.get("results") or report.get("rows") or report.get("samples") or []
    samples: List[Dict[str, Any]] = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        conf = r.get("confidence")
        if conf is None:
            conf = r.get("best_relevance")
        if conf is None:
            ev = r.get("evidence") or []
            conf = max((float(e.get("relevance") or 0.0) for e in ev if isinstance(e, dict)), default=0.0)
        answerable = r.get("answerable")
        if answerable is None:
            answerable = str(r.get("expected", "answer")).lower() == "answer"
        correct = r.get("correct")
        if correct is None:
            correct = bool(r.get("behaviour_ok", r.get("fact_rate", 0.0) >= 0.5))
        samples.append({
            "id": r.get("id", ""),
            "confidence": float(conf or 0.0),
            "answerable": bool(answerable),
            "correct": bool(correct),
            "question_type": str(r.get("question_type") or ""),
        })
    return samples


def calibrate_thresholds(
    samples: Sequence[Dict[str, Any]],
    *,
    low_grid: Optional[Sequence[float]] = None,
    high_grid: Optional[Sequence[float]] = None,
    min_abstention_accuracy: float = 0.90,
) -> CalibrationResult:
    """Grid-search (low_threshold, high_threshold) maximizing answer quality and abstention accuracy."""
    if not samples:
        return CalibrationResult(
            low_threshold=0.30,
            high_threshold=0.55,
            numeric_high_threshold=0.60,
            wrong_abstention_rate=0.0,
            abstention_accuracy=1.0,
            answer_coverage=0.0,
            objective_score=0.0,
            sample_count=0,
        )

    lows = list(low_grid) if low_grid is not None else [round(0.15 + 0.05 * i, 2) for i in range(9)]   # 0.15..0.55
    highs = list(high_grid) if high_grid is not None else [round(0.35 + 0.05 * i, 2) for i in range(10)]  # 0.35..0.80

    answerable_samples = [s for s in samples if s["answerable"]]
    unanswerable_samples = [s for s in samples if not s["answerable"]]

    best: Optional[CalibrationResult] = None
    for low in lows:
        for high in highs:
            if high < low + 0.05:
                continue

            # Evaluate abstention behavior at ``low``
            if unanswerable_samples:
                correct_abstains = sum(1 for s in unanswerable_samples if s["confidence"] < low)
                abst_acc = correct_abstains / len(unanswerable_samples)
            else:
                abst_acc = 1.0

            if answerable_samples:
                wrong_abstains = sum(1 for s in answerable_samples if s["confidence"] < low)
                wrong_abst_rate = wrong_abstains / len(answerable_samples)
                high_answered = [s for s in answerable_samples if s["confidence"] >= high]
                coverage = len(high_answered) / len(answerable_samples)
                high_precision = (
                    sum(1 for s in high_answered if s["correct"]) / len(high_answered)
                    if high_answered else 0.0
                )
            else:
                wrong_abst_rate = 0.0
                coverage = 0.0
                high_precision = 1.0

            # Penalize candidates that violate the abstention accuracy floor
            penalty = 0.0 if abst_acc >= min_abstention_accuracy else (min_abstention_accuracy - abst_acc) * 2.0
            score = (0.40 * abst_acc) + (0.30 * (1.0 - wrong_abst_rate)) + (0.20 * high_precision) + (0.10 * coverage) - penalty

            cand = CalibrationResult(
                low_threshold=low,
                high_threshold=high,
                numeric_high_threshold=min(0.95, round(high + 0.05, 2)),
                wrong_abstention_rate=wrong_abst_rate,
                abstention_accuracy=abst_acc,
                answer_coverage=coverage,
                objective_score=score,
                sample_count=len(samples),
            )
            if best is None or cand.objective_score > best.objective_score:
                best = cand

    assert best is not None
    return best


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate Adaptive RAG confidence thresholds from eval JSON.")
    parser.add_argument("--input", required=True, help="Path to evaluation report JSON.")
    parser.add_argument("--output", default="", help="Optional output path to save calibrated thresholds JSON.")
    parser.add_argument("--min-abstention-accuracy", type=float, default=0.90)
    args = parser.parse_args(argv)

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    samples = data if isinstance(data, list) else extract_samples(data)
    res = calibrate_thresholds(samples, min_abstention_accuracy=args.min_abstention_accuracy)
    payload = res.to_dict()
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
