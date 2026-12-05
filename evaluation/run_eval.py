"""Evaluation runner for the chat RAG (max 50 questions in golden_set.json).

It runs the SAME pipeline the chatbot uses (query understanding, MSA rewrite,
multi-query hybrid search, reranking, confidence gate) and reports:

  * retrieval:  Recall@k, nDCG@k, HitRate@k, MRR, MAP   (answerable questions)
  * behaviour:  abstention accuracy on unanswerable questions, WRONG abstentions on
                answerable ones, small-talk handling
  * grounding:  how many reference facts appear in the retrieved context
  * optional (--answers): generate real answers and check them for the reference
                facts and for the answer-verification result (needs Ollama)

Usage
-----
    python -m evaluation.run_eval                 # retrieval + behaviour
    python -m evaluation.run_eval --answers       # also generate and check answers
    python -m evaluation.run_eval --k 5 10 --json out.json
    python -m evaluation.run_eval --limit 10      # quick subset

Fails soft: if the vector store or a model is unavailable it prints a clear
diagnostic instead of a stack trace.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Ensure project root on path when executed as a script.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from evaluation.metrics import aggregate_metrics, match_ranking_to_gold  # noqa: E402

GOLDEN_PATH = Path(__file__).resolve().parent / "golden_set.json"


# --------------------------------------------------------------------------- #
# Document keys: map a retrieved chunk to the stem used in gold_sources.
# --------------------------------------------------------------------------- #
def _stem(value: str) -> str:
    """File name / source id -> bare document stem (extension, ``_parsed``,
    ``pdf_`` / ``text_`` prefixes and folders removed)."""
    if not value:
        return ""
    name = Path(str(value)).name
    for suffix in (".pdf", ".md", ".txt"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
    if name.endswith("_parsed"):
        name = name[: -len("_parsed")]
    for prefix in ("pdf_", "text_"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name.strip()


def _chunk_doc_key(chunk: Dict[str, Any]) -> str:
    meta = chunk.get("metadata", {}) or {}
    for candidate in (
        meta.get("file_name"), chunk.get("file_name"),
        meta.get("source_id"), chunk.get("source_id"),
    ):
        if candidate:
            return _stem(candidate)
    parent = chunk.get("parent_id") or ""
    return _stem(parent.split("__PARENT__")[0]) if parent else ""


def _load_golden(limit: Optional[int] = None) -> List[Dict[str, Any]]:
    with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
        queries = json.load(f).get("queries", [])
    return queries[:limit] if limit else queries


# --------------------------------------------------------------------------- #
# Fact check: compared after the same Arabic letter folding the index uses.
# --------------------------------------------------------------------------- #
def _facts_found(text: str, facts: Sequence[str]) -> Tuple[int, int]:
    from src.normalization import normalize_arabic

    haystack = normalize_arabic(text or "")
    hits = sum(1 for fact in facts if fact and normalize_arabic(fact) in haystack)
    return hits, len(facts)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def run(args: argparse.Namespace) -> Dict[str, Any]:
    queries = _load_golden(limit=args.limit)
    k_values = sorted(set(args.k))
    max_k = max(k_values)
    print(f"Loaded {len(queries)} golden queries (k={k_values}). Answers: {'ON' if args.answers else 'OFF'}")

    try:
        from src.core.smalltalk import classify_smalltalk
        from src.rag_chatbot_engine import RAGChatbotEngine

        engine = RAGChatbotEngine()
        _ = engine.retriever.collection.count()
        if args.answers:
            # a cached answer carries no verification result and would not test the pipeline
            engine.cache.clear()
    except Exception as exc:  # noqa: BLE001
        print("\n[FATAL] Could not build the retrieval stack / reach the vector store.")
        print(f"        {type(exc).__name__}: {exc}")
        print("        Install requirements and build the index first (python main.py ingest-pdfs --pdfs-dir data).")
        return {"error": str(exc)}

    per_query: List[Tuple[List[str], set]] = []
    detail: List[Dict[str, Any]] = []
    n_unanswerable = abstained_correctly = 0
    n_answerable = wrong_abstentions = 0
    smalltalk_total = smalltalk_ok = 0
    grounding: List[float] = []
    answer_fact_rates: List[float] = []
    verified_answers = generated_answers = 0

    for i, item in enumerate(queries, start=1):
        qid = item.get("id", f"q{i}")
        query = item.get("query", "")
        gold = item.get("gold_sources", [])
        expected = item.get("expected") or ("answer" if item.get("answerable", True) else "abstain")
        history = item.get("history")
        facts = item.get("reference_facts", [])

        if expected == "smalltalk":
            smalltalk_total += 1
            ok = classify_smalltalk(query) is not None
            smalltalk_ok += int(ok)
            print(f"  [{qid}] {'OK ' if ok else 'BAD'} small talk")
            detail.append({"id": qid, "expected": expected, "ok": ok})
            continue

        t0 = time.perf_counter()
        try:
            ctx = engine.retrieve_context(query, history=history)
        except Exception as exc:  # noqa: BLE001
            print(f"  [{qid}] ERROR: {type(exc).__name__}: {exc}")
            ctx = {"candidates": [], "route": "ERROR", "confidence": {"score": 0.0}}
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        candidates = ctx["candidates"]
        route = ctx["route"]
        abstained = route == "DETERMINISTIC"
        retrieved_ids = [_chunk_doc_key(c) for c in candidates]
        projected, gold_set = match_ranking_to_gold(retrieved_ids, gold)

        if expected == "answer":
            n_answerable += 1
            wrong_abstentions += int(abstained)
            if gold:
                per_query.append((projected, gold_set))
            context_text = " ".join((c.get("parent_text") or c.get("text") or "") for c in candidates[:5])
            hits, total = _facts_found(context_text, facts)
            frac = hits / total if total else 1.0
            if facts:
                grounding.append(frac)
        else:
            n_unanswerable += 1
            abstained_correctly += int(abstained)
            frac = 1.0

        row = {
            "id": qid, "query": query, "expected": expected, "route": route,
            "abstained": abstained, "top_confidence": ctx["confidence"].get("score"),
            "n_retrieved": len(candidates), "retrieved_docs": retrieved_ids[:max_k],
            "gold_docs": gold, "context_fact_coverage": round(frac, 3), "latency_ms": round(elapsed_ms, 1),
        }

        if args.answers and expected == "answer" and not abstained:
            try:
                res = engine.process_query(query, history=history, lang=item.get("expected_language"))
                ans = res.get("answer", "")
                hits, total = _facts_found(ans, facts)
                rate = hits / total if total else 1.0
                answer_fact_rates.append(rate)
                verification = res.get("verification") or {}
                generated_answers += 1
                verified_answers += int(bool(verification.get("ok")))
                row.update({"answer": ans, "answer_fact_rate": round(rate, 3),
                            "verification": verification, "llm_error": res.get("llm_error", False)})
            except Exception as exc:  # noqa: BLE001
                row["answer_error"] = f"{type(exc).__name__}: {exc}"

        detail.append(row)
        if expected == "answer":
            status = "HIT " if (gold_set & set(projected[:max_k])) else "MISS"
            if abstained:
                status = "ABST"
        else:
            status = "OK  " if abstained else "BAD "
        print(f"  [{qid}] {status} route={route:<14} {elapsed_ms:7.0f} ms  {query[:44]}")

    agg = aggregate_metrics(per_query, k_values=k_values)
    agg["abstention_accuracy"] = abstained_correctly / n_unanswerable if n_unanswerable else 1.0
    agg["wrong_abstention_rate"] = wrong_abstentions / n_answerable if n_answerable else 0.0
    agg["context_fact_coverage"] = sum(grounding) / len(grounding) if grounding else 0.0
    agg["smalltalk_accuracy"] = smalltalk_ok / smalltalk_total if smalltalk_total else 1.0
    if args.answers and generated_answers:
        agg["answer_fact_rate"] = sum(answer_fact_rates) / len(answer_fact_rates)
        agg["answers_verified_rate"] = verified_answers / generated_answers

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    for key in ("n_queries", "n_scored"):
        print(f"{key:<26} {agg.get(key)}")
    for k in k_values:
        print(f"Recall@{k:<19} {agg.get(f'recall@{k}', 0):.4f}")
        print(f"nDCG@{k:<21} {agg.get(f'ndcg@{k}', 0):.4f}")
        print(f"HitRate@{k:<18} {agg.get(f'hit_rate@{k}', 0):.4f}")
    print(f"{'MRR':<26} {agg.get('mrr', 0):.4f}")
    print(f"{'MAP':<26} {agg.get('map', 0):.4f}")
    print(f"{'Abstention accuracy':<26} {agg['abstention_accuracy']:.4f}   (unanswerable -> refused)")
    print(f"{'Wrong abstention rate':<26} {agg['wrong_abstention_rate']:.4f}   (answerable -> refused; lower is better)")
    print(f"{'Context fact coverage':<26} {agg['context_fact_coverage']:.4f}")
    print(f"{'Small-talk accuracy':<26} {agg['smalltalk_accuracy']:.4f}")
    if "answer_fact_rate" in agg:
        print(f"{'Answer fact rate':<26} {agg['answer_fact_rate']:.4f}")
        print(f"{'Answers verified':<26} {agg['answers_verified_rate']:.4f}")
    print("=" * 60)

    result = {"aggregate": agg, "per_query": detail}
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\nWrote detailed results to {args.json}")
    return result


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the chat RAG on the golden set.")
    parser.add_argument("--k", type=int, nargs="+", default=[5, 10], help="k values (default: 5 10)")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N queries.")
    parser.add_argument("--answers", action="store_true", help="Also generate answers (needs Ollama).")
    parser.add_argument("--json", type=str, default=None, help="Write detailed per-query JSON to this path.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    result = run(_parse_args(argv))
    return 1 if "error" in result else 0


if __name__ == "__main__":
    raise SystemExit(main())
