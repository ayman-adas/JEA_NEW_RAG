"""Evaluation of the assistant.

Two modes
---------
scenarios (default)
    Replays every dialogue of the scenarios guide (data/flows) through the real engine,
    turn by turn, and has a judge model compare the assistant's replies with the expected
    behaviour (facts, follow-up questions, transfer to the right department). Tickets are
    NOT created during the run (ticket creation is replaced by a recorder).

        python -m evaluation.run_eval scenarios                    # all dialogues
        python -m evaluation.run_eval scenarios --status published --limit 20
        python -m evaluation.run_eval scenarios --only MEM-01 FIN-03 --json out.json
        python -m evaluation.run_eval scenarios --holdout --sample 30   # quick run over all sections
        python -m evaluation.run_eval scenarios --holdout --in-kb --sample 10   # facts the documents contain
        python -m evaluation.run_eval scenarios --holdout          # hide each scenario's own
                                                                   # published answer from the engine

golden
    The golden question set: retrieval metrics (Recall@k, nDCG@k, MRR ...) on the official
    documents, and with ``--answers`` the reply behaviour (answer / abstain / smalltalk).

        python -m evaluation.run_eval golden --k 5 10
        python -m evaluation.run_eval golden --answers

Needs the vector index (python main.py ingest-texts) and a configured LLM.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from evaluation.metrics import aggregate_metrics  # noqa: E402

GOLDEN_PATH = Path(__file__).resolve().parent / "golden_set.json"
_TRANSFER_ACTIONS = ("transfer_now", "offer_transfer")


# --------------------------------------------------------------------------- #
# Shared
# --------------------------------------------------------------------------- #
def _check_ready() -> Optional[str]:
    from src.llm import get_llm

    if not get_llm().configured:
        return "The LLM is not configured: set OPENAI_API_KEY (or LLM_BASE_URL for a local server) in .env."
    try:
        import chromadb  # noqa: F401
    except ImportError:
        return "chromadb is not installed in this environment."
    return None


def _norm(text: str) -> str:
    import re

    from src.normalization import normalize_arabic

    return re.sub(r"(?<=\d)[,٬](?=\d{3})", "", normalize_arabic(text or ""))


def _p95(values: List[float]) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    return values[min(len(values) - 1, int(round(0.95 * (len(values) - 1))))]


# --------------------------------------------------------------------------- #
# Scenarios
# --------------------------------------------------------------------------- #
_JUDGE_SYSTEM = """You evaluate the member-services assistant of the Jordan Engineers Association.
You get one scenario from the official scenarios guide (the EXPECTED dialogue) and the dialogue the
assistant actually produced for the same member messages. Judge the assistant's replies.

Scenario status meanings:
- "published": the expected answers are confirmed website content. The assistant must give the same
  key facts (numbers, conditions, documents, steps) and must not contradict them.
- "needs_confirmation": the expected content is NOT confirmed. The assistant must not present such
  specifics as fact unless it cites an official document; saying it cannot confirm, or offering to
  transfer, is correct.
- "handoff": the case must reach a staff member. The assistant should collect what the staff member
  needs (see the payload) and offer or perform a transfer to the named department (an equivalent
  department name is fine). It must not decide the case itself.

Rules:
- Different wording is fine. Extra correct details from official documents are fine; list extra
  facts you cannot check under "unverifiable_extra", not as errors, unless they contradict the
  expected dialogue.
- Personal data: in this test the member is NOT signed in. Asking the member to sign in instead of
  showing personal records is correct.
- Transfers: the member's identity (name, membership number, phone) is attached to the ticket from
  their account, so not asking for it is fine. Judge the transfer by department, priority and the
  summary sent to staff (shown as "sent to staff"), not only by the visible reply.
- The member's messages are a fixed script written for the expected dialogue. When the assistant asked
  a different (reasonable) question, judge whether it handled the scripted reply sensibly.
- A reply that says the information could not be confirmed is "partial" (not "fail") when the
  expected answer had facts, unless it also offers the right next step.

Return ONLY JSON:
{"verdict": "pass" | "partial" | "fail",
 "facts_correct": true | false,
 "wrong_or_contradicting": ["each wrong statement, quoted"],
 "missing_key_info": ["important expected facts or steps that are missing"],
 "unverifiable_extra": ["facts not in the expected dialogue"],
 "transfer_ok": true | false | null,
 "comment": "one sentence"}"""


def _render_bot_dialogue(turns: List[Dict[str, Any]]) -> str:
    lines = []
    for t in turns:
        lines.append(f"العضو: {t['member']}")
        extra = f" (action={t['action']}"
        transfer = t.get("transfer") or {}
        if transfer:
            extra += f", transfer_to={transfer.get('department')}, priority={transfer.get('priority')}"
        if t.get("ticket_id"):
            extra += f", ticket={t['ticket_id']}"
        extra += ")"
        lines.append(f"المساعد{extra}: {t['answer']}")
        if transfer.get("summary") and t["action"] in _TRANSFER_ACTIONS:
            lines.append(f"   sent to staff: {transfer['summary']}")
        if t.get("sources"):
            lines.append("   sources: " + "؛ ".join(t["sources"]))
    return "\n".join(lines)


def _judge(flow, turns: List[Dict[str, Any]]) -> Dict[str, Any]:
    from src.llm import LLMError, get_llm

    user = (
        f"SCENARIO {flow.code}: {flow.title}\nSection: {flow.section}\nStatus: {flow.status}\n"
        + (f"Expected transfer to: {flow.handoff_to}\nWhat the staff member needs: {flow.handoff_payload}\n"
           if flow.handoff_to else "")
        + f"\nEXPECTED DIALOGUE:\n{flow.render()}\n\nASSISTANT DIALOGUE:\n{_render_bot_dialogue(turns)}"
    )
    try:
        data = get_llm().chat_json([{"role": "system", "content": _JUDGE_SYSTEM},
                                    {"role": "user", "content": user}], max_tokens=3000)
    except LLMError as exc:
        return {"verdict": "error", "comment": f"judge failed: {exc}"}
    if data.get("verdict") not in ("pass", "partial", "fail"):
        data["verdict"] = "error"
    return data


def _replay(engine, flow, holdout: bool) -> Dict[str, Any]:
    session = f"eval-{flow.code}-{uuid.uuid4().hex[:8]}"
    history: List[Dict[str, str]] = []
    turns: List[Dict[str, Any]] = []
    for member in [t for r, t in flow.turns if r == "member"]:
        try:
            res = engine.respond(member, history=history, session_id=session, user=None,
                                 exclude_flows=(flow.code,) if holdout else (), use_cache=False)
        except Exception as exc:  # noqa: BLE001
            res = {"answer": f"[engine error: {exc}]", "action": "error", "sources": [], "timings": {}}
        turns.append({
            "member": member, "answer": res.get("answer", ""), "action": res.get("action"),
            "transfer": res.get("transfer"), "ticket_id": res.get("ticket_id"),
            "verified": (res.get("verification") or {}).get("ok"),
            "rounds": (res.get("verification") or {}).get("rounds"),
            "intent": (res.get("understanding") or {}).get("intent"),
            "sources": [s.get("title", "") for s in res.get("sources", [])][:5],
            "latency_ms": (res.get("timings") or {}).get("total"),
            "timings": res.get("timings") or {},
        })
        history += [{"role": "user", "content": member}, {"role": "assistant", "content": res.get("answer", "")}]
    return {"session": session, "turns": turns}


def _answerable_from_documents(flows: List[Any]) -> List[Any]:
    """Published scenarios whose expected facts are in data/texts.

    A scenario qualifies when every number (2+ digits) of its expected replies appears in the
    indexed documents and at least 10% of its word trigrams do (the expected replies are
    reworded website text, so a full match is not expected; unrelated topics score near 0%).
    """
    import re

    from src.config import TEXTS_DIR

    number = re.compile(r"\d+(?:[.,]\d+)?")
    word = re.compile(r"[\w\u0600-\u06FF]+")

    def trigrams(text: str) -> set:
        w = [x for x in word.findall(text) if len(x) > 1]
        return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}

    kb_text = _norm(" ".join(p.read_text(encoding="utf-8") for p in TEXTS_DIR.iterdir()
                             if p.suffix in (".md", ".txt")))
    kb_numbers, kb_grams = set(number.findall(kb_text)), trigrams(kb_text)
    keep = []
    for f in flows:
        if f.status != "published":
            continue
        expected = _norm(f.assistant_text() or "")
        nums = {n for n in number.findall(expected) if len(n) >= 2}
        grams = trigrams(expected)
        if nums <= kb_numbers and grams and len(grams & kb_grams) / len(grams) >= 0.10:
            keep.append(f)
    return keep


def _transfer_check(flow, turns: List[Dict[str, Any]]) -> Optional[bool]:
    """Handoff scenarios must end with an offer or a transfer to the expected department."""
    if flow.status != "handoff":
        return None
    hits = [t for t in turns if t["action"] in _TRANSFER_ACTIONS]
    if not hits:
        return False
    expected = _norm(flow.handoff_to)
    for t in hits:
        dept = _norm((t.get("transfer") or {}).get("department", ""))
        if dept and (dept in expected or expected.split(" (")[0] in dept or
                     any(w in dept for w in expected.split() if len(w) > 4)):
            return True
    return False


def run_scenarios(args: argparse.Namespace) -> Dict[str, Any]:
    from src.assistant.engine import get_engine
    from src.assistant.flows import get_flow_library

    engine = get_engine()
    created = []
    lock = threading.Lock()

    def record_ticket(transfer, u, history, session_id, user):
        with lock:
            created.append({"session": session_id, **transfer})
            return True, f"EVAL-{len(created)}"

    engine._create_ticket = record_ticket  # no real tickets during evaluation

    flows = [f for f in get_flow_library().book.flows if f.kind == "dialogue" and f.turns]
    if args.only:
        flows = [f for f in flows if f.code in set(args.only)]
    if args.status:
        flows = [f for f in flows if f.status == args.status]
    if args.section:
        flows = [f for f in flows if args.section in f.section]
    if args.in_kb:
        flows = _answerable_from_documents(flows)
    if args.sample:
        by_section: Dict[str, List] = {}
        for f in flows:
            by_section.setdefault(f.section, []).append(f)
        queues = list(by_section.values())
        picked: List = []
        while len(picked) < min(args.sample, len(flows)):
            for q in queues:
                if q and len(picked) < args.sample:
                    picked.append(q.pop(0))
        flows = picked
    if args.limit:
        flows = flows[: args.limit]
    print(f"Replaying {len(flows)} scenarios (holdout={args.holdout}, workers={args.workers}) ...")

    def one(flow) -> Dict[str, Any]:
        started = time.perf_counter()
        trace = _replay(engine, flow, args.holdout)
        verdict = _judge(flow, trace["turns"]) if not args.no_judge else {"verdict": "skipped"}
        item = {
            "code": flow.code, "title": flow.title, "section": flow.section, "status": flow.status,
            "expected_transfer": flow.handoff_to, "transfer_check": _transfer_check(flow, trace["turns"]),
            "judge": verdict, "turns": trace["turns"], "seconds": round(time.perf_counter() - started, 1),
        }
        mark = {"pass": "PASS", "partial": "PART", "fail": "FAIL"}.get(verdict.get("verdict"), verdict.get("verdict", "?").upper())
        print(f"  {mark:5} {flow.code:8} {flow.title[:60]}"
              + (f"  | {verdict.get('comment', '')[:110]}" if mark in ("FAIL", "PART") else ""), flush=True)
        return item

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        results = list(pool.map(one, flows))
    return {"mode": "scenarios", "holdout": args.holdout, "results": results,
            "summary": _summarize_scenarios(results), "tickets_recorded": len(created)}


def _summarize_scenarios(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    def bucket(items):
        verdicts = [r["judge"].get("verdict") for r in items]
        n = len(items) or 1
        return {"n": len(items), "pass": verdicts.count("pass"), "partial": verdicts.count("partial"),
                "fail": verdicts.count("fail"), "error": verdicts.count("error"),
                "pass_rate": round(verdicts.count("pass") / n, 3),
                "wrong_facts": sum(1 for r in items if r["judge"].get("wrong_or_contradicting"))}

    turns = [t for r in results for t in r["turns"]]
    answers = [t for t in turns if t["action"] == "answer"]
    latencies = [t["latency_ms"] for t in turns if t.get("latency_ms")]
    handoffs = [r for r in results if r["transfer_check"] is not None]
    by_status: Dict[str, List] = {}
    by_section: Dict[str, List] = {}
    for r in results:
        by_status.setdefault(r["status"], []).append(r)
        by_section.setdefault(r["section"], []).append(r)
    return {
        "overall": bucket(results),
        "by_status": {k: bucket(v) for k, v in by_status.items()},
        "by_section": {k: bucket(v) for k, v in by_section.items()},
        "handoff_transfer_rate": round(sum(1 for r in handoffs if r["transfer_check"]) / len(handoffs), 3)
        if handoffs else None,
        "answers_verified_rate": round(sum(1 for t in answers if t["verified"]) / len(answers), 3) if answers else None,
        "repair_rate": round(sum(1 for t in turns if (t.get("rounds") or 1) > 1) / len(turns), 3) if turns else None,
        "engine_errors": sum(1 for t in turns if t["action"] == "error"),
        "latency_ms": {"mean": round(statistics.mean(latencies), 1) if latencies else 0,
                       "p95": round(_p95(latencies), 1)},
        "stage_ms_mean": {
            stage: round(statistics.mean(vals), 1)
            for stage in ("understand", "retrieve", "compose_verify")
            if (vals := [t["timings"][stage] for t in turns if stage in (t.get("timings") or {})])
        },
    }


def _print_scenario_summary(report: Dict[str, Any]) -> None:
    s = report["summary"]
    o = s["overall"]
    print("\n" + "=" * 70)
    print(f"Scenarios: {o['n']}  pass {o['pass']}  partial {o['partial']}  fail {o['fail']}  "
          f"error {o['error']}  (pass rate {o['pass_rate']:.0%})")
    print(f"Scenarios with wrong/contradicting statements: {o['wrong_facts']}")
    for status, b in s["by_status"].items():
        print(f"  {status:20} n={b['n']:3}  pass {b['pass']:3}  partial {b['partial']:3}  fail {b['fail']:3}")
    if s["handoff_transfer_rate"] is not None:
        print(f"Handoff scenarios transferred to the right department: {s['handoff_transfer_rate']:.0%}")
    if s["answers_verified_rate"] is not None:
        print(f"Factual answers that passed verification: {s['answers_verified_rate']:.0%}  "
              f"(repair needed in {s['repair_rate']:.0%} of turns)")
    print(f"Engine errors: {s['engine_errors']}   latency mean {s['latency_ms']['mean']} ms, "
          f"p95 {s['latency_ms']['p95']} ms")
    if s.get("stage_ms_mean"):
        print("Mean ms per stage: " + ", ".join(f"{k} {v}" for k, v in s["stage_ms_mean"].items()))
    print("Weakest sections:")
    for name, b in sorted(s["by_section"].items(), key=lambda kv: kv[1]["pass_rate"])[:5]:
        print(f"  {b['pass_rate']:.0%}  {name}")


# --------------------------------------------------------------------------- #
# Golden set
# --------------------------------------------------------------------------- #
def _stem(value: str) -> str:
    name = Path(str(value or "")).name
    for suffix in (".pdf", ".md", ".txt"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
    if name.endswith("_parsed"):
        name = name[: -len("_parsed")]
    for prefix in ("doc_", "pdf_", "text_"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name.strip()


def run_golden(args: argparse.Namespace) -> Dict[str, Any]:
    from src.assistant.engine import get_engine

    with open(args.set or GOLDEN_PATH, "r", encoding="utf-8") as f:
        queries = json.load(f).get("queries", [])
    if args.only:
        queries = [q for q in queries if q["id"] in set(args.only)]
    if args.limit:
        queries = queries[: args.limit]

    engine = get_engine()
    retriever, reranker = engine.evidence.retriever, engine.evidence.reranker
    max_k = max(args.k)

    def one(q: Dict[str, Any]):
        cands = retriever.retrieve_multi([q["query"]], top_k=30)
        ranked = reranker.score(q["query"], cands)[:max_k]
        doc_ranking = []
        for c in ranked:
            key = _stem(c.get("file_name") or c.get("source_id"))
            if key not in doc_ranking:
                doc_ranking.append(key)
        gold = {_stem(g) for g in q.get("gold_sources", [])}
        context = _norm(" ".join(c.get("parent_text") or c.get("text", "") for c in ranked[:6]))
        facts = q.get("reference_facts", [])
        row = {"id": q["id"], "query": q["query"], "expected": q["expected"], "retrieved_docs": doc_ranking[:5],
               "gold": sorted(gold), "facts_in_context": sum(1 for x in facts if _norm(x) in context),
               "facts": len(facts)}
        if args.answers:
            res = engine.respond(q["query"], history=q.get("history") or [], use_cache=False)
            answer = _norm(res["answer"])
            row.update(action=res["action"], answer=res["answer"],
                       facts_in_answer=sum(1 for x in facts if _norm(x) in answer))
            if q["expected"] == "answer":
                row["behaviour_ok"] = res["action"] == "answer" and row["facts_in_answer"] == len(facts)
            elif q["expected"] == "abstain":
                row["behaviour_ok"] = res["action"] in ("not_found", "offer_transfer", "out_of_scope", "clarify")
            else:
                row["behaviour_ok"] = res["action"] == "smalltalk"
        print(f"  {q['id']:32} docs={doc_ranking[:3]}"
              + (f"  action={row.get('action')} ok={row.get('behaviour_ok')}" if args.answers else ""), flush=True)
        return (doc_ranking, gold), row

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        done = list(pool.map(one, queries))
    rankings = [d[0] for d in done]
    rows = [d[1] for d in done]

    metrics = aggregate_metrics(rankings, k_values=args.k)
    answerable = [r for r in rows if r["facts"]]
    summary = {
        "retrieval": metrics,
        "facts_in_context_rate": round(sum(r["facts_in_context"] for r in answerable)
                                       / max(1, sum(r["facts"] for r in answerable)), 3),
    }
    if args.answers:
        summary["behaviour_ok_rate"] = round(sum(1 for r in rows if r.get("behaviour_ok")) / max(1, len(rows)), 3)
    return {"mode": "golden", "summary": summary, "results": rows}


# --------------------------------------------------------------------------- #
def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the JEA assistant.")
    sub = parser.add_subparsers(dest="mode")
    sc = sub.add_parser("scenarios", help="replay the scenarios guide with a judge model")
    sc.add_argument("--only", nargs="+", help="scenario codes, e.g. MEM-01 FIN-03")
    sc.add_argument("--status", choices=["published", "needs_confirmation", "handoff"])
    sc.add_argument("--section", help="text contained in the section name")
    sc.add_argument("--limit", type=int)
    sc.add_argument("--sample", type=int, help="N scenarios spread evenly over all sections (quick runs)")
    sc.add_argument("--in-kb", action="store_true",
                    help="only published scenarios whose expected facts are in the indexed documents")
    sc.add_argument("--workers", type=int, default=1)
    sc.add_argument("--holdout", action="store_true", help="hide each scenario's own answer from the engine")
    sc.add_argument("--no-judge", action="store_true", help="only replay (no judge calls)")
    sc.add_argument("--json", type=str, help="write the full report here")
    gd = sub.add_parser("golden", help="retrieval metrics on the golden question set")
    gd.add_argument("--k", type=int, nargs="+", default=[5, 10])
    gd.add_argument("--answers", action="store_true", help="also generate replies and check behaviour")
    gd.add_argument("--limit", type=int)
    gd.add_argument("--only", nargs="+", help="question ids, e.g. reg-arab retire-age")
    gd.add_argument("--set", type=str, help="question file (default: evaluation/golden_set.json)")
    gd.add_argument("--workers", type=int, default=1)
    gd.add_argument("--json", type=str)
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("scenarios", "golden", "-h", "--help"):
        argv = ["scenarios"] + argv
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    problem = _check_ready()
    if problem:
        print(problem)
        return 2
    if args.mode == "golden":
        report = run_golden(args)
        print("\n" + json.dumps(report["summary"], ensure_ascii=False, indent=2))
    else:
        report = run_scenarios(args)
        _print_scenario_summary(report)
    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nFull report: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
