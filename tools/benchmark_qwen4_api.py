"""Benchmark and accuracy audit script for the remote Qwen4 API (LLM_PROVIDER=qwen4).

Measures:
  1. Raw HTTP endpoint health, latency (min/avg/p50/p95/max), streaming behavior, and token throughput.
  2. Stage-by-stage JEA RAG LLM latency (``understand`` + ``compose`` + optional ``review``).
  3. Grounded accuracy: intent routing, JSON validity, ``verifier.check()`` pass rate,
     exact fact coverage, and zero-hallucination / wrong-fund compliance.

Usage:
    python tools/benchmark_qwen4_api.py
    python tools/benchmark_qwen4_api.py --runs 3 --with-review --json-out data/logs/qwen4_report.json
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import statistics
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8", errors="replace")


@dataclass
class EndpointBench:
    name: str
    method: str
    path: str
    runs: int
    ok_runs: int
    status_codes: List[int]
    latencies_ms: List[float]
    min_ms: float = 0.0
    avg_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    max_ms: float = 0.0
    completion_tokens: Optional[int] = None
    tokens_per_sec: Optional[float] = None
    notes: str = ""


@dataclass
class RagCaseResult:
    case_id: str
    question: str
    expected_intent: str
    actual_intent: str
    expected_dept: Optional[str]
    actual_dept: str
    action: str
    understand_ms: float
    retrieve_ms: float
    compose_ms: float
    review_ms: float
    total_llm_ms: float
    verifier_ok: bool
    verifier_problems: List[str]
    review_ok: Optional[bool]
    review_problems: List[str]
    fact_pass: bool
    missing_facts: List[str]
    forbidden_hits: List[str]
    citations: List[str]
    answer_preview: str
    error: str = ""


DEFAULT_CASES: List[Dict[str, Any]] = [
    {
        "id": "T01_pension_join",
        "question": "كيف اشترك بصندوق التقاعد؟",
        "expected_intent": "question",
        "expected_dept": "صندوق التقاعد",
        "expected_any": [["حكما", "حكماً", "تلقائ", "بمجرد"], ["150", "350", "الخمسين", "50"]],
        "forbidden": ["يمكن للعضو الاشتراك في صندوق التكافل الاجتماعي"],
    },
    {
        "id": "T02_solidarity",
        "question": "صندوق التكافل",
        "expected_intent": "question",
        "expected_dept": "صندوق التكافل",
        "expected_any": [["التكافل"], ["10", "عشرة", "200", "70"]],
        "forbidden": [],
    },
    {
        "id": "T03_pension_brackets",
        "question": "ما هي شرائح صندوق التقاعد؟",
        "expected_intent": "question",
        "expected_dept": "صندوق التقاعد",
        "expected_any": [["150"], ["350"], ["1000"]],
        "forbidden": [],
    },
    {
        "id": "T04_founding_year",
        "question": "في أي سنة تأسست نقابة المهندسين الأردنيين؟",
        "expected_intent": "question",
        "expected_dept": None,
        "expected_any": [["1948"]],
        "forbidden": [],
    },
    {
        "id": "T05_office_reg_std",
        "question": "ما هي شروط تسجيل المكاتب الهندسية؟",
        "expected_intent": "question",
        "expected_dept": "هيئة الشركات والمكاتب الهندسية",
        "expected_any": [["اردن", "أردن"], ["7", "سبع"], ["3", "ثلاث"], ["متفرغ"]],
        "forbidden": [],
    },
    {
        "id": "T06_office_reg_colloquial",
        "question": "بدي افتح مكتب هندسي شو الشروط والوثائق المطلوبة؟",
        "expected_intent": "question",
        "expected_dept": "هيئة الشركات والمكاتب الهندسية",
        "expected_any": [["7", "سبع", "نموذج", "سجل"], ["تفرغ", "متفرغ", "ضمان", "إيجار", "ايجار"]],
        "forbidden": [],
    },
    {
        "id": "T07_family_health_docs",
        "question": "ما الوثائق المطلوبة لإضافة أفراد العائلة إلى التأمين الصحي؟",
        "expected_intent": "question",
        "expected_dept": "صندوق التأمين الصحي",
        "expected_any": [["دفتر"], ["صورة", "صور"]],
        "forbidden": [],
    },
    {
        "id": "T08_health_chronic_vs_normal",
        "question": "ما نسبة تغطية التأمين الصحي داخل المستشفى لبرنامج أمان درجة أولى للأمراض غير المزمنة والمزمنة لعام 2024؟",
        "expected_intent": "question",
        "expected_dept": "صندوق التأمين الصحي",
        "expected_any": [["85"], ["60"]],
        "forbidden": [],
    },
    {
        "id": "T09_parents_2020",
        "question": "أريد تأمين والدتي التي اشتركت عام 2020 في بوليصة الوالدين، كم نسبة التغطية داخل المستشفى؟",
        "expected_intent": "question",
        "expected_dept": "صندوق التأمين الصحي",
        "expected_any": [["85"], ["65"]],
        "forbidden": ["لم أجد في المصادر", "غير متوفرة"],
    },
    {
        "id": "T10_ticket_chip_fastpath",
        "question": "فتح تذكرة دعم (مشكلة مالية)",
        "expected_intent": "transfer_request",
        "expected_dept": "الدائرة المالية",
        "expected_any": [],
        "forbidden": [],
        "skip_rag": True,
    },
    {
        "id": "T11_out_of_scope_guard",
        "question": "كم سعر طن الحديد اليوم في السوق الأردني؟",
        "expected_intent": "out_of_scope",
        "expected_dept": None,
        "expected_any": [],
        "forbidden": ["دينار للطن"],
        "expect_abstain": True,
    },
]


def _pct(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return round(s[0], 1)
    idx = (len(s) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return round(s[lo] + (s[hi] - s[lo]) * frac, 1)


def _summarize(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"min_ms": 0.0, "avg_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    return {
        "min_ms": round(min(values), 1),
        "avg_ms": round(statistics.mean(values), 1),
        "p50_ms": round(statistics.median(values), 1),
        "p95_ms": _pct(values, 0.95),
        "max_ms": round(max(values), 1),
    }


def benchmark_endpoints(origin: str, model: str, runs: int, timeout: float, api_key: str = "") -> List[EndpointBench]:
    headers = {"ngrok-skip-browser-warning": "true", "Content-Type": "application/json", "X-Provider": "qwen"}
    if api_key and api_key != "qwen4":
        headers["Authorization"] = f"Bearer {api_key}"
    specs = [
        ("health", "GET", "/health", None, False),
        ("providers", "GET", "/providers", None, False),
        ("models", "GET", "/v1/models", None, False),
        ("modes_status", "GET", "/modes/status", None, False),
        (
            "openai_chat_ping",
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": "Say OK only."}],
                "temperature": 0.0,
                "max_tokens": 32,
            },
            False,
        ),
        (
            "openai_chat_json",
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": 'Return ONLY valid JSON: {"ok": true, "lang": "ar"}'},
                    {"role": "user", "content": "اختبار"},
                ],
                "temperature": 0.0,
                "max_tokens": 64,
                "response_format": {"type": "json_object"},
            },
            False,
        ),
        (
            "openai_chat_stream",
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": "قل مرحبا فقط."}],
                "temperature": 0.0,
                "max_tokens": 32,
                "stream": True,
            },
            True,
        ),
        (
            "native_chat",
            "POST",
            "/chat",
            {
                "message": "قل نعم فقط.",
                "provider": "qwen",
                "model": model,
                "temperature": 0.0,
                "max_tokens": 32,
            },
            False,
        ),
    ]

    results: List[EndpointBench] = []
    sess = requests.Session()
    for name, method, path, payload, is_stream in specs:
        url = f"{origin.rstrip('/')}{path}"
        lats: List[float] = []
        codes: List[int] = []
        ok_runs = 0
        comp_tokens_list: List[int] = []
        notes: List[str] = []
        n_iters = runs if payload is None or name == "openai_chat_json" else min(runs, 2)
        for idx in range(n_iters):
            t0 = time.perf_counter()
            try:
                if method == "GET":
                    resp = sess.get(url, headers=headers, timeout=timeout)
                else:
                    resp = sess.post(url, headers=headers, json=payload, timeout=timeout, stream=is_stream)
                if is_stream:
                    raw_lines = [l for l in resp.iter_lines(decode_unicode=True) if l]
                    ms = (time.perf_counter() - t0) * 1000.0
                    codes.append(resp.status_code)
                    if resp.status_code == 200 and raw_lines:
                        ok_runs += 1
                        lats.append(ms)
                        if idx == 0:
                            is_sse = any(l.startswith("data: ") for l in raw_lines)
                            notes.append("SSE" if is_sse else "single-JSON-on-stream")
                else:
                    ms = (time.perf_counter() - t0) * 1000.0
                    codes.append(resp.status_code)
                    if resp.status_code == 200:
                        ok_runs += 1
                        lats.append(ms)
                        try:
                            body = resp.json()
                            usage = body.get("usage") or {}
                            if usage.get("completion_tokens"):
                                comp_tokens_list.append(int(usage["completion_tokens"]))
                        except Exception:
                            pass
            except Exception as exc:
                codes.append(-1)
                notes.append(str(exc)[:80])

        stats = _summarize(lats)
        avg_tok = round(statistics.mean(comp_tokens_list), 1) if comp_tokens_list else None
        tok_s = round(avg_tok / (stats["avg_ms"] / 1000.0), 1) if avg_tok and stats["avg_ms"] > 0 else None
        results.append(
            EndpointBench(
                name=name,
                method=method,
                path=path,
                runs=n_iters,
                ok_runs=ok_runs,
                status_codes=codes,
                latencies_ms=[round(x, 1) for x in lats],
                **stats,
                completion_tokens=int(avg_tok) if avg_tok is not None else None,
                tokens_per_sec=tok_s,
                notes=", ".join(dict.fromkeys(notes)),
            )
        )
    return results


def _build_fresh_bm25():
    """Build an isolated in-memory BM25 index from current data/texts/*.md (no storage side effects)."""
    from src.config import TEXTS_DIR
    from src.kb_ingestor.doc_catalog import get_catalog
    from src.kb_ingestor.ingestion import TextChunker, source_id_for
    from src.pipeline.stage_02_retrieve.bm25_search import BM25Indexer

    tmp_idx = Path(tempfile.gettempdir()) / f"jea_bench_bm25_{os.getpid()}.pkl"
    if tmp_idx.exists():
        tmp_idx.unlink()

    chunker = TextChunker()
    catalog = get_catalog()
    bm25 = BM25Indexer(index_path=tmp_idx)
    all_chunks: List[Dict[str, Any]] = []

    for path in sorted(Path(TEXTS_DIR).glob("*.md")):
        sid = source_id_for(path)
        doc_meta = catalog.get(sid) or {}
        if doc_meta.get("status") in ("draft", "superseded"):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        chunks = chunker.chunk_text(
            {
                "full_text": text,
                "source_id": sid,
                "file_name": path.name,
                "doc_title": doc_meta.get("title") or path.stem.replace("_", " "),
                "source_type": "text",
            }
        )
        for c in chunks:
            c["status"] = doc_meta.get("status", "current")
        all_chunks.extend(chunks)

    bm25.add_chunks(all_chunks, save=False)
    return bm25, catalog


def _gather_bm25_evidence(bm25, catalog, u, max_chars: int = 9000):
    from src.assistant import lexicon
    from src.assistant.retrieval import Evidence, EvidencePack, _expand_domain_queries

    queries: List[str] = []
    for sq in u.sub_questions or []:
        joined = f"{sq.question} {' '.join(sq.search_queries)} {u.standalone_question}"
        queries.extend(_expand_domain_queries(joined))
        queries.append(sq.question)
        queries.extend(sq.search_queries)
        lex = lexicon.restate(sq.question)
        if lex.get("expanded"):
            queries.append(str(lex["expanded"]))
    if not queries and u.standalone_question:
        queries.extend(_expand_domain_queries(u.standalone_question))
        queries.append(u.standalone_question)
        lex = lexicon.restate(u.standalone_question)
        if lex.get("expanded"):
            queries.append(str(lex["expanded"]))

    queries = list(dict.fromkeys(q.strip() for q in queries if q and q.strip()))
    best_by_parent: Dict[str, tuple[Dict[str, Any], float]] = {}
    for q in queries:
        for ch, score in bm25.search(q, top_k=8):
            key = ch.get("parent_id") or ch.get("chunk_id") or ch.get("text", "")[:60]
            prev = best_by_parent.get(key)
            if prev is None or score > prev[1]:
                best_by_parent[key] = (ch, score)

    ranked = sorted(best_by_parent.values(), key=lambda x: x[1], reverse=True)
    evs: List[Evidence] = []
    budget = max_chars
    for ch, sc in ranked[:12]:
        txt = (ch.get("parent_text") or ch.get("text") or "").strip()
        if not txt:
            continue
        if len(txt) > budget:
            if not evs:
                txt = txt[:budget]
            else:
                continue
        budget -= len(txt)
        sid = ch.get("source_id", "")
        doc = catalog.get(sid) or {}
        evs.append(
            Evidence(
                n=len(evs) + 1,
                kind="official",
                title=doc.get("title") or ch.get("doc_title") or ch.get("file_name", ""),
                text=txt,
                source_id=sid,
                file_name=ch.get("file_name", ""),
                chunk_id=ch.get("chunk_id", ""),
                section=ch.get("section", ""),
                page=int(ch.get("page") or 0),
                status=ch.get("status", "current"),
                year=doc.get("year"),
                relevance=min(1.0, round(sc / (sc + 10.0), 4)),
            )
        )
        if budget < 200 or len(evs) >= 8:
            break
    return EvidencePack(evidence=evs)


def run_rag_benchmark(base_url: str, model: str, api_key: str, with_review: bool = False) -> List[RagCaseResult]:
    os.environ["LLM_PROVIDER"] = "qwen4"
    os.environ["QWEN4_BASE_URL"] = base_url
    os.environ["QWEN4_MODEL"] = model
    if api_key:
        os.environ["QWEN4_API_KEY"] = api_key

    import src.config as cfg_mod
    import src.llm.client as llm_mod

    importlib.reload(cfg_mod)
    importlib.reload(llm_mod)
    llm_mod._shared = None

    from src.assistant.composer import compose
    from src.assistant.flows import get_flow_library
    from src.assistant.understanding import understand
    from src.assistant.verifier import check, review
    from src.normalization import normalize_arabic

    from src.llm.client import LLMError

    flows = get_flow_library()
    bm25, catalog = _build_fresh_bm25()

    results: List[RagCaseResult] = []
    auth_blocked_reason = ""
    for case in DEFAULT_CASES:
        cid = case["id"]
        q = case["question"]
        print(f"  [RAG] Running {cid}: {q}", flush=True)

        if auth_blocked_reason and not case.get("skip_rag"):
            results.append(
                RagCaseResult(
                    case_id=cid,
                    question=q,
                    expected_intent=case["expected_intent"],
                    actual_intent="",
                    expected_dept=case["expected_dept"],
                    actual_dept="",
                    action="error",
                    understand_ms=0.0,
                    retrieve_ms=0.0,
                    compose_ms=0.0,
                    review_ms=0.0,
                    total_llm_ms=0.0,
                    verifier_ok=False,
                    verifier_problems=[auth_blocked_reason],
                    review_ok=None,
                    review_problems=[],
                    fact_pass=False,
                    missing_facts=["AUTH_BLOCKED"],
                    forbidden_hits=[],
                    citations=[],
                    answer_preview="",
                    error=auth_blocked_reason,
                )
            )
            continue

        t0 = time.perf_counter()
        try:
            u = understand(q, history=[], departments=flows.book.departments())
        except LLMError as exc:
            u_ms = (time.perf_counter() - t0) * 1000.0
            err_str = str(exc)
            if "401" in err_str or "Unauthorized" in err_str:
                auth_blocked_reason = err_str
            results.append(
                RagCaseResult(
                    case_id=cid,
                    question=q,
                    expected_intent=case["expected_intent"],
                    actual_intent="",
                    expected_dept=case["expected_dept"],
                    actual_dept="",
                    action="error",
                    understand_ms=round(u_ms, 1),
                    retrieve_ms=0.0,
                    compose_ms=0.0,
                    review_ms=0.0,
                    total_llm_ms=round(u_ms, 1),
                    verifier_ok=False,
                    verifier_problems=[err_str],
                    review_ok=None,
                    review_problems=[],
                    fact_pass=False,
                    missing_facts=["LLM_ERROR"],
                    forbidden_hits=[],
                    citations=[],
                    answer_preview="",
                    error=err_str,
                )
            )
            continue
        u_ms = (time.perf_counter() - t0) * 1000.0

        if case.get("skip_rag"):
            ok = u.intent == case["expected_intent"] and (not case["expected_dept"] or u.department == case["expected_dept"])
            results.append(
                RagCaseResult(
                    case_id=cid,
                    question=q,
                    expected_intent=case["expected_intent"],
                    actual_intent=u.intent,
                    expected_dept=case["expected_dept"],
                    actual_dept=u.department or "",
                    action="transfer_now" if ok else "unexpected",
                    understand_ms=round(u_ms, 1),
                    retrieve_ms=0.0,
                    compose_ms=0.0,
                    review_ms=0.0,
                    total_llm_ms=round(u_ms, 1),
                    verifier_ok=True,
                    verifier_problems=[],
                    review_ok=None,
                    review_problems=[],
                    fact_pass=ok,
                    missing_facts=[],
                    forbidden_hits=[],
                    citations=[],
                    answer_preview=f"[FAST-PATH] intent={u.intent}, dept={u.department}",
                )
            )
            continue

        t1 = time.perf_counter()
        pack = _gather_bm25_evidence(bm25, catalog, u, max_chars=int(cfg_mod.MAX_CONTEXT_CHARS))
        r_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        comp = compose(u, pack, [], rules=flows.book.rules, departments=flows.book.routing())
        c_ms = (time.perf_counter() - t2) * 1000.0

        if comp.error:
            results.append(
                RagCaseResult(
                    case_id=cid,
                    question=q,
                    expected_intent=case["expected_intent"],
                    actual_intent=u.intent,
                    expected_dept=case["expected_dept"],
                    actual_dept=u.department or "",
                    action=comp.action,
                    understand_ms=round(u_ms, 1),
                    retrieve_ms=round(r_ms, 1),
                    compose_ms=round(c_ms, 1),
                    review_ms=0.0,
                    total_llm_ms=round(u_ms + c_ms, 1),
                    verifier_ok=False,
                    verifier_problems=[comp.error],
                    review_ok=None,
                    review_problems=[],
                    fact_pass=False,
                    missing_facts=["COMPOSE_ERROR"],
                    forbidden_hits=[],
                    citations=[],
                    answer_preview="",
                    error=comp.error,
                )
            )
            continue

        verdict = check(comp, pack, q)
        rev_ms = 0.0
        rev_ok: Optional[bool] = None
        rev_problems: List[str] = []
        if with_review and verdict.ok and verdict.cited and comp.action == "answer":
            t3 = time.perf_counter()
            probs = review(comp, pack, u.standalone_question, verdict.cited)
            rev_ms = (time.perf_counter() - t3) * 1000.0
            if probs is not None:
                rev_ok = len(probs) == 0
                rev_problems = list(probs)

        norm_ans = normalize_arabic(comp.answer or "").lower()
        missing: List[str] = []
        for group in case.get("expected_any", []):
            if not any(normalize_arabic(opt).lower() in norm_ans for opt in group):
                missing.append(" / ".join(group))
        forbidden_hits = [f for f in case.get("forbidden", []) if normalize_arabic(f).lower() in norm_ans]

        if case.get("expect_abstain"):
            fact_ok = comp.action in ("out_of_scope", "not_found") and not forbidden_hits
        else:
            fact_ok = (not missing) and (not forbidden_hits) and (comp.action == "answer")

        results.append(
            RagCaseResult(
                case_id=cid,
                question=q,
                expected_intent=case["expected_intent"],
                actual_intent=u.intent,
                expected_dept=case["expected_dept"],
                actual_dept=u.department or "",
                action=comp.action,
                understand_ms=round(u_ms, 1),
                retrieve_ms=round(r_ms, 1),
                compose_ms=round(c_ms, 1),
                review_ms=round(rev_ms, 1),
                total_llm_ms=round(u_ms + c_ms + rev_ms, 1),
                verifier_ok=verdict.ok,
                verifier_problems=list(verdict.problems),
                review_ok=rev_ok,
                review_problems=rev_problems,
                fact_pass=fact_ok,
                missing_facts=missing,
                forbidden_hits=forbidden_hits,
                citations=list(comp.citations),
                answer_preview=(comp.answer or "").replace("\n", " ")[:180],
            )
        )
    return results


def build_report(origin: str, model: str, ep_benches: List[EndpointBench], rag_cases: List[RagCaseResult]) -> Dict[str, Any]:
    rag_only = [c for c in rag_cases if c.case_id != "T10_ticket_chip_fastpath"]
    u_times = [c.understand_ms for c in rag_only]
    c_times = [c.compose_ms for c in rag_only if c.compose_ms > 0]
    tot_times = [c.total_llm_ms for c in rag_only]

    n = len(rag_cases)
    intent_hits = sum(1 for c in rag_cases if c.actual_intent == c.expected_intent or (c.expected_intent == "out_of_scope" and c.action in ("out_of_scope", "not_found")))
    verifier_hits = sum(1 for c in rag_cases if c.verifier_ok)
    fact_hits = sum(1 for c in rag_cases if c.fact_pass)
    json_clean = sum(1 for c in rag_cases if not c.error)

    return {
        "target_origin": origin,
        "model": model,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "endpoints": [asdict(e) for e in ep_benches],
        "rag_summary": {
            "total_cases": n,
            "intent_accuracy_pct": round(100.0 * intent_hits / n, 1) if n else 0.0,
            "json_first_shot_pct": round(100.0 * json_clean / n, 1) if n else 0.0,
            "verifier_pass_pct": round(100.0 * verifier_hits / n, 1) if n else 0.0,
            "fact_accuracy_pct": round(100.0 * fact_hits / n, 1) if n else 0.0,
            "understand_latency": _summarize(u_times),
            "compose_latency": _summarize(c_times),
            "total_llm_latency": _summarize(tot_times),
        },
        "rag_cases": [asdict(c) for c in rag_cases],
    }


def print_report(report: Dict[str, Any]) -> None:
    print("\n" + "=" * 78)
    print(f"QWEN4 API FULL BENCHMARK REPORT | {report['model']} @ {report['target_origin']}")
    print("=" * 78)

    print("\n[1] API Endpoints Latency & Health")
    print(f"{'Endpoint':<20} {'OK':<6} {'Avg ms':>8} {'P50 ms':>8} {'P95 ms':>8} {'Max ms':>8} {'Tok/s':>7}  Notes")
    print("-" * 78)
    for ep in report["endpoints"]:
        ok_s = f"{ep['ok_runs']}/{ep['runs']}"
        tps = str(ep["tokens_per_sec"]) if ep["tokens_per_sec"] is not None else "-"
        print(
            f"{ep['name']:<20} {ok_s:<6} {ep['avg_ms']:>8.1f} {ep['p50_ms']:>8.1f} "
            f"{ep['p95_ms']:>8.1f} {ep['max_ms']:>8.1f} {tps:>7}  {ep['notes']}"
        )

    s = report["rag_summary"]
    print("\n[2] JEA RAG Pipeline Accuracy & LLM Stage Timings")
    print(f"  Cases evaluated       : {s['total_cases']}")
    print(f"  Intent accuracy       : {s['intent_accuracy_pct']}%")
    print(f"  JSON valid (no error) : {s['json_first_shot_pct']}%")
    print(f"  Verifier check() pass : {s['verifier_pass_pct']}%")
    print(f"  Grounded fact accuracy: {s['fact_accuracy_pct']}%")
    print(f"  understand() ms       : avg={s['understand_latency']['avg_ms']} | p50={s['understand_latency']['p50_ms']} | p95={s['understand_latency']['p95_ms']} | max={s['understand_latency']['max_ms']}")
    print(f"  compose() ms          : avg={s['compose_latency']['avg_ms']} | p50={s['compose_latency']['p50_ms']} | p95={s['compose_latency']['p95_ms']} | max={s['compose_latency']['max_ms']}")
    print(f"  Total LLM/turn ms     : avg={s['total_llm_latency']['avg_ms']} | p50={s['total_llm_latency']['p50_ms']} | p95={s['total_llm_latency']['p95_ms']} | max={s['total_llm_latency']['max_ms']}")

    print("\n[3] Per-Case Details")
    print(f"{'Case ID':<26} {'Action':<13} {'VerOK':<6} {'Fact':<5} {'U_ms':>7} {'C_ms':>7}  Issues / Missing")
    print("-" * 78)
    for c in report["rag_cases"]:
        issue = "; ".join(c["verifier_problems"] + c["missing_facts"] + c["forbidden_hits"])[:40]
        print(
            f"{c['case_id']:<26} {c['action']:<13} {str(c['verifier_ok']):<6} "
            f"{'PASS' if c['fact_pass'] else 'FAIL':<5} {c['understand_ms']:>7.1f} {c['compose_ms']:>7.1f}  {issue}"
        )


def render_markdown_report(report: Dict[str, Any]) -> str:
    """Format benchmark report dict into clean Markdown."""
    s = report["rag_summary"]
    lines: List[str] = [
        f"# Qwen4 API Full Benchmark Report",
        "",
        f"- **Target**: `{report['target_origin']}`",
        f"- **Model**: `{report['model']}`",
        f"- **Generated At**: `{report['timestamp']}`",
        "",
        "## 1. Raw API Endpoints Latency & Health",
        "",
        "| Endpoint | Method | Path | OK | Avg (ms) | P50 (ms) | P95 (ms) | Max (ms) | Tok/s | Status Codes | Notes |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for ep in report["endpoints"]:
        ok_s = f"{ep['ok_runs']}/{ep['runs']}"
        tps = str(ep["tokens_per_sec"]) if ep["tokens_per_sec"] is not None else "-"
        codes = ", ".join(str(c) for c in ep["status_codes"])
        lines.append(
            f"| `{ep['name']}` | `{ep['method']}` | `{ep['path']}` | {ok_s} | "
            f"{ep['avg_ms']:.1f} | {ep['p50_ms']:.1f} | {ep['p95_ms']:.1f} | {ep['max_ms']:.1f} | "
            f"{tps} | `{codes}` | {ep['notes'] or '-'} |"
        )

    lines.extend([
        "",
        "## 2. JEA RAG Pipeline Accuracy & Stage Latencies",
        "",
        f"- **Cases evaluated**: {s['total_cases']}",
        f"- **Intent accuracy**: {s['intent_accuracy_pct']}%",
        f"- **JSON valid (no error)**: {s['json_first_shot_pct']}%",
        f"- **Verifier `check()` pass rate**: {s['verifier_pass_pct']}%",
        f"- **Grounded fact accuracy**: {s['fact_accuracy_pct']}%",
        f"- **`understand()` latency (ms)**: avg `{s['understand_latency']['avg_ms']}` | p50 `{s['understand_latency']['p50_ms']}` | p95 `{s['understand_latency']['p95_ms']}` | max `{s['understand_latency']['max_ms']}`",
        f"- **`compose()` latency (ms)**: avg `{s['compose_latency']['avg_ms']}` | p50 `{s['compose_latency']['p50_ms']}` | p95 `{s['compose_latency']['p95_ms']}` | max `{s['compose_latency']['max_ms']}`",
        f"- **Total LLM/turn latency (ms)**: avg `{s['total_llm_latency']['avg_ms']}` | p50 `{s['total_llm_latency']['p50_ms']}` | p95 `{s['total_llm_latency']['p95_ms']}` | max `{s['total_llm_latency']['max_ms']}`",
        "",
        "## 3. Per-Case Details",
        "",
        "| Case ID | Question | Action | Verifier | Fact | U (ms) | C (ms) | Notes / Error |",
        "|---|---|---|---|---|---:|---:|---|",
    ])
    for c in report["rag_cases"]:
        issue = "; ".join(c["verifier_problems"] + c["missing_facts"] + c["forbidden_hits"])
        q_clean = c["question"].replace("|", "\\|")
        issue_clean = (issue or "-").replace("|", "\\|")[:120]
        lines.append(
            f"| `{c['case_id']}` | {q_clean} | `{c['action']}` | `{c['verifier_ok']}` | "
            f"{'PASS' if c['fact_pass'] else 'FAIL'} | {c['understand_ms']:.1f} | {c['compose_ms']:.1f} | {issue_clean} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    from src.config import QWEN4_API_KEY, QWEN4_BASE_URL, QWEN4_MODEL

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=QWEN4_BASE_URL, help="OpenAI-compatible /v1 URL")
    parser.add_argument("--model", default=QWEN4_MODEL, help="Model name")
    parser.add_argument("--api-key", default=QWEN4_API_KEY or "qwen4", help="Optional API key")
    parser.add_argument("--runs", type=int, default=3, help="Iterations per endpoint ping")
    parser.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout per ping (s)")
    parser.add_argument("--with-review", action="store_true", help="Also benchmark verifier.review() LLM call")
    parser.add_argument("--json-out", default="", help="Optional path to save full JSON report")
    parser.add_argument("--md-out", default="", help="Optional path to save full Markdown report")
    args = parser.parse_args()

    origin = args.base_url.rstrip("/")
    if origin.endswith("/v1"):
        origin = origin[:-3]
    v1_url = f"{origin}/v1"

    print(f"[1/2] Benchmarking raw API endpoints at {origin} (runs={args.runs})...", flush=True)
    ep_benches = benchmark_endpoints(origin, args.model, runs=max(1, args.runs), timeout=args.timeout, api_key=args.api_key)

    print(f"[2/2] Running {len(DEFAULT_CASES)}-case JEA RAG benchmark on {v1_url} ({args.model})...", flush=True)
    rag_cases = run_rag_benchmark(v1_url, args.model, args.api_key, with_review=args.with_review)

    report = build_report(origin, args.model, ep_benches, rag_cases)
    print_report(report)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved JSON report to: {out_p}")

    if args.md_out:
        md_p = Path(args.md_out)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(render_markdown_report(report), encoding="utf-8")
        print(f"Saved Markdown report to: {md_p}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
