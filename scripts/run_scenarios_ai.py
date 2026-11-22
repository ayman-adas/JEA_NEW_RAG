#!/usr/bin/env python3
"""JEA AI Assistant - Scenarios Runner & Evaluation Script.

Runs member questions from the official Jordan Engineers Association scenarios
(198 scenarios across 16 departments) through the AI Assistant (RAG Engine)
and records both the official expected answers and the AI's actual answers.

Usage:
  python scripts/run_scenarios_ai.py                      # Interactive or default sample
  python scripts/run_scenarios_ai.py --code MEM-01         # Single scenario
  python scripts/run_scenarios_ai.py --section 1          # Section 1 (Acceptance & Registration)
  python scripts/run_scenarios_ai.py --section HLT        # Healthcare section (HLT-01 ... HLT-36)
  python scripts/run_scenarios_ai.py --sample 10          # Sample of 10 diverse scenarios
  python scripts/run_scenarios_ai.py --all                # Run all 198 scenarios
  python scripts/run_scenarios_ai.py --output report.md   # Save results to custom Markdown file
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.assistant.flows import Flow, get_flow_library
from src.assistant.engine import get_engine
from src.core.rag_engine import RAGChatbot


def get_all_scenarios(file_path: Optional[str] = None) -> List[Flow]:
    """Retrieves all dialogue scenarios from the flowbook or a custom file."""
    if file_path:
        p = Path(file_path).resolve()
        from src.assistant.flows import parse_flowbook
        book = parse_flowbook(p.read_text(encoding="utf-8"), source_name=p.name)
        return [f for f in book.flows if f.kind == "dialogue" and f.turns]
    lib = get_flow_library()
    flows = [f for f in lib.book.flows if f.kind == "dialogue" and f.turns]
    return flows


def extract_first_member_question(flow: Flow) -> str:
    """Extracts the initial member question from a dialogue flow."""
    for role, text in flow.turns:
        if role in ("member", "user", "العضو"):
            return text.strip()
    return flow.title.strip()


def run_single_scenario(engine, flow: Flow, session_id: Optional[str] = None) -> Dict[str, Any]:
    """Runs a scenario question through the AI Assistant and collects the response."""
    user_question = extract_first_member_question(flow)
    expected_answer = flow.assistant_text() or ""
    
    sid = session_id or f"eval_{flow.code}_{int(time.time())}"
    start_t = time.perf_counter()
    
    try:
        res = engine.respond(user_question, session_id=sid)
        elapsed = round((time.perf_counter() - start_t) * 1000.0, 1)
        ai_answer = res.get("answer", "")
        action = res.get("action", "unknown")
        ticket_id = res.get("ticket_id")
        escalated = res.get("escalated", False)
        sources = res.get("sources", [])
        status = "success"
    except Exception as exc:
        elapsed = round((time.perf_counter() - start_t) * 1000.0, 1)
        ai_answer = f"Error: {exc}"
        action = "error"
        ticket_id = None
        escalated = False
        sources = []
        status = "failed"

    return {
        "code": flow.code,
        "title": flow.title,
        "section": flow.section,
        "status": flow.status,
        "handoff_to": flow.handoff_to,
        "member_question": user_question,
        "expected_answer": expected_answer,
        "ai_answer": ai_answer,
        "action": action,
        "ticket_id": ticket_id,
        "escalated": escalated,
        "sources_count": len(sources),
        "latency_ms": elapsed,
        "run_status": status,
    }


def generate_markdown_report(results: List[Dict[str, Any]], output_path: Path) -> None:
    """Generates a clean, readable Markdown report of questions and AI answers."""
    lines = [
        "# نقابة المهندسين الأردنيين - تقرير إجابات المساعد الذكي على السيناريوهات",
        f"**تاريخ التشغيل:** {time.strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"**إجمالي السيناريوهات:** {len(results)}  ",
        "---",
        "",
        "## جدول ملخص النتائج",
        "| الرمز | العنوان | الإجراء (Action) | التذكرة | زمن الاستجابة |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ]

    for r in results:
        t_id = f"#{r['ticket_id']}" if r['ticket_id'] else "-"
        lines.append(f"| **{r['code']}** | {r['title']} | `{r['action']}` | {t_id} | {r['latency_ms']} ms |")

    lines.extend(["", "---", "", "## تفاصيل الأسئلة وإجابات المساعد الذكي", ""])

    for idx, r in enumerate(results, 1):
        lines.append(f"### {idx}. [{r['code']}] {r['title']}")
        lines.append(f"- **القسم / الدائرة:** {r['section']}")
        lines.append(f"- **حالة السيناريو:** `{r['status']}`")
        if r['handoff_to']:
            lines.append(f"- **الجهة المحال إليها:** {r['handoff_to']}")
        lines.append("")
        lines.append(f"**سؤال العضو:**\n> {r['member_question']}")
        lines.append("")
        lines.append(f"**إجابة المساعد الذكي (AI Response):**\n```text\n{r['ai_answer']}\n```")
        lines.append("")
        lines.append(f"**الإجابة الرسمية المعتمدة في الوثيقة (Expected Guide Answer):**\n```text\n{r['expected_answer']}\n```")
        lines.append("")
        lines.append(f"*الإجراء:* `{r['action']}` | *الزمن:* {r['latency_ms']} ms | *المصادر:* {r['sources_count']}")
        lines.append("")
        lines.append("---")
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run JEA Member Scenarios through the AI Assistant")
    parser.add_argument("--code", type=str, help="Run a specific scenario code (e.g. MEM-01, HLT-05)")
    parser.add_argument("--section", type=str, help="Filter by section number (1-16) or prefix (e.g. MEM, PAY, RET, TKF, HLT, ESV, APP, TRN, ENG, DIV, BRN, INV, TEL, CMP, OUT, GEN)")
    parser.add_argument("--sample", type=int, default=None, help="Run a sample of N scenarios across sections")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of scenarios")
    parser.add_argument("--all", action="store_true", help="Run all 198 scenarios")
    parser.add_argument("--file", type=str, default=None, help="Path to custom scenarios .md file (defaults to data/flows/)")
    parser.add_argument("--output", type=str, default="AI_SCENARIO_ANSWERS.md", help="Output Markdown report path")
    parser.add_argument("--json", type=str, default=None, help="Optional output JSON file")

    args = parser.parse_args()

    print("=" * 80)
    print("🤖 نقابة المهندسين الأردنيين — مشغل سيناريوهات المساعد الذكي")
    print("=" * 80)

    flows = get_all_scenarios(args.file)
    print(f"تم تحميل {len(flows)} سيناريو معتمد من دليل الخدمات.")

    # Filtering
    selected: List[Flow] = []
    if args.code:
        code_upper = args.code.strip().upper()
        selected = [f for f in flows if f.code.upper() == code_upper]
        if not selected:
            print(f"[!] لم يتم العثور على السيناريو بالرمز: {args.code}")
            return
    elif args.section:
        sec = args.section.strip()
        if sec.isdigit():
            # Section number e.g. "1", "2"
            selected = [f for f in flows if f.section.startswith(f"{sec}.") or f.section.startswith(f"{sec} ")]
        else:
            # Prefix e.g. "MEM", "HLT", "RET"
            sec_upper = sec.upper()
            selected = [f for f in flows if f.code.upper().startswith(sec_upper)]
    elif args.all:
        selected = flows
    elif args.sample:
        step = max(1, len(flows) // args.sample)
        selected = flows[::step][:args.sample]
    else:
        # Default: 10 representative scenarios across key departments
        sample_codes = ["MEM-01", "MEM-02", "PAY-01", "PAY-03", "RET-01", "RET-08", "TKF-01", "HLT-01", "HLT-17", "GEN-01"]
        selected = [f for f in flows if f.code in sample_codes]
        if len(selected) < 10:
            selected = flows[:10]

    if args.limit and len(selected) > args.limit:
        selected = selected[:args.limit]

    print(f"-> تم تحديد {len(selected)} سيناريو للتنفيذ.\n")

    engine = get_engine()
    results = []

    for i, flow in enumerate(selected, 1):
        q = extract_first_member_question(flow)
        print(f"[{i}/{len(selected)}] تشغيل ({flow.code}) - {flow.title}")
        print(f"     سؤال العضو: \"{q[:75]}...\"" if len(q) > 75 else f"     سؤال العضو: \"{q}\"")

        res = run_single_scenario(engine, flow)
        results.append(res)

        print(f"     -> الإجراء: {res['action']} | الزمن: {res['latency_ms']} ms | الحفظ: {res['status']}")
        if res['ai_answer']:
            preview = res['ai_answer'].replace('\n', ' ')[:100]
            print(f"     -> رد المساعد: \"{preview}...\"")
        print("-" * 60)

    # Save Markdown report
    out_path = ROOT_DIR / args.output
    generate_markdown_report(results, out_path)
    print(f"\n[✓] تم حفظ التقرير الكامل في: {out_path.name}")

    if args.json:
        json_path = ROOT_DIR / args.json
        json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[✓] تم حفظ مخرجات JSON في: {json_path.name}")

    print("=" * 80)


if __name__ == "__main__":
    main()
