"""How well does retrieval cope with the way people really ask?

Each case is a question written in dialect / everyday words plus the document that
holds the answer. The search runs twice, with the query lexicon off and on, and the
language model is switched off, so the numbers show what the vocabulary tables alone
achieve.

    python -m evaluation.dialect_eval

Reported per run:  hit@3 (the right document is among the top 3 results) and
answered (confidence reached the answer threshold, i.e. the user would get an answer
instead of "not found").
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# (question, words that must appear in the right document's title; "" = must be refused)
CASES = [
    # health insurance
    ("شو بيغطي التأمين الصحي؟", "التأمين الصحي|برامج"),
    ("شو بيستثنوا من التأمين؟", "استثناءات"),
    ("عندي سكري، بيغطي التأمين العلاج؟", "المزمنة|برامج"),
    ("بدي أضيف مرتي وولادي على التأمين", "التأمين الصحي|برامج"),
    ("أبوي بدو تأمين صحي", "الوالدين|برامج"),
    ("شو مصاريف تقويم الأسنان؟", "السنية"),
    ("حامل وبدي أولد، بيغطوا الولادة؟", "برامج|التأمين الصحي"),
    # benefits and loans
    ("قديش بتدفع النقابة لمنفعة الزواج؟", "الزواج"),
    ("بدي أتزوج، شو بتعطيني النقابة؟", "الزواج"),
    ("كم سقف قرض الحج وكم قسط؟", "الحج"),
    ("بدي أروح عمرة، بيساعدوا؟", "العمرة"),
    ("في رحلات وسياحة للمهندسين؟", "السياحة"),
    ("بدي قرض عشان أفرش بيتي", "الاثاث|الأثاث"),
    ("بدي أرمم بيتي، في تمويل؟", "مواد بناء"),
    ("كم نسبة المرابحة على قرض الحج؟", "الحج"),
    ("بدي أكمل ماجستير، في دعم؟", "التعليم"),
    ("شو منفعة الملابس؟", "الالبسه|الألبسة"),
    ("شو بيعطوا للمهندس لما بتوفى؟", "التكافل|التقاعد|التأمين"),
    # membership and registration
    ("بدي أسجل بالنقابة شو الأوراق؟", "تسجيل"),
    ("كم الرسوم اللي لازم أدفعها لما أقدّم طلب انتساب؟", "تسجيل"),
    ("لو رفضوا طلبي، بيرجعوا لي المصاري؟", "تسجيل"),
    ("أنا سوري ومهندس، بقدر أسجل؟", "العرب"),
    ("أنا أمريكي وبدي أشتغل مهندس بالأردن", "الاجانب|الأجانب"),
    ("وين بقدّم طلب الانتساب؟", "تسجيل"),
    ("بدي أطلع هوية نقابية", "عضوية|هوية"),
    ("غيّرت اسمي، كيف بعدل بياناتي؟", "تعديل"),
    ("كيف بدفع اشتراكي اونلاين؟", "الاستعلام|الدفع"),
    ("خلصت الجامعة هسا شو بدي أعمل؟", "الشباب|تسجيل"),
    ("ابني توجيهي وبدو يدخل هندسة، شو في نشرة؟", "النشرة"),
    # pension and money
    ("متى بقدر أتقاعد؟", "التقاعد"),
    ("كيف بنحسب راتب التقاعد؟", "التقاعد"),
    ("شو الخدمات اللي بيعطيها صندوق التقاعد؟", "التقاعد"),
    ("كم بياخد المهندس راتب بالنقابة؟", "الرواتب"),
    # rules
    ("شو شروط فتح مكتب هندسي؟", "المكاتب"),
    ("في نزاع مع شريكي، شو بيقول قانون التحكيم؟", "التحكيم"),
    ("شو العقوبة لو خالفت أخلاق المهنة؟", "ميثاق|النظام الداخلي"),
    ("مين بيراقب على مواقع البناء؟", "الرقابة|البناء"),
    ("كيف بصير مهندس معتمد مهنياً؟", "التأهيل"),
    ("شو لجان الارتباط؟", "لجان"),
    ("بدي أعمل دورة تدريب، وين؟", "التدريب|ETC"),
    # must be refused
    ("كيف الطقس اليوم؟", ""),
    ("كيف بأعمل كيكة الشوكولاتة؟", ""),
    ("من فاز بمباراة كرة القدم أمس؟", ""),
]

THRESHOLD = 0.30  # CONFIDENCE_MEDIUM_THRESHOLD: below this the system answers "not found"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    from src.config import CONFIDENCE_MEDIUM_THRESHOLD
    from src.core.rag_engine import ChatEngineHolder
    from src.pipeline.stage_01_understand import lexicon

    engine = ChatEngineHolder.get()
    engine.generator.generate = lambda prompt: ("", False)  # vocabulary tables only, no model

    results = {}
    configs = (
        ("lexicon OFF", False, False),
        ("lexicon ON (search only)", True, False),
        ("lexicon ON (+ reranker)", True, True),
    )
    for label, enabled, rerank_terms in configs:
        lexicon.ENABLED = enabled
        lexicon.RERANK_WITH_TERMS = rerank_terms
        rows = []
        for question, expected in CASES:
            engine._translation_cache.clear()
            ctx = engine.retrieve_context(question)
            titles = [str(c.get("doc_title") or c.get("title") or "") for c in ctx["candidates"][:3]]
            score = float(ctx["confidence"].get("score") or 0.0)
            answered = score >= CONFIDENCE_MEDIUM_THRESHOLD and bool(ctx["candidates"])
            hit = any(any(word in t for word in expected.split("|")) for t in titles) if expected else None
            rows.append({"q": question, "expected": expected, "top": titles[:2], "score": round(score, 3),
                         "answered": answered, "hit3": hit})
        results[label] = rows

    answerable = [i for i, (_, e) in enumerate(CASES) if e]
    refused = [i for i, (_, e) in enumerate(CASES) if not e]
    print(f"{len(answerable)} answerable questions, {len(refused)} that must be refused\n")
    for label, rows in results.items():
        hit = sum(1 for i in answerable if rows[i]["hit3"])
        ans = sum(1 for i in answerable if rows[i]["answered"])
        ok_refuse = sum(1 for i in refused if not rows[i]["answered"])
        print(f"{label:26} right document in top 3: {hit}/{len(answerable)}   answered: {ans}/{len(answerable)}"
              f"   refused correctly: {ok_refuse}/{len(refused)}")

    print("\nQuestions that changed:")
    off, on = results["lexicon OFF"], results["lexicon ON (+ reranker)"]
    for i, (question, expected) in enumerate(CASES):
        a, b = off[i], on[i]
        if (a["hit3"], a["answered"]) != (b["hit3"], b["answered"]):
            print(f"  {question}\n     off: hit={a['hit3']} answered={a['answered']} score={a['score']}"
                  f"   on: hit={b['hit3']} answered={b['answered']} score={b['score']}")
    print("\nStill failing with the lexicon on:")
    for i in answerable:
        r = on[i]
        if not (r["hit3"] and r["answered"]):
            print(f"  {r['q']}  hit={r['hit3']} answered={r['answered']} score={r['score']} top={r['top']}")
    for i in refused:
        if on[i]["answered"]:
            print(f"  SHOULD BE REFUSED: {on[i]['q']} score={on[i]['score']} top={on[i]['top']}")

    out = ROOT / "evaluation" / "dialect_eval_report.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nFull report: {out}")
    _ = CONFIDENCE_MEDIUM_THRESHOLD


if __name__ == "__main__":
    main()
