"""The assistant pipeline pieces: flows parsing/search, verification and the engine's decisions.

Model calls are replaced by fakes, so these tests check the logic around the model:
what is verified, what is shown, when a ticket is created.
"""
from unittest.mock import MagicMock

import pytest

from src.assistant import engine as engine_mod
from src.assistant.composer import Composition, parse_composition
from src.assistant.flows import FlowLibrary, parse_flowbook
from src.assistant.retrieval import Evidence, EvidencePack
from src.assistant.understanding import SubQuestion, Understanding
from src.assistant.verifier import check, numbers_in, quote_supported, word_numbers
from src.config import FLOWS_DIR

FLOWBOOK = """# دليل السيناريوهات

## قواعد يلتزم بها المساعد
لا يعطي بيانات عضو لغير صاحبها.
يحول للموظف عند الحاجة.

## فهرس الأقسام
| 1 | القبول | MEM-01 … MEM-02 | 2 |

## 1. قسم القبول والتسجيل
تقدم هذه الخدمات في المبنى الرئيسي.
المصادر: دليل الخدمات

### MEM-01   كم رسوم الانتساب؟   [منشور على الموقع]

- **العضو:** : كم رسوم الانتساب؟
- **المساعد الذكي:** : الرسوم 136 ديناراً: 75 ديناراً رسوم دراسة الطلب و61 ديناراً الاشتراك السنوي.

### MEM-02   خريج ثانوية إدارة معلوماتية   [تحويل لموظف]

- **العضو:** : أنا توجيهي إدارة معلوماتية، بنفع أنتسب؟
- **المساعد الذكي:** : الحكم يعتمد على علاماتك فسأحول حالتك.
⇢ التحويل إلى: قسم القبول والتسجيل
ما يُرسَل للموظف: سنة التخرج؛ العلامات

### MEM-03   عرض غير مؤكد   [يلزم تأكيد النقابة]

- **العضو:** : في عرض جديد؟
- **المساعد الذكي:** : سأتأكد لك.

## ملاحظات على جودة المصادر
هذا القسم لا يدخل.
"""


# --------------------------------------------------------------------------- #
@pytest.mark.unit
class TestFlowBook:
    def test_parses_rules_statuses_turns_and_handoff(self):
        book = parse_flowbook(FLOWBOOK)
        assert "لغير صاحبها" in book.rules
        dialogues = {f.code: f for f in book.flows if f.kind == "dialogue"}
        assert set(dialogues) == {"MEM-01", "MEM-02", "MEM-03"}
        assert dialogues["MEM-01"].citable and not dialogues["MEM-03"].citable
        assert dialogues["MEM-01"].turns[0] == ("member", "كم رسوم الانتساب؟")
        assert dialogues["MEM-02"].handoff_to == "قسم القبول والتسجيل"
        assert "سنة التخرج" in dialogues["MEM-02"].handoff_payload
        assert book.departments() == ["قسم القبول والتسجيل"]
        assert book.routing() == ["قسم القبول والتسجيل — الحالات: خريج ثانوية إدارة معلوماتية"]

    def test_section_text_is_reference_only_and_appendix_is_skipped(self):
        book = parse_flowbook(FLOWBOOK)
        refs = [f for f in book.flows if f.kind == "reference"]
        assert refs and all(not f.citable for f in refs)
        assert not any("لا يدخل" in f.render() for f in book.flows)

    def test_lexical_search_finds_the_right_flow(self, tmp_path):
        (tmp_path / "flows.md").write_text(FLOWBOOK, encoding="utf-8")
        lib = FlowLibrary(flows_dir=tmp_path, use_dense=False)
        top = lib.search(["رسوم الانتساب"], k=1)
        assert top[0][0].code == "MEM-01"
        assert all(f.code != "MEM-01" for f, _ in lib.search(["رسوم الانتساب"], k=3, exclude=("MEM-01",)))

    def test_real_scenarios_file_parses(self):
        files = sorted(FLOWS_DIR.glob("*.md"))
        if not files:
            pytest.skip("no flows file")
        book = parse_flowbook(files[0].read_text(encoding="utf-8"))
        dialogues = [f for f in book.flows if f.kind == "dialogue"]
        assert len(dialogues) >= 190
        assert all(f.turns for f in dialogues)
        assert book.rules


# --------------------------------------------------------------------------- #
def _pack():
    return EvidencePack(evidence=[
        Evidence(n=1, kind="official", title="شروط تسجيل الأردنيين",
                 text="رسوم دراسة الطلب 75 ديناراً والاشتراك السنوي 61 ديناراً، المجموع 136 ديناراً."),
        Evidence(n=2, kind="official", title="منفعة الحج", text="سقف التمويل 2,500 دينار تسدد على 24 شهراً."),
    ], best_relevance=0.8)


@pytest.mark.unit
class TestVerifier:
    def test_numbers_are_canonical(self):
        assert numbers_in("2,500 و ٢٥٠٠ و 21.50") == {"2500", "21.5"}

    def test_number_words_in_sources(self):
        src = ("بإكمال سن الستين سنة للمهندس و سن الخامسة والخمسين للمهندسة، إلى أن يصبح "
               "اثنين وستين سنة، الثامنة عشرة من العمر، ثلاثمائة دينار، ثلاثة آلاف")
        found = word_numbers(src)
        assert {"60", "55", "62", "18", "300", "3000"} <= found
        assert "54" not in found

    def test_number_written_in_words_is_supported(self):
        pack = EvidencePack(evidence=[Evidence(n=1, kind="official", title="نظام التقاعد",
                                               text="وذلك بإكمال سن الستين سنة، إلى أن يصبح اثنين وستين سنة")])
        comp = Composition(action="answer", answer="سن الإحالة 60 ويرتفع إلى 62 سنة [المصدر 1]",
                           claims=[{"source": 1, "quote": "وذلك بإكمال سن الستين سنة"}])
        assert check(comp, pack, "متى أتقاعد؟").ok

    def test_quote_matching(self):
        src = "رسوم دراسة الطلب 75 ديناراً والاشتراك السنوي 61 ديناراً"
        assert quote_supported("رسوم دراسة الطلب 75 ديناراً", src)
        assert not quote_supported("رسوم دراسة الطلب 57 ديناراً", src)

    def test_grounded_answer_passes(self):
        comp = Composition(action="answer", answer="الرسوم 136 ديناراً [المصدر 1]",
                           claims=[{"source": 1, "quote": "المجموع 136 ديناراً"}])
        v = check(comp, _pack(), "كم الرسوم؟")
        assert v.ok and v.cited == [1]

    def test_invented_number_fails(self):
        comp = Composition(action="answer", answer="الرسوم 150 ديناراً [المصدر 1]",
                           claims=[{"source": 1, "quote": "المجموع 136 ديناراً"}])
        v = check(comp, _pack(), "كم الرسوم؟")
        assert not v.ok and any("150" in p for p in v.problems)

    def test_number_from_an_uncited_source_fails(self):
        comp = Composition(action="answer", answer="الرسوم 136 والسقف 2500 [المصدر 1]",
                           claims=[{"source": 1, "quote": "المجموع 136 ديناراً"}])
        v = check(comp, _pack(), "")
        assert v.ok and 2 in v.cited

    def test_fake_quote_and_missing_source_fail(self):
        comp = Composition(action="answer", answer="نص [المصدر 9]",
                           claims=[{"source": 1, "quote": "الانتساب مجاني لجميع الخريجين"}])
        v = check(comp, _pack(), "")
        assert not v.ok and len(v.problems) >= 2

    def test_member_numbers_may_be_repeated(self):
        comp = Composition(action="clarify", answer="ذكرت أنك تخرجت عام 2019، هل الجامعة أردنية؟")
        assert check(comp, _pack(), "تخرجت 2019").ok

    def test_facts_without_sources_are_rejected(self):
        comp = Composition(action="answer", answer="الرسوم 136", claims=[])
        assert not check(comp, EvidencePack(), "").ok

    def test_parse_composition_normalizes(self):
        c = parse_composition({"action": "weird", "answer": " x ", "claims": [{"source": "2", "quote": "q"}, {"quote": ""}],
                               "transfer": {"department": "قسم القبول", "priority": "??"}})
        assert c.action == "answer" and c.answer == "x"
        assert c.claims == [{"source": 2, "quote": "q"}]
        assert c.transfer["priority"] == "normal" and c.transfer["request_kind"] == "استفسار"


# --------------------------------------------------------------------------- #
def _engine(monkeypatch, understanding, compositions, pack=None):
    """An engine whose model steps return the given understanding and compositions in order."""
    monkeypatch.setattr(engine_mod, "understand", lambda *a, **k: understanding)
    queue = list(compositions)
    calls = []

    def fake_compose(u, p, history, **kwargs):
        calls.append(kwargs.get("feedback"))
        return queue.pop(0) if queue else Composition(action="not_found", answer="لم أجد")

    monkeypatch.setattr(engine_mod, "compose", fake_compose)
    flows = MagicMock()
    flows.book.departments.return_value = ["قسم القبول والتسجيل"]
    flows.book.routing.return_value = ["قسم القبول والتسجيل"]
    flows.book.rules = ""
    evidence = MagicMock()
    evidence.gather.return_value = pack if pack is not None else _pack()
    cache = MagicMock()
    cache.get.return_value = None
    eng = engine_mod.AssistantEngine(evidence=evidence, flows=flows, cache=cache, review_enabled=False)
    tickets = []
    monkeypatch.setattr(eng, "_create_ticket",
                        lambda transfer, u, history, sid, user: tickets.append(transfer) or (True, 501))
    monkeypatch.setattr(eng, "_log_unanswered", lambda u, action: None)
    return eng, calls, tickets, cache


def _u(**kw):
    base = dict(message="كم رسوم الانتساب؟", standalone_question="كم رسوم الانتساب؟",
                sub_questions=[SubQuestion("كم رسوم الانتساب؟", ["رسوم الانتساب"])])
    base.update(kw)
    return Understanding(**base)


GOOD = Composition(action="answer", answer="الرسوم 136 ديناراً [المصدر 1]",
                   claims=[{"source": 1, "quote": "المجموع 136 ديناراً"}])
BAD = Composition(action="answer", answer="الرسوم 150 ديناراً [المصدر 1]",
                  claims=[{"source": 1, "quote": "المجموع 136 ديناراً"}])


@pytest.mark.unit
class TestEngine:
    def test_verified_answer_is_returned_and_cached(self, monkeypatch):
        eng, calls, _, cache = _engine(monkeypatch, _u(), [GOOD])
        res = eng.respond("كم رسوم الانتساب؟", session_id="s1")
        assert res["action"] == "answer" and "136" in res["answer"]
        assert res["verification"]["ok"] and res["verification"]["rounds"] == 1
        assert res["sources"]
        cache.put.assert_called_once()

    def test_cache_hit_skips_the_model_and_follow_ups_bypass_it(self, monkeypatch):
        eng, calls, _, cache = _engine(monkeypatch, _u(), [GOOD])
        cache.get.return_value = {"answer": "الرسوم 136 ديناراً [المصدر 1]", "sources": []}
        monkeypatch.setattr(engine_mod, "understand", MagicMock(side_effect=AssertionError("model called")))
        res = eng.respond("كم  رسوم الانتساب؟")
        assert res["cache_hit"] and "136" in res["answer"]

        cache.reset_mock()
        monkeypatch.setattr(engine_mod, "understand", lambda *a, **k: _u())
        eng.respond("كم رسوم الانتساب؟", history=[{"role": "user", "content": "مرحبا"}])
        cache.get.assert_not_called()
        cache.put.assert_not_called()

    def test_wrong_number_is_repaired(self, monkeypatch):
        eng, calls, _, _ = _engine(monkeypatch, _u(), [BAD, GOOD])
        res = eng.respond("كم رسوم الانتساب؟")
        assert "136" in res["answer"] and "150" not in res["answer"]
        assert res["verification"]["rounds"] == 2
        assert calls[1] and any("150" in p for p in calls[1])   # the problem is fed back to the model

    def test_unverifiable_reply_is_never_shown(self, monkeypatch):
        eng, _, tickets, cache = _engine(monkeypatch, _u(department="قسم القبول والتسجيل"), [BAD, BAD, BAD])
        res = eng.respond("كم رسوم الانتساب؟", session_id="s2")
        assert "150" not in res["answer"]
        assert res["action"] == "offer_transfer" and res["can_escalate"]
        assert not tickets                      # offered, not created
        cache.put.assert_not_called()

    def test_ticket_only_after_consent(self, monkeypatch):
        offer = Composition(action="offer_transfer", answer="هل تريد أن أحول سؤالك؟",
                            transfer={"department": "قسم القبول والتسجيل", "summary": "ثانوية إدارة معلوماتية",
                                      "priority": "normal", "request_kind": "استفسار"})
        eng, _, tickets, _ = _engine(monkeypatch, _u(), [offer])
        first = eng.respond("أنا توجيهي إدارة معلوماتية، بنفع أنتسب؟", session_id="s3")
        assert first["action"] == "offer_transfer" and not tickets

        monkeypatch.setattr(engine_mod, "understand", lambda *a, **k: _u(
            message="نعم", intent="transfer_reply", transfer_reply="accept"))
        second = eng.respond("نعم", session_id="s3")
        assert second["action"] == "transfer_now" and second["ticket_id"] == 501 and second["escalated"]
        assert tickets[0]["department"] == "قسم القبول والتسجيل"
        assert tickets[0]["summary"] == "ثانوية إدارة معلوماتية"

    def test_affirmative_reply_preserves_original_inquiry_and_no_double_hash(self, monkeypatch):
        offer = Composition(action="offer_transfer", answer="هل تريد أن أحول سؤالك إلى الاستعلامات العامة؟",
                            transfer={"department": "الاستعلامات العامة", "summary": "كم عدد الموظفين عندكم بالنقابة",
                                      "priority": "normal", "request_kind": "استفسار"})
        eng, _, tickets, _ = _engine(monkeypatch, _u(), [offer])
        first = eng.respond("كم عدد الموظفين عندكم بالنقابة", session_id="s_emp")
        assert first["action"] == "offer_transfer" and not tickets

        # User replies with colloquial affirmation "ياريت"
        monkeypatch.setattr(engine_mod, "understand", lambda *a, **k: _u(
            message="ياريت", intent="transfer_reply", transfer_reply="accept",
            case_summary="العضو يوافق على التحويل إلى الاستعلامات العامة"))
        second = eng.respond("ياريت", session_id="s_emp")
        assert second["action"] == "transfer_now" and second["escalated"]
        # Summary must NOT be overwritten by "العضو يوافق على التحويل"
        assert tickets[0]["summary"] == "كم عدد الموظفين عندكم بالنقابة"
        # Must have clean single hash #501, not ##501
        assert "#501" in second["answer"]
        assert "##501" not in second["answer"]

    def test_ticket_stores_only_relevant_context(self, monkeypatch):
        from src.services import backend_client
        from src.cache_db import ticket_registry as registry_mod

        sent = []

        class FakeClient:
            def create_internal_ticket(self, **kw):
                sent.append(kw)
                return {"success": True, "ticket_id": "1080"}

        monkeypatch.setattr(backend_client, "BackendTicketingClient", FakeClient)
        monkeypatch.setattr(registry_mod.ticket_registry, "find_open", lambda *a: None)

        eng = engine_mod.AssistantEngine(evidence=MagicMock(), flows=MagicMock(), cache=MagicMock())
        history = [
            {"role": "user", "content": "مرحبا"},
            {"role": "assistant", "content": "أهلاً بك. كيف أقدر أساعدك؟"},
            {"role": "user", "content": "متى يفتح المركز الصحي؟"},
            {"role": "assistant", "content": "يفتح المركز الصحي في الشميساني من 8 صباحاً حتى 3 عصراً."},
            {"role": "user", "content": "كم عدد الموظفين عندكم بالنقابة"},
            {"role": "assistant", "content": "لم أجد في مصادر النقابة عدد الموظفين العاملين فيها... هل تريد أن أحول سؤالك إلى الاستعلامات العامة؟"},
        ]
        transfer = {
            "department": "الاستعلامات العامة",
            "summary": "كم عدد الموظفين عندكم بالنقابة",
            "question": "كم عدد الموظفين عندكم بالنقابة",
            "priority": "normal",
            "request_kind": "استفسار",
        }
        u = _u(message="ياريت، ورقمي 0791234567")
        ok, t_id = eng._create_ticket(transfer, u, history, session_id="s_rel", user={"name": "مهندس"})
        assert ok and t_id == "1080"
        ticket_content = sent[0]["content"]

        # Irrelevant past smalltalk and previous questions must NOT be in the ticket
        assert "مرحبا" not in ticket_content
        assert "متى يفتح المركز الصحي" not in ticket_content
        assert "الشميساني من 8 صباحاً" not in ticket_content

        # Relevant question and member confirmation with details MUST be present
        assert "كم عدد الموظفين عندكم بالنقابة" in ticket_content
        assert "0791234567" in ticket_content
        assert sent[0]["user_phone"] == "0791234567"
        assert "قيمة افتراضية" not in ticket_content

    def test_interactive_quick_reply_payloads(self, monkeypatch):
        from src.assistant.understanding import understand

        # Deterministic button payloads
        u_yes = understand("CONFIRM_ESCALATION_YES")
        assert u_yes.intent == "transfer_reply" and u_yes.transfer_reply == "accept"

        u_no = understand("CONFIRM_ESCALATION_NO")
        assert u_no.intent == "transfer_reply" and u_no.transfer_reply == "decline"

        u_ar = understand("نعم، حوّل طلبي")
        assert u_ar.intent == "transfer_reply" and u_ar.transfer_reply == "accept"

        offer = Composition(action="offer_transfer", answer="هل تريد تحويل طلبك؟",
                            transfer={"department": "الاستعلامات العامة", "summary": "استفسار"})
        eng, _, tickets, _ = _engine(monkeypatch, _u(), [offer])
        first = eng.respond("سؤال غير مجاب عنه", session_id="s_btn")
        assert first["action"] == "offer_transfer"
        assert first["quick_replies"] is not None
        assert any(b["id"] == "CONFIRM_ESCALATION_YES" for b in first["quick_replies"])

        monkeypatch.setattr(engine_mod, "understand", lambda *a, **k: u_yes)
        second = eng.respond("CONFIRM_ESCALATION_YES", session_id="s_btn")
        assert second["action"] == "transfer_now"
        assert second["escalated"]
        assert second["ticket_id"] == 501

    def test_details_given_for_an_offer_reach_the_ticket(self, monkeypatch):
        offer = Composition(action="offer_transfer", answer="سأحوّلها للدائرة المالية. ما تاريخ العمليتين؟",
                            transfer={"department": "قسم القبول والتسجيل", "summary": "خصم مزدوج",
                                      "priority": "high", "request_kind": "شكوى"})
        eng, _, tickets, _ = _engine(monkeypatch, _u(), [offer])
        eng.respond("انخصم المبلغ مرتين", session_id="s5")
        monkeypatch.setattr(engine_mod, "understand", lambda *a, **k: _u(
            message="5 تشرين الأول، البطاقة آخرها 4417", intent="transfer_reply", transfer_reply="accept",
            case_summary="خصم مزدوج بتاريخ 5 تشرين الأول، البطاقة تنتهي بـ 4417"))
        res = eng.respond("5 تشرين الأول، البطاقة آخرها 4417", session_id="s5")
        assert res["action"] == "transfer_now" and "4417" in tickets[0]["summary"]
        assert tickets[0]["priority"] == "high"

    def test_follow_up_ticket_links_to_the_first(self, monkeypatch):
        from src.cache_db import ticket_registry as registry_mod
        from src.services import backend_client

        sent = []

        class FakeClient:
            def create_internal_ticket(self, **kw):
                sent.append(kw)
                return {"success": True, "ticket_id": f"T{len(sent)}"}

        monkeypatch.setattr(backend_client, "BackendTicketingClient", FakeClient)
        monkeypatch.setattr(registry_mod.ticket_registry, "find_open", lambda *a: None)
        eng = engine_mod.AssistantEngine(evidence=MagicMock(), flows=MagicMock(), cache=MagicMock())
        transfer = {"department": "الموافقات الطبية", "summary": "حالة طارئة", "priority": "immediate"}
        assert eng._create_ticket(transfer, _u(), [], "s6", None) == (True, "T1")
        details = {**transfer, "summary": "مستشفى الأمل، 0770000000"}
        assert eng._create_ticket(details, _u(message="مستشفى الأمل"), [], "s6", None) == (True, "T2")
        assert "#T1" in sent[1]["title"] and "#T1" in sent[1]["content"] and "مستشفى الأمل" in sent[1]["content"]
        assert "#T" not in sent[0]["title"]

    def test_declined_offer_creates_nothing(self, monkeypatch):
        offer = Composition(action="offer_transfer", answer="هل تريد أن أحول سؤالك؟",
                            transfer={"department": "قسم القبول والتسجيل", "summary": "s"})
        eng, _, tickets, _ = _engine(monkeypatch, _u(), [offer, Composition(action="smalltalk", answer="تمام")])
        eng.respond("سؤال", session_id="s4")
        monkeypatch.setattr(engine_mod, "understand", lambda *a, **k: _u(
            message="لا شكراً", intent="transfer_reply", transfer_reply="decline"))
        eng.respond("لا شكراً", session_id="s4")
        assert not tickets and eng._take_offer("s4") is None

    def test_urgent_case_is_transferred_immediately(self, monkeypatch):
        now = Composition(action="transfer_now", answer="سأحول حالتك فوراً.",
                          transfer={"department": "صندوق التأمين الصحي", "summary": "حالة طارئة",
                                    "priority": "immediate"})
        eng, _, tickets, _ = _engine(monkeypatch, _u(intent="case", urgency="immediate"), [now])
        res = eng.respond("أبي بالمستشفى والتأمين رافض")
        assert res["escalated"] and res["ticket_id"] == 501 and "#501" in res["answer"]
        assert tickets[0]["priority"] == "immediate"

    def test_model_unavailable_gives_an_error_not_a_guess(self, monkeypatch):
        eng, _, _, _ = _engine(monkeypatch, _u(), [Composition(error="LLM is not configured")])
        res = eng.respond("كم رسوم الانتساب؟")
        assert res["action"] == "error" and "136" not in res["answer"]

    def test_stream_replays_the_verified_reply(self, monkeypatch):
        eng, _, _, _ = _engine(monkeypatch, _u(), [GOOD])
        events = list(eng.respond_stream("كم رسوم الانتساب؟"))
        assert events[0]["type"] == "meta" and events[-1]["type"] == "done"
        assert "".join(e["token"] for e in events if e["type"] == "token") == events[-1]["answer"]

    def test_followup_phone_number_updates_existing_ticket(self, monkeypatch):
        import time
        eng, _, tickets, _ = _engine(monkeypatch, _u(), [GOOD])
        eng._last_ticket["sess_test_1"] = (time.time(), 1073, "دائرة الشؤون النقابية")

        res = eng.respond("رقمي 0785115632", session_id="sess_test_1")
        assert res["ticket_id"] == 1073
        assert "0785115632" in res["answer"]
        assert "1073" in res["answer"]
        assert len(tickets) == 0  # No new duplicate ticket created!

    def test_composer_transfer_auto_recovery(self):
        from src.assistant.composer import parse_composition
        data = {
            "action": "answer",
            "answer": "أرسلت للدعم الفني بخصوص المشكلة وسيتواصل معك الموظف قريباً.",
            "transfer": None,
        }
        comp = parse_composition(data)
        assert comp.action == "offer_transfer"
        assert comp.transfer is not None
        assert comp.transfer["department"] == "الدعم الفني للخدمات الإلكترونية"

    def test_details_with_phone_creates_new_ticket_even_if_old_ticket_existed(self, monkeypatch):
        import time
        offer = Composition(action="offer_transfer", answer="هل توافق على التحويل؟ يرجى تزويدي بالاسم والهاتف",
                            transfer={"department": "إدارة الشؤون النقابية", "summary": "نزاع رواتب مكتب"})
        eng, _, tickets, _ = _engine(monkeypatch, _u(), [offer])
        # Simulate an older ticket existing in session
        eng._last_ticket["sess_office_dispute"] = (time.time() - 400, 1060, "الاستعلامات العامة")
        # First turn: bot offers transfer
        eng.respond("أنا بشتغل بمكتب والراتب 250", session_id="sess_office_dispute")
        # Second turn: member provides details with phone
        reply_u = _u(
            message="مكتب 206532 رقم عضويتي 121215 اتخرجت السنة الماضية شهر 3 تلفوني 0788445632",
            intent="case",
            case_summary="مهندس بمكتب 206532 يتقاضى 250 دينار",
        )
        monkeypatch.setattr(engine_mod, "understand", lambda *a, **k: reply_u)
        res = eng.respond("مكتب 206532 رقم عضويتي 121215 اتخرجت السنة الماضية شهر 3 تلفوني 0788445632", session_id="sess_office_dispute")
        assert res["action"] == "transfer_now"
        assert res["escalated"] is True
        assert res["ticket_id"] == 501  # new ticket created!
        assert len(tickets) == 1
        assert "0788445632" in tickets[0]["summary"]

    def test_explicit_ticket_request_creates_ticket_immediately(self, monkeypatch):
        ticket_u = _u(
            message="عندي مشكلة في التأمين الصحي وبدي افتح تذكرة",
            intent="transfer_request",
            department="صندوق التأمين الصحي",
            case_summary="مشكلة في التأمين الصحي",
        )
        eng, _, tickets, _ = _engine(monkeypatch, ticket_u, [])
        res = eng.respond("عندي مشكلة في التأمين الصحي وبدي افتح تذكرة", session_id="sess_direct_ticket")
        assert res["action"] == "transfer_now"
        assert res["escalated"] is True
        assert res["ticket_id"] == 501
        assert len(tickets) == 1
        assert tickets[0]["department"] == "صندوق التأمين الصحي"

    def test_quick_replies_suppressed_when_asking_details(self, monkeypatch):
        offer = Composition(
            action="offer_transfer",
            answer="هل توافق على التحويل؟ وإن وافقت يرجى تزويدي بما يلي:\n• اسم المكتب\n• رقم العضوية",
            transfer={"department": "إدارة الشؤون النقابية", "summary": "نزاع راتب"},
        )
        eng, _, _, _ = _engine(monkeypatch, _u(), [offer])
        res = eng.respond("عندي نزاع على الراتب", session_id="s_detail")
        assert res["action"] == "offer_transfer"
        assert "quick_replies" not in res or res["quick_replies"] is None

    def test_bare_affirmation_when_details_demanded_asks_for_details(self, monkeypatch):
        offer = Composition(
            action="offer_transfer",
            answer="هل توافق على التحويل؟ وإن وافقت يرجى تزويدي بما يلي:\n• اسم المكتب\n• رقم العضوية",
            transfer={"department": "إدارة الشؤون النقابية", "summary": "نزاع راتب"},
        )
        eng, _, tickets, _ = _engine(monkeypatch, _u(), [offer])
        eng.respond("عندي نزاع على الراتب", session_id="s_detail_2")

        # Member sends bare affirmation without supplying details
        yes_u = _u(message="نعم، حوّل طلبي", intent="transfer_reply", transfer_reply="accept")
        monkeypatch.setattr(engine_mod, "understand", lambda *a, **k: yes_u)
        res = eng.respond("نعم، حوّل طلبي", session_id="s_detail_2")
        assert res["action"] == "offer_transfer"
        assert len(tickets) == 0  # No empty ticket created!
        assert "يرجى تزويدي بالتفاصيل" in res["answer"]

    def test_decline_returns_arabic_message_with_arabic_context(self, monkeypatch):
        offer = Composition(action="offer_transfer", answer="هل تريد تحويل طلبك؟",
                            transfer={"department": "الاستعلامات العامة", "summary": "استفسار"})
        eng, _, _, _ = _engine(monkeypatch, _u(), [offer])
        eng.respond("سؤال عن النقابة", session_id="s_dec")

        dec_u = _u(message="CONFIRM_ESCALATION_NO", intent="transfer_reply", transfer_reply="decline")
        monkeypatch.setattr(engine_mod, "understand", lambda *a, **k: dec_u)
        res = eng.respond("CONFIRM_ESCALATION_NO", session_id="s_dec", history=[{"role": "user", "content": "سؤال عن النقابة"}])
        assert res["action"] == "smalltalk"
        assert "حسناً، لن أقوم بتحويل الطلب" in res["answer"]
        assert "Alright" not in res["answer"]

    def test_sentence_id_citations_verify_and_catch_hallucinated_numbers(self):
        from src.assistant.composer import render_sources
        pack = _pack()
        rendered = render_sources(pack)
        assert "[S1-1]" in rendered
        good_comp = parse_composition({
            "action": "answer",
            "answer": "الرسوم 136 ديناراً [المصدر 1].",
            "citations": ["S1-1"],
        })
        assert check(good_comp, pack, "كم رسوم الانتساب؟").ok
        bad_comp = parse_composition({
            "action": "answer",
            "answer": "الرسوم 999 ديناراً [المصدر 1].",
            "citations": ["S1-1"],
        })
        assert not check(bad_comp, pack, "كم رسوم الانتساب؟").ok

    def test_complaint_followup_finds_open_ticket_and_adds_note(self, monkeypatch):
        from src.cache_db import ticket_registry as registry_mod
        from src.services import backend_client

        notes_sent = []
        monkeypatch.setattr(
            registry_mod.ticket_registry,
            "find_by_user_or_ref",
            lambda **kw: [{"id": 1004, "reference_id": "1004", "status": "open", "created_at": "2026-11-24 10:00:00"}],
        )
        monkeypatch.setattr(
            backend_client.BackendTicketingClient,
            "add_ticket_note",
            lambda self, tid, note: notes_sent.append((tid, note)) or True,
        )
        eng, _, _, _ = _engine(monkeypatch, _u(), [GOOD])
        res = eng.respond("قدمت شكوى ولحد الان ما حد رد علي", session_id="s_followup")
        assert res["ticket_id"] == "1004"
        assert res["escalated"] is True
        assert "1004" in res["answer"]
        assert len(notes_sent) == 1

    def test_complaint_followup_without_ticket_asks_for_ref(self, monkeypatch):
        from src.cache_db import ticket_registry as registry_mod
        from src.cache_db.session_manager import get_session_manager
        get_session_manager().clear("s_followup_none")
        monkeypatch.setattr(registry_mod.ticket_registry, "find_by_user_or_ref", lambda **kw: [])
        eng, _, _, _ = _engine(monkeypatch, _u(), [GOOD])
        res = eng.respond("قدمت شكوى ولحد الان ما حد رد علي", session_id="s_followup_none")
        assert res["action"] == "offer_transfer"
        assert res["can_escalate"] is True
        assert "الرقم المرجعي" in res["answer"]

    def test_bare_yes_after_kb_followup_question_does_not_escalate(self, monkeypatch):
        from src.assistant import understanding as u_mod

        kb_history = [
            {"role": "user", "content": "كيف بنتسب للنقابة؟"},
            {
                "role": "assistant",
                "content": "• يُعرض الطلب على مجلس الشعبة.\n\nهل تريد أن أبيّن لك الوثائق المطلوبة والرسوم لخريجي الجامعات الأردنية؟",
            },
        ]
        # Even without LLM configured, "نعم" without an escalation offer must NOT short-circuit to transfer_reply
        import src.llm as llm_mod
        monkeypatch.setattr(llm_mod, "get_llm", lambda: type("L", (), {"configured": False})())
        u_no_llm = u_mod.understand("نعم", history=kb_history)
        assert u_no_llm.intent != "transfer_reply"
        assert u_no_llm.transfer_reply == "none"

        # Even if understand() ever returned transfer_reply without a pending offer, engine must not escalate
        bad_u = _u(message="نعم", intent="transfer_reply", transfer_reply="accept",
                   standalone_question="ما هي الوثائق المطلوبة والرسوم لخريجي الجامعات الأردنية؟")
        eng, _, tickets, _ = _engine(monkeypatch, bad_u, [GOOD])
        res = eng.respond("نعم", session_id="s_kb_yes", history=kb_history)
        assert res["action"] == "answer"
        assert res["escalated"] is False
        assert len(tickets) == 0
        assert "تحويل طلبك" not in res["answer"]

    def test_format_history_preserves_trailing_followup_question(self):
        from src.assistant.understanding import format_history

        long_body = "الوثائق المطلوبة: " + ("تفاصيل كثيرة جدا. " * 60)
        closing_q = "هل تريد أن أبسّط لك هذه القائمة على شكل نقاط مختصرة (Checklist)؟"
        formatted = format_history([{"role": "assistant", "content": long_body + closing_q}], chars=400)
        assert "Checklist" in formatted
        assert "هل تريد أن أبسّط" in formatted

    def test_informational_mention_of_tech_support_does_not_auto_escalate(self):
        from src.assistant.composer import parse_composition
        data = {
            "action": "answer",
            "answer": "يمكنك التواصل مع الدعم الفني للخدمات الإلكترونية عبر تطبيق JEA أو الرقم 065000900.",
            "transfer": None,
        }
        comp = parse_composition(data)
        assert comp.action == "answer"
        assert comp.transfer is None

    def test_contact_followup_question_does_not_escalate(self, monkeypatch):
        eng, _, tickets, _ = _engine(monkeypatch, _u(
            message="ورقم التلفون والإيميل؟",
            intent="question",
            standalone_question="ما هو رقم هاتف نقابة المهندسين وبريدها الإلكتروني؟",
        ), [GOOD])
        history = [
            {"role": "user", "content": "شو حساباتكم الرسمية؟"},
            {"role": "assistant", "content": "حسابات النقابة الرسمية...\n\nهل تريد رقم هاتف النقابة وبريدها الإلكتروني أيضاً؟"},
        ]
        res = eng.respond("ورقم التلفون والإيميل؟", session_id="s_contact_q", history=history)
        assert res["action"] == "answer"
        assert res["escalated"] is False
        assert len(tickets) == 0

    def test_route_maps_new_kb_domain_keywords(self, monkeypatch):
        eng, _, _, _ = _engine(monkeypatch, _u(), [GOOD])
        monkeypatch.setattr(eng, "_departments", lambda: [
            "الاستعلامات العامة",
            "صندوق التأمين الصحي",
            "صندوق التقاعد",
            "إدارة الشؤون النقابية",
        ])
        assert eng._route("تأمين رعاية") == "صندوق التأمين الصحي"
        assert eng._route("قسم القبول والتسجيل") == "إدارة الشؤون النقابية"
        assert eng._route("الشرائح التقاعدية") == "صندوق التقاعد"

    def test_service_request_without_transfer_words_does_not_escalate(self, monkeypatch):
        # Even if understand() misclassifies "بدي شهادة تصنيف" as transfer_request, engine must NOT open a ticket
        misclassified_u = _u(
            message="عندي مكتب هندسي وبدي شهادة تصنيف.",
            intent="transfer_request",
            department="صندوق التأمين الصحي",
        )
        eng, _, tickets, _ = _engine(monkeypatch, misclassified_u, [GOOD])
        res = eng.respond("عندي مكتب هندسي وبدي شهادة تصنيف.", session_id="s_office_cert")
        assert res["action"] == "answer"
        assert res["escalated"] is False
        assert len(tickets) == 0

    def test_unconfirmed_composer_transfer_now_downgrades_to_offer(self, monkeypatch):
        unconfirmed = Composition(
            action="transfer_now",
            answer="سأحول طلبك إلى هيئة المكاتب.",
            transfer={"department": "هيئة المكاتب والشركات الهندسية", "summary": "طلب تصنيف مكتب", "priority": "normal"},
        )
        eng, _, tickets, _ = _engine(monkeypatch, _u(intent="case", urgency="normal"), [unconfirmed])
        res = eng.respond("عندي مكتب هندسي وبدي شهادة تصنيف.", session_id="s_downgrade")
        assert res["action"] == "offer_transfer"
        assert res["escalated"] is False
        assert len(tickets) == 0

    def test_insurance_application_delay_does_not_trigger_ticket_lookup(self, monkeypatch):
        # CMP-03: "قدمت طلب تأمين لأهلي من شهر وما حدا رد علي" should NOT return "لم أتمكن من العثور على شكوى مفتوحة"
        eng, _, _, _ = _engine(monkeypatch, _u(
            message="قدمت طلب تأمين لأهلي من شهر وما حدا رد علي",
            intent="case",
            department="صندوق التأمين الصحي",
        ), [GOOD])
        res = eng.respond("قدمت طلب تأمين لأهلي من شهر وما حدا رد علي", session_id="s_cmp03")
        assert "شكوى مفتوحة" not in res["answer"]

    def test_solidarity_balance_guides_to_app18_service(self):
        # APP-18: Solidarity fund balance query without login must direct to historical solidarity payments service
        from src.services.jea_user_query_service import get_user_query_service
        svc = get_user_query_service()
        out = svc.handle_personal_inquiry(
            query="كم رصيدي في صندوق التكافل؟",
            user_context=None,
            history=None,
            lang="ar",
            intent="financial",
        )
        assert out is not None
        assert "كشف المبالغ المسددة تاريخياً لصندوق التكافل" in out["answer"]

    def test_directory_matches_conjunction_variants_in_specialty(self):
        # HLT-32: "صدرية و حساسية - أطفال" vs "صدرية وحساسية – أطفال"
        from src.assistant.directory import _matches
        assert _matches("صدرية و حساسية - أطفال", "صدرية وحساسية – أطفال")
        assert _matches("أطفال صدرية وحساسية", "صدرية وحساسية – أطفال")

    def test_pick_onnx_provider_uses_cuda_when_available(self, monkeypatch):
        import types
        from src.core.devices import pick_onnx_provider
        fake_ort = types.SimpleNamespace(get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
        monkeypatch.setitem(__import__("sys").modules, "onnxruntime", fake_ort)
        assert pick_onnx_provider("cuda") == "CUDAExecutionProvider"
        assert pick_onnx_provider("cpu") == "CPUExecutionProvider"

    def test_verifier_allows_other_numbers_in_cited_source_and_inline_citations(self):
        from src.assistant.retrieval import Evidence, EvidencePack
        from src.assistant.verifier import check
        pack = EvidencePack(evidence=[
            Evidence(n=1, kind="official", title="التأمين الصحي", section="أمان",
                     text="الدرجة الخاصة: 457 دينار.\nالدرجة الأولى: 342 دينار.", source_id="s1")
        ])
        # Cites only S1-1 but uses 342 from S1-2 in the same cited source 1
        c1 = Composition(action="answer", answer="الدرجة الأولى 342 دينار [المصدر 1].", citations=["S1-1"])
        assert check(c1, pack, "كم قسط الدرجة الأولى؟").ok
        # Uses inline [المصدر 1] without structured citations/claims
        c2 = Composition(action="answer", answer="الدرجة الخاصة 457 دينار [المصدر 1].", citations=[])
        assert check(c2, pack, "كم قسط الدرجة الخاصة؟").ok

    def test_app20_resident_disbursement_not_routed_to_pension_statement(self):
        from src.services.jea_user_query_service import get_user_query_service
        svc = get_user_query_service()
        assert svc.handle_personal_inquiry(
            query="بدي أطلب صرفية مقيم، وكم آخر مبلغ انحوّل؟",
            user_context=None, history=None, lang="ar", intent="pension_statement"
        ) is None


# ---------------------------------------------------------------------------
# flows.py – staff summary table isolation
# ---------------------------------------------------------------------------
_FLOWBOOK_CMP = """\
## 1. الشكاوى والمقترحات

### CMP-01   شكوى طويلة   [تحويل لموظف]

- **العضو:** لدي شكوى.
- **المساعد الذكي:** سأسجل شكواك.
- **العضو:** تعويض من التقاعد.
- **المساعد الذكي:** سجلتها برقم CMP-2026-0001.
⇢ التحويل إلى: صندوق التقاعد
ما يُرسَل للموظف: شكوى CMP-2026-0001
الملخص الذي يصل إلى الموظف (مثال):

| الجهة المعنية | صندوق التقاعد |
| :--- | :--- |
| المشكلة في سطر | تأخر صرف تعويض |
| الأولوية | عالية |

### CMP-02   مقترح   [منشور على الموقع]

- **العضو:** اقتراح لتحسين الخدمة.
- **المساعد الذكي:** شكراً، سجلت اقتراحك.
"""


def test_parser_strips_staff_summary_tables():
    """parse_flowbook must NOT include employee-only summary tables in dialogue turns."""
    book = parse_flowbook(_FLOWBOOK_CMP)
    cmp01 = next(f for f in book.flows if f.code == "CMP-01")
    all_text = " ".join(t for _, t in cmp01.turns)
    # Staff summary content must be absent
    assert "الملخص الذي يصل إلى الموظف" not in all_text
    assert "| :--- | :--- |" not in all_text
    assert "الأولوية" not in all_text
    # The actual dialogue turns must be present
    assert len(cmp01.turns) == 4
    assert cmp01.handoff_to == "صندوق التقاعد"
    # CMP-02 must be parsed separately and not contaminated
    cmp02 = next(f for f in book.flows if f.code == "CMP-02")
    assert len(cmp02.turns) == 2


def test_verifier_rejects_wrong_fund_substitution():
    pack = EvidencePack(evidence=[
        Evidence(n=1, kind="official", title="صناديق النقابة",
                 text="يمكن للعضو الاشتراك في صندوق التكافل الاجتماعي لتوفير المساعدات المالية."),
    ])
    wrong_comp = parse_composition({
        "action": "answer",
        "answer": "نعم، يمكن للعضو الاشتراك في صندوق التكافل الاجتماعي. [المصدر S1-1]",
        "citations": ["S1-1"],
    })
    v = check(wrong_comp, pack, "كيف اشترك بصندوق التقاعد؟")
    assert not v.ok
    assert any("صندوق التقاعد" in p for p in v.problems)


def test_turn1_financial_ticket_chip_fast_path_and_find_open_resilience(monkeypatch):
    import src.llm as llm_mod
    from src.assistant import understanding as u_mod
    from src.cache_db import ticket_registry as tr_mod

    monkeypatch.setattr(llm_mod, "get_llm", lambda: (_ for _ in ()).throw(AssertionError("LLM must not be called")))
    u1 = u_mod.understand("فتح تذكرة دعم مشكلة مالية")
    u2 = u_mod.understand("فتح تذكرة دعم (مشكلة مالية)")
    for u in (u1, u2):
        assert u.intent == "transfer_request"
        assert u.department == "الدائرة المالية"

    # Even if understand() is real and ticket_registry.find_open throws, engine still creates ticket
    eng, _, tickets, _ = _engine(monkeypatch, u1, [])
    monkeypatch.setattr(engine_mod, "understand", u_mod.understand)
    monkeypatch.setattr(tr_mod.ticket_registry, "find_open", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("sqlite locked")))
    res = eng.respond("فتح تذكرة دعم (مشكلة مالية)", session_id="sess_fin_chip")
    assert res["action"] == "transfer_now"
    assert res["escalated"] is True
    assert len(tickets) == 1
    assert tickets[0]["department"] == "الدائرة المالية"


def test_domain_query_expansions_for_offices_pension_and_family_insurance():
    from src.assistant.retrieval import (
        expand_health_insurance_queries,
        expand_office_registration_queries,
        expand_pension_queries,
    )

    for phrasing in (
        "ما هي شروط تسجيل المكاتب الهندسية؟",
        "بدي افتح مكتب هندسي شو المطلوب؟",
        "كيف ارخص مكتب استشاري؟",
    ):
        exp = expand_office_registration_queries(phrasing)
        assert exp and any("سجل المكاتب" in q for q in exp)

    pension_exp = expand_pension_queries("ما هي شرائح صندوق التقاعد؟")
    assert any("150" in q and "1000" in q for q in pension_exp)

    health_exp = expand_health_insurance_queries("ما الوثائق المطلوبة لإضافة أفراد العائلة إلى التأمين الصحي؟")
    assert any("دفتر عائلة" in q for q in health_exp)


def test_crawler_extract_markdown_preserves_timeline_years():
    from bs4 import BeautifulSoup
    import sys
    from pathlib import Path
    tools_dir = str(Path(__file__).resolve().parents[2] / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from crawl_jea_website import extract_markdown

    html = """
    <div id="MainContent_DivContent">
      <h3>التأسيس والمسيرة التاريخية</h3>
      <div class="about-timeline-item">
        <div class="about-year">1948</div>
        <p class="about-timeline-text">تأسست نقابة المهندسين الأردنيين كجمعية للمهندسين</p>
      </div>
      <div class="about-timeline-item">
        <div class="about-year">1958</div>
        <p class="about-timeline-text">انعقدت أول هيئة عامة لنقابة أصحاب المهن الهندسية</p>
      </div>
    </div>
    """
    soup = BeautifulSoup(html, "lxml")
    md = extract_markdown(soup.find(id="MainContent_DivContent"))
    assert "1948" in md
    assert "1958" in md
    assert "تأسست نقابة المهندسين الأردنيين" in md


def test_health_expansion_does_not_hijack_pension_solidarity_or_loans():
    from src.assistant.retrieval import (
        expand_health_insurance_queries,
        expand_pension_queries,
        expand_solidarity_queries,
    )

    assert expand_health_insurance_queries("كيف اشترك بصندوق التقاعد؟") == []
    assert expand_health_insurance_queries("ما هو صندوق التكافل الاجتماعي وما شروط الاشتراكات؟") == []
    assert expand_health_insurance_queries("عمري 32، كم قسط تمويل مواد البناء؟") == []
    assert expand_health_insurance_queries("كم رسم الاشتراك السنوي في النقابة؟") == []

    # True health queries still expand as expected
    assert expand_health_insurance_queries("عمري 32، كم قسط أمان الدرجة الأولى؟")
    assert expand_health_insurance_queries("كم سعر الاشتراك في التأمين الصحي؟")

    assert expand_pension_queries("كيف اشترك بصندوق التقاعد؟")
    assert expand_solidarity_queries("ما هو صندوق التكافل؟")


def test_verifier_accepts_inline_s_citation_and_guides_citations_not_claims():
    pack = EvidencePack(evidence=[
        Evidence(n=1, kind="official", title="صندوق التكافل",
                 text="يهدف صندوق التكافل الاجتماعي إلى توفير تعويض تكافلي للأعضاء المشتركين."),
    ])
    inline_s = parse_composition({"action": "answer", "answer": "يوفر الصندوق تعويضاً تكافلياً [S1-1]."})
    assert check(inline_s, pack, "ما هو صندوق التكافل؟").ok

    missing_cites = parse_composition({"action": "answer", "answer": "يوفر الصندوق تعويضاً تكافلياً."})
    v = check(missing_cites, pack, "ما هو صندوق التكافل؟")
    assert not v.ok
    assert any("citations" in p for p in v.problems)


def test_compose_retries_empty_answer_and_engine_avoids_strip_on_empty(monkeypatch):
    import src.llm as llm_mod
    from src.assistant.composer import compose

    calls = []

    class FakeLLM:
        def chat_json(self, messages, **kwargs):
            calls.append(kwargs.get("temperature"))
            if len(calls) == 1:
                return {"action": "answer", "answer": "", "citations": []}
            return {"action": "answer", "answer": "العضو مشترك حكماً [المصدر 1].", "citations": ["S1-1"]}

    monkeypatch.setattr(llm_mod, "get_llm", lambda: FakeLLM())
    u = _u(message="كيف يمكنني الاشتراك في صندوق التقاعد؟")
    pack = EvidencePack(evidence=[Evidence(n=1, kind="official", title="التقاعد", text="العضو مشترك حكماً.")])
    comp = compose(u, pack, [], rules="", departments=[])
    assert comp.answer == "العضو مشترك حكماً [المصدر 1]."
    assert calls == [None, 0.2]

    # When round-1 reply is empty, round-2 repair must NOT force strip=True ("use not_found")
    strip_flags = []
    empty_comp = Composition(action="answer", answer="", raw={"action": "answer", "answer": ""})
    good_comp = Composition(action="answer", answer="العضو مشترك حكماً [المصدر 1].", citations=["S1-1"])

    def fake_compose(u_, pack_, history_, **kw):
        strip_flags.append(kw.get("strip"))
        return empty_comp if len(strip_flags) == 1 else good_comp

    eng, _, _, _ = _engine(monkeypatch, u, [])
    monkeypatch.setattr(engine_mod, "compose", fake_compose)
    comp2, verdict2, rounds = eng._compose_verified(u, pack, [], "", "كيف يمكنني الاشتراك في صندوق التقاعد؟")
    assert verdict2.ok
    assert rounds == 2
    assert strip_flags == [None, False]


def test_verifier_allows_section_header_numbers_and_guides_citations_on_uncited_number():
    pack = EvidencePack(evidence=[
        Evidence(n=1, kind="official", title="نظام التقاعد 2023",
                 section="المادة (14): القسط التقاعدي الشهري",
                 text="تُحدد الشريحة الأساسية للاشتراك التقاعدي للمهندسين."),
        Evidence(n=2, kind="official", title="ملخص تعديلات نظام التقاعد",
                 text="أقل شريحة هي شريحة 350 دينار وتوجد شريحة 500 دينار."),
    ])
    header_cited = parse_composition({
        "action": "answer",
        "answer": "تُحدد الشريحة وفق المادة 14 من نظام التقاعد 2023 [المصدر 1].",
        "citations": ["S1-1"],
    })
    assert check(header_cited, pack, "ما شروط الاشتراك؟").ok

    uncited_num = parse_composition({
        "action": "answer",
        "answer": "الشريحة الأساسية وفق المادة 14 تبدأ من 350 دينار [المصدر 1].",
        "citations": ["S1-1"],
    })
    v = check(uncited_num, pack, "ما شروط الاشتراك؟")
    assert v.ok and 2 in v.cited

    missing_num = parse_composition({
        "action": "answer",
        "answer": "الشريحة الأساسية وفق المادة 14 تبدأ من 999 دينار [المصدر 1].",
        "citations": ["S1-1"],
    })
    v_bad = check(missing_num, pack, "ما شروط الاشتراك؟")
    assert not v_bad.ok and any("999" in pr for pr in v_bad.problems)


def test_repair_prompt_forbids_switching_answer_to_offer_transfer_or_not_found(monkeypatch):
    from src.assistant.composer import build_messages

    u = _u(message="كيف يمكنني الاشتراك في صندوق التقاعد؟")
    pack = EvidencePack(evidence=[
        Evidence(n=1, kind="official", title="ملخص التقاعد", text="الشريحة الأساسية 350 دينار."),
    ])
    prev = {"action": "answer", "answer": "الشريحة الأساسية 350 دينار.", "citations": []}

    for strip_flag in (False, True):
        msgs = build_messages(
            u, pack, [], rules="", departments=[],
            feedback=["The number 350 is in a source you did not cite: add its sentence ID to 'citations' (e.g. ['S1-1']) and cite [المصدر N] inline in 'answer'."],
            previous=prev,
            strip=strip_flag,
        )
        repair_user = msgs[-1]["content"]
        assert 'repairing an existing "action": "answer" reply' in repair_user
        assert 'Do NOT change "action" to "offer_transfer" or "not_found"' in repair_user

    # Citation-only repair in _compose_verified must keep strip=False
    strip_flags = []
    uncited_comp = Composition(action="answer", answer="الشريحة الأساسية 350 دينار.", raw=prev)
    cited_comp = Composition(
        action="answer",
        answer="الشريحة الأساسية 350 دينار [المصدر 1].",
        citations=["S1-1"],
    )

    def fake_compose(u_, pack_, history_, **kw):
        strip_flags.append(kw.get("strip"))
        return uncited_comp if len(strip_flags) == 1 else cited_comp

    eng, _, _, _ = _engine(monkeypatch, u, [])
    monkeypatch.setattr(engine_mod, "compose", fake_compose)
    comp2, verdict2, rounds = eng._compose_verified(u, pack, [], "", "كيف يمكنني الاشتراك في صندوق التقاعد؟")
    assert verdict2.ok
    assert rounds == 2
    assert strip_flags == [None, False]


def test_composer_scope_rule_present_only_with_history():
    from src.assistant.composer import build_messages

    u = _u(message='شرائح صندوق التقاعد')
    pack = EvidencePack(evidence=[Evidence(n=1, kind='official', title='التقاعد', text='الشريحة 150.')])
    hist = [{'role': 'user', 'content': 'ما هي شروط تسجيل مكتب هندسي جديد؟'}, {'role': 'assistant', 'content': 'لم أتمكن من التأكيد.'}]
    with_hist = build_messages(u, pack, hist, rules='', departments=[])[1]['content']
    no_hist = build_messages(u, pack, [], rules='', departments=[])[1]['content']
    assert 'SCOPE RULE' in with_hist
    assert 'SCOPE RULE' not in no_hist


def test_create_ticket_never_raises(monkeypatch):
    eng, _, _, _ = _engine(monkeypatch, _u(), [])

    def boom(*a, **k):
        raise RuntimeError('db locked')

    monkeypatch.setattr(eng, '_create_ticket_impl', boom)
    ok, tid = engine_mod.AssistantEngine._create_ticket(eng, {'department': 'x'}, _u(), [], 's-x', {})
    assert ok is False and tid is None



def test_verifier_ignores_invented_citation_ids_when_a_real_one_exists():
    pack = EvidencePack(evidence=[Evidence(n=1, kind='official', title='المكاتب', text='يجب أن يكون المهندس أردني الجنسية.')])
    padded = parse_composition({'action': 'answer', 'answer': 'يشترط أن يكون أردني الجنسية [المصدر 1].', 'citations': ['S1-1'] + [f'S1-{i}' for i in range(26, 101)]})
    assert check(padded, pack, 'ما شروط المكتب؟').ok
    only_fake = parse_composition({'action': 'answer', 'answer': 'نص', 'citations': [f'S1-{i}' for i in range(26, 101)]})
    v = check(only_fake, pack, 'ما شروط المكتب؟')
    assert not v.ok and len([p for p in v.problems if 'do not exist' in p]) == 1


def test_pension_signup_retrieval_rerank_and_general_case_guard(monkeypatch):
    from src.assistant import composer as composer_mod
    from src.assistant import understanding as und_mod
    from src.assistant.retrieval import EvidenceRetriever, expand_pension_queries

    exp = expand_pension_queries("تسجيل في صندوق التقاعد")
    assert any("المادة 12" in q for q in exp)
    rq = EvidenceRetriever._rerank_query("كيف أسجل في صندوق التقاعد؟", [], domain_extra=exp)
    assert "المادة 12" in rq

    assert "BSc in engineering" not in composer_mod._SYSTEM
    assert "Jordanian nationality" not in composer_mod._SYSTEM

    class FakeLLM:
        configured = True

        def chat_json(self, *a, **k):
            return {
                "language": "ar",
                "intent": "case",
                "standalone_question": "كيف أسجل في صندوق التقاعد؟",
                "sub_questions": [{"question": "كيف أسجل في صندوق التقاعد؟", "search_queries": ["شروط الاشتراك في صندوق التقاعد"]}],
                "confidence": 0.9,
            }

    monkeypatch.setattr("src.llm.get_llm", lambda: FakeLLM())
    u_q = und_mod.understand("كيف أسجل في صندوق التقاعد؟", [])
    assert u_q.intent == "question"


def test_verifier_handles_sentence_index_confused_as_inline_source():
    pack = EvidencePack(evidence=[
        Evidence(n=1, kind="official", title="نظام المكاتب", text="يشترط للتسجيل التفرغ والخبرة 7 سنوات."),
    ])
    grounded_with_stray = parse_composition({
        "action": "answer",
        "answer": "يشترط التفرغ والخبرة 7 سنوات [المصدر 23] [المصدر 24].",
        "citations": ["S1-1"],
    })
    assert check(grounded_with_stray, pack, "شروط المكتب").ok

    only_stray = parse_composition({
        "action": "answer",
        "answer": "يشترط التفرغ [المصدر 23] [المصدر 23] [المصدر 24].",
        "citations": [],
    })
    v = check(only_stray, pack, "شروط المكتب")
    assert not v.ok
    missing_msgs = [p for p in v.problems if "does not exist in SOURCES" in p]
    assert len(missing_msgs) == 1 and "23" in missing_msgs[0] and "24" in missing_msgs[0]


def test_gather_excludes_wrong_fund_flows_and_passages():
    from src.assistant.flows import Flow, PUBLISHED
    from src.assistant.retrieval import EvidenceRetriever

    tkf_flow = Flow(
        code="TKF-02",
        title="شروط الاشتراك",
        status=PUBLISHED,
        section="2. صندوق التكافل الاجتماعي",
        turns=[("member", "بقدر أشترك؟"), ("assistant", "لا يتجاوز عمرك 45 عاماً في صندوق التكافل.")],
    )
    ret_flow = Flow(
        code="RET-02",
        title="الاشتراك في صندوق التقاعد",
        status=PUBLISHED,
        section="3. صندوق التقاعد",
        turns=[("member", "كيف أسجل بالتقاعد؟"), ("assistant", "الاشتراك إلزامي حتى سن 47 للمهندس و43 للمهندسة.")],
    )

    class FakeRetriever:
        catalog = {}

        def retrieve_multi(self, queries, **kw):
            return [
                {"chunk_id": "c_tkf", "parent_id": "p_tkf", "source_id": "s1", "doc_title": "الصناديق",
                 "section": "شروط الاشتراك", "text": "شروط الاشتراك في التكافل: عمرك أقل من 45 عاماً والمادة 7.",
                 "parent_text": "شروط الاشتراك في التكافل: عمرك أقل من 45 عاماً والمادة 7. مبنى التقاعد والخدمات التأمينية."},
                {"chunk_id": "c_ret", "parent_id": "p_ret", "source_id": "s2", "doc_title": "نظام التقاعد",
                 "section": "المادة (12): العضوية", "text": "يعتبر العضو مشتركاً حكماً في صندوق التقاعد ألا يزيد عمره عن 47.",
                 "parent_text": "يعتبر العضو مشتركاً حكماً في صندوق التقاعد ألا يزيد عمره عن 47."},
            ]

    class FakeReranker:
        def rerank(self, rq, cands, top_k=6):
            for c in cands:
                c["relevance"] = 0.8
            return cands[:top_k]

    class FakeFlows:
        def search(self, queries, **kw):
            return [(tkf_flow, 0.90), (ret_flow, 0.85)]

    er = EvidenceRetriever(retriever=FakeRetriever(), reranker=FakeReranker(), flows=FakeFlows())
    u = _u(message="كيف أسجل في صندوق التقاعد؟", standalone_question="كيف أسجل في صندوق التقاعد؟")
    pack = er.gather(u)
    assert [f.code for f in pack.examples] == ["RET-02"]
    assert all("التكافل" not in ev.text and "45" not in ev.text for ev in pack.evidence)
    assert any("المادة (12)" in ev.section or "47" in ev.text for ev in pack.evidence)
