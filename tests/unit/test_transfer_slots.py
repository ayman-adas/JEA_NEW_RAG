"""Unit tests for pending transfer slot extraction and continuation."""

from unittest.mock import MagicMock, patch

from src.assistant.engine import AssistantEngine
from src.assistant.understanding import SubQuestion, Understanding


def _make_engine():
    flows = MagicMock()
    flows.book.routing.return_value = [
        "الدائرة العقارية والتمويل – موظف خدمة الزملاء",
        "الاستعلامات العامة",
    ]
    flows.book.departments.return_value = [
        "الدائرة العقارية والتمويل – موظف خدمة الزملاء",
        "الاستعلامات العامة",
    ]
    flows.book.rules = ""
    flows._signature = "test-sig"
    evidence = MagicMock()
    cache = MagicMock()
    cache.get.return_value = None
    return AssistantEngine(evidence=evidence, flows=flows, cache=cache, review_enabled=False)


def test_multiline_transfer_slots_captured_without_kb_fallback():
    engine = _make_engine()
    session_id = "wa-transfer-1"
    history = [
        {"role": "user", "content": "أريد نقل اشتراك فايبر أورانج"},
        {
            "role": "assistant",
            "content": (
                "أقترح أن أرسل الطلب إلى الدائرة العقارية والتمويل – موظف خدمة الزملاء.\n"
                "هل توافق؟ وإن وافقت، اكتب لي رقم الاشتراك، والعنوان الجديد، وموعد الانتقال."
            ),
        },
    ]
    engine._remember_offer(
        session_id,
        {
            "department": "الدائرة العقارية والتمويل – موظف خدمة الزملاء",
            "summary": "طلب نقل اشتراك فايبر أورانج",
            "priority": "normal",
            "request_kind": "طلب تحويل",
            "question": "أريد نقل اشتراك فايبر أورانج",
        },
    )

    fake_u = Understanding(
        message="1216512\nعمان - حي المنصور\n1-12-2026",
        language="ar",
        intent="question",
        standalone_question="1216512 عمان - حي المنصور 1-12-2026",
        sub_questions=[SubQuestion("1216512 عمان - حي المنصور 1-12-2026", [])],
    )

    with patch("src.assistant.engine.understand", return_value=fake_u):
        res = engine.respond(
            "1216512\nعمان - حي المنصور\n1-12-2026",
            history=history,
            session_id=session_id,
            use_cache=False,
        )

    assert res["action"] == "offer_transfer"
    assert res["can_escalate"] is True
    assert "1216512" in res["answer"]
    assert "عمان - حي المنصور" in res["answer"]
    assert "1-12-2026" in res["answer"]
    assert "لم أتمكن من تأكيد" not in res["answer"]
    engine.evidence.gather.assert_not_called()

    # Pending offer should now contain all captured slots for the confirmation turn
    saved = engine._peek_offer(session_id)
    assert saved is not None
    assert saved["details"]["subscription_number"] == "1216512"
    assert saved["details"]["address"] == "عمان - حي المنصور"
    assert saved["details"]["date"] == "1-12-2026"


def test_whatsapp_member_context_includes_phone_and_handles_current_phone_phrase():
    engine = _make_engine()
    ctx_from_user = engine._member_context({"name": "أيمن", "phone": "0785115632", "channel": "whatsapp"})
    assert "0785115632" in ctx_from_user
    assert "do NOT ask" in ctx_from_user

    ctx_from_session = engine._member_context({"name": "أيمن"}, session_id="wa_962785115632@c.us")
    assert "0785115632" in ctx_from_session

    # When user replies "100006\nورقم تلفوني الحالي" after being asked for membership number & phone
    history = [
        {"role": "assistant", "content": "يرجى كتابة رقم عضويتك ورقم هاتفك هنا في رسالة واحدة."},
    ]
    session_id = "wa_962785115632@c.us"
    engine._remember_offer(
        session_id,
        {
            "department": "صندوق التقاعد",
            "summary": "استفسار تقاعد",
            "priority": "normal",
            "request_kind": "استفسار",
        },
    )
    fake_u = Understanding(message="100006\nورقم تلفوني الحالي", language="ar", intent="question")
    with patch("src.assistant.engine.understand", return_value=fake_u):
        res = engine.respond(
            "100006\nورقم تلفوني الحالي",
            history=history,
            session_id=session_id,
            user={"name": "أيمن", "channel": "whatsapp"},
            use_cache=False,
        )
    assert "100006" in res["answer"]
    assert "رقم العضوية" in res["answer"]
    assert "0785115632" in res["answer"]
    assert "العنوان الجديد" not in res["answer"]


def test_confirmed_transfer_followup_creates_ticket_and_is_never_downgraded(monkeypatch):
    """Reproduces the exact screenshot bug: user already consented, gave membership # and then phone -> MUST open ticket."""
    from src.assistant import engine as engine_mod

    engine = _make_engine()
    history = [
        {
            "role": "assistant",
            "content": "م. أيمن، شكراً لموافقتك. سأحوّل سؤالك إلى موظف صندوق التقاعد... يرجى كتابة رقم عضويتك ورقم هاتفك.",
        },
        {"role": "user", "content": "100006\nورقم تلفوني الحالي"},
        {
            "role": "assistant",
            "content": "م. أيمن، استلمت رقم عضويتك 100006. لم يصلني رقم هاتفك... ما رقم هاتفك؟",
        },
    ]
    fake_u = Understanding(
        message="0777602924",
        language="ar",
        intent="question",
        standalone_question="رقم الهاتف 0777602924 ورقم العضوية 100006",
    )
    fake_comp = {
        "action": "transfer_now",
        "answer": "م. أيمن، شكراً لك. أحوّل سؤالك الآن إلى موظف صندوق التقاعد مع الملخص الكامل.",
        "citations": [],
        "transfer": {
            "department": "صندوق التقاعد",
            "summary": "رقم العضوية 100006، الهاتف 0777602924",
            "priority": "normal",
            "request_kind": "استفسار",
        },
    }
    monkeypatch.setattr(engine_mod, "understand", lambda *a, **k: fake_u)
    monkeypatch.setattr(
        engine_mod,
        "compose",
        lambda *a, **k: engine_mod.parse_composition(fake_comp)
        if hasattr(engine_mod, "parse_composition")
        else __import__("src.assistant.composer", fromlist=["parse_composition"]).parse_composition(fake_comp),
    )
    engine.evidence.gather.return_value = __import__("src.assistant.retrieval", fromlist=["EvidencePack"]).EvidencePack()
    with patch.object(engine, "_create_ticket", return_value=(True, 8899)) as mock_create:
        res = engine.respond(
            "0777602924",
            history=history,
            session_id="wa-ticket-bug",
            use_cache=False,
        )
    assert res["action"] == "transfer_now"
    assert res["escalated"] is True
    assert res["ticket_created"] is True
    assert res["ticket_id"] == 8899
    assert "8899" in res["answer"]
    mock_create.assert_called_once()


def test_multiline_transfer_slots_with_explicit_consent_creates_ticket():
    engine = _make_engine()
    session_id = "wa-transfer-2"
    history = [
        {"role": "user", "content": "أريد نقل اشتراك فايبر أورانج"},
        {
            "role": "assistant",
            "content": "هل توافق؟ وإن وافقت، اكتب لي رقم الاشتراك، والعنوان الجديد، وموعد الانتقال.",
        },
    ]
    engine._remember_offer(
        session_id,
        {
            "department": "الدائرة العقارية والتمويل – موظف خدمة الزملاء",
            "summary": "طلب نقل اشتراك فايبر أورانج",
            "priority": "normal",
            "request_kind": "طلب تحويل",
        },
    )

    fake_u = Understanding(
        message="نعم موافق\n1216512\nعمان - حي المنصور\n1-12-2026",
        language="ar",
        intent="case",
        standalone_question="نعم موافق 1216512 عمان - حي المنصور 1-12-2026",
    )

    with patch("src.assistant.engine.understand", return_value=fake_u), patch.object(
        engine, "_create_ticket", return_value=(True, "9012")
    ) as mock_ticket:
        res = engine.respond(
            "نعم موافق\n1216512\nعمان - حي المنصور\n1-12-2026",
            history=history,
            session_id=session_id,
            use_cache=False,
        )

    assert res["action"] == "transfer_now"
    assert res["escalated"] is True
    assert res["ticket_id"] == 9012
    assert "1216512" in res["answer"]
    assert "عمان - حي المنصور" in res["answer"]
    assert "1-12-2026" in res["answer"]
    mock_ticket.assert_called_once()


def test_new_question_after_transfer_offer_is_not_treated_as_slots():
    assert AssistantEngine._looks_like_slot_values("كم رسوم الانتساب للمهندس الجديد؟") is False


def test_tel17_price_discrepancy_follows_required_protocol():
    engine = _make_engine()
    session_id = "wa-tel17-1"
    msg = "الموظف حكالي سعر الفايبر غير اللي على موقعكم."
    fake_u = Understanding(
        message=msg,
        language="ar",
        intent="question",
        standalone_question=msg,
        sub_questions=[SubQuestion(msg, [])],
    )
    with patch("src.assistant.engine.understand", return_value=fake_u):
        res = engine.respond(msg, history=[], session_id=session_id, use_cache=False)

    assert res["action"] == "offer_transfer"
    assert res["can_escalate"] is True
    assert "صفحتان بأسعار مختلفة" in res["answer"]
    assert "السعر الملزم هو ما يعطيك إياه موظف الشركة في عقدك" in res["answer"]
    assert "أي عرض، وكم السعر الذي قيل لك؟" in res["answer"]
    assert "25.52" not in res["answer"]
    assert engine._peek_offer(session_id) is not None
    engine.evidence.gather.assert_not_called()


def test_normal_fiber_price_query_does_not_trigger_tel17():
    assert AssistantEngine._is_telecom_price_discrepancy("كم سعر فايبر أورانج 600 ميجا؟") is False
