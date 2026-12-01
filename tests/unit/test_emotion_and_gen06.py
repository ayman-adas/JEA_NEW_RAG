"""Unit tests for emotion/sentiment detection and GEN-06 angry-member escalation."""

from unittest.mock import MagicMock, patch

from src.assistant.composer import build_messages
from src.assistant.engine import AssistantEngine
from src.assistant.retrieval import EvidencePack
from src.assistant.understanding import Understanding, detect_emotion


def _make_engine():
    flows = MagicMock()
    flows.book.routing.return_value = ["الاستعلامات العامة", "دائرة الشؤون النقابية"]
    flows.book.departments.return_value = ["الاستعلامات العامة", "دائرة الشؤون النقابية"]
    flows.book.rules = ""
    flows._signature = "sig"
    evidence = MagicMock()
    cache = MagicMock()
    cache.get.return_value = None
    return AssistantEngine(evidence=evidence, flows=flows, cache=cache, review_enabled=False)


def test_detect_emotion_categories():
    assert detect_emotion("كلكم نفس الشي، ما حدا بشتغل عندكم!") == "angry"
    assert detect_emotion("This is unacceptable and useless!!") == "angry"
    assert detect_emotion("صارلي شهرين وفي تأخير مستمر") == "frustrated"
    assert detect_emotion("توفي والدي المهندس الله يرحمه") == "distressed"
    assert detect_emotion("شكراً جزيلاً") == "grateful"
    assert detect_emotion("كم رسوم الانتساب؟") == "neutral"


def test_gen06_angry_member_turn1_offers_transfer_and_turn2_escalates_immediately():
    engine = _make_engine()
    session_id = "wa-gen06"

    # Turn 1: Angry general complaint
    msg1 = "كلكم نفس الشي، ما حدا بشتغل عندكم!"
    u1 = Understanding(
        message=msg1,
        language="ar",
        intent="unclear",
        standalone_question=msg1,
        emotion="angry",
    )
    with patch("src.assistant.engine.understand", return_value=u1):
        res1 = engine.respond(msg1, history=[], session_id=session_id, use_cache=False)

    assert res1["understanding"]["emotion"] == "angry"
    assert res1["action"] == "offer_transfer"
    assert res1["can_escalate"] is True
    assert "أحولها لموظف مباشرة" in res1["answer"]

    # Turn 2: Member states the core issue -> MUST escalate immediately (no clarify loop!)
    msg2 = "بدي أشوف طلبي وين وصل بس."
    history = [
        {"role": "user", "content": msg1},
        {"role": "assistant", "content": res1["answer"]},
    ]
    u2 = Understanding(
        message=msg2,
        language="ar",
        intent="case",
        standalone_question=msg2,
        emotion="neutral",
    )
    with patch("src.assistant.engine.understand", return_value=u2), patch.object(
        engine, "_create_ticket", return_value=(True, "5501")
    ) as mock_ticket:
        res2 = engine.respond(msg2, history=history, session_id=session_id, use_cache=False)

    assert res2["action"] == "transfer_now"
    assert res2["escalated"] is True
    assert res2["ticket_created"] is True
    assert res2["ticket_id"] == 5501
    mock_ticket.assert_called_once()


def test_composer_injects_emotional_context():
    u_angry = Understanding(message="تأخير غير مقبول!", language="ar", emotion="angry")
    msgs = build_messages(u_angry, EvidencePack(), [], rules="", departments=["الاستعلامات العامة"])
    assert "EMOTIONAL CONTEXT (Angry / Frustrated Member)" in msgs[0]["content"]

    u_distressed = Understanding(message="توفي والدي", language="ar", emotion="distressed")
    msgs2 = build_messages(u_distressed, EvidencePack(), [], rules="", departments=["صندوق التقاعد"])
    assert "EMOTIONAL CONTEXT (Distressed / Sensitive Situation)" in msgs2[0]["content"]
