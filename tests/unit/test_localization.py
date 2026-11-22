from src.core.localization import detect_text_language, parse_accept_language, resolve_language, t
from src.core.message_moderation import message_moderator


def test_detect_text_language():
    assert detect_text_language("ما هي شروط التقاعد؟") == "ar"
    assert detect_text_language("What are the membership requirements?") == "en"
    assert detect_text_language("Hello") == "en"
    assert detect_text_language("مرحبا") == "ar"
    assert detect_text_language("") == "ar"
    # Button payloads must default to Arabic
    assert detect_text_language("confirm_escalation_no") == "ar"
    assert detect_text_language("CONFIRM_ESCALATION_NO") == "ar"
    assert detect_text_language("ticket_confirm_yes") == "ar"


def test_parse_accept_language():
    assert parse_accept_language("en-US,en;q=0.9,ar;q=0.8") == "en"
    assert parse_accept_language("ar-JO,ar;q=0.9,en;q=0.8") == "ar"
    assert parse_accept_language(None) is None


def test_resolve_language():
    # Explicit hint wins
    assert resolve_language(lang_hint="en", text="ما هي الشروط؟") == "en"
    assert resolve_language(lang_hint="ar", text="What are the rules?") == "ar"

    # Text detection fallback
    assert resolve_language(text="How to subscribe to health insurance?") == "en"
    assert resolve_language(text="كيفية الاشتراك بالتأمين الصحي؟") == "ar"

    # Button payloads default to Arabic
    assert resolve_language(text="confirm_escalation_no") == "ar"
    assert resolve_language(text="CONFIRM_ESCALATION_YES") == "ar"

    # History-based resolution
    hist_ar = [{"role": "user", "content": "كيف حالك"}, {"role": "assistant", "content": "أهلاً بك"}]
    assert resolve_language(text="ok", history=hist_ar) == "ar"

    # Header fallback
    assert resolve_language(accept_language="en-US,en;q=0.9") == "en"
    assert resolve_language(accept_language="ar-JO,ar;q=0.9") == "ar"


def test_translations_catalog():
    ar_abstain = t("ABSTAIN_MESSAGE", "ar")
    en_abstain = t("ABSTAIN_MESSAGE", "en")
    assert "لم أتمكن" in ar_abstain
    assert "couldn't find" in en_abstain

    ar_blocked = t("BLOCKED_RESPONSE", "ar")
    en_blocked = t("BLOCKED_RESPONSE", "en")
    assert "أخلاقيات الحوار" in ar_blocked
    assert "ethical dialogue" in en_blocked

    # Formatting interpolation
    escalation_ar = t("TICKET_ESCALATED_SUFFIX", "ar", ticket_id="123")
    escalation_en = t("TICKET_ESCALATED_SUFFIX", "en", ticket_id="123")
    assert "#123" in escalation_ar and "تذكرة" in escalation_ar
    assert "#123" in escalation_en and "support ticket" in escalation_en


def test_moderation_localization():
    ar_resp = message_moderator.blocked_response(lang="ar")
    en_resp = message_moderator.blocked_response(lang="en")
    assert "عذراً" in ar_resp
    assert "Sorry" in en_resp

