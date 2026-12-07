import pytest

from src.assistant.formatter import format_assistant_reply, sanitize_sensitive_data


def test_sanitize_iban():
    text = "يرجى تحويل الرسوم إلى الحساب (IBAN) رقم JO94CBJO0010000000000123456789"
    sanitized = sanitize_sensitive_data(text, lang="ar")
    assert "JO94CBJO" not in sanitized
    assert "IBAN" not in sanitized
    assert "رقم الحساب البنكي" in sanitized


def test_sanitize_iban_en():
    text = "Please submit your IBAN number or transfer to TR12345678901234567890123456"
    sanitized = sanitize_sensitive_data(text, lang="en")
    assert "TR12345678" not in sanitized
    assert "bank account number" in sanitized


def test_format_headers_and_bold():
    raw = "### عنوان رئيسي\n**تنبيه:** هذا نص تجريبي.\n#### عنوان فرعي"
    formatted = format_assistant_reply(raw, lang="ar")
    assert "*عنوان رئيسي*" in formatted
    assert "*تنبيه:*" in formatted
    assert "*عنوان فرعي*" in formatted
    assert "###" not in formatted
    assert "**" not in formatted


def test_format_bullets_and_lists():
    raw = """
- الخطوة الأولى
+ الخطوة الثانية
* الخطوة الثالثة
*الخطوة الرابعة بدون مسافة
1- التقديم
2) المتابعة
"""
    formatted = format_assistant_reply(raw, lang="ar")
    assert "• الخطوة الأولى" in formatted
    assert "• الخطوة الثانية" in formatted
    assert "• الخطوة الثالثة" in formatted
    assert "• الخطوة الرابعة بدون مسافة" in formatted
    assert "1. التقديم" in formatted
    assert "2. المتابعة" in formatted


def test_format_spacing_and_newlines():
    raw = "هذه جملة تجريبية  .  \n\n\n\nسطر جديد بعد فراغ كبير."
    formatted = format_assistant_reply(raw, lang="ar")
    assert "تجريبية." in formatted
    assert "\n\n\n" not in formatted


def test_strip_sentence_id_citation_markers():
    raw = "الاشتراك الزامي للأعضاء [المصدر S1-1] حسب النظام [S1-2] [Source 1]."
    formatted = format_assistant_reply(raw, lang="ar")
    assert "[المصدر" not in formatted
    assert "[S1-2]" not in formatted
    assert "[Source" not in formatted
    assert "الاشتراك الزامي للأعضاء حسب النظام." in formatted
