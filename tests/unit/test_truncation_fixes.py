"""Unit tests for preventing mid-word / mid-stream response truncation."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.assistant.formatter import split_whatsapp_message
from src.llm.client import (
    LLMClient,
    LLMTruncatedError,
    stream_json_answer_field,
)


def test_stream_json_answer_field_decodes_escapes_and_completes():
    chunks = [
        '{"action": "answer", "ans',
        'wer": "مرحباً\\n• البند الأول\\t\\u0627\\"',
        'نهاية\\"\\nتم"}',
    ]
    out = "".join(stream_json_answer_field(iter(chunks)))
    assert out == 'مرحباً\n• البند الأول\tا"نهاية"\nتم'


def test_stream_json_answer_field_raises_on_unclosed_quote():
    chunks = [
        '{"action": "answer", "answer": "هل توافق على الإرسال؟ ورقم هات',
    ]
    with pytest.raises(LLMTruncatedError):
        list(stream_json_answer_field(iter(chunks)))


def test_anthropic_non_stream_retries_on_max_tokens():
    client = LLMClient(
        base_url="https://api.anthropic.com",
        api_key="test-key",
        model="claude-sonnet-4-6",
        provider="anthropic",
    )
    resp1 = MagicMock(status_code=200)
    resp1.json.return_value = {
        "stop_reason": "max_tokens",
        "content": [{"type": "text", "text": '{"action":"answer","answer":"ورقم هات'}],
    }
    resp2 = MagicMock(status_code=200)
    resp2.json.return_value = {
        "stop_reason": "end_turn",
        "content": [{"type": "text", "text": '{"action":"answer","answer":"ورقم هاتفك."}'}],
    }
    client._post = MagicMock(side_effect=[resp1, resp2])

    out = client.chat([{"role": "user", "content": "hi"}], max_tokens=1000)
    assert out == '{"action":"answer","answer":"ورقم هاتفك."}'
    assert client._post.call_count == 2
    second_payload = client._post.call_args_list[1].kwargs["json"]
    assert second_payload["max_tokens"] == 4000


def test_chat_json_retries_when_json_was_truncated():
    client = LLMClient(
        base_url="https://api.openai.com/v1",
        api_key="test-key",
        model="gpt-4o",
        provider="openai",
    )
    client.chat = MagicMock(
        side_effect=[
            '{"action": "answer", "answer": "مقطوع عند الشرك',
            '{"action": "answer", "answer": "مكتمل عند الشركة."}',
        ]
    )
    result = client.chat_json([{"role": "user", "content": "hi"}], max_tokens=1500)
    assert result["answer"] == "مكتمل عند الشركة."
    assert client.chat.call_count == 2
    assert client.chat.call_args_list[1].kwargs["max_tokens"] >= 8000


def test_anthropic_stream_raises_on_max_tokens_stop_reason():
    client = LLMClient(
        base_url="https://api.anthropic.com",
        api_key="test-key",
        model="claude-sonnet-4-6",
        provider="anthropic",
    )
    sse_lines = [
        'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"{\\"answer\\": \\"نص"}}',
        'data: {"type":"message_delta","delta":{"stop_reason":"max_tokens"}}',
        'data: {"type":"message_stop"}',
    ]
    resp = MagicMock(status_code=200)
    resp.iter_lines.return_value = iter(sse_lines)
    client._post = MagicMock(return_value=resp)

    with pytest.raises(LLMTruncatedError):
        list(client.chat_stream([{"role": "user", "content": "hi"}], max_tokens=500))


def test_openai_stream_raises_on_length_finish_reason():
    client = LLMClient(
        base_url="https://api.openai.com/v1",
        api_key="test-key",
        model="gpt-4o",
        provider="openai",
    )
    sse_lines = [
        'data: {"choices":[{"delta":{"content":"{\\"answer\\": \\"نص"},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"length"}]}',
        "data: [DONE]",
    ]
    resp = MagicMock(status_code=200)
    resp.iter_lines.return_value = iter(sse_lines)
    client._post = MagicMock(return_value=resp)

    with pytest.raises(LLMTruncatedError):
        list(client.chat_stream([{"role": "user", "content": "hi"}], max_tokens=500))


def test_split_whatsapp_message_never_cuts_mid_word():
    para1 = "هذا هو السطر الأول الكامل من الرسالة."
    para2 = "هذا هو السطر الثاني الكامل الذي يجب أن ينفصل عند حدود الفقرة أو المسافة وليس في منتصف الكلمة."
    text = f"{para1}\n\n{para2}"
    chunks = split_whatsapp_message(text, max_chars=50)
    assert len(chunks) >= 2
    reconstructed_words = " ".join(chunks).split()
    original_words = text.split()
    assert reconstructed_words == original_words
