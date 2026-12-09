"""LLM client: JSON parsing and recovery from replies cut off by the token limit."""

from unittest.mock import MagicMock

import pytest

from src.llm import client as client_mod
from src.llm.client import LLMClient, LLMError, parse_json_reply


def _response(content, finish_reason="stop"):
    resp = MagicMock(status_code=200)
    resp.json.return_value = {"choices": [{"message": {"content": content}, "finish_reason": finish_reason}]}
    return resp


@pytest.mark.unit
class TestLLMClient:
    def test_parse_json_reply_tolerates_fences_and_prose(self):
        assert parse_json_reply('```json\n{"a": 1}\n```') == {"a": 1}
        assert parse_json_reply('Here it is: {"a": 2} done') == {"a": 2}
        with pytest.raises(LLMError):
            parse_json_reply("no json here")

    def test_cut_off_reply_is_retried_with_a_larger_budget(self, monkeypatch):
        budgets = []

        def post(url, headers, json, timeout):
            budgets.append(json["max_tokens"])
            return _response("", "length") if len(budgets) == 1 else _response('{"ok": true}')

        monkeypatch.setattr(client_mod.requests, "post", post)
        llm = LLMClient(base_url="http://local/v1", api_key="k", model="m")
        assert llm.chat_json([{"role": "user", "content": "hi"}], max_tokens=500) == {"ok": True}
        assert budgets == [500, 2000]

    def test_budget_growth_is_bounded(self, monkeypatch):
        calls = []

        def post(url, headers, json, timeout):
            calls.append(json["max_tokens"])
            return _response("partial", "length")

        monkeypatch.setattr(client_mod.requests, "post", post)
        llm = LLMClient(base_url="http://local/v1", api_key="k", model="m")
        assert llm.chat([{"role": "user", "content": "hi"}], max_tokens=500) == "partial"
        assert calls == [500, 2000, 8000]

    def test_anthropic_chat_call(self, monkeypatch):
        captured = {}

        def post(url, headers, json, timeout):
            captured["url"] = url
            captured["headers"] = headers
            captured["json"] = json
            resp = MagicMock(status_code=200)
            resp.json.return_value = {
                "id": "msg_123",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": '{"reply": "from claude"}'}],
            }
            return resp

        monkeypatch.setattr(client_mod.requests, "post", post)
        llm = LLMClient(provider="anthropic", api_key="sk-ant-test", model="claude-3-5-sonnet-20241022")
        messages = [
            {"role": "system", "content": "You are a guild colleague."},
            {"role": "user", "content": "Hello!"},
        ]
        result = llm.chat_json(messages)
        assert result == {"reply": "from claude"}
        assert captured["url"] == "https://api.anthropic.com/v1/messages"
        assert captured["headers"]["x-api-key"] == "sk-ant-test"
        assert captured["headers"]["anthropic-version"] == "2023-06-01"
        assert captured["json"]["system"] == "You are a guild colleague."
        assert captured["json"]["messages"] == [{"role": "user", "content": "Hello!"}]

    def test_anthropic_temperature_deprecated_retry(self, monkeypatch):
        attempts = []

        def post(url, headers, json, timeout):
            attempts.append(dict(json))
            if len(attempts) == 1:
                resp = MagicMock(status_code=400)
                resp.text = '{"type":"error","error":{"type":"invalid_request_error","message":"`temperature` is deprecated for this model."}}'
                return resp
            resp = MagicMock(status_code=200)
            resp.json.return_value = {
                "id": "msg_456",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "success without temp"}],
            }
            return resp

        monkeypatch.setattr(client_mod.requests, "post", post)
        llm = LLMClient(provider="anthropic", api_key="sk-ant-test", model="claude-sonnet-5-5")
        res = llm.chat([{"role": "user", "content": "hi"}], temperature=0.7)
        assert res == "success without temp"
        assert len(attempts) == 2
        assert "temperature" in attempts[0]
        assert "temperature" not in attempts[1]

    def test_stream_json_answer_field(self):
        from src.llm.client import stream_json_answer_field

        chunks = ['{"action": "answer", "answer": "متطلبات ', 'الانتساب هي ', 'الشهادة الجامعية.", "claims": []}']
        extracted = list(stream_json_answer_field(iter(chunks)))
        assert "".join(extracted) == "متطلبات الانتساب هي الشهادة الجامعية."

    def test_anthropic_chat_stream(self, monkeypatch):
        sse_lines = [
            'data: {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}',
            'data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello "}}',
            'data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "world!"}}',
            'data: {"type": "message_stop"}',
        ]

        resp = MagicMock(status_code=200)
        resp.iter_lines.return_value = sse_lines

        monkeypatch.setattr(client_mod.requests, "post", lambda *a, **k: resp)
        llm = LLMClient(provider="anthropic", api_key="sk-ant-test", model="claude-sonnet-5-5")
        tokens = list(llm.chat_stream([{"role": "user", "content": "hi"}]))
        assert "".join(tokens) == "Hello world!"

    def test_qwen4_injects_claude_system_prompt_only_and_handles_json_stream(self, monkeypatch):
        captured_chat = {}

        def post(url, headers, json, timeout, stream=False):
            captured_chat["url"] = url
            captured_chat["headers"] = headers
            captured_chat["json"] = json
            resp = MagicMock(status_code=200)
            if stream:
                import json as json_mod
                resp.iter_lines.return_value = [
                    json_mod.dumps({"choices": [{"message": {"content": "streamed reply"}, "finish_reason": "stop"}]})
                ]
            else:
                resp.json.return_value = {
                    "choices": [{"message": {"content": '{"action": "answer", "answer": "ok"}'}, "finish_reason": "stop"}]
                }
            return resp

        monkeypatch.setattr(client_mod.requests, "post", post)
        orig_msgs = [
            {"role": "system", "content": "You are the JEA assistant."},
            {"role": "user", "content": "مرحبا"},
        ]

        qwen4_llm = LLMClient(
            provider="qwen4",
            base_url="https://example.ngrok-free.app/v1",
            api_key="qwen4",
            model="Qwen4-35B-A3B",
        )
        res = qwen4_llm.chat_json(orig_msgs)
        assert res == {"action": "answer", "answer": "ok"}
        assert captured_chat["headers"]["ngrok-skip-browser-warning"] == "true"
        assert captured_chat["headers"]["X-Provider"] == "qwen"
        sent_sys = captured_chat["json"]["messages"][0]["content"]
        assert "[CLAUDE-PARITY BEHAVIORAL LAYER]" in sent_sys
        assert orig_msgs[0]["content"] == "You are the JEA assistant."  # caller list not mutated

        # Non-SSE single JSON completion on stream=True must still yield tokens
        streamed = "".join(qwen4_llm.chat_stream([{"role": "user", "content": "مرحبا"}]))
        assert streamed == "streamed reply"
        assert captured_chat["json"]["messages"][0]["role"] == "system"
        assert "[CLAUDE-PARITY BEHAVIORAL LAYER]" in captured_chat["json"]["messages"][0]["content"]

        # Non-qwen4 providers must keep original system prompt unchanged
        openai_llm = LLMClient(provider="openai", base_url="http://localhost:11434/v1", api_key="ollama", model="qwen2.5:7b")
        openai_llm.chat_json(orig_msgs)
        assert "[CLAUDE-PARITY BEHAVIORAL LAYER]" not in captured_chat["json"]["messages"][0]["content"]

    def test_qwen4_config_provider_selection(self, monkeypatch):
        import importlib
        import src.config as cfg_mod

        try:
            monkeypatch.setenv("LLM_PROVIDER", "qwen4")
            monkeypatch.setenv("QWEN4_BASE_URL", "https://869f-149-200-200-134.ngrok-free.app/v1")
            monkeypatch.setenv("QWEN4_MODEL", "Qwen4-35B-A3B")
            reloaded = importlib.reload(cfg_mod)
            assert reloaded.LLM_PROVIDER == "qwen4"
            assert reloaded.LLM_BASE_URL == "https://869f-149-200-200-134.ngrok-free.app/v1"
            assert reloaded.LLM_MODEL == "Qwen4-35B-A3B"
            assert reloaded.LLM_FAST_MODEL == "Qwen4-35B-A3B"
        finally:
            monkeypatch.undo()
            importlib.reload(cfg_mod)

    def test_empty_or_think_only_reply_retries_instead_of_returning_empty(self, monkeypatch):
        temps = []

        def post(url, headers, json, timeout):
            temps.append(json.get("temperature"))
            return _response("<think>internal only</think>", "stop") if len(temps) == 1 else _response('{"ok": true}', "stop")

        monkeypatch.setattr(client_mod.requests, "post", post)
        monkeypatch.setattr(client_mod.time, "sleep", lambda *_: None)
        llm = LLMClient(base_url="http://local/v1", api_key="k", model="m", retries=2)
        assert llm.chat_json([{"role": "user", "content": "hi"}], temperature=0.0) == {"ok": True}
        assert len(temps) == 2
        assert temps[1] == 0.2
