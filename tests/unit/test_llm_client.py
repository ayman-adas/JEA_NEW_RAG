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
