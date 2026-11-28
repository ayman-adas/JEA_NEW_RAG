"""Unit tests for the Model Router & Fallback Gateway in LLMClient."""

from unittest.mock import MagicMock

import pytest

from src.llm.client import LLMClient, LLMError


def test_primary_success_skips_fallback():
    client = LLMClient(
        base_url="https://api.openai.com/v1",
        api_key="k1",
        model="gpt-4o",
        provider="openai",
        fallbacks=[{"base_url": "https://api.anthropic.com", "api_key": "k2", "model": "claude-sonnet-4-6", "provider": "anthropic"}],
    )
    client._chat_primary = MagicMock(return_value="primary-ok")
    out = client.chat([{"role": "user", "content": "hi"}])
    assert out == "primary-ok"
    client._chat_primary.assert_called_once()


def test_primary_failure_routes_to_fallback():
    client = LLMClient(
        base_url="https://api.openai.com/v1",
        api_key="k1",
        model="gpt-4o",
        provider="openai",
        fallbacks=[{"base_url": "https://api.anthropic.com", "api_key": "k2", "model": "claude-sonnet-4-6", "provider": "anthropic"}],
    )
    client._chat_primary = MagicMock(side_effect=LLMError("HTTP 503: upstream down"))
    fb_clients = client._get_fallback_clients()
    assert len(fb_clients) == 1
    fb_clients[0]._chat_primary = MagicMock(return_value="fallback-ok")

    out = client.chat([{"role": "user", "content": "hi"}])
    assert out == "fallback-ok"
    fb_clients[0]._chat_primary.assert_called_once()


def test_stream_failure_before_first_token_routes_to_fallback():
    client = LLMClient(
        base_url="https://api.openai.com/v1",
        api_key="k1",
        model="gpt-4o",
        provider="openai",
        fallbacks=[{"base_url": "https://api.openai.com/v1", "api_key": "k2", "model": "gpt-4o-mini", "provider": "openai"}],
    )

    def broken_stream(*args, **kwargs):
        raise LLMError("timeout")
        yield ""

    def ok_stream(*args, **kwargs):
        yield "hello "
        yield "world"

    client._chat_stream_primary = broken_stream
    fb = client._get_fallback_clients()[0]
    fb._chat_stream_primary = ok_stream

    assert "".join(client.chat_stream([{"role": "user", "content": "hi"}])) == "hello world"


def test_all_providers_fail_raises_llm_error():
    client = LLMClient(
        base_url="https://api.openai.com/v1",
        api_key="k1",
        model="gpt-4o",
        provider="openai",
        fallbacks=[{"base_url": "https://api.openai.com/v1", "api_key": "k2", "model": "gpt-4o-mini", "provider": "openai"}],
    )
    client._chat_primary = MagicMock(side_effect=LLMError("primary down"))
    client._get_fallback_clients()[0]._chat_primary = MagicMock(side_effect=LLMError("fallback down"))

    with pytest.raises(LLMError, match="fallback down"):
        client.chat([{"role": "user", "content": "hi"}])
