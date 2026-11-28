"""One chat client for every language-model call in the project.

It speaks the OpenAI ``/chat/completions`` protocol, which OpenAI, Ollama
(``http://localhost:11434/v1``), vLLM and most other servers implement, so moving
from OpenAI to a local model is a configuration change only:

    LLM_BASE_URL=http://localhost:11434/v1
    LLM_API_KEY=ollama
    LLM_MODEL=qwen2.5:14b-instruct
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Any, Dict, Generator, List, Optional

import requests

from src.config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_FAST_MODEL,
    LLM_MAX_TOKENS,
    LLM_MODEL,
    LLM_PROVIDER,
    LLM_TIMEOUT_SEC,
)

# Expose LLM_API_KEY as a dynamic-aware getter too
def _get_llm_api_key() -> str:
    try:
        from src.core.dynamic_config import get_setting
        return str(get_setting("llm_api_key", LLM_API_KEY) or LLM_API_KEY)
    except Exception:
        return LLM_API_KEY


def _get_llm_max_tokens() -> int:
    try:
        from src.core.dynamic_config import get_setting
        return int(get_setting("llm_max_tokens", LLM_MAX_TOKENS) or LLM_MAX_TOKENS)
    except Exception:
        return LLM_MAX_TOKENS

logger = logging.getLogger("llm")

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)
_THINK_RE = re.compile(r"<\s*(think|thinking|reasoning)\s*>.*?</\s*\1\s*>", re.IGNORECASE | re.DOTALL)
_RETRYABLE = (408, 409, 429, 500, 502, 503, 504)
_MAX_BUDGET = 16000


class LLMError(RuntimeError):
    """The model could not be reached or did not return a usable reply."""


def parse_json_reply(text: str) -> Dict[str, Any]:
    """Parse a JSON object from a model reply (tolerates code fences, stray prose, and truncated JSON)."""
    cleaned = _FENCE_RE.sub("", _THINK_RE.sub("", text or "")).strip()
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start >= 0 and end > start:
            try:
                value = json.loads(cleaned[start:end + 1])
            except json.JSONDecodeError:
                value = None
        else:
            value = None

        if value is None:
            # Fallback: Truncated JSON containing "answer": "..."
            ans_match = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)', cleaned)
            if ans_match:
                try:
                    extracted = json.loads(f'"{ans_match.group(1)}"')
                except Exception:
                    extracted = ans_match.group(1)
                return {"action": "answer", "answer": extracted, "claims": [], "transfer": None}
            raise LLMError("The model reply is not JSON.")
    if not isinstance(value, dict):
        raise LLMError("The model reply is JSON but not an object.")
    return value


def stream_json_answer_field(token_stream: Generator[str, None, None]) -> Generator[str, None, None]:
    """Yield answer text tokens from a streamed JSON response {"action": "...", "answer": "..."} as they arrive."""
    _ESCAPES = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\", "/": "/"}
    buffer = ""
    in_answer = False
    escape = False
    done = False
    for chunk in token_stream:
        if done:
            continue
        if not in_answer:
            buffer += chunk
            match = re.search(r'"answer"\s*:\s*"', buffer)
            if match:
                in_answer = True
                after = buffer[match.end():]
                buffer = ""
                for char in after:
                    if escape:
                        yield _ESCAPES.get(char, char)
                        escape = False
                    elif char == '\\':
                        escape = True
                    elif char == '"':
                        in_answer = False
                        done = True
                        break
                    else:
                        yield char
            elif len(buffer) > 60 and not buffer.lstrip().startswith("{"):
                in_answer = True
                yield buffer
                buffer = ""
        else:
            for char in chunk:
                if escape:
                    yield _ESCAPES.get(char, char)
                    escape = False
                elif char == '\\':
                    escape = True
                elif char == '"':
                    in_answer = False
                    done = True
                    break
                else:
                    yield char


class LLMClient:
    def __init__(
        self,
        base_url: str = LLM_BASE_URL,
        api_key: str = LLM_API_KEY,
        model: str = LLM_MODEL,
        fast_model: str = LLM_FAST_MODEL,
        timeout: float = LLM_TIMEOUT_SEC,
        retries: int = 2,
        provider: Optional[str] = None,
    ):
        if provider:
            self.provider = provider.lower()
        elif "anthropic.com" in (base_url or "") or (LLM_PROVIDER == "anthropic" and (not base_url or "anthropic" in base_url)):
            self.provider = "anthropic"
        else:
            self.provider = "openai"

        self.base_url = (base_url or "").rstrip("/")
        self.api_key = api_key or ""
        self.model = model
        self.fast_model = fast_model or model
        self.timeout = timeout
        self.retries = retries
        # Some models reject a temperature; remember that per model instead of failing every call.
        self._no_temperature: set = set()
        # Persistent HTTP connection pooling for sub-second API round-trips
        self._session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=10, pool_maxsize=20, max_retries=1)
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)

    @property
    def configured(self) -> bool:
        if self.provider == "anthropic":
            return bool(self.api_key and self.model)
        if not (self.base_url and self.model):
            return False
        return bool(self.api_key) or "api.openai.com" not in self.base_url

    def _post(self, *args, **kwargs):
        if getattr(self, "_session", None) is not None and getattr(requests.post, "__code__", None) == requests.api.post.__code__:
            return self._session.post(*args, **kwargs)
        return requests.post(*args, **kwargs)

    def _chat_anthropic(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "anthropic-beta": "prompt-caching-2024-07-31",
            "content-type": "application/json",
        }
        system_prompt = ""
        claude_messages: List[Dict[str, str]] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                system_prompt = f"{system_prompt}\n\n{content}".strip() if system_prompt else content
            elif role in ("user", "assistant"):
                if not content:
                    continue
                if claude_messages and claude_messages[-1]["role"] == role:
                    claude_messages[-1]["content"] += f"\n\n{content}"
                else:
                    claude_messages.append({"role": role, "content": content})

        if not claude_messages:
            claude_messages = [{"role": "user", "content": "Hello"}]

        payload: Dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": claude_messages,
        }
        if system_prompt:
            if len(system_prompt) >= 1000:
                payload["system"] = [
                    {
                        "type": "text",
                        "text": system_prompt,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            else:
                payload["system"] = system_prompt
        if model not in self._no_temperature and 0.0 < temperature <= 1.0:
            payload["temperature"] = temperature

        url = f"{self.base_url}/v1/messages" if not self.base_url.endswith("/v1/messages") else self.base_url

        last_error = ""
        attempt = 0
        while attempt <= self.retries:
            try:
                resp = self._post(url, headers=headers, json=payload, timeout=(5.0, self.timeout))
            except requests.RequestException as exc:
                last_error = f"network error: {exc}"
            else:
                if resp.status_code == 200:
                    data = resp.json()
                    content_blocks = data.get("content", [])
                    text = "".join(b.get("text", "") for b in content_blocks if b.get("type") == "text")
                    return _THINK_RE.sub("", text).strip()
                body = resp.text[:400]
                last_error = f"HTTP {resp.status_code}: {body}"
                if resp.status_code == 400 and "temperature" in body:
                    self._no_temperature.add(model)
                    payload.pop("temperature", None)
                    continue
                if resp.status_code == 404 and model != self.model:
                    logger.warning("Anthropic model %s not found (404); falling back to base model %s", model, self.model)
                    model = self.model
                    payload["model"] = self.model
                    continue
                if resp.status_code not in _RETRYABLE:
                    break
            if attempt < self.retries:
                time.sleep(1.5 * (attempt + 1))
            attempt += 1
        logger.warning("Anthropic LLM call failed (%s): %s", model, last_error)
        raise LLMError(last_error or "The Anthropic model call failed.")

    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        json_mode: bool = False,
        fast: bool = False,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
    ) -> str:
        if max_tokens is None:
            max_tokens = _get_llm_max_tokens()
        if not self.configured:
            raise LLMError("No language model is configured (set LLM_BASE_URL / LLM_MODEL).")
        model = self.fast_model if fast else self.model
        if self.provider == "anthropic":
            return self._chat_anthropic(model, messages, temperature, max_tokens)
        payload: Dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens}
        if model not in self._no_temperature:
            payload["temperature"] = temperature
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_error = ""
        attempt, adaptations, grown = 0, 0, 0
        while attempt <= self.retries:
            try:
                resp = self._post(
                    f"{self.base_url}/chat/completions", headers=headers, json=payload,
                    timeout=(10.0, self.timeout),
                )
            except requests.RequestException as exc:
                last_error = f"network error: {exc}"
            else:
                if resp.status_code == 200:
                    try:
                        choice = resp.json()["choices"][0]
                        content = choice["message"]["content"] or ""
                    except (KeyError, IndexError, ValueError) as exc:
                        raise LLMError(f"Unexpected response from the model server: {exc}") from exc
                    # Reasoning models spend part of the budget on hidden reasoning: a reply cut
                    # off by the limit (often empty) is retried with a larger budget.
                    budget_key = "max_tokens" if "max_tokens" in payload else "max_completion_tokens"
                    if (choice.get("finish_reason") == "length" and grown < 2
                            and payload.get(budget_key, 0) < _MAX_BUDGET):
                        payload[budget_key] = min(_MAX_BUDGET, int(payload[budget_key]) * 4)
                        grown += 1
                        logger.info("Model reply cut off; retrying with %s=%s", budget_key, payload[budget_key])
                        continue
                    return _THINK_RE.sub("", content).strip()
                body = resp.text[:300]
                last_error = f"HTTP {resp.status_code}: {body}"
                if resp.status_code == 404 and model != self.model:
                    logger.warning("Model %s not found on server (404); falling back to base model %s", model, self.model)
                    model = self.model
                    payload["model"] = self.model
                    continue
                if adaptations < 3 and resp.status_code == 400:
                    if "temperature" in body and "temperature" in payload:
                        self._no_temperature.add(model)
                        payload.pop("temperature", None)
                        adaptations += 1
                        continue
                    if "max_tokens" in body and "max_tokens" in payload:
                        payload["max_completion_tokens"] = payload.pop("max_tokens")
                        adaptations += 1
                        continue
                if resp.status_code not in _RETRYABLE:
                    break
            if attempt < self.retries:
                time.sleep(1.5 * (attempt + 1))
            attempt += 1
        logger.warning("LLM call failed (%s): %s", model, last_error)
        raise LLMError(last_error or "The model call failed.")

    def chat_json(self, messages: List[Dict[str, str]], **kwargs: Any) -> Dict[str, Any]:
        """Chat call that must return a JSON object; one corrective retry on bad JSON."""
        text = self.chat(messages, json_mode=True, **kwargs)
        try:
            return parse_json_reply(text)
        except LLMError:
            retry = messages + [
                {"role": "assistant", "content": text},
                {"role": "user", "content": "Your reply was not a valid JSON object. Reply again with only the JSON object."},
            ]
            return parse_json_reply(self.chat(retry, json_mode=True, **kwargs))

    def _chat_anthropic_stream(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> Generator[str, None, None]:
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "anthropic-beta": "prompt-caching-2024-07-31",
            "content-type": "application/json",
        }
        system_prompt = ""
        claude_messages: List[Dict[str, str]] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                system_prompt = f"{system_prompt}\n\n{content}".strip() if system_prompt else content
            elif role in ("user", "assistant"):
                if not content:
                    continue
                if claude_messages and claude_messages[-1]["role"] == role:
                    claude_messages[-1]["content"] += f"\n\n{content}"
                else:
                    claude_messages.append({"role": role, "content": content})

        if not claude_messages:
            claude_messages = [{"role": "user", "content": "Hello"}]

        payload: Dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": claude_messages,
            "stream": True,
        }
        if system_prompt:
            if len(system_prompt) >= 1000:
                payload["system"] = [
                    {
                        "type": "text",
                        "text": system_prompt,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            else:
                payload["system"] = system_prompt
        if model not in self._no_temperature and 0.0 < temperature <= 1.0:
            payload["temperature"] = temperature

        url = f"{self.base_url}/v1/messages" if not self.base_url.endswith("/v1/messages") else self.base_url

        try:
            resp = self._post(url, headers=headers, json=payload, timeout=(10.0, self.timeout), stream=True)
        except requests.RequestException as exc:
            raise LLMError(f"network error: {exc}") from exc

        if resp.status_code != 200:
            body = resp.text[:400]
            if resp.status_code == 404 and model != self.model:
                logger.warning("Anthropic model %s not found (404); falling back to base model %s for stream", model, self.model)
                yield from self._chat_anthropic_stream(self.model, messages, temperature, max_tokens)
                return
            # Newer Claude models reject temperature; drop it and retry once without streaming.
            if resp.status_code == 400 and "temperature" in body:
                self._no_temperature.add(model)
                payload.pop("temperature", None)
                payload.pop("stream", None)
                try:
                    resp2 = self._post(url, headers=headers, json=payload, timeout=(10.0, self.timeout))
                except requests.RequestException as exc2:
                    raise LLMError(f"network error: {exc2}") from exc2
                if resp2.status_code == 200:
                    data = resp2.json()
                    text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
                    yield _THINK_RE.sub("", text).strip()
                    return
                raise LLMError(f"HTTP {resp2.status_code}: {resp2.text[:400]}")
            raise LLMError(f"HTTP {resp.status_code}: {body}")

        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = raw_line if isinstance(raw_line, str) else raw_line.decode("utf-8")
            if line.startswith("data: "):
                data_str = line[6:].strip()
                if not data_str or data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                except Exception:
                    continue
                evt_type = event.get("type")
                if evt_type == "content_block_delta":
                    delta = event.get("delta", {})
                    if delta.get("type") == "text_delta":
                        text = delta.get("text", "")
                        if text:
                            yield text
                elif evt_type == "message_stop":
                    break

    def _chat_openai_stream(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> Generator[str, None, None]:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if model not in self._no_temperature and 0.0 < temperature <= 1.0:
            payload["temperature"] = temperature
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url}/chat/completions"
        try:
            resp = self._post(url, headers=headers, json=payload, timeout=(10.0, self.timeout), stream=True)
        except requests.RequestException as exc:
            raise LLMError(f"network error: {exc}") from exc

        if resp.status_code != 200:
            body = resp.text[:400]
            if resp.status_code == 404 and model != self.model:
                logger.warning("Model %s not found (404); falling back to base model %s for stream", model, self.model)
                yield from self._chat_openai_stream(self.model, messages, temperature, max_tokens)
                return
            raise LLMError(f"HTTP {resp.status_code}: {body}")

        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = raw_line if isinstance(raw_line, str) else raw_line.decode("utf-8")
            if line.startswith("data: "):
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                    choices = event.get("choices", [])
                    if choices:
                        delta = choices[0].get("delta", {})
                        content = delta.get("content", "")
                        if content:
                            yield content
                except Exception:
                    continue

    def chat_stream(
        self,
        messages: List[Dict[str, str]],
        *,
        fast: bool = False,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
    ) -> Generator[str, None, None]:
        if max_tokens is None:
            max_tokens = _get_llm_max_tokens()
        if not self.configured:
            raise LLMError("No language model is configured (set LLM_BASE_URL / LLM_MODEL).")
        model = self.fast_model if fast else self.model
        if self.provider == "anthropic":
            yield from self._chat_anthropic_stream(model, messages, temperature, max_tokens)
        else:
            yield from self._chat_openai_stream(model, messages, temperature, max_tokens)


_shared: Optional[LLMClient] = None
_lock = threading.Lock()

# Track last signature to detect config changes at runtime
_last_config_sig: str = ""


def _config_signature() -> str:
    """Return a string that changes whenever any live LLM setting changes."""
    try:
        from src.core.dynamic_config import get_setting
        parts = [
            str(get_setting("llm_base_url", "")),
            str(get_setting("llm_model", "")),
            str(get_setting("llm_fast_model", "")),
            str(get_setting("llm_provider", "")),
            str(get_setting("llm_timeout_sec", "")),
            str(get_setting("llm_max_tokens", "")),
        ]
        return "|".join(parts)
    except Exception:
        return ""


def get_llm() -> LLMClient:
    """Return the shared LLM client, rebuilding it on-the-fly when config changes."""
    global _shared, _last_config_sig
    sig = _config_signature()
    if _shared is None or (sig and sig != _last_config_sig):
        with _lock:
            new_sig = _config_signature()
            if _shared is None or (new_sig and new_sig != _last_config_sig):
                try:
                    from src.core.dynamic_config import get_setting
                    _shared = LLMClient(
                        base_url=str(get_setting("llm_base_url", LLM_BASE_URL) or LLM_BASE_URL),
                        api_key=str(get_setting("llm_api_key", LLM_API_KEY) or LLM_API_KEY),
                        model=str(get_setting("llm_model", LLM_MODEL) or LLM_MODEL),
                        fast_model=str(get_setting("llm_fast_model", LLM_FAST_MODEL) or LLM_FAST_MODEL),
                        timeout=float(get_setting("llm_timeout_sec", LLM_TIMEOUT_SEC) or LLM_TIMEOUT_SEC),
                        provider=str(get_setting("llm_provider", LLM_PROVIDER) or LLM_PROVIDER) or None,
                    )
                except Exception:
                    if _shared is None:
                        _shared = LLMClient()
                _last_config_sig = new_sig
    return _shared


def reset_llm_client() -> None:
    """Force-rebuild the shared LLM client on the next call. Called after config change."""
    global _shared, _last_config_sig
    with _lock:
        _shared = None
        _last_config_sig = ""
