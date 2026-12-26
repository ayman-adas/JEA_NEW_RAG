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
    LLM_FALLBACK_API_KEY,
    LLM_FALLBACK_BASE_URL,
    LLM_FALLBACK_MODEL,
    LLM_FALLBACK_PROVIDER,
    LLM_FAST_MODEL,
    LLM_MAX_TOKENS,
    LLM_MODEL,
    LLM_PROVIDER,
    LLM_TIMEOUT_SEC,
)

logger = logging.getLogger("llm")

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)
_THINK_RE = re.compile(r"<\s*(think|thinking|reasoning)\s*>.*?</\s*\1\s*>", re.IGNORECASE | re.DOTALL)
_RETRYABLE = (408, 409, 429, 500, 502, 503, 504)
_MAX_BUDGET = 16000
_QWEN4_CLAUDE_MARKER = "[CLAUDE-PARITY BEHAVIORAL LAYER]"
_QWEN4_CLAUDE_SYSTEM_PROMPT = (
    f"\n\n{_QWEN4_CLAUDE_MARKER}\n"
    "Operate with the analytical rigor, restraint, honesty, and structural precision of Claude Sonnet:\n"
    "1. Strict Evidence Grounding: State facts, numbers, dates, percentages, fees, and conditions ONLY when explicitly written in the supplied sources. Never extrapolate, guess, merge rules across categories/years/programs, or fabricate quotes or citations. If a fact is absent, state so plainly.\n"
    "2. Meticulous Table & Fine-Print Precision: Inspect every table column header, row label, age/year bracket, footnote, asterisk, and exclusion or exception clause without omitting critical qualifiers.\n"
    "3. Direct, Zero-Fluff Peer Tone: Lead immediately with the answer; avoid conversational filler, self-referential AI disclaimers, unnecessary apologies, and generic closings.\n"
    "4. Exact Output Contract Discipline: Follow the requested output schema strictly. When JSON is requested, return ONLY one valid raw JSON object matching the schema—no markdown fences, no leaked reasoning, and no trailing prose."
)


class LLMError(RuntimeError):
    """The model could not be reached or did not return a usable reply."""


class LLMTruncatedError(LLMError):
    """The model output was cut off by max_tokens / length limit."""


def _parse_json_reply_meta(text: str) -> tuple[Dict[str, Any], bool]:
    """Parse a JSON object from a model reply, returning (dict, was_truncated)."""
    cleaned = _FENCE_RE.sub("", _THINK_RE.sub("", text or "")).strip()
    try:
        value = json.loads(cleaned)
        if not isinstance(value, dict):
            raise LLMError("The model reply is JSON but not an object.")
        return value, False
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start >= 0 and end > start:
            try:
                value = json.loads(cleaned[start:end + 1])
                if not isinstance(value, dict):
                    raise LLMError("The model reply is JSON but not an object.")
                return value, False
            except json.JSONDecodeError:
                pass

        # Fallback: Truncated JSON containing "answer": "..."
        ans_match = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)', cleaned)
        if ans_match:
            raw_ans = ans_match.group(1)
            try:
                extracted = json.loads(f'"{raw_ans}"')
            except Exception:
                extracted = raw_ans
            return {"action": "answer", "answer": extracted, "claims": [], "transfer": None}, True
        raise LLMError("The model reply is not JSON.")


def parse_json_reply(text: str) -> Dict[str, Any]:
    """Parse a JSON object from a model reply (tolerates code fences, stray prose, and truncated JSON)."""
    value, _ = _parse_json_reply_meta(text)
    return value


def stream_json_answer_field(token_stream: Generator[str, None, None]) -> Generator[str, None, None]:
    """Yield answer text tokens from a streamed JSON response {"action": "...", "answer": "..."} as they arrive.

    Raises LLMTruncatedError if the stream ends inside the JSON "answer" string before its closing quote.
    """
    buffer = ""
    in_answer = False
    saw_answer_start = False
    saw_answer_end = False
    plain_mode = False
    escape = False
    unicode_buf: Optional[str] = None

    _SIMPLE_ESCAPES = {
        "n": "\n",
        "r": "\r",
        "t": "\t",
        "b": "\b",
        "f": "\f",
        '"': '"',
        "\\": "\\",
        "/": "/",
    }

    def _consume_chars(chars: str):
        nonlocal in_answer, saw_answer_end, escape, unicode_buf
        out: List[str] = []
        for char in chars:
            if unicode_buf is not None:
                unicode_buf += char
                if len(unicode_buf) == 4:
                    try:
                        out.append(chr(int(unicode_buf, 16)))
                    except ValueError:
                        out.append("\\u" + unicode_buf)
                    unicode_buf = None
                continue
            if escape:
                escape = False
                if char == "u":
                    unicode_buf = ""
                else:
                    out.append(_SIMPLE_ESCAPES.get(char, char))
                continue
            if char == "\\":
                escape = True
            elif char == '"':
                in_answer = False
                saw_answer_end = True
                break
            else:
                out.append(char)
        return out

    for chunk in token_stream:
        if not in_answer and not saw_answer_end:
            buffer += chunk
            match = re.search(r'"answer"\s*:\s*"', buffer)
            if match:
                in_answer = True
                saw_answer_start = True
                after = buffer[match.end():]
                buffer = ""
                for piece in _consume_chars(after):
                    yield piece
            elif len(buffer) > 60 and not buffer.lstrip().startswith("{"):
                in_answer = True
                plain_mode = True
                yield buffer
                buffer = ""
        elif in_answer:
            if plain_mode:
                yield chunk
            else:
                for piece in _consume_chars(chunk):
                    yield piece

    if saw_answer_start and in_answer and not saw_answer_end and not plain_mode:
        raise LLMTruncatedError("Streamed JSON answer was truncated before closing quote.")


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
        fallbacks: Optional[List[Dict[str, Any]]] = None,
    ):
        if provider:
            self.provider = provider.lower()
        elif LLM_PROVIDER == "qwen4" and (not base_url or base_url.rstrip("/") == LLM_BASE_URL):
            self.provider = "qwen4"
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
        # Thread-local persistent HTTP connection pooling (safe under concurrent requests)
        self._thread_local = threading.local()

        # Model router / fallback gateway targets
        if fallbacks is not None:
            self._fallback_configs = list(fallbacks)
        elif LLM_FALLBACK_MODEL or LLM_FALLBACK_BASE_URL:
            self._fallback_configs = [{
                "base_url": LLM_FALLBACK_BASE_URL or self.base_url,
                "api_key": LLM_FALLBACK_API_KEY or self.api_key,
                "model": LLM_FALLBACK_MODEL or self.model,
                "fast_model": LLM_FALLBACK_MODEL or self.fast_model,
                "provider": LLM_FALLBACK_PROVIDER or None,
                "timeout": timeout,
                "retries": 1,
            }]
        else:
            self._fallback_configs = []
        self._fallback_clients: Optional[List["LLMClient"]] = None

    def _get_fallback_clients(self) -> List["LLMClient"]:
        if self._fallback_clients is None:
            clients: List[LLMClient] = []
            for cfg in self._fallback_configs:
                c = LLMClient(
                    base_url=cfg.get("base_url", ""),
                    api_key=cfg.get("api_key", ""),
                    model=cfg.get("model", self.model),
                    fast_model=cfg.get("fast_model", cfg.get("model", self.model)),
                    timeout=float(cfg.get("timeout", self.timeout)),
                    retries=int(cfg.get("retries", 1)),
                    provider=cfg.get("provider"),
                    fallbacks=[],  # prevent recursive fallback chains
                )
                if c.configured:
                    clients.append(c)
            self._fallback_clients = clients
        return self._fallback_clients

    @property
    def configured(self) -> bool:
        if self.provider == "anthropic":
            return bool(self.api_key and self.model)
        if not (self.base_url and self.model):
            return False
        return bool(self.api_key) or "api.openai.com" not in self.base_url

    def _get_session(self) -> requests.Session:
        sess = getattr(self._thread_local, "session", None)
        if sess is None:
            sess = requests.Session()
            adapter = requests.adapters.HTTPAdapter(pool_connections=10, pool_maxsize=20, max_retries=1)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            self._thread_local.session = sess
        return sess

    def _reset_thread_session(self) -> None:
        sess = getattr(self._thread_local, "session", None)
        if sess is not None:
            try:
                sess.close()
            except Exception:
                pass
            self._thread_local.session = None

    def _post(self, *args, **kwargs):
        if getattr(self, "_thread_local", None) is not None and getattr(requests.post, "__code__", None) == requests.api.post.__code__:
            try:
                return self._get_session().post(*args, **kwargs)
            except requests.RequestException:
                self._reset_thread_session()
                raise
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
        attempt, grown = 0, 0
        while attempt <= self.retries:
            try:
                resp = self._post(url, headers=headers, json=payload, timeout=(5.0, self.timeout))
            except requests.RequestException as exc:
                last_error = f"network error: {exc}"
            else:
                if resp.status_code == 200:
                    data = resp.json()
                    if (data.get("stop_reason") == "max_tokens" and grown < 2
                            and payload.get("max_tokens", 0) < _MAX_BUDGET):
                        payload["max_tokens"] = min(_MAX_BUDGET, int(payload["max_tokens"]) * 4)
                        grown += 1
                        logger.info("Anthropic reply cut off by max_tokens; retrying with max_tokens=%s",
                                    payload["max_tokens"])
                        continue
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

    def _prepare_messages(self, messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """Inject the Claude-parity behavioral layer ONLY into the system prompt for qwen4."""
        if self.provider != "qwen4":
            return messages
        updated: List[Dict[str, str]] = []
        has_system = False
        for msg in messages:
            copied = dict(msg)
            if copied.get("role") == "system":
                has_system = True
                content = copied.get("content") or ""
                if _QWEN4_CLAUDE_MARKER not in content:
                    copied["content"] = f"{content}{_QWEN4_CLAUDE_SYSTEM_PROMPT}".strip()
            updated.append(copied)
        if not has_system:
            updated.insert(0, {"role": "system", "content": _QWEN4_CLAUDE_SYSTEM_PROMPT.strip()})
        return updated

    def _openai_headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.provider == "qwen4" or "ngrok" in (self.base_url or "").lower():
            headers["ngrok-skip-browser-warning"] = "true"
        if self.provider == "qwen4":
            headers["X-Provider"] = "qwen"
        return headers

    def _chat_primary(
        self,
        messages: List[Dict[str, str]],
        *,
        json_mode: bool = False,
        fast: bool = False,
        temperature: float = 0.0,
        max_tokens: int = LLM_MAX_TOKENS,
    ) -> str:
        if not self.configured:
            raise LLMError("No language model is configured (set LLM_BASE_URL / LLM_MODEL).")
        messages = self._prepare_messages(messages)
        model = self.fast_model if fast else self.model
        if self.provider == "anthropic":
            return self._chat_anthropic(model, messages, temperature, max_tokens)
        payload: Dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens}
        if model not in self._no_temperature:
            payload["temperature"] = temperature
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = self._openai_headers()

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
                    cleaned = _THINK_RE.sub("", content).strip()
                    if not cleaned:
                        last_error = "Model returned an empty reply."
                        if model not in self._no_temperature and float(payload.get("temperature", 0.0)) == 0.0:
                            payload["temperature"] = 0.2
                        if attempt < self.retries:
                            attempt += 1
                            time.sleep(1.0 * attempt)
                            continue
                        raise LLMError(last_error)
                    return cleaned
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

    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        json_mode: bool = False,
        fast: bool = False,
        temperature: float = 0.0,
        max_tokens: int = LLM_MAX_TOKENS,
    ) -> str:
        try:
            return self._chat_primary(
                messages,
                json_mode=json_mode,
                fast=fast,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except LLMError as primary_exc:
            fallbacks = self._get_fallback_clients()
            if not fallbacks:
                raise
            for fb in fallbacks:
                try:
                    logger.warning(
                        "Primary LLM (%s/%s) failed (%s); routing to fallback (%s/%s)",
                        self.provider, self.model, primary_exc, fb.provider, fb.model,
                    )
                    return fb._chat_primary(
                        messages,
                        json_mode=json_mode,
                        fast=fast,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                except LLMError as fb_exc:
                    logger.warning("Fallback LLM (%s/%s) also failed: %s", fb.provider, fb.model, fb_exc)
                    primary_exc = fb_exc
            raise primary_exc

    def chat_json(self, messages: List[Dict[str, str]], **kwargs: Any) -> Dict[str, Any]:
        """Chat call that must return a JSON object; retries on truncation or bad JSON."""
        text = self.chat(messages, json_mode=True, **kwargs)
        try:
            parsed, was_truncated = _parse_json_reply_meta(text)
            if was_truncated:
                cur_budget = int(kwargs.get("max_tokens") or LLM_MAX_TOKENS or 4000)
                if cur_budget < _MAX_BUDGET:
                    bigger = min(_MAX_BUDGET, max(8000, cur_budget * 2))
                    logger.warning("chat_json received truncated JSON; retrying with max_tokens=%s", bigger)
                    retry_kwargs = {**kwargs, "max_tokens": bigger}
                    text2 = self.chat(messages, json_mode=True, **retry_kwargs)
                    parsed2, _ = _parse_json_reply_meta(text2)
                    return parsed2
            return parsed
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

        stop_reason = None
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
                elif evt_type == "message_delta":
                    delta = event.get("delta", {})
                    if delta.get("stop_reason"):
                        stop_reason = delta.get("stop_reason")
                elif evt_type == "message_stop":
                    break
        if stop_reason == "max_tokens":
            raise LLMTruncatedError(f"Anthropic stream cut off at max_tokens={max_tokens}")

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
        headers = self._openai_headers()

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

        finish_reason = None
        saw_sse = False
        raw_lines: List[str] = []
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = raw_line if isinstance(raw_line, str) else raw_line.decode("utf-8")
            if line.startswith("data: "):
                saw_sse = True
                data_str = line[6:].strip()
                if not data_str or data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                    choices = event.get("choices", [])
                    if choices:
                        if choices[0].get("finish_reason"):
                            finish_reason = choices[0].get("finish_reason")
                        delta = choices[0].get("delta", {})
                        content = delta.get("content", "")
                        if content:
                            yield content
                except Exception:
                    continue
            elif not saw_sse:
                raw_lines.append(line)

        if not saw_sse and raw_lines:
            try:
                body = json.loads("".join(raw_lines))
                choice = (body.get("choices") or [{}])[0]
                if choice.get("finish_reason"):
                    finish_reason = choice.get("finish_reason")
                content = (choice.get("message") or {}).get("content") or ""
                cleaned = _THINK_RE.sub("", content).strip()
                if cleaned:
                    yield cleaned
            except Exception:
                pass
        if finish_reason == "length":
            raise LLMTruncatedError(f"OpenAI stream cut off at max_tokens={max_tokens}")

    def _chat_stream_primary(
        self,
        messages: List[Dict[str, str]],
        *,
        fast: bool = False,
        temperature: float = 0.0,
        max_tokens: int = LLM_MAX_TOKENS,
    ) -> Generator[str, None, None]:
        if not self.configured:
            raise LLMError("No language model is configured (set LLM_BASE_URL / LLM_MODEL).")
        messages = self._prepare_messages(messages)
        model = self.fast_model if fast else self.model
        if self.provider == "anthropic":
            yield from self._chat_anthropic_stream(model, messages, temperature, max_tokens)
        else:
            yield from self._chat_openai_stream(model, messages, temperature, max_tokens)

    def chat_stream(
        self,
        messages: List[Dict[str, str]],
        *,
        fast: bool = False,
        temperature: float = 0.0,
        max_tokens: int = LLM_MAX_TOKENS,
    ) -> Generator[str, None, None]:
        yielded = False
        try:
            for chunk in self._chat_stream_primary(
                messages, fast=fast, temperature=temperature, max_tokens=max_tokens
            ):
                yielded = True
                yield chunk
            return
        except LLMError as primary_exc:
            fallbacks = self._get_fallback_clients()
            if yielded or not fallbacks:
                raise
            for fb in fallbacks:
                try:
                    logger.warning(
                        "Primary stream (%s/%s) failed before first token (%s); routing to fallback (%s/%s)",
                        self.provider, self.model, primary_exc, fb.provider, fb.model,
                    )
                    yield from fb._chat_stream_primary(
                        messages, fast=fast, temperature=temperature, max_tokens=max_tokens
                    )
                    return
                except LLMError as fb_exc:
                    primary_exc = fb_exc
            raise primary_exc


_shared: Optional[LLMClient] = None
_lock = threading.Lock()


def get_llm() -> LLMClient:
    global _shared
    if _shared is None:
        with _lock:
            if _shared is None:
                _shared = LLMClient()
    return _shared


def reset_llm_client() -> None:
    """Reset the shared LLM client singleton (used for crash recovery)."""
    global _shared
    with _lock:
        _shared = None
