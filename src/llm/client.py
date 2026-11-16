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
from typing import Any, Dict, List, Optional

import requests

from src.config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_FAST_MODEL,
    LLM_MAX_TOKENS,
    LLM_MODEL,
    LLM_TIMEOUT_SEC,
)

logger = logging.getLogger("llm")

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)
_THINK_RE = re.compile(r"<\s*(think|thinking|reasoning)\s*>.*?</\s*\1\s*>", re.IGNORECASE | re.DOTALL)
_RETRYABLE = (408, 409, 429, 500, 502, 503, 504)
_MAX_BUDGET = 16000


class LLMError(RuntimeError):
    """The model could not be reached or did not return a usable reply."""


def parse_json_reply(text: str) -> Dict[str, Any]:
    """Parse a JSON object from a model reply (tolerates code fences and stray prose)."""
    cleaned = _FENCE_RE.sub("", _THINK_RE.sub("", text or "")).strip()
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise LLMError("The model reply is not JSON.")
        try:
            value = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError as exc:
            raise LLMError(f"The model reply is not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise LLMError("The model reply is JSON but not an object.")
    return value


class LLMClient:
    def __init__(
        self,
        base_url: str = LLM_BASE_URL,
        api_key: str = LLM_API_KEY,
        model: str = LLM_MODEL,
        fast_model: str = LLM_FAST_MODEL,
        timeout: float = LLM_TIMEOUT_SEC,
        retries: int = 2,
    ):
        self.base_url = (base_url or "").rstrip("/")
        self.api_key = api_key or ""
        self.model = model
        self.fast_model = fast_model or model
        self.timeout = timeout
        self.retries = retries
        # Some models reject a temperature; remember that per model instead of failing every call.
        self._no_temperature: set = set()

    @property
    def configured(self) -> bool:
        if not (self.base_url and self.model):
            return False
        return bool(self.api_key) or "api.openai.com" not in self.base_url

    def chat(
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
        model = self.fast_model if fast else self.model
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
                resp = requests.post(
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


_shared: Optional[LLMClient] = None
_lock = threading.Lock()


def get_llm() -> LLMClient:
    global _shared
    if _shared is None:
        with _lock:
            if _shared is None:
                _shared = LLMClient()
    return _shared
