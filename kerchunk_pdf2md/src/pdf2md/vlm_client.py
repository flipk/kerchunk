"""Vision LLM HTTP client supporting OpenAI/Gemini (/v1/chat/completions) and Ollama (/api/chat)."""

from __future__ import annotations

import base64
import io
import logging
import random
import time
from dataclasses import dataclass
from typing import Any

import httpx
from PIL import Image

from pdf2md.config import VLMConfig

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class VLMError(RuntimeError):
    """Raised when a Vision LLM API call fails."""

    def __init__(
        self,
        message: str,
        *,
        reasoning: str | None = None,
        latency_sec: float = 0.0,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> None:
        super().__init__(message)
        self.reasoning = reasoning
        self.latency_sec = latency_sec
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens


@dataclass(frozen=True, slots=True)
class VLMResponse:
    """Result of a single Vision LLM transcription call."""

    content: str
    model: str
    latency_sec: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning: str | None = None


@dataclass(frozen=True, slots=True)
class ProbeResult:
    """Result of the preflight connectivity and vision capability check."""

    ok: bool
    base_url: str
    model: str
    latency_sec: float
    response_preview: str
    models_endpoint_ok: bool


def _make_probe_png() -> bytes:
    """Generate a tiny 16x16 PNG in memory for vision preflight testing."""
    img = Image.new("RGB", (16, 16), color=(240, 240, 240))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _extract_message_text(data: dict[str, Any]) -> str:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise VLMError(f"Unexpected VLM response (missing choices): {data!r}")
    message = choices[0].get("message", {})
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
        return "\n".join(parts).strip()
    raise VLMError(f"Unexpected VLM message content format: {content!r}")


def _extract_reasoning_text(data: dict[str, Any]) -> str | None:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    message = choices[0].get("message", {})
    for key in ("reasoning", "thinking", "reasoning_content"):
        val = message.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _extract_ollama_message_text(data: dict[str, Any]) -> str:
    message = data.get("message")
    if not isinstance(message, dict):
        raise VLMError(f"Unexpected Ollama VLM response (missing message): {data!r}")
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    raise VLMError(f"Unexpected Ollama VLM message content format: {content!r}")


def _extract_ollama_reasoning_text(data: dict[str, Any]) -> str | None:
    message = data.get("message")
    if not isinstance(message, dict):
        return None
    for key in ("thinking", "reasoning", "reasoning_content"):
        val = message.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _extract_usage(data: dict[str, Any], *, is_ollama: bool) -> tuple[int | None, int | None]:
    if is_ollama:
        return data.get("prompt_eval_count"), data.get("eval_count")
    usage = data.get("usage") or {}
    return usage.get("prompt_tokens"), usage.get("completion_tokens")


def _derive_ollama_host(base_url: str) -> str:
    url = base_url.rstrip("/")
    if url.endswith("/v1"):
        return url[:-3]
    return url


class VLMClient:
    """OpenAI-compatible Vision LLM HTTP client."""

    def __init__(
        self,
        config: VLMConfig,
        *,
        max_retries: int | None = None,
        backoff_base_sec: float = 1.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.config = config
        self.max_retries = config.max_retries if max_retries is None else max_retries
        self.backoff_base_sec = backoff_base_sec
        self._owns_client = client is None

        if client is not None:
            self._client = client
        else:
            headers = {"Content-Type": "application/json"}
            if config.api_key:
                headers["Authorization"] = f"Bearer {config.api_key}"
            verify: bool | str = config.ca_bundle if config.ca_bundle else config.verify_ssl
            timeout = httpx.Timeout(config.timeout_sec, connect=min(30.0, config.timeout_sec))
            self._client = httpx.Client(headers=headers, verify=verify, timeout=timeout)

    def __enter__(self) -> VLMClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _sleep_backoff(self, attempt: int) -> None:
        delay = self.backoff_base_sec * (2**attempt) + random.uniform(0.0, 0.5)
        time.sleep(delay)

    def transcribe_image(
        self,
        image_bytes: bytes,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
        json_schema: dict[str, Any] | None = None,
        json_schema_name: str = "response",
    ) -> VLMResponse:
        """Send a base64-encoded PNG to the configured VLM chat endpoint and return the transcription."""
        b64_png = base64.b64encode(image_bytes).decode("ascii")
        effective_max_tokens = max_tokens if max_tokens is not None else self.config.max_tokens
        effective_temp = temperature if temperature is not None else self.config.temperature
        is_ollama = self.config.api_format == "ollama"

        if is_ollama:
            url = f"{_derive_ollama_host(self.config.base_url)}/api/chat"
            options: dict[str, Any] = {
                "temperature": effective_temp,
                "frequency_penalty": self.config.frequency_penalty,
                "presence_penalty": self.config.presence_penalty,
                "num_predict": effective_max_tokens,
            }
            if self.config.repeat_penalty is not None:
                options["repeat_penalty"] = self.config.repeat_penalty
            if self.config.repeat_last_n is not None:
                options["repeat_last_n"] = self.config.repeat_last_n
            payload: dict[str, Any] = {
                "model": self.config.model,
                "stream": False,
                "think": self.config.thinking,
                "options": options,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": user_prompt,
                        "images": [b64_png],
                    },
                ],
            }
            if json_schema is not None:
                payload["format"] = json_schema
        else:
            url = f"{self.config.base_url.rstrip('/')}/chat/completions"
            payload = {
                "model": self.config.model,
                "temperature": effective_temp,
                "max_tokens": effective_max_tokens,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64_png}"},
                            },
                        ],
                    },
                ],
            }
            if self.config.api_format != "gemini":
                payload["frequency_penalty"] = self.config.frequency_penalty
                payload["presence_penalty"] = self.config.presence_penalty
            if self.config.repetition_penalty is not None:
                payload["repetition_penalty"] = self.config.repetition_penalty
            if not self.config.thinking:
                payload["chat_template_kwargs"] = {"enable_thinking":False}
            if json_schema is not None:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": json_schema_name,
                        "strict": True,
                        "schema": json_schema,
                    },
                }

        last_error: Exception | None = None
        empty_attempts = 0
        max_empty_retries = 1
        for attempt in range(self.max_retries + 1):
            start = time.perf_counter()
            try:
                resp = self._client.post(url, json=payload)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    logger.warning(
                        "VLM request transport error (attempt %d/%d): %s",
                        attempt + 1,
                        self.max_retries + 1,
                        exc,
                    )
                    self._sleep_backoff(attempt)
                    continue
                raise VLMError(
                    f"Failed to reach VLM endpoint {url} after {self.max_retries + 1} attempts: {exc}"
                ) from exc

            latency = time.perf_counter() - start
            if resp.status_code in RETRYABLE_STATUS_CODES:
                snippet = resp.text[:300]
                last_error = VLMError(f"HTTP {resp.status_code}: {snippet}")
                if attempt < self.max_retries:
                    logger.warning(
                        "VLM endpoint returned HTTP %d (attempt %d/%d), retrying...",
                        resp.status_code,
                        attempt + 1,
                        self.max_retries + 1,
                    )
                    self._sleep_backoff(attempt)
                    continue
                raise VLMError(
                    f"VLM endpoint {url} returned HTTP {resp.status_code} after "
                    f"{self.max_retries + 1} attempts: {snippet}"
                )

            if resp.status_code >= 400:
                snippet = resp.text[:500]
                raise VLMError(
                    f"VLM endpoint {url} rejected request with HTTP {resp.status_code}: {snippet}"
                )

            try:
                data = resp.json()
            except ValueError as exc:
                raise VLMError(
                    f"VLM endpoint {url} returned non-JSON response: {resp.text[:300]!r}"
                ) from exc

            content = (
                _extract_ollama_message_text(data) if is_ollama else _extract_message_text(data)
            )
            reasoning = (
                _extract_ollama_reasoning_text(data) if is_ollama else _extract_reasoning_text(data)
            )
            prompt_tokens, completion_tokens = _extract_usage(data, is_ollama=is_ollama)
            if not content.strip():
                empty_attempts += 1
                last_error = VLMError(
                    "VLM returned empty transcription content",
                    reasoning=reasoning,
                    latency_sec=latency,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )
                if empty_attempts <= max_empty_retries and attempt < self.max_retries:
                    retry_temp = max(effective_temp, 0.5)
                    if is_ollama:
                        payload["options"]["temperature"] = retry_temp
                    else:
                        payload["temperature"] = retry_temp
                    logger.warning(
                        "VLM returned empty content (empty attempt %d/%d), retrying with temperature=%.2f...",
                        empty_attempts,
                        max_empty_retries + 1,
                        retry_temp,
                    )
                    self._sleep_backoff(attempt)
                    continue
                raise VLMError(
                    f"VLM endpoint {url} returned empty transcription content after "
                    f"{empty_attempts} attempts",
                    reasoning=reasoning,
                    latency_sec=latency,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )
            return VLMResponse(
                content=content,
                model=str(data.get("model") or self.config.model),
                latency_sec=latency,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                reasoning=reasoning,
            )

        raise VLMError(f"VLM request failed: {last_error}")

    def unload_ollama(self) -> bool:
        """Ask Ollama to unload the active model from VRAM (keep_alive=0)."""
        host = _derive_ollama_host(self.config.base_url)
        url = f"{host}/api/generate"
        payload = {"model": self.config.model, "keep_alive": 0}
        try:
            resp = self._client.post(url, json=payload, timeout=30.0)
            if resp.status_code == 200:
                logger.info("Unloaded Ollama model %s from VRAM", self.config.model)
                return True
            logger.warning(
                "Ollama unload at %s returned HTTP %d: %s",
                url,
                resp.status_code,
                resp.text[:200],
            )
            return False
        except httpx.HTTPError as exc:
            logger.warning("Failed to unload Ollama model at %s: %s", url, exc)
            return False

    def check(self) -> ProbeResult:
        """Verify endpoint reachability, auth/TLS, and base64 PNG vision support."""
        is_ollama = self.config.api_format == "ollama"
        if is_ollama:
            models_url = f"{_derive_ollama_host(self.config.base_url)}/api/tags"
        else:
            models_url = f"{self.config.base_url.rstrip('/')}/models"
        models_endpoint_ok = False

        try:
            resp = self._client.get(models_url, timeout=min(30.0, self.config.timeout_sec))
            if resp.status_code == 200:
                models_endpoint_ok = True
                data = resp.json()
                if is_ollama:
                    model_ids = [
                        str(item.get("name") or item.get("model"))
                        for item in data.get("models", [])
                        if isinstance(item, dict) and (item.get("name") or item.get("model"))
                    ]
                else:
                    model_ids = [
                        str(item.get("id"))
                        for item in data.get("data", [])
                        if isinstance(item, dict) and item.get("id")
                    ]
                if model_ids and self.config.model not in model_ids:
                    available = ", ".join(model_ids[:20])
                    raise VLMError(
                        f"Model {self.config.model!r} was not found at {models_url}. "
                        f"Available models: {available}"
                    )
            elif resp.status_code in {401, 403}:
                raise VLMError(
                    f"Authentication failed at {models_url} (HTTP {resp.status_code}). "
                    "Check api_key / PDF2MD_API_KEY."
                )
            elif resp.status_code not in {404, 405, 501}:
                logger.debug("GET %s returned HTTP %d; continuing to vision probe", models_url, resp.status_code)
        except httpx.HTTPError as exc:
            raise VLMError(
                f"Cannot reach VLM endpoint {models_url}: {exc}. "
                "Check base_url, network connectivity, and TLS/ca_bundle settings."
            ) from exc

        probe_png = _make_probe_png()
        result = self.transcribe_image(
            probe_png,
            system_prompt="You are a connectivity test.",
            user_prompt="Reply with the single word OK.",
            max_tokens=256,
            temperature=0.0,
        )
        preview = result.content.replace("\n", " ")[:80]
        return ProbeResult(
            ok=True,
            base_url=self.config.base_url,
            model=result.model,
            latency_sec=result.latency_sec,
            response_preview=preview,
            models_endpoint_ok=models_endpoint_ok,
        )
