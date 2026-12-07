"""Tests for pdf2md.vlm_client."""

from __future__ import annotations

import json

import httpx
import pytest

from pdf2md.config import VLMConfig
from pdf2md.vlm_client import VLMClient, VLMError, _derive_ollama_host, _make_probe_png


def _make_config(**overrides: object) -> VLMConfig:
    defaults = {
        "profile": "home",
        "base_url": "http://localhost:11434/v1",
        "model": "qwen3.8:27b",
        "api_key": "ollama",
        "workers": 1,
        "timeout_sec": 30.0,
        "max_image_dim": 1600,
        "unload_after_ollama": True,
        "verify_ssl": True,
        "ca_bundle": None,
    }
    defaults.update(overrides)
    return VLMConfig(**defaults)  # type: ignore[arg-type]


def test_derive_ollama_host() -> None:
    assert _derive_ollama_host("http://localhost:11434/v1") == "http://localhost:11434"
    assert _derive_ollama_host("http://localhost:11434/v1/") == "http://localhost:11434"
    assert _derive_ollama_host("http://localhost:11434") == "http://localhost:11434"


def test_check_and_unload_success() -> None:
    seen_requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append((request.method, str(request.url)))
        if request.url.path.endswith("/v1/models"):
            return httpx.Response(200, json={"data": [{"id": "qwen3.8:27b"}]})
        if request.url.path.endswith("/v1/chat/completions"):
            body = json.loads(request.content.decode("utf-8"))
            assert body["model"] == "qwen3.8:27b"
            user_content = body["messages"][1]["content"]
            assert user_content[1]["image_url"]["url"].startswith("data:image/png;base64,")
            return httpx.Response(
                200,
                json={
                    "model": "qwen3.8:27b",
                    "choices": [{"message": {"content": "OK"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 1},
                },
            )
        if request.url.path.endswith("/api/generate"):
            body = json.loads(request.content.decode("utf-8"))
            assert body == {"model": "qwen3.8:27b", "keep_alive": 0}
            return httpx.Response(200, json={"done": True})
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    with VLMClient(_make_config(), client=http_client, backoff_base_sec=0.0) as client:
        probe = client.check()
        assert probe.ok is True
        assert probe.models_endpoint_ok is True
        assert probe.response_preview == "OK"
        assert client.unload_ollama() is True

    http_client.close()
    assert len(seen_requests) == 3


def test_check_fails_when_model_missing() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/v1/models"):
            return httpx.Response(200, json={"data": [{"id": "other-model"}]})
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    with VLMClient(_make_config(), client=http_client) as client:
        with pytest.raises(VLMError, match="not found"):
            client.check()
    http_client.close()


def test_transcribe_retries_on_503() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(503, text="busy")
        return httpx.Response(
            200,
            json={
                "model": "qwen3.8:27b",
                "choices": [{"message": {"content": "transcribed"}}],
            },
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    with VLMClient(_make_config(), client=http_client, max_retries=3, backoff_base_sec=0.0) as client:
        resp = client.transcribe_image(
            _make_probe_png(),
            system_prompt="sys",
            user_prompt="usr",
        )
        assert resp.content == "transcribed"
        assert attempts == 3
    http_client.close()


def test_vlm_client_uses_config_max_retries() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503, text="busy")

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    with VLMClient(_make_config(max_retries=1), client=http_client, backoff_base_sec=0.0) as client:
        assert client.max_retries == 1
        with pytest.raises(VLMError, match="2 attempts"):
            client.transcribe_image(
                _make_probe_png(),
                system_prompt="sys",
                user_prompt="usr",
            )
    http_client.close()
    assert attempts == 2
