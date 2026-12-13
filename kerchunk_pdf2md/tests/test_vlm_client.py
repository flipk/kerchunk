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


def test_transcribe_payload_penalties_ollama_and_vllm() -> None:
    captured: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append((request.url.path, body))
        if request.url.path.endswith("/api/chat"):
            return httpx.Response(
                200,
                json={
                    "model": "qwen3-vl:8b",
                    "message": {
                        "role": "assistant",
                        "content": "ollama ok",
                        "thinking": "brief thought",
                    },
                    "prompt_eval_count": 42,
                    "eval_count": 17,
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "nemotron-3-550B",
                "choices": [{"message": {"content": "vllm ok"}}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 12},
            },
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        ollama_cfg = _make_config(
            api_format="ollama",
            model="qwen3-vl:8b",
            max_tokens=4096,
            temperature=0.2,
            frequency_penalty=0.4,
            presence_penalty=0.2,
            repeat_penalty=1.15,
            repeat_last_n=512,
            repetition_penalty=1.12,
        )
        with VLMClient(ollama_cfg, client=http_client, backoff_base_sec=0.0) as client:
            ollama_resp = client.transcribe_image(
                _make_probe_png(), system_prompt="sys", user_prompt="usr"
            )

        vllm_cfg = _make_config(
            api_format="openai",
            model="nemotron-3-550B",
            frequency_penalty=0.4,
            presence_penalty=0.2,
            repeat_penalty=1.15,
            repeat_last_n=512,
            repetition_penalty=1.12,
            unload_after_ollama=False,
        )
        with VLMClient(vllm_cfg, client=http_client, backoff_base_sec=0.0) as client:
            vllm_resp = client.transcribe_image(
                _make_probe_png(), system_prompt="sys", user_prompt="usr"
            )

        gemini_cfg = _make_config(
            api_format="gemini",
            model="gemini-4-carbon",
            frequency_penalty=0.4,
            presence_penalty=0.2,
            unload_after_ollama=False,
        )
        with VLMClient(gemini_cfg, client=http_client, backoff_base_sec=0.0) as client:
            gemini_resp = client.transcribe_image(
                _make_probe_png(), system_prompt="sys", user_prompt="usr"
            )
    finally:
        http_client.close()

    assert len(captured) == 3
    (ollama_path, ollama_payload), (vllm_path, vllm_payload), (gemini_path, gemini_payload) = captured

    assert ollama_path == "/api/chat"
    assert ollama_payload["stream"] is False
    assert ollama_payload["think"] is False
    assert ollama_payload["options"] == {
        "temperature": 0.2,
        "frequency_penalty": 0.4,
        "presence_penalty": 0.2,
        "num_predict": 4096,
        "repeat_penalty": 1.15,
        "repeat_last_n": 512,
    }
    assert "repetition_penalty" not in ollama_payload
    assert "temperature" not in ollama_payload
    user_msg = ollama_payload["messages"][1]
    assert user_msg["content"] == "usr"
    assert isinstance(user_msg["images"], list) and len(user_msg["images"]) == 1
    assert not user_msg["images"][0].startswith("data:")
    assert ollama_resp.content == "ollama ok"
    assert ollama_resp.reasoning == "brief thought"
    assert ollama_resp.prompt_tokens == 42
    assert ollama_resp.completion_tokens == 17

    assert vllm_path == "/v1/chat/completions"
    assert vllm_payload["frequency_penalty"] == 0.4
    assert vllm_payload["presence_penalty"] == 0.2
    assert vllm_payload["repetition_penalty"] == 1.12
    assert "options" not in vllm_payload
    assert "repeat_penalty" not in vllm_payload
    assert "repeat_last_n" not in vllm_payload
    assert "think" not in vllm_payload
    assert vllm_resp.content == "vllm ok"
    assert vllm_resp.prompt_tokens == 30
    assert vllm_resp.completion_tokens == 12

    assert gemini_path == "/v1/chat/completions"
    assert "frequency_penalty" not in gemini_payload
    assert "presence_penalty" not in gemini_payload
    assert "options" not in gemini_payload
    assert gemini_resp.content == "vllm ok"


def test_ollama_check_and_empty_retry() -> None:
    seen_temps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3-vl:8b"}]})
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            seen_temps.append(body["options"]["temperature"])
            if len(seen_temps) == 1:
                return httpx.Response(
                    200,
                    json={"model": "qwen3-vl:8b", "message": {"role": "assistant", "content": ""}},
                )
            return httpx.Response(
                200,
                json={"model": "qwen3-vl:8b", "message": {"role": "assistant", "content": "OK"}},
            )
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg = _make_config(api_format="ollama", model="qwen3-vl:8b", max_retries=2)
    with VLMClient(cfg, client=http_client, backoff_base_sec=0.0) as client:
        probe = client.check()
        assert probe.ok is True
        assert probe.models_endpoint_ok is True
        assert probe.response_preview == "OK"
    http_client.close()
    assert seen_temps == [0.0, 0.5]


def test_thinking_flag_payload_ollama_and_openai() -> None:
    captured: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append((request.url.path, body))
        if request.url.path.endswith("/api/chat"):
            return httpx.Response(
                200,
                json={"model": "qwen3-vl:8b", "message": {"role": "assistant", "content": "ok"}},
            )
        return httpx.Response(
            200,
            json={"model": "nemotron-3-550B", "choices": [{"message": {"content": "ok"}}]},
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        for api_format, thinking in [
            ("ollama", False),
            ("ollama", True),
            ("openai", False),
            ("openai", True),
        ]:
            cfg = _make_config(api_format=api_format, thinking=thinking)
            with VLMClient(cfg, client=http_client, backoff_base_sec=0.0) as client:
                client.transcribe_image(_make_probe_png(), system_prompt="sys", user_prompt="usr")
    finally:
        http_client.close()

    assert len(captured) == 4
    assert captured[0][1]["think"] is False
    assert captured[1][1]["think"] is True
    assert captured[2][1]["chat_template_kwargs"] == {"enable_thinking":False}
    assert "think" not in captured[2][1]
    assert "reasoning_effort" not in captured[2][1]
    assert "chat_template_kwargs" not in captured[3][1]
    assert "think" not in captured[3][1]


def test_json_schema_payload_ollama_and_openai() -> None:
    captured: list[tuple[str, dict]] = []
    schema = {
        "type": "object",
        "properties": {
            "reason": {"type": "string"},
            "type": {"type": "string", "enum": ["a", "b"]},
        },
        "required": ["reason", "type"],
        "additionalProperties": False,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append((request.url.path, body))
        if request.url.path.endswith("/api/chat"):
            return httpx.Response(
                200,
                json={"model": "qwen3-vl:8b", "message": {"role": "assistant", "content": "{}"}},
            )
        return httpx.Response(
            200,
            json={"model": "qwen3-vl:8b", "choices": [{"message": {"content": "{}"}}]},
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        for api_format in ("ollama", "openai"):
            cfg = _make_config(api_format=api_format, model="qwen3-vl:8b")
            with VLMClient(cfg, client=http_client, backoff_base_sec=0.0) as client:
                client.transcribe_image(
                    _make_probe_png(),
                    system_prompt="sys",
                    user_prompt="usr",
                    json_schema=schema,
                    json_schema_name="figure_classification",
                )
    finally:
        http_client.close()

    assert len(captured) == 2
    ollama_payload = captured[0][1]
    openai_payload = captured[1][1]

    assert ollama_payload["format"] == schema
    assert "response_format" not in ollama_payload

    assert openai_payload["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "figure_classification",
            "strict": True,
            "schema": schema,
        },
    }
    assert "format" not in openai_payload
