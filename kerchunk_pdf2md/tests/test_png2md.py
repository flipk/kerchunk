"""Tests for the png2md CLI tool, including --json output."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from pdf2md.cache import compute_cache_key
from pdf2md.config import VLMConfig
from pdf2md.png2md import main
from pdf2md.prompts import PROMPT_VERSION, get_figure_prompts
from pdf2md.vlm_client import VLMError, VLMResponse


def _make_config() -> VLMConfig:
    return VLMConfig(
        profile="home",
        base_url="http://localhost:11434/v1",
        model="qwen2.5vl:7b",
        api_key="dummy",
        workers=1,
        timeout_sec=180.0,
        max_image_dim=2048,
        verify_ssl=True,
        unload_after_ollama=False,
    )


def _mock_client_context(
    response: VLMResponse | list[VLMResponse] | None = None,
    error: VLMError | None = None,
):
    client = MagicMock()
    if error is not None:
        client.transcribe_image.side_effect = error
    elif isinstance(response, list):
        client.transcribe_image.side_effect = response
    else:
        client.transcribe_image.return_value = response

    ctx = MagicMock()
    ctx.__enter__.return_value = client
    ctx.__exit__.return_value = False
    return ctx


def test_png2md_json_default_path_and_schema(tmp_path: Path) -> None:
    image_path = tmp_path / "figure_1.png"
    image_bytes = b"\x89PNG\r\n\x1a\nfake-png-bytes"
    image_path.write_bytes(image_bytes)

    existing_json = tmp_path / "figure_1.json"
    existing_json.write_text('{"old": true}\n', encoding="utf-8")

    cls_response = VLMResponse(
        content='{"reason": "Shows interconnected functional blocks.", "type": "block_diagram"}',
        model="qwen2.5vl:7b",
        latency_sec=0.25,
        prompt_tokens=80,
        completion_tokens=15,
    )
    fig_response = VLMResponse(
        content="Block: A | Parent Block: Top-Level | Details: src\nConnection: A -> B",
        model="qwen2.5vl:7b",
        latency_sec=1.0,
        prompt_tokens=120,
        completion_tokens=45,
        reasoning="Identified two blocks.",
    )
    cfg = _make_config()
    sys_prompt, usr_prompt = get_figure_prompts(
        "block_diagram",
        section_heading="Clock Tree",
        caption="Figure 1",
        surrounding_text="See diagram.",
    )

    with (
        patch("pdf2md.png2md.load_config", return_value=cfg) as mock_load_config,
        patch(
            "pdf2md.png2md.VLMClient",
            return_value=_mock_client_context(response=[cls_response, fig_response]),
        ),
    ):
        rc = main(
            [
                str(image_path),
                "--json",
                "--profile",
                "home",
                "--section",
                "Clock Tree",
                "--caption",
                "Figure 1",
                "--context",
                "See diagram.",
            ]
        )

    assert rc == 0
    mock_load_config.assert_called_once_with(
        config_path=None,
        profile="home",
        cli_overrides={},
    )
    assert existing_json.is_file()

    data = json.loads(existing_json.read_text(encoding="utf-8"))
    expected_key = compute_cache_key(
        image_bytes,
        prompt_version=PROMPT_VERSION,
        doc_type="hardware",
        model_id="qwen2.5vl:7b",
        kind="figure",
    )
    assert data == {
        "cache_key": expected_key,
        "content": (
            "Shows interconnected functional blocks.\n\n"
            "Block: A | Parent Block: Top-Level | Details: src\nConnection: A -> B"
        ),
        "model": "qwen2.5vl:7b",
        "doc_type": "hardware",
        "prompt_version": PROMPT_VERSION,
        "kind": "figure",
        "latency_sec": 1.25,
        "prompt_tokens": 200,
        "completion_tokens": 60,
        "reasoning": "Identified two blocks.",
        "error": None,
        "image_path": str(image_path),
        "system_prompt": sys_prompt,
        "user_prompt": usr_prompt,
        "figure_type": "block_diagram",
        "classification_reason": "Shows interconnected functional blocks.",
    }


def test_png2md_json_output_override(tmp_path: Path) -> None:
    image_path = tmp_path / "fig.png"
    image_path.write_bytes(b"png-data")
    out_path = tmp_path / "nested" / "custom.json"

    response = VLMResponse(
        content="Table content",
        model="qwen2.5vl:7b",
        latency_sec=0.5,
    )

    with (
        patch("pdf2md.png2md.load_config", return_value=_make_config()),
        patch("pdf2md.png2md.VLMClient", return_value=_mock_client_context(response=response)),
    ):
        rc = main([str(image_path), "--json", "-o", str(out_path)])

    assert rc == 0
    assert out_path.is_file()
    assert not image_path.with_suffix(".json").exists()
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["content"] == "Table content"
    assert data["error"] is None


def test_png2md_json_writes_error_json_on_vlm_error(tmp_path: Path, capsys) -> None:
    image_path = tmp_path / "bad.png"
    image_path.write_bytes(b"png-data")

    err = VLMError(
        "timeout after 180s",
        reasoning="partial thought",
        latency_sec=180.0,
        prompt_tokens=200,
        completion_tokens=0,
    )

    with (
        patch("pdf2md.png2md.load_config", return_value=_make_config()),
        patch("pdf2md.png2md.VLMClient", return_value=_mock_client_context(error=err)),
    ):
        rc = main([str(image_path), "--json"])

    assert rc == 1
    captured = capsys.readouterr()
    assert "VLM error: timeout after 180s" in captured.err

    json_path = tmp_path / "bad.json"
    assert json_path.is_file()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["content"] == ""
    assert data["error"] == "timeout after 180s"
    assert data["reasoning"] == "partial thought"
    assert data["latency_sec"] == 180.0
    assert data["prompt_tokens"] == 200
    assert data["completion_tokens"] == 0
    assert data["model"] == "qwen2.5vl:7b"
    assert data["image_path"] == str(image_path)


def test_png2md_markdown_stdout_unchanged(tmp_path: Path, capsys) -> None:
    image_path = tmp_path / "fig.png"
    image_path.write_bytes(b"png-data")

    response = VLMResponse(
        content="Hello **world**",
        model="qwen2.5vl:7b",
        latency_sec=0.4,
    )

    with (
        patch("pdf2md.png2md.load_config", return_value=_make_config()),
        patch("pdf2md.png2md.VLMClient", return_value=_mock_client_context(response=response)),
    ):
        rc = main([str(image_path)])

    assert rc == 0
    captured = capsys.readouterr()
    assert captured.out == "Hello **world**\n"
    assert not image_path.with_suffix(".json").exists()


def test_png2md_noise_or_empty_skips_stage2_and_emits_notice(tmp_path: Path, capsys) -> None:
    image_path = tmp_path / "blank.png"
    image_path.write_bytes(b"png-data")

    cls_response = VLMResponse(
        content='{"reason": "Blank decorative border.", "type": "noise_or_empty"}',
        model="qwen2.5vl:7b",
        latency_sec=0.2,
    )
    mock_ctx = _mock_client_context(response=[cls_response])

    with (
        patch("pdf2md.png2md.load_config", return_value=_make_config()),
        patch("pdf2md.png2md.VLMClient", return_value=mock_ctx),
    ):
        rc = main([str(image_path)])

    assert rc == 0
    captured = capsys.readouterr()
    assert captured.out == "[noise_or_empty] Blank decorative border.\n"
    assert mock_ctx.__enter__.return_value.transcribe_image.call_count == 1


def test_png2md_single_stage_uses_one_call_and_handles_noise(tmp_path: Path, capsys) -> None:
    image_path = tmp_path / "fig.png"
    image_path.write_bytes(b"png-data")

    cfg = VLMConfig(
        profile="home",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model="gemini-4-carbon",
        api_key="dummy",
        workers=1,
        timeout_sec=180.0,
        max_image_dim=2048,
        verify_ssl=True,
        unload_after_ollama=False,
        api_format="gemini",
        two_stage=False,
    )
    resp = VLMResponse(
        content="Bitfield layout of GPIOx_MODER.\n\nRegister: GPIOx_MODER | Offset: 0x00 | Bits: 31:30 | Field: MODER15[1:0] | Access: rw | Reset: 0x0",
        model="gemini-4-carbon",
        latency_sec=0.8,
    )
    mock_ctx = _mock_client_context(response=[resp])

    with (
        patch("pdf2md.png2md.load_config", return_value=cfg),
        patch("pdf2md.png2md.VLMClient", return_value=mock_ctx),
    ):
        rc = main([str(image_path)])

    assert rc == 0
    assert mock_ctx.__enter__.return_value.transcribe_image.call_count == 1
    assert "GPIOx_MODER" in capsys.readouterr().out

    noise_resp = VLMResponse(
        content="[noise_or_empty] Decorative page header rule.",
        model="gemini-4-carbon",
        latency_sec=0.3,
    )
    noise_ctx = _mock_client_context(response=[noise_resp])
    with (
        patch("pdf2md.png2md.load_config", return_value=cfg),
        patch("pdf2md.png2md.VLMClient", return_value=noise_ctx),
    ):
        rc2 = main([str(image_path)])

    assert rc2 == 0
    assert noise_ctx.__enter__.return_value.transcribe_image.call_count == 1
    assert capsys.readouterr().out == "[noise_or_empty] Decorative page header rule.\n"
