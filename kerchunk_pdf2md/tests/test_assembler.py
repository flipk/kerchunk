"""Tests for pdf2md.assembler and end-to-end pdf2md.pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from pdf2md.assembler import _sanitize_vlm_markdown, assemble_document
from pdf2md.config import VLMConfig
from pdf2md.extractor import DocumentExtraction, PageExtraction, VLMWorkItem
from pdf2md.pipeline import convert_pdf
from pdf2md.vlm_client import VLMClient
from tests.test_triage import _create_sample_pdf


def test_sanitize_unwraps_fences_blockquoted_tables_and_image_links() -> None:
    raw = (
        "```markdown\n"
        "> | Mux | Source |\n"
        "> | --- | --- |\n"
        "> | 00 | PCLK |\n"
        "\n"
        "![diagram](fig1.png)\n"
        "```"
    )
    cleaned = _sanitize_vlm_markdown(raw)
    assert "```" not in cleaned
    assert "![" not in cleaned
    assert "| Mux | Source |" in cleaned
    assert not cleaned.startswith(">")


def test_assemble_document_emits_top_level_figures_and_failed_markers(tmp_path: Path) -> None:
    pdf_path = tmp_path / "dummy.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")

    fig_item = VLMWorkItem(
        item_id="fig001",
        kind="figure",
        page_num=1,
        bbox=(0, 0, 100, 100),
        image_path=tmp_path / "fig001.png",
        caption="Figure 1-1: Clock Tree",
    )
    bad_item = VLMWorkItem(
        item_id="bad002",
        kind="full_page",
        page_num=2,
        bbox=(0, 0, 612, 792),
        image_path=tmp_path / "bad002.png",
    )
    extraction = DocumentExtraction(
        pdf_path=pdf_path,
        total_pages=2,
        processed_pages=[1, 2],
        pages=[
            PageExtraction(
                page_num=1,
                triage="hybrid_figures",
                markdown="# Intro\n\n{{VLM_ITEM:fig001}}",
                vlm_items=[fig_item],
                table_count=1,
            ),
            PageExtraction(
                page_num=2,
                triage="full_page_vlm",
                markdown="{{VLM_ITEM:bad002}}",
                vlm_items=[bad_item],
            ),
        ],
        vlm_items=[fig_item, bad_item],
    )

    result = assemble_document(
        extraction,
        transcriptions={"fig001": "- `PCLK` drives prescaler\n\n| Sel | Clk |\n| --- | --- |\n| 0 | HSI |"},
        failures={"bad002": "HTTP 503 timeout"},
        mode="hybrid",
        doc_type="hardware",
        model_id="qwen3.8:27b",
        prompt_version="v1",
        cache_hits=0,
        cache_misses=2,
        elapsed_sec=3.5,
    )

    assert "#### Figure 1-1: Clock Tree" in result.markdown
    assert "| Sel | Clk |" in result.markdown
    assert "<!-- VLM_FAILED: page=2 item=bad002 reason=HTTP 503 timeout -->" in result.markdown
    assert result.manifest["figure_count"] == 1
    assert result.manifest["table_count"] == 1
    assert len(result.manifest["failed_items"]) == 1


def test_convert_pdf_end_to_end_with_cache_and_ollama_unload(tmp_path: Path) -> None:
    pdf_path = _create_sample_pdf(tmp_path / "manual.pdf")
    out_dir = tmp_path / "out"
    cache_dir = tmp_path / "cache"

    chat_calls = 0
    unload_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal chat_calls, unload_calls
        if request.url.path.endswith("/v1/chat/completions"):
            chat_calls += 1
            body = json.loads(request.content.decode("utf-8"))
            if body.get("response_format", {}).get("type") == "json_schema":
                reply = '{"reason": "Clock tree block diagram.", "type": "block_diagram"}'
            else:
                reply = "- `PCLK` -> `UART_BRR[15:4]`\n\n| Sel | Clk |\n| --- | --- |\n| 0 | PCLK |"
            return httpx.Response(
                200,
                json={
                    "model": "qwen3.8:27b",
                    "choices": [{"message": {"content": reply}}],
                },
            )
        if request.url.path.endswith("/api/generate"):
            unload_calls += 1
            return httpx.Response(200, json={"done": True})
        return httpx.Response(404)

    config = VLMConfig(
        profile="home",
        base_url="http://localhost:11434/v1",
        model="qwen3.8:27b",
        api_key="ollama",
        workers=1,
        timeout_sec=30.0,
        max_image_dim=1600,
        unload_after_ollama=True,
        verify_ssl=True,
    )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        with VLMClient(config, client=http_client) as vlm:
            res1 = convert_pdf(
                pdf_path,
                output_dir=out_dir,
                config=config,
                mode="hybrid",
                doc_type="hardware",
                cache_dir=cache_dir,
                vlm_client=vlm,
            )
            assert res1.markdown_path.is_file()
            assert res1.manifest_path.is_file()
            assert chat_calls == 3  # 2 calls for hardware figure (page 3) + 1 full-page diagram (page 4)
            assert unload_calls == 1

            md = res1.markdown_path.read_text(encoding="utf-8")
            assert "#### Figure 1-1: UART Clock Tree" in md
            assert "Clock tree block diagram." in md
            assert "| Sel | Clk |" in md

            manifest = json.loads(res1.manifest_path.read_text(encoding="utf-8"))
            assert manifest["cache_hits"] == 0
            assert manifest["cache_misses"] == 2

            # Second run should hit cache for all items -> 0 new VLM calls
            res2 = convert_pdf(
                pdf_path,
                output_dir=out_dir,
                config=config,
                mode="hybrid",
                doc_type="hardware",
                cache_dir=cache_dir,
                vlm_client=vlm,
            )
            assert chat_calls == 3
            assert res2.assembly.manifest["cache_hits"] == 2
            assert res2.assembly.manifest["cache_misses"] == 0
    finally:
        http_client.close()
