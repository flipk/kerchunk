"""Unit tests for `pdf2md.progress` and `pdf2md.prompts`."""

import io

import pytest

from pdf2md.progress import ProgressBar
from pdf2md.prompts import (
    CLASSIFICATION_JSON_SCHEMA,
    HARDWARE_FIGURE_PROMPTS,
    VALID_FIGURE_TYPES,
    get_classification_prompts,
    get_figure_prompts,
    get_prompts,
)


class _FakeTTY(io.StringIO):
    def isatty(self) -> bool:
        return True


class TestProgressBar:
    def test_non_tty_emits_periodic_lines(self) -> None:
        buf = io.StringIO()
        with ProgressBar("Extracting", 10, unit="pages", stream=buf) as bar:
            for _ in range(10):
                bar.advance()
        out = buf.getvalue()
        assert "Extracting: 0/10 pages (0%)" in out
        assert "Extracting: 10/10 pages (100%)" in out

    def test_tty_uses_carriage_return_and_trailing_newline(self) -> None:
        buf = _FakeTTY()
        with ProgressBar("VLM", 4, unit="items", width=10, stream=buf) as bar:
            bar.advance(2)
            bar.advance(2)
        out = buf.getvalue()
        assert "\rVLM [" in out
        assert "4/4 items (100%)" in out
        assert out.endswith("\n")

    def test_disabled_or_zero_total_writes_nothing(self) -> None:
        buf = io.StringIO()
        with ProgressBar("Skip", 0, stream=buf) as bar:
            bar.advance()
        with ProgressBar("Off", 5, enabled=False, stream=buf) as bar:
            bar.advance(5)
        assert buf.getvalue() == ""

    def test_set_total_updates_progress(self) -> None:
        buf = io.StringIO()
        with ProgressBar("Dynamic", 2, stream=buf) as bar:
            bar.set_total(4)
            bar.advance(4)
        assert "4/4 items (100%)" in buf.getvalue()


class TestPrompts:
    @pytest.mark.parametrize("doc_type", ["hardware", "general"])
    @pytest.mark.parametrize("kind", ["figure", "full_page"])
    def test_all_prompt_combinations(self, doc_type: str, kind: str) -> None:
        sys_p, usr_p = get_prompts(doc_type, kind)  # type: ignore[arg-type]
        assert sys_p.strip()
        if doc_type == "hardware" and kind == "figure":
            assert "Classify" in usr_p
        else:
            assert "Transcribe" in usr_p

    def test_context_fields_and_truncation(self) -> None:
        long_text = "word " * 100
        _, usr_p = get_prompts(
            "hardware",
            "figure",
            section_heading="12.4 UART",
            caption="Figure 12-1 Clock Tree",
            surrounding_text=long_text,
        )
        assert "Section: 12.4 UART" in usr_p
        assert "Caption: Figure 12-1 Clock Tree" in usr_p
        assert "Surrounding context:" in usr_p
        # Surrounding context snippet is capped at 300 chars
        ctx_line = [ln for ln in usr_p.splitlines() if ln.startswith("Surrounding context:")][0]
        assert len(ctx_line) <= len("Surrounding context: ") + 300

    def test_hardware_full_page_clarifies_bitfields_and_narrow_cell_wraps(self) -> None:
        sys_p, _ = get_prompts("hardware", "full_page")
        assert "RDP[7:0]" in sys_p
        assert "internal width" in sys_p or "internal bit width" in sys_p
        assert "Reserve d" in sys_p

    def test_classification_prompt_lists_all_valid_figure_types(self) -> None:
        sys_p, usr_p = get_classification_prompts(section_heading="5.1 RCC")
        assert "Section: 5.1 RCC" in usr_p
        for fig_type in VALID_FIGURE_TYPES:
            assert fig_type in sys_p

    @pytest.mark.parametrize("figure_type", sorted(HARDWARE_FIGURE_PROMPTS))
    def test_get_figure_prompts_covers_all_non_noise_types(self, figure_type: str) -> None:
        sys_p, usr_p = get_figure_prompts(figure_type, caption="Figure 1")
        assert sys_p.strip()
        assert "Caption: Figure 1" in usr_p
        assert "Transcribe" in usr_p

    def test_get_figure_prompts_unknown_falls_back_to_other(self) -> None:
        sys_unknown, _ = get_figure_prompts("totally_unknown_type")
        sys_other, _ = get_figure_prompts("other")
        assert sys_unknown == sys_other

    def test_classification_json_schema_structure(self) -> None:
        props = CLASSIFICATION_JSON_SCHEMA["properties"]
        assert list(props.keys()) == ["reason", "type"]
        assert CLASSIFICATION_JSON_SCHEMA["required"] == ["reason", "type"]
        assert CLASSIFICATION_JSON_SCHEMA["additionalProperties"] is False
        assert set(props["type"]["enum"]) == VALID_FIGURE_TYPES

    @pytest.mark.parametrize("figure_type", sorted(HARDWARE_FIGURE_PROMPTS))
    def test_all_hardware_figure_prompts_have_unclear_escape_hatch(self, figure_type: str) -> None:
        sys_p, _ = get_figure_prompts(figure_type)
        assert "[unclear]" in sys_p

    def test_register_bitfield_prompt_handles_vertical_alignment_and_subrows(self) -> None:
        sys_p, _ = get_figure_prompts("register_bitfield")
        assert "Do NOT count cells horizontally" in sys_p
        assert "RDP[7:0]" in sys_p
        assert "sub-rows" in sys_p

    def test_single_stage_hardware_figure_prompt(self) -> None:
        sys_p, usr_p = get_prompts("hardware", "figure", two_stage=False, caption="Figure 2")
        assert "Caption: Figure 2" in usr_p
        assert "Transcribe" in usr_p
        assert "[noise_or_empty]" in sys_p
        assert "Do NOT count cells horizontally" in sys_p
        assert "[unclear]" in sys_p


def test_find_local_context_strips_bit_header_rows() -> None:
    from pdf2md.extractor import _find_local_context

    text_blocks = [
        ((50.0, 100.0, 500.0, 120.0), "Address offset: 0x14 Reset value: 0x0FFF AAED."),
        ((50.0, 125.0, 500.0, 140.0), "31 30 29 28 27 26 25 24 23 22 21 20 19 18 17 16"),
    ]
    heading, ctx = _find_local_context((50.0, 150.0, 500.0, 220.0), text_blocks, "FLASH_OPTCR")
    assert heading == "FLASH_OPTCR"
    assert "Address offset: 0x14" in ctx
    assert "31 30 29" not in ctx
