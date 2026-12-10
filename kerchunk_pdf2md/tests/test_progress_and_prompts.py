"""Unit tests for `pdf2md.progress` and `pdf2md.prompts`."""

import io

import pytest

from pdf2md.progress import ProgressBar
from pdf2md.prompts import get_prompts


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

    @pytest.mark.parametrize("kind", ["figure", "full_page"])
    def test_hardware_prompts_clarify_bitfields_and_narrow_cell_wraps(self, kind: str) -> None:
        sys_p, _ = get_prompts("hardware", kind)  # type: ignore[arg-type]
        assert "RDP[7:0]" in sys_p
        assert "internal width" in sys_p or "internal bit width" in sys_p
        assert "Reserve d" in sys_p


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
