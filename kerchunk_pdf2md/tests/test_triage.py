"""Tests for Phase 1 CPU extraction and triage (pdf2md.extractor)."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from pdf2md.cli import main as cli_main
from pdf2md.extractor import (
    _detect_heading_level,
    _escape_markdown_line,
    _is_complex_table,
    _normalize_header_footer,
    _table_to_gfm,
    extract_pdf,
    parse_page_range,
)


def _create_sample_pdf(path: Path) -> Path:
    """Create a 4-page synthetic technical PDF with headers, footers, a table, and a diagram."""
    doc = pymupdf.open()

    for idx in range(4):
        page = doc.new_page(width=612, height=792)
        # Repeating header and footer
        page.insert_text((50, 35), "ACME SoC Reference Manual", fontsize=9)
        page.insert_text((280, 765), f"Page {idx + 1}", fontsize=9)

        if idx == 0:
            page.insert_text((50, 100), "1 UART Peripheral", fontsize=18)
            page.insert_text(
                (50, 140),
                "The UART supports full-duplex asynchronous serial communication.",
                fontsize=10,
            )
        elif idx == 1:
            page.insert_text((50, 100), "1.1 Register Summary", fontsize=14)
            # Draw a bordered 3x3 table
            x_cols = [50, 180, 320, 460]
            y_rows = [130, 160, 190, 220]
            for x in x_cols:
                page.draw_line((x, y_rows[0]), (x, y_rows[-1]))
            for y in y_rows:
                page.draw_line((x_cols[0], y), (x_cols[-1], y))
            cells = [
                ["Offset", "Name", "Access"],
                ["0x00", "UART_DR", "R/W"],
                ["0x04", "UART_SR", "RO"],
            ]
            for r_idx, row in enumerate(cells):
                for c_idx, val in enumerate(row):
                    page.insert_text((x_cols[c_idx] + 8, y_rows[r_idx] + 18), val, fontsize=10)
        elif idx == 2:
            page.insert_text((50, 100), "1.2 Clock Tree", fontsize=14)
            page.insert_text((50, 130), "See the block diagram below for clock routing.", fontsize=10)
            # Draw a large vector block diagram (> 2% page area)
            page.draw_rect(pymupdf.Rect(80, 180, 480, 420), width=1.5)
            page.draw_rect(pymupdf.Rect(110, 210, 220, 280), width=1.0)
            page.draw_rect(pymupdf.Rect(300, 210, 440, 280), width=1.0)
            page.draw_line((220, 245), (300, 245), width=1.0)
            page.insert_text((80, 445), "Figure 1-1: UART Clock Tree", fontsize=10)
        elif idx == 3:
            # Mostly full-page vector diagram with minimal text -> triggers full_page_vlm in hybrid
            page.draw_rect(pymupdf.Rect(40, 90, 570, 680), width=1.5)
            page.draw_line((40, 300), (570, 300), width=1.0)

    doc.set_toc(
        [
            [1, "1 UART Peripheral", 1],
            [2, "1.1 Register Summary", 2],
            [2, "1.2 Clock Tree", 3],
        ]
    )
    doc.save(path)
    doc.close()
    return path


def test_parse_page_range() -> None:
    assert parse_page_range(10) == list(range(1, 11))
    assert parse_page_range(10, max_pages=3) == [1, 2, 3]
    assert parse_page_range(10, page_range="3-6") == [3, 4, 5, 6]
    assert parse_page_range(10, page_range="3-15", max_pages=2) == [3, 4]
    with pytest.raises(ValueError):
        parse_page_range(10, page_range="5-2")


def test_table_to_gfm_and_complexity() -> None:
    gfm = _table_to_gfm([["Bit", "Name"], ["0", "EN | Enable"]])
    assert "| Bit | Name |" in gfm
    assert "| 0 | EN \\| Enable |" in gfm
    assert _is_complex_table([["0"] * 16, ["1"] * 16]) is True
    assert _is_complex_table([["Offset", "Name"], ["0x00", "CTRL"]]) is False


def test_extract_text_only_strips_headers_and_extracts_tables(tmp_path: Path) -> None:
    pdf_path = _create_sample_pdf(tmp_path / "manual.pdf")
    result = extract_pdf(pdf_path, mode="text-only")

    assert result.total_pages == 4
    assert result.processed_pages == [1, 2, 3, 4]
    assert result.vlm_items == []

    md = result.combined_markdown()
    assert "# 1 UART Peripheral" in md
    assert "## 1.1 Register Summary" in md
    assert "| Offset | Name | Access |" in md
    assert "| 0x00 | UART_DR | R/W |" in md
    # Repeating header and page numbers should be stripped
    assert "ACME SoC Reference Manual" not in md
    assert "Page 1" not in md


def test_extract_hybrid_detects_vector_figure_and_full_page_escalation(tmp_path: Path) -> None:
    pdf_path = _create_sample_pdf(tmp_path / "manual.pdf")
    render_dir = tmp_path / "renders"
    result = extract_pdf(pdf_path, mode="hybrid", render_dir=render_dir)

    assert result.pages[0].triage == "text_only"
    assert result.pages[1].triage == "text_only"
    assert result.pages[2].triage == "hybrid_figures"
    assert len(result.pages[2].vlm_items) == 1
    fig_item = result.pages[2].vlm_items[0]
    assert fig_item.kind == "figure"
    assert fig_item.caption == "Figure 1-1: UART Clock Tree"
    assert fig_item.image_path.is_file()
    assert f"{{{{VLM_ITEM:{fig_item.item_id}}}}}" in result.pages[2].markdown

    assert result.pages[3].triage == "full_page_vlm"
    assert result.pages[3].escalation_reason == "scanned_or_diagram_page"
    assert result.pages[3].vlm_items[0].image_path.is_file()


def test_cli_text_only_mode(tmp_path: Path) -> None:
    pdf_path = _create_sample_pdf(tmp_path / "manual.pdf")
    out_dir = tmp_path / "out"
    rc = cli_main([str(pdf_path), "--mode", "text-only", "--max-pages", "2", "-o", str(out_dir)])
    assert rc == 0
    out_md = out_dir / "manual.md"
    assert out_md.is_file()
    content = out_md.read_text(encoding="utf-8")
    assert "# 1 UART Peripheral" in content
    assert "| Offset | Name | Access |" in content


def test_escape_markdown_line_and_heading_detection() -> None:
    assert _escape_markdown_line("# Immediate addressing") == r"\# Immediate addressing"
    assert _escape_markdown_line("> shift right") == r"\> shift right"
    assert _escape_markdown_line("* comment line") == r"\* comment line"
    assert _escape_markdown_line("Normal body text") == "Normal body text"

    assert _detect_heading_level("CHAPTER 3", max_size=12.0, is_bold=True, body_font_size=12.0, toc_lookup={}) == 1
    assert _detect_heading_level("APPENDIX A", max_size=12.0, is_bold=True, body_font_size=12.0, toc_lookup={}) == 1
    assert _detect_heading_level("3.1 INTRODUCTION", max_size=12.0, is_bold=True, body_font_size=12.0, toc_lookup={}) == 2
    assert _detect_heading_level("B.6.1 Prebyte", max_size=12.0, is_bold=True, body_font_size=12.0, toc_lookup={}) == 3
    assert _detect_heading_level("NOTE", max_size=12.0, is_bold=True, body_font_size=12.0, toc_lookup={}) is None
    assert (
        _detect_heading_level(
            "3.1 INTRODUCTION ...................... 3-1",
            max_size=12.0,
            is_bold=True,
            body_font_size=12.0,
            toc_lookup={},
        )
        is None
    )


def test_normalize_header_footer_handles_appendix_and_roman_pages() -> None:
    base = "PC-COMPATIBLE 8-BIT CROSS ASSEMBLERS USER'S MANUAL MOTOROLA FREEWARE"
    norm_chap = _normalize_header_footer(f"{base} 3-1")
    norm_app_a = _normalize_header_footer(f"{base} A-1")
    norm_app_b = _normalize_header_footer(f"{base} B-11")
    norm_roman = _normalize_header_footer(f"{base} iii")
    assert norm_chap == norm_app_a == norm_app_b == norm_roman


def test_extract_same_size_bold_headings_lists_and_escaped_syntax(tmp_path: Path) -> None:
    pdf_path = tmp_path / "asm_manual.pdf"
    doc = pymupdf.open()
    for idx, page_tag in enumerate(["i", "3-1", "A-1", "A-2"]):
        page = doc.new_page(width=612, height=792)
        page.insert_text((50, 760), f"ACME ASM MANUAL {page_tag}", fontsize=8)
        if idx == 1:
            page.insert_text((240, 60), "CHAPTER 3", fontsize=12, fontname="hebo")
            page.insert_text((50, 100), "3.1", fontsize=12, fontname="hebo")
            page.insert_text((100, 100), "INTRODUCTION", fontsize=12, fontname="hebo")
            page.insert_text((50, 130), "The assembler processes source files.", fontsize=12, fontname="helv")
        elif idx == 2:
            page.insert_text((240, 60), "APPENDIX A", fontsize=12, fontname="hebo")
            page.insert_text((50, 100), "1.", fontsize=12, fontname="helv")
            page.insert_text((80, 100), "First item.", fontsize=12, fontname="helv")
            page.insert_text((50, 125), "2.", fontsize=12, fontname="helv")
            page.insert_text((80, 125), "Second item.", fontsize=12, fontname="helv")
            page.insert_text((100, 170), "#", fontsize=12, fontname="helv")
            page.insert_text((150, 170), "Immediate addressing", fontsize=12, fontname="helv")
            page.insert_text((100, 185), "$", fontsize=12, fontname="helv")
            page.insert_text((150, 185), "Hexadecimal constant", fontsize=12, fontname="helv")
    doc.save(pdf_path)
    doc.close()

    result = extract_pdf(pdf_path, mode="text-only")
    md = result.combined_markdown()
    assert "# CHAPTER 3" in md
    assert "## 3.1 INTRODUCTION" in md
    assert "# APPENDIX A" in md
    assert r"\# Immediate addressing" in md
    assert "$ Hexadecimal constant" in md
    assert "1. First item." in md
    assert "2. Second item." in md
    assert "ACME ASM MANUAL" not in md
