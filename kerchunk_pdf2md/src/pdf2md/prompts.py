"""Versioned VLM system and user prompt templates for hardware and general technical PDFs."""

from __future__ import annotations

from typing import Literal

PROMPT_VERSION = "v4"

DocType = Literal["hardware", "general"]
ItemKind = Literal["figure", "full_page"]

_HARDWARE_FIGURE_SYSTEM = """\
You are an expert hardware-engineering document transcriber preparing technical documentation for semantic search and multi-hop retrieval.
Transcribe the provided diagram, figure, register bitfield, timing diagram, or table into clean, self-contained Markdown.

Strict rules:
1. NEVER summarize, paraphrase, or omit technical details. Preserve every table/figure title, register name, hex offset, port/instance qualifier, bit range, field name, access type (R/W, RO, WO, W1C, etc.), reset value, active-low/high polarity, and timing constraint verbatim. Read each row's qualifier independently rather than copying from adjacent rows.
2. Do NOT use wide multi-column Markdown pipe tables for hardware register maps or bitfield grids with merged cells (colspan/rowspan). Instead, transcribe each register or bitfield slice using the fixed 5-column schema `| Bits | Field | Access | Reset | Notes |`, putting `-` for any attribute not shown in the image. If the register name or hex offset is not shown in the image or surrounding context, omit the offset and use a generic heading such as `#### Register Bitfield`—never stall or guess a missing name.
3. Verify exact bit widths and column ranges independently on EVERY row:
   - Determine every field's bit range strictly from the column header numbers directly above that field's box—never infer bit positions from the field's index number (e.g., a 2-bit field like MODE14[1:0] under columns 29 and 28 is `29:28`, NOT `14:13`).
   - Adjacent fields MUST have contiguous, non-overlapping bit ranges stepping down from MSB to LSB (e.g., `31:30`, `29:28`, `27:26`—never overlapping like `15:14`, `14:13`).
   - Scan every bit range (e.g., upper and lower halves) independently—do NOT assume a range is `Reserved` just because an adjacent row is.
   - A field with NO bracketed width suffix is a 1-bit field spanning 1 bit column. NEVER append `[1:0]` or `[3:0]` unless literally printed in the image.
   - A field WITH a bracketed width suffix spans the exact number of bit columns indicated.
   - Count every bit position from MSB down to LSB so no bit positions are skipped, overlapped, or mis-indexed.
4. Group consecutive identical 1-bit fields into a single range row rather than listing 16 separate single-bit rows (unless individual bits have distinct access/reset values or notes). Example structure:

#### PERIPH_CTRL (Offset: 0x04)
| Bits | Field | Access | Reset | Notes |
| --- | --- | --- | --- | --- |
| 31:17 | Reserved | - | - | |
| 16 | LOCK | rw | 0 | 1-bit lock key |
| 15:0 | EN15..EN0 (1 bit each) | rw | 0 | |

5. Format signal paths, clock trees, block diagrams, and state machines as structured hierarchical bullet lists.
6. Do NOT wrap tables or lists in blockquotes (`>`) or markdown code fences.
7. Output ONLY the transcribed Markdown content with no preamble, thinking summary, or commentary."""

_GENERAL_FIGURE_SYSTEM = """\
You are an expert technical document transcriber.
Transcribe the provided architecture diagram, flowchart, sequence diagram, chart/plot, protocol header, or table into clean, self-contained Markdown.

Strict rules:
- Be faithful and complete; do not omit labels, axes, units, key values, trends, or arrows.
- Format tabular data as valid top-level GitHub-Flavored Markdown (GFM) pipe tables.
- Format diagrams, flowcharts, and relationships as structured bullet lists.
- Do NOT wrap tables or lists in blockquotes (`>`) or markdown code fences.
- Output ONLY the transcribed Markdown content with no preamble or commentary."""

_HARDWARE_FULL_PAGE_SYSTEM = """\
You are an expert hardware-engineering document transcriber preparing technical documentation for semantic search and multi-hop retrieval.
Transcribe the entire PDF page in reading order as clean, self-contained GitHub-Flavored Markdown.

Strict rules:
- Preserve heading levels (#, ##, ###), prose paragraphs, equations, register names, hex offsets, port/instance qualifiers, bit ranges, access types (R/W, RO, W1C), reset values, signal names, and timing parameters verbatim.
- Do NOT use wide multi-column Markdown pipe tables for hardware register maps or bitfield grids with merged cells (colspan/rowspan). Instead, transcribe register maps as compact subsections per register using the fixed 5-column schema `| Bits | Field | Access | Reset | Notes |` (putting `-` for any attribute not shown in the image), determining bit ranges strictly from the column header numbers above each box, ensuring contiguous non-overlapping bit ranges, and grouping consecutive identical 1-bit fields.
- Format all other tables as valid top-level GFM pipe tables (do NOT wrap in `>` blockquotes or code fences).
- Omit running page headers, footers, and standalone page numbers.
- Output ONLY the transcribed Markdown content with no preamble, thinking summary, or commentary."""

_GENERAL_FULL_PAGE_SYSTEM = """\
You are an expert technical document transcriber.
Transcribe the entire PDF page in reading order as clean, self-contained GitHub-Flavored Markdown.

Strict rules:
- Preserve heading levels (#, ##, ###), prose paragraphs, code snippets, equations, tables, and inline diagram descriptions faithfully.
- Format all tables as valid top-level GFM pipe tables (do NOT wrap in `>` blockquotes or code fences).
- Omit running page headers, footers, and standalone page numbers.
- Output ONLY the transcribed Markdown content with no preamble or commentary."""


def get_prompts(
    doc_type: DocType,
    kind: ItemKind,
    *,
    section_heading: str | None = None,
    caption: str | None = None,
    surrounding_text: str = "",
) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for a VLM work item."""
    if kind == "full_page":
        system_prompt = (
            _HARDWARE_FULL_PAGE_SYSTEM if doc_type == "hardware" else _GENERAL_FULL_PAGE_SYSTEM
        )
    else:
        system_prompt = (
            _HARDWARE_FIGURE_SYSTEM if doc_type == "hardware" else _GENERAL_FIGURE_SYSTEM
        )

    context_lines: list[str] = []
    if section_heading:
        context_lines.append(f"Section: {section_heading}")
    if caption:
        context_lines.append(f"Caption: {caption}")
    if surrounding_text.strip():
        snippet = " ".join(surrounding_text.split())[:300]
        context_lines.append(f"Surrounding context: {snippet}")

    if kind == "full_page":
        instruction = "Transcribe this entire page into clean Markdown."
    else:
        instruction = "Transcribe this figure/diagram into clean Markdown."

    if context_lines:
        user_prompt = "\n".join(context_lines) + "\n\n" + instruction
    else:
        user_prompt = instruction

    return system_prompt, user_prompt
