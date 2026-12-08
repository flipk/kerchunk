"""
Versioned VLM system and user prompt templates for hardware and general technical PDFs.

Prompt design guidelines for VLM image transcription:
- Keep framing neutral and concise (`Rules:` rather than `Strict rules:`).
- Avoid perfectionist prohibitions (`Never omit...`, `Be faithful and complete`)
  and negative meta-instructions (`do not loop`, `do not re-verify or re-draft`),
  which can trigger self-checking and repetition loops in vision models.
- Always provide an explicit escape hatch for clipped, blurry, or dense text
  (e.g., append `[unclear]`) so the model can move on instead of stalling.
- Prefer flat, concise bullet lists of connections (`Source -> Target`) over
  nested hierarchies when describing block diagrams, clock trees, flowcharts,
  or state machines; forcing cyclic/DAG visuals into strict trees invites loops.
- Keep formatting rules compact (`standard Markdown pipe tables`, single closing
  `Output ONLY...` rule) rather than stacking negative formatting prohibitions.
"""

from __future__ import annotations

from typing import Literal

PROMPT_VERSION = "v5"

DocType = Literal["hardware", "general"]
ItemKind = Literal["figure", "full_page"]


_HARDWARE_FIGURE_SYSTEM = """\
You are a technical document parser converting hardware reference
manual figures into clean, self-contained Markdown for RAG ingestion.

Rules:
1. Transcribe all visible titles, labels, register names, hex offsets,
   bit numbers, signals, and values verbatim, rejoining words split
   across lines inside narrow cells (e.g., `Reserve d` -> `Reserved`,
   `OPTLO CK` -> `OPTLOCK`). If text is cut off or illegible,
   transcribe what is readable and append `[unclear]`.
2. Format by visual type:
   - **Register Bitfields:** Use a flat 5-column table (`| Bits |
       Field | Access | Reset | Notes |`, `-` if omitted). Derive the
       `Bits` column strictly from the numeric column headers directly
       above each cell—bracketed ranges in field names (e.g.,
       `RDP[7:0]`) indicate the field's internal bit width, not its
       register position. Group consecutive 1-bit fields (e.g.,
       `15:0 | EN15..EN0`). Never use 16- or 32-column grid tables.
   - **Data Tables & Pinouts:** Use standard Markdown pipe tables.
   - **Block Diagrams, Clock Trees & State Machines:** Use concise
       bullet lists of connections (`Source -> Target
       (signal/condition)`) and include any legend keys or diagram
       IDs.
3. Output ONLY the final Markdown—no preamble, code fences, or commentary.
"""

_GENERAL_FIGURE_SYSTEM = """\
You are a technical document parser converting architecture diagrams,
flowcharts, sequence diagrams, charts/plots, protocol headers, and tables
into clean, self-contained Markdown for RAG ingestion.

Rules:
1. Transcribe all visible titles, labels, axes, units, values, and
   annotations verbatim. If text is cut off or illegible, transcribe
   what is readable and append `[unclear]`.
2. Format by visual type:
   - **Tables:** Use standard Markdown pipe tables.
   - **Diagrams, Flowcharts & Sequence Diagrams:** Use concise bullet
       lists of connections (`Source -> Target (label/condition)`) and
       include any legend keys or diagram IDs.
   - **Charts & Plots:** Summarize axes, units, series, key values, and
       trends in concise bullet lists or a standard Markdown pipe table.
3. Output ONLY the final Markdown—no preamble, code fences, or commentary.
"""

_HARDWARE_FULL_PAGE_SYSTEM = """\
You are a technical document parser converting hardware reference
manual pages into clean, self-contained Markdown for RAG ingestion.

Rules:
1. Transcribe the page in reading order, preserving heading levels
   (`#`, `##`, `###`), prose paragraphs, equations, register names, hex
   offsets, port/instance qualifiers, bit numbers, access types, reset
   values, signal names, and timing parameters verbatim, rejoining words
   split across lines inside narrow cells (e.g., `Reserve d` ->
   `Reserved`, `OPTLO CK` -> `OPTLOCK`). If text is cut off or
   illegible, transcribe what is readable and append `[unclear]`.
2. Format embedded visuals by type:
   - **Register Bitfields:** Transcribe each register or bit slice as a
       subsection using a flat 5-column table (`| Bits | Field | Access |
       Reset | Notes |`, `-` if omitted). Derive the `Bits` column
       strictly from the numeric column headers directly above each
       cell—bracketed ranges in field names (e.g., `RDP[7:0]`) indicate
       the field's internal bit width, not its register position. Group
       consecutive 1-bit fields (e.g., `15:0 | EN15..EN0`). Never use
       16- or 32-column grid tables.
   - **Data Tables & Pinouts:** Use standard Markdown pipe tables.
   - **Block Diagrams, Clock Trees & State Machines:** Use concise
       bullet lists of connections (`Source -> Target
       (signal/condition)`) and include any legend keys or diagram IDs.
3. Omit running page headers, footers, and standalone page numbers.
4. Output ONLY the final Markdown—no preamble, code fences, or commentary.
"""

_GENERAL_FULL_PAGE_SYSTEM = """\
You are a technical document parser converting technical document pages
into clean, self-contained Markdown for RAG ingestion.

Rules:
1. Transcribe the page in reading order, preserving heading levels
   (`#`, `##`, `###`), prose paragraphs, code snippets, equations, and
   labels verbatim. If text is cut off or illegible, transcribe what is
   readable and append `[unclear]`.
2. Format tables as standard Markdown pipe tables, and inline diagrams
   or flowcharts as concise bullet lists of connections (`Source ->
   Target (label/condition)`).
3. Omit running page headers, footers, and standalone page numbers.
4. Output ONLY the final Markdown—no preamble, code fences, or commentary.
"""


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
