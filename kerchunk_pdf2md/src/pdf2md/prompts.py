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
- Always provide sufficient `escape hatches` in the rules which provide the VLM
  a way out of ambiguities or traps that produce reasoning loops.
"""

from __future__ import annotations

from typing import Literal

PROMPT_VERSION = "v6"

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
       Field | Access | Reset | Notes |`, `-` if omitted). Derive `Bits`
       from the numeric column headers directly above each cell (use `?`
       if headers are missing or alignment is ambiguous)—bracketed
       ranges in field names (e.g., `RDP[7:0]`) indicate the field's
       internal bit width, not its register position. Group consecutive
       1-bit fields (e.g., `15:0 | EN15..EN0`). Never use 16- or
       32-column grid tables.
   - **Data Tables & Pinouts:** Use standard Markdown pipe tables
       (repeat merged cell values, or use a bullet list if the layout
       is too irregular).
   - **Block Diagrams, Clock Trees & State Machines:** Use concise
       bullet lists of connections (`Source -> Target
       (signal/condition)`) and include any legend keys or diagram
       IDs. If a path or target is obscured, list the component or
       best-guess link with `[unclear]`.
   - **Other Visuals (waveforms, schematics, etc.):** Summarize key
       labels, signals, and relationships in concise bullet points. If
       the image has no technical content (e.g., blank or decorative),
       output `[no technical content]`.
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
   - **Tables:** Use standard Markdown pipe tables (repeat merged cell
       values, or use a bullet list if the layout is too irregular).
   - **Diagrams, Flowcharts & Sequence Diagrams:** Use concise bullet
       lists of connections (`Source -> Target (label/condition)`) and
       include any legend keys or diagram IDs. If a path or target is
       obscured, list the component or best-guess link with `[unclear]`.
   - **Charts & Plots:** Summarize axes, units, series, approximate
       values/ranges, and trends in concise bullet lists or a standard
       Markdown pipe table.
   - **Other Visuals:** Summarize key labels and relationships in
       concise bullet points. If the image has no technical content
       (e.g., blank or decorative), output `[no technical content]`.
3. Output ONLY the final Markdown—no preamble, code fences, or commentary.
"""

_HARDWARE_FULL_PAGE_SYSTEM = """\
You are a technical document parser converting hardware reference
manual pages into clean, self-contained Markdown for RAG ingestion.

Rules:
1. Transcribe the page in reading order (place sidebars, callouts, and
   footnotes after the section they appear near), preserving heading
   levels (`#`, `##`, `###`), prose paragraphs, equations, register
   names, hex offsets, port/instance qualifiers, bit numbers, access
   types, reset values, signal names, and timing parameters verbatim,
   rejoining words split across lines inside narrow cells (e.g.,
   `Reserve d` -> `Reserved`, `OPTLO CK` -> `OPTLOCK`). If text is cut
   off or illegible, transcribe what is readable and append `[unclear]`.
2. Format embedded visuals by type:
   - **Register Bitfields:** Transcribe each register or bit slice as a
       subsection using a flat 5-column table (`| Bits | Field | Access |
       Reset | Notes |`, `-` if omitted). Derive `Bits` from the numeric
       column headers directly above each cell (use `?` if headers are
       missing or alignment is ambiguous)—bracketed ranges in field
       names (e.g., `RDP[7:0]`) indicate the field's internal bit width,
       not its register position. Group consecutive 1-bit fields (e.g.,
       `15:0 | EN15..EN0`). Never use 16- or 32-column grid tables.
   - **Data Tables & Pinouts:** Use standard Markdown pipe tables
       (repeat merged cell values, or use a bullet list if the layout
       is too irregular).
   - **Block Diagrams, Clock Trees & State Machines:** Use concise
       bullet lists of connections (`Source -> Target
       (signal/condition)`) and include any legend keys or diagram IDs.
       If a path or target is obscured, list the component or
       best-guess link with `[unclear]`.
   - **Other Visuals (waveforms, schematics, etc.):** Summarize key
       labels, signals, and relationships in concise bullet points.
3. Omit running page headers, footers, and standalone page numbers.
4. Output ONLY the final Markdown—no preamble, code fences, or commentary.
"""

_GENERAL_FULL_PAGE_SYSTEM = """\
You are a technical document parser converting technical document pages
into clean, self-contained Markdown for RAG ingestion.

Rules:
1. Transcribe the page in reading order (place sidebars, callouts, and
   footnotes after the section they appear near), preserving heading
   levels (`#`, `##`, `###`), prose paragraphs, code snippets,
   equations, and labels verbatim. If text is cut off or illegible,
   transcribe what is readable and append `[unclear]`.
2. Format tables as standard Markdown pipe tables (repeat merged cell
   values, or use a bullet list if the layout is too irregular), inline
   diagrams or flowcharts as concise bullet lists of connections
   (`Source -> Target (label/condition)`, using `[unclear]` if a path
   or target is obscured), and other embedded visuals as concise bullet
   summaries.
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
