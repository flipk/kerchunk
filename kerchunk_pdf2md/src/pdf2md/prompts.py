"""Versioned VLM system and user prompt templates for hardware and general technical PDFs.

Architecture & Prompt Engineering Guide (Two-Stage Hardware Vision Decoding)
===========================================================================

This module implements a two-stage vision decoding pipeline tuned specifically for
small, quantized Vision-Language Models (VLMs) such as ``qwen3-vl-instruct:8b``
running locally on consumer GPUs (e.g., an RTX 4090).

Why Hardware Reference Manual Figures Are Uniquely Difficult for 8B VLMs
------------------------------------------------------------------------
Hardware datasheets and MCU reference manuals (such as STM32 RM documents) are
among the hardest documents a small VLM can encounter:

1. **Dense, fine-grained grids and multi-axis spans:** Register maps routinely
   combine 16- or 32-column bit grids with wide column-spanning cells (e.g., a
   12-bit ``Reserved`` block), row-spanning register names/offsets on the left,
   and stacked vertical sub-rows for field names, ``ro``/``rw`` access types,
   and ``0``/``1`` reset values.
2. **Vision patchification causes horizontal count drift:** ViT-based encoders
   slice images into patches, which blurs 1-pixel vertical cell borders. When a
   small VLM is asked to count cells horizontally across a 16-column row, it
   frequently drifts by 1-2 bits—silently corrupting every remaining bit index
   in the row.
3. **Narrow-cell text wrapping and visual ambiguity:** Narrow bit cells split
   words mid-token (``Reserve d``, ``OPTLO CK``), bracketed field names like
   ``RDP[7:0]`` look like register bit positions even though they denote internal
   field width, and schematics/timing diagrams contain crossing wires and dense
   arrows that are easy to mis-trace.
4. **Confident hallucination under pressure:** Without explicit permission to
   express uncertainty, small instruct models fill in plausible hardware defaults
   from pretraining (inventing pin numbers, ``t_SU`` specs, or plot coordinates)
   rather than reporting what is actually legible.
5. **Schema overload:** Cramming 9 different extraction formats into a single
   system prompt dilutes attention in an 8B model and causes format mixing.

How the Two-Stage Pipeline Solves This
--------------------------------------
**Stage 1 — Constrained Classification (``_HARDWARE_CLASSIFY_SYSTEM``):**
The image is first classified into one of 10 fixed figure types using structured
JSON Schema decoding (``format`` on Ollama ``/api/chat``; ``response_format``
with ``type: "json_schema"`` on OpenAI/vLLM ``/v1/chat/completions``).

- *``reason`` before ``type`` (implicit chain-of-thought):* Autoregressive models
  generate strictly left-to-right. Placing the free-text ``reason`` key before
  the enum-constrained ``type`` key lets a non-thinking instruct model spend a
  few tokens describing visual cues before the grammar engine locks ``type`` to
  one of the valid enum strings.
- *Clean technical ``reason``:* Because ``transcriber.py`` prepends ``reason`` to
  the final Markdown output, the prompt forbids meta-commentary ("this is
  classified as...") so the description doubles as a clean RAG summary.
- *Explicit boundary rules:* Bare enum names confuse 8B models on hybrid figures.
  Each class includes a 1-line disambiguation—most importantly routing
  multi-register bit-grid maps (``31..0`` / ``15..0`` columns) to
  ``register_bitfield`` rather than ``general_table`` or ``register_summary_table``.
- *Early exit on ``noise_or_empty``:* Decorative borders, logos, and blank crops
  skip Stage 2 completely, saving latency and preventing hallucinated output.

**Stage 2 — Focused, Type-Specific Extraction (``HARDWARE_FIGURE_PROMPTS``):**
Once the figure type is known, a short, dedicated prompt extracts its content:

- *Flat ``Key: Value | Key: Value`` lines over Markdown tables:* Small VLMs lose
  column alignment in wide pipe tables, whereas repeated key-value lines stay
  anchored and chunk cleanly for downstream RAG retrieval.
- *Vertical edge-reading instead of horizontal counting:* Small VLMs are much
  stronger at vertical column alignment than horizontal span math. The
  ``register_bitfield`` prompt explicitly forbids counting cells across a row and
  instead instructs the model to read the bit number directly above each box's
  left edge (MSB) and right edge (LSB).
- *Collapsing sub-rows & grouping 1-bit runs:* Stacked ``Field`` / ``ro``-``rw``
  / ``Reset`` sub-rows are merged into one line per field so access and reset
  metadata stay bound to their field. Consecutive identical 1-bit fields (e.g.,
  ``OT15..OT0``) are grouped to prevent repetition loops and off-by-one drift.
- *Concrete 1-line examples without literal brackets:* Small instruct models
  frequently copy ``[placeholder]`` brackets verbatim into their output. Giving
  a single concrete example line (using ``<...>`` in the template and real values
  in the example) dramatically improves format adherence.
- *Universal ``[unclear]`` / ``N/A`` escape hatches & scoped ambition:* Every
  prompt forbids guessing, distinguishes omitted columns (``N/A``) from illegible
  content (``[unclear]``), and avoids tasks 8B VLMs cannot do reliably (such as
  guessing unlabeled pin directions in timing diagrams, extracting full pin-level
  netlists from dense schematics, or fabricating 3-point curve coordinates).

Frontier Models & the Single-Stage Alternative (``two_stage = false``)
----------------------------------------------------------------------
Larger frontier VLMs (such as ``gemini-4-carbon``) do not suffer from the same
schema-overload problem as 8B dense models. They can hold all 9 diagram formats
in a single unified system prompt (``_HARDWARE_SINGLE_STAGE_FIGURE_SYSTEM``),
use native reasoning to identify the figure type internally, and emit the
extraction in one pass:

- **Lower latency and token cost:** Sending the image once instead of twice cuts
  API round-trips and vision-token prefill in half—a major advantage on metered
  cloud APIs.
- **Same visual guardrails:** Even frontier models benefit from explicit rules
  for hardware geometry, so the single-stage prompt retains vertical bit-header
  edge-reading, ``ro``/``rw`` sub-row collapsing, multi-level table headers,
  ``[unclear]``/``N/A`` escape hatches, and ``[noise_or_empty]`` detection.

**Where mid-tier MoE reasoning models sit (e.g., ``Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4``):**
A 30B-total / 3B-active sparse MoE reasoning model can run single-stage (best
paired with ``thinking = true`` so its native reasoning replaces Stage 1).
However, when running on an unmetered internal server (no per-token cost),
keeping ``two_stage = true`` (with ``thinking = false`` so Stage 1 does not
exhaust ``CLASSIFICATION_MAX_TOKENS``) can still be advantageous: 3B active
parameters in NVFP4 still benefit from a shorter, laser-focused Stage 2 prompt
on dense 16/32-column bit grids, and Stage 1 provides structured ``figure_type``
metadata and fast ``noise_or_empty`` short-circuiting.
"""

from __future__ import annotations

from typing import Any, Literal

PROMPT_VERSION = "v8"

DocType = Literal["hardware", "general"]
ItemKind = Literal["figure", "full_page"]
FigureType = Literal[
    "register_bitfield",
    "register_summary_table",
    "timing_diagram",
    "state_chart",
    "block_diagram",
    "schematic",
    "plot_or_chart",
    "general_table",
    "noise_or_empty",
    "other",
]

FIGURE_TYPE_ORDER: tuple[FigureType, ...] = (
    "register_bitfield",
    "register_summary_table",
    "timing_diagram",
    "state_chart",
    "block_diagram",
    "schematic",
    "plot_or_chart",
    "general_table",
    "noise_or_empty",
    "other",
)

VALID_FIGURE_TYPES: frozenset[str] = frozenset(FIGURE_TYPE_ORDER)

CLASSIFICATION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reason": {
            "type": "string",
            "description": (
                "One concise technical sentence describing what the figure depicts "
                "(no meta-commentary about classification)."
            ),
        },
        "type": {
            "type": "string",
            "enum": list(FIGURE_TYPE_ORDER),
        },
    },
    "required": ["reason", "type"],
    "additionalProperties": False,
}

_HARDWARE_CLASSIFY_SYSTEM = """\
Classify this hardware manual figure into one of the fixed types below.
Output ONLY raw JSON (no code fences) with keys in this exact order:
{"reason": "...", "type": "..."}

Field rules:
- reason: One concise technical sentence describing what the figure depicts (e.g., "Bitfield layout of the GPIOx_MODER register showing 2-bit mode fields."). Do not write meta-commentary like "This is classified as..." and avoid double quotes inside the string.
- type: MUST be one of:
  - register_bitfield: A single register bitfield diagram OR a multi-register map table with bit-number columns (e.g., 31..0 or 15..0) and field/access/reset sub-rows.
  - register_summary_table: A register offset/reset summary table WITHOUT bit-column grids (columns like Register, Offset, Access, Reset, Description).
  - timing_diagram: Signal waveforms over time with clock edges, pulses, or timing arrows (e.g., t_SU, t_HOLD).
  - state_chart: Finite state machine with state circles/boxes and labeled transition arrows.
  - block_diagram: System or peripheral architecture with functional blocks, muxes, buses, clock trees, or dataflow arrows.
  - schematic: Electrical circuit diagram with discrete components (resistors, capacitors, crystals, diodes, transistors) and power/ground rails.
  - plot_or_chart: X-Y graph, curve, bar chart, or operating region plot with numeric axes.
  - general_table: Any other tabular data (pinouts, alternate functions, electrical specs, truth tables) without register bit-number grids.
  - noise_or_empty: Blank crop, decorative line/border, logo, or clipped artifact with no technical content.
  - other: Any technical figure that does not fit the categories above.
"""

# Small VLMs are much stronger at vertical column alignment than horizontal span math.
_HARDWARE_REGISTER_BITFIELD_SYSTEM = """\
Extract this register bitfield diagram or multi-register bit-map table into flat, single-line records, reading top-to-bottom and left-to-right (MSB to LSB).
Output one line per field using this format:
Register: <name or N/A> | Offset: <hex or N/A> | Bits: <MSB:LSB or single bit> | Field: <name> | Access: <rw/ro/wo/w1tc/etc or N/A> | Reset: <value or N/A>
Example:
Register: GPIOx_MODER | Offset: 0x00 | Bits: 31:30 | Field: MODER15[1:0] | Access: rw | Reset: 0x0

Rules:
- Do NOT count cells horizontally across wide rows. For each field box, read the bit number directly above its left edge (MSB) and directly above its right edge (LSB) from the bit-number header row.
- Bracketed ranges inside a field name (e.g., RDP[7:0]) show internal width, not register bit position; always derive Bits from the column headers above the cell.
- Collapse stacked sub-rows for a register (field name row, access row like ro/rw, and reset value row) into a single line per field, carrying the Register and Offset from any left-hand merged cells.
- Group consecutive identical 1-bit fields when they share the same access and reset value (e.g., Bits: 15:0 | Field: OT15..OT0 | Access: rw | Reset: 0).
- Rejoin words split across lines inside narrow cells (e.g., "Reserve d" -> "Reserved").
- Include Reserved fields.
- Transcribe only what is explicitly visible. Never guess missing values; write N/A if omitted and [unclear] if a bit boundary or label is illegible.
- Output raw text lines only, no markdown tables, JSON, or commentary.
"""

_HARDWARE_REGISTER_SUMMARY_TABLE_SYSTEM = """\
Extract this register summary table into individual single-line records.
Identify the Peripheral or Section name at the top if present, and include it on every line.
Output one line per register using this format:
Peripheral: <name or N/A> | Register: <name> | Offset: <hex or N/A> | Access: <type or N/A> | Reset: <hex or N/A> | Description: <summary or N/A>
Example:
Peripheral: TIM1 | Register: TIM1_CR1 | Offset: 0x00 | Access: rw | Reset: 0x0000 | Description: Control register 1

Rules:
- Read row by row from top to bottom.
- If a column (such as Access or Description) does not exist in the table, write N/A for that field; do not shift adjacent columns into it.
- If a cell is blank or '-', write N/A.
- Transcribe only what is explicitly visible. Never guess missing values; append [unclear] if text is cut off or illegible.
- Output raw text lines only, no markdown tables, JSON, or commentary.
"""

_HARDWARE_GENERAL_TABLE_SYSTEM = """\
Convert this table into self-contained, single-line text records.
First, identify the table title or caption if visible.
For every data row in the table, output one line formatted as:
<Table Title> | <Column 1 Header>: <Row Value 1> | <Column 2 Header>: <Row Value 2> | ...
Example:
Table 12. Pin Definitions | Pin: PA9 | Type: I/O | Alternate Function - AF7: USART1_TX | Notes: 5V tolerant

Rules:
- If no table title is visible, omit the leading title segment and start with the first column header.
- Repeat the column headers on every single line. For multi-level or column-spanning parent headers, combine them as "Parent Header - Sub Header".
- If a cell spans multiple rows (merged cell), repeat its value on each applicable line.
- If a cell is blank or '-', write N/A.
- Preserve exact units (e.g., MHz, mA, ns, hex values).
- Transcribe only what is explicitly visible; if a spanning cell boundary or label is ambiguous or illegible, mark it [unclear].
- Output raw text lines only, no markdown tables, JSON, or commentary.
"""

_HARDWARE_TIMING_DIAGRAM_SYSTEM = """\
Extract this timing diagram into sequential, line-by-line records.
First, state the Diagram Title or Operation name if visible.

Next, list every signal waveform from top to bottom:
Signal: <name> | Behavior: <brief description of transitions, e.g., active-low pulse, valid during CLK high>
Example:
Signal: SCK | Behavior: Idle low, data sampled on rising edge

Then, list every labeled timing parameter or arrow constraint:
Parameter: <symbol/name> | From: <signal and edge/event> | To: <signal and edge/event> | Spec: <value/formula or N/A>
Example:
Parameter: t_SU | From: MOSI valid | To: SCK rising edge | Spec: min 5 ns

Rules:
- Specify clock edges explicitly (rising edge, falling edge, high level, low level) only when clearly shown.
- Preserve exact symbols and subscripts (e.g., t_SU, t_HOLD, t_d).
- Transcribe only what is explicitly visible. Do not invent timing specs or signal directions; write N/A if omitted and [unclear] if an arrow endpoint or label is ambiguous.
- Output raw text lines only, no markdown tables, JSON, or commentary.
"""

_HARDWARE_STATE_CHART_SYSTEM = """\
Extract this state machine diagram into flat, line-by-line records.
First, state the State Machine Title or Module name if visible.

Next, list every state circle or box:
State: <name> | Encoding: <binary/hex or N/A> | Outputs/Actions: <signals asserted in this state or N/A>
Example:
State: IDLE (Initial) | Encoding: 0b00 | Outputs/Actions: BUSY = 0

Then, list every visible transition arrow between states:
Transition: <Source State> -> <Destination State> | Condition: <trigger expression or N/A> | Action: <transition output or N/A>
Example:
Transition: IDLE -> ACTIVE | Condition: START == 1 & !ERR | Action: N/A

Rules:
- Only list transitions that have visible arrows in the diagram; include self-loops where Source State and Destination State are identical.
- Mark the initial/reset state clearly if indicated by a reset arrow.
- Use exact boolean operators (!, &, |, ==) as written in the diagram.
- Transcribe only what is explicitly visible; write [unclear] if an arrow target or condition is obscured or illegible.
- Output raw text lines only, no markdown tables, JSON, or commentary.
"""

_HARDWARE_BLOCK_DIAGRAM_SYSTEM = """\
Extract this hardware block diagram into structured, line-by-line records.
First, state the System or Subsystem Title if visible.

Next, list all functional blocks and sub-blocks:
Block: <name> | Parent Block: <enclosing container name or Top-Level> | Details: <bus width, clock domain, or text inside block, else N/A>
Example:
Block: Prescaler | Parent Block: TIM1 | Details: 16-bit, CK_PSC

Then, list all visible connections, buses, and signal arrows between blocks:
Connection: <Source Block> -> <Destination Block> | Signal/Bus: <label or Unlabeled> | Width/Type: <bit width/type or Unspecified>
Example:
Connection: Prescaler -> Counter | Signal/Bus: CK_CNT | Width/Type: Clock

Rules:
- For bidirectional arrows, write <Block A> <-> <Block B>.
- If an arrow enters or exits the diagram boundary, label the external end as External Interface or its pin/port name.
- Transcribe only what is explicitly visible; write [unclear] if a bus path or label is obscured or illegible.
- Output raw text lines only, no markdown tables, JSON, or commentary.
"""

_HARDWARE_SCHEMATIC_SYSTEM = """\
Extract this circuit schematic into a component list and connection summary.
First, state the Schematic Title or Circuit Function if visible.

Next, list every labeled component and IC block:
Component: <designator> | Type: <Resistor/Capacitor/Crystal/IC/Diode/etc> | Value/Part: <value/part number or Unspecified>
Example:
Component: R1 | Type: Resistor | Value/Part: 10k

Then, list every named net, rail, or clearly traceable electrical connection:
Net: <net label or Unnamed> | Connected: <Component.Pin or Component - Component.Pin or Rail/Ground>
Example:
Net: NRST | Connected: U1.NRST - R1 - C1 - VDD

Rules:
- Explicitly include power and ground rails (e.g., VDD, VCC, VSS, GND) when clearly connected.
- Only treat crossing wires as connected if there is a junction dot or direct termination on a pin.
- Transcribe only what is explicitly visible. Do not guess unreadable pin numbers or trace ambiguous overlapping wires; append [unclear] where a wire path or pin label cannot be read reliably.
- Output raw text lines only, no markdown tables, JSON, or commentary.
"""

_HARDWARE_PLOT_OR_CHART_SYSTEM = """\
Extract this plot or chart into structured, line-by-line records.
First, state the Chart Title if visible.

Next, state the axes definitions:
X-Axis: <label> | Unit: <unit or N/A> | Range: <min to max> | Scale: <Linear or Logarithmic>
Y-Axis: <label> | Unit: <unit or N/A> | Range: <min to max> | Scale: <Linear or Logarithmic>
Example:
X-Axis: Temperature | Unit: C | Range: -40 to 125 | Scale: Linear

Then, for each plotted curve, bar series, or operating region, output one line:
Series: <legend label or condition> | Trend: <increasing/decreasing/flat/threshold> | Key Points: <explicitly readable (x, y) pairs or N/A> | Notes: <operating limits, shaded regions, or callout text, else N/A>
Example:
Series: VDD = 3.3V | Trend: increasing | Key Points: (-40, ~1.2), (25, ~1.5), (125, ~2.1) | Notes: Typical current

Rules:
- Report only explicitly labeled values or points clearly readable on gridlines (prefix estimated values with '~'). Do not fabricate coordinates; if exact points cannot be read reliably, write N/A for Key Points and describe the range and trend in Notes.
- Transcribe only what is explicitly visible; append [unclear] if labels or scales are illegible.
- Output raw text lines only, no markdown tables, JSON, or commentary.
"""

_HARDWARE_OTHER_SYSTEM = """\
Provide a concise 2-sentence technical summary of this figure, followed by a verbatim transcription of all visible labels, captions, values, and annotations.

Rules:
- Preserve exact symbols, units, hex values, and signal or register names.
- Transcribe only what is explicitly visible; if text is cut off or illegible, transcribe what is readable and append [unclear].
- Output raw text lines only, no markdown tables, JSON, or commentary.
"""

HARDWARE_FIGURE_PROMPTS: dict[str, str] = {
    "register_bitfield": _HARDWARE_REGISTER_BITFIELD_SYSTEM,
    "register_summary_table": _HARDWARE_REGISTER_SUMMARY_TABLE_SYSTEM,
    "timing_diagram": _HARDWARE_TIMING_DIAGRAM_SYSTEM,
    "state_chart": _HARDWARE_STATE_CHART_SYSTEM,
    "block_diagram": _HARDWARE_BLOCK_DIAGRAM_SYSTEM,
    "schematic": _HARDWARE_SCHEMATIC_SYSTEM,
    "plot_or_chart": _HARDWARE_PLOT_OR_CHART_SYSTEM,
    "general_table": _HARDWARE_GENERAL_TABLE_SYSTEM,
    "other": _HARDWARE_OTHER_SYSTEM,
}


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


_HARDWARE_SINGLE_STAGE_FIGURE_SYSTEM = """\
You are a technical hardware documentation parser extracting figures and tables from MCU/ASIC reference manuals into flat, self-contained text records for RAG ingestion.

First, determine whether the image contains technical content:
- If the image is blank, a decorative line/border, a logo, or a clipped artifact with no technical content, output ONLY:
  [noise_or_empty] <one concise sentence explaining why>

Otherwise, start with one concise technical sentence describing what the figure depicts (no meta-commentary), followed by a blank line, and then extract the figure using the matching format below:

1. **Register Bitfields & Multi-Register Bit Maps** (single register bitfield diagrams OR multi-register map tables with bit-number columns like 31..0 or 15..0):
   Output one line per field, top-to-bottom and left-to-right (MSB to LSB):
   Register: <name or N/A> | Offset: <hex or N/A> | Bits: <MSB:LSB or bit> | Field: <name> | Access: <rw/ro/wo/w1tc/etc or N/A> | Reset: <value or N/A>
   - Do NOT count cells horizontally across wide rows; read the bit number directly above each cell's left edge (MSB) and right edge (LSB) from the bit-number header row.
   - Bracketed ranges inside a field name (e.g., RDP[7:0]) show internal width, not register bit position; always derive Bits from the column headers above the cell.
   - Collapse stacked sub-rows (field name, ro/rw access, reset value) into a single line per field, carrying Register and Offset from left-hand merged cells.
   - Group consecutive identical 1-bit fields when they share access and reset (e.g., Bits: 15:0 | Field: OT15..OT0 | Access: rw | Reset: 0).
   - Rejoin narrow-cell wrapped words (e.g., "Reserve d" -> "Reserved") and include Reserved fields.

2. **Register Summary Tables** (offset/reset summary tables WITHOUT bit-column grids):
   Output one line per register:
   Peripheral: <name or N/A> | Register: <name> | Offset: <hex or N/A> | Access: <type or N/A> | Reset: <hex or N/A> | Description: <summary or N/A>
   - If a column does not exist in the table, write N/A; never shift adjacent columns.

3. **General Tables** (pinouts, alternate functions, electrical specs, truth tables):
   Output one line per data row, repeating column headers on every line:
   <Table Title if visible> | <Column 1 Header>: <Value 1> | <Column 2 Header>: <Value 2> | ...
   - Combine multi-level spanning headers as "Parent Header - Sub Header".
   - Repeat row-spanning merged cell values on every applicable line; omit the title segment if no title is visible.

4. **Timing Diagrams**:
   List each signal top-to-bottom:
   Signal: <name> | Behavior: <transitions, edges, active levels>
   Then list each labeled timing parameter:
   Parameter: <symbol> | From: <signal and edge/event> | To: <signal and edge/event> | Spec: <value/formula or N/A>

5. **State Machines / State Charts**:
   List each state (marking the initial/reset state):
   State: <name> | Encoding: <binary/hex or N/A> | Outputs/Actions: <signals or N/A>
   Then list each visible transition (including self-loops, preserving exact boolean operators):
   Transition: <Source> -> <Destination> | Condition: <expression or N/A> | Action: <output or N/A>

6. **Block Diagrams & Clock Trees**:
   List blocks and nested sub-blocks:
   Block: <name> | Parent Block: <container or Top-Level> | Details: <width/clock/text or N/A>
   Then list visible connections (`<->` for bidirectional, `External Interface` for boundary ports):
   Connection: <Source> -> <Destination> | Signal/Bus: <label or Unlabeled> | Width/Type: <width/type or Unspecified>

7. **Circuit Schematics**:
   List labeled components:
   Component: <designator> | Type: <type> | Value/Part: <value/part or Unspecified>
   Then list named nets, power/ground rails, and clearly traceable connections (only connect crossing wires with a junction dot):
   Net: <label or Unnamed> | Connected: <Component.Pin - Component.Pin - Rail>

8. **Plots & Charts**:
   State axes:
   X-Axis: <label> | Unit: <unit or N/A> | Range: <min to max> | Scale: <Linear or Logarithmic>
   Y-Axis: <label> | Unit: <unit or N/A> | Range: <min to max> | Scale: <Linear or Logarithmic>
   Then list each curve/series (only report explicitly labeled or gridline-readable points, prefixing estimates with '~'):
   Series: <label/condition> | Trend: <trend> | Key Points: <(x, y) pairs or N/A> | Notes: <limits/callouts or N/A>

9. **Other Technical Figures**:
   Provide a verbatim transcription of all visible labels, captions, values, and annotations.

Universal Rules:
- Transcribe only what is explicitly visible. Never guess missing values, pin numbers, or coordinates; write N/A if omitted and [unclear] if text, boundaries, or wire paths are illegible or ambiguous.
- Preserve exact symbols, units, hex values, subscripts, and signal or register names.
- Output raw text lines only—no markdown tables, code fences, JSON, or conversational filler.
"""


def _format_user_prompt(
    instruction: str,
    *,
    section_heading: str | None = None,
    caption: str | None = None,
    surrounding_text: str = "",
) -> str:
    context_lines: list[str] = []
    if section_heading:
        context_lines.append(f"Section: {section_heading}")
    if caption:
        context_lines.append(f"Caption: {caption}")
    if surrounding_text.strip():
        snippet = " ".join(surrounding_text.split())[:300]
        context_lines.append(f"Surrounding context: {snippet}")

    if context_lines:
        return "\n".join(context_lines) + "\n\n" + instruction
    return instruction


def get_classification_prompts(
    *,
    section_heading: str | None = None,
    caption: str | None = None,
    surrounding_text: str = "",
) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for Phase 1 hardware figure classification."""
    user_prompt = _format_user_prompt(
        "Classify this figure.",
        section_heading=section_heading,
        caption=caption,
        surrounding_text=surrounding_text,
    )
    return _HARDWARE_CLASSIFY_SYSTEM, user_prompt


def get_figure_prompts(
    figure_type: str,
    *,
    section_heading: str | None = None,
    caption: str | None = None,
    surrounding_text: str = "",
) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for Phase 2 type-specific hardware figure transcription."""
    system_prompt = HARDWARE_FIGURE_PROMPTS.get(figure_type, _HARDWARE_OTHER_SYSTEM)
    user_prompt = _format_user_prompt(
        "Transcribe this figure/diagram.",
        section_heading=section_heading,
        caption=caption,
        surrounding_text=surrounding_text,
    )
    return system_prompt, user_prompt


def get_prompts(
    doc_type: DocType,
    kind: ItemKind,
    *,
    section_heading: str | None = None,
    caption: str | None = None,
    surrounding_text: str = "",
    two_stage: bool = True,
) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for a VLM work item."""
    if kind == "full_page":
        system_prompt = (
            _HARDWARE_FULL_PAGE_SYSTEM if doc_type == "hardware" else _GENERAL_FULL_PAGE_SYSTEM
        )
        instruction = "Transcribe this entire page into clean Markdown."
    elif doc_type == "hardware":
        if two_stage:
            return get_classification_prompts(
                section_heading=section_heading,
                caption=caption,
                surrounding_text=surrounding_text,
            )
        system_prompt = _HARDWARE_SINGLE_STAGE_FIGURE_SYSTEM
        instruction = "Transcribe this figure/diagram."
    else:
        system_prompt = _GENERAL_FIGURE_SYSTEM
        instruction = "Transcribe this figure/diagram into clean Markdown."

    user_prompt = _format_user_prompt(
        instruction,
        section_heading=section_heading,
        caption=caption,
        surrounding_text=surrounding_text,
    )
    return system_prompt, user_prompt
