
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

How the Two-Stage Pipeline Addresses This
-----------------------------------------

*see `consumer-vlm-realities.md`
([markdown](consumer-vlm-realities.md) or [html](consumer-vlm-realities.html))
on the real world difficulties*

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
