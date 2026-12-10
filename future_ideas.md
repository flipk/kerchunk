
# using a non-thinking VLM

For **Qwen3-VL-8B-Instruct**, this prompt is **on the upper edge of what a single-pass 8B non-thinking model can execute reliably**, though it is very doable if you simplify a few multi-step reasoning traps.

Qwen3-VL-8B has strong OCR and document-parsing capability, so basic transcription and table generation will work well. However, without a thinking/scratchpad pass, 8B models struggle when asked to perform **simultaneous spatial alignment, conditional branching, and post-processing aggregation** in a single forward pass.

### Where an 8B Non-Thinking Model Will Struggle

| Rule in Your Prompt | Why It Trips Up an 8B Non-Thinking Model |
| --- | --- |
| **Stacked bit-header alignment** (`register_map`) | Mapping a visual box in row 2 up to bit numbers in row 1—while ignoring bracketed widths like `RDP[7:0]`—requires multi-step spatial arithmetic. Without `<think>` tokens to count columns, 8B models frequently misalign bit ranges by 1–2 bits. |
| **Collapsing & grouping rules** (`31:16 | Reserved`, `EN15..EN0`) | Doing OCR *and* run-length aggregation (`EN15`, `EN14`, ... `EN0` $\rightarrow$ `EN15..EN0`) simultaneously in one pass often causes the model to skip fields, hallucinate range endpoints, or forget to collapse consecutive `Reserved` cells. |
| **Counting rows for fallback** (`exceeds ~40 rows, fall back to a flat bullet list`) | Autoregressive models do not know how many rows a table has until they generate them. An 8B model will often start a pipe table and either run past 40 rows or switch mid-table into bullets. |
| **5 conditional schemas in one prompt** | Carrying instructions for `data_table`, `diagram`, `other`, and `empty` inside the prompt context adds token noise even when the image is a `register_map`, slightly diluting attention on strict formatting rules (like "no code fences"). |

---

### How to Make It Rock-Solid on `qwen3-vl:8b-instruct`

You can keep the fast non-thinking 8B model and dramatically boost accuracy with three adjustments:

#### 1. Split Classification from Extraction (Two-Stage Pipeline)

Instead of stuffing all 5 schemas into one mega-prompt, run a tiny, ultra-fast first call (~20 tokens output) to classify the image, then send **only the matching extraction prompt** in the second call:

* **Call 1 (Classifier):** *"Classify this hardware manual figure into exactly one word: `register_map`, `data_table`, `diagram`, `other`, or `empty`."*
* **Call 2 (Extractor):** Send only the rules for that specific type. Cutting 75% of irrelevant conditional instructions noticeably improves instruction adherence on 8B models.

#### 2. Offload Aggregation & Collapsing to Python Post-Processing

Have the 8B VLM do what it excels at—**verbatim visual transcription**—and let a 15-line Python regex/parser script do the deterministic cleanup:

* Let the model output every bit/field row individually (`| 31 | Reserved | ... |`, `| 30 | Reserved | ... |`, or `| 15 | EN15 | ... |`), and collapse consecutive `Reserved` rows or `EN15..EN0` sequences in Python afterward.
* Similarly, don't ask the VLM to count 40 rows; parse the pipe table in Python and convert it to a bullet list programmatically if `len(rows) > 40`.

#### 3. Give One Concrete Few-Shot Example per Type

8B non-thinking models follow **structural examples** far better than abstract prose rules. Adding a 4-line example of a split bit-header register map (showing `RDP[7:0]` mapped to bits `23:16` rather than `7:0`) will cut bit-alignment errors in half.

---

### Verdict

* **As written:** It will follow the top-level structure (`<!-- type: ... -->`, Markdown tables, no commentary) ~85–90% of the time, but expect occasional off-by-one bit ranges on stacked register maps and inconsistent collapsing of `Reserved` / indexed fields.
* **With a 2-step router + Python post-processing:** `qwen3-vl:8b-instruct` is fast, cheap, and accurate enough for production RAG ingestion.
