"""Phase 3: Kerchunk-native Markdown and audit manifest assembly."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pdf2md.extractor import DocumentExtraction, VLMWorkItem

_OUTER_FENCE_RE = re.compile(r"^\s*```(?:markdown|md)?\s*\n(.*?)\n```\s*$", re.DOTALL | re.IGNORECASE)
_IMAGE_LINK_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
_BLOCKQUOTE_TABLE_RE = re.compile(r"^(?:>\s*)+(\|.*\|)\s*$")
_MULTI_BLANK_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True, slots=True)
class AssemblyResult:
    """Final assembled Markdown and JSON-serializable audit manifest."""

    markdown: str
    manifest: dict[str, Any]


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _sanitize_vlm_markdown(text: str) -> str:
    cleaned = text.strip()
    fence_match = _OUTER_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    # Unwrap accidental '>' blockquotes around GFM table rows so Kerchunk parses them as top-level tables
    lines: list[str] = []
    for line in cleaned.splitlines():
        bq_match = _BLOCKQUOTE_TABLE_RE.match(line)
        if bq_match:
            lines.append(bq_match.group(1))
        else:
            lines.append(line)
    cleaned = "\n".join(lines)

    # Strip any external image links to keep output 100% self-contained
    cleaned = _IMAGE_LINK_RE.sub("", cleaned).strip()
    return cleaned


def _format_figure_section(item: VLMWorkItem, transcription: str) -> str:
    heading = item.caption.strip() if item.caption else f"Figure (Page {item.page_num})"
    body = _sanitize_vlm_markdown(transcription)
    return f"#### {heading}\n\n{body}" if body else f"#### {heading}"


def _format_failed_marker(item: VLMWorkItem, reason: str) -> str:
    safe_reason = " ".join(reason.split()).replace("-->", "--")[:200]
    marker = f"<!-- VLM_FAILED: page={item.page_num} item={item.item_id} reason={safe_reason} -->"
    if item.fallback_markdown:
        return f"{marker}\n\n{item.fallback_markdown}"
    return marker


def assemble_document(
    extraction: DocumentExtraction,
    *,
    transcriptions: dict[str, str],
    failures: dict[str, str],
    skipped_items: set[str] | None = None,
    mode: str,
    doc_type: str,
    model_id: str,
    prompt_version: str,
    cache_hits: int,
    cache_misses: int,
    elapsed_sec: float,
) -> AssemblyResult:
    """Splice Phase 2 VLM transcriptions into Phase 1 Markdown and build the audit manifest."""
    item_by_id: dict[str, VLMWorkItem] = {item.item_id: item for item in extraction.vlm_items}
    skipped = skipped_items or set()

    page_blocks: list[str] = []
    triage_counts = {"text_only": 0, "hybrid_figures": 0, "full_page_vlm": 0}
    total_tables = 0
    transcribed_figures = 0
    skipped_noise = 0
    failed_records: list[dict[str, Any]] = []

    for page in extraction.pages:
        triage_counts[page.triage] = triage_counts.get(page.triage, 0) + 1
        total_tables += page.table_count

        md = page.markdown
        for item in page.vlm_items:
            token = f"{{{{VLM_ITEM:{item.item_id}}}}}"
            if item.item_id in skipped:
                replacement = ""
                skipped_noise += 1
            elif item.item_id in failures:
                reason = failures[item.item_id]
                replacement = _format_failed_marker(item, reason)
                failed_records.append(
                    {
                        "page": item.page_num,
                        "item_id": item.item_id,
                        "kind": item.kind,
                        "reason": reason,
                        "image_path": str(item.image_path),
                    }
                )
            elif item.item_id in transcriptions:
                raw_text = transcriptions[item.item_id]
                sanitized = _sanitize_vlm_markdown(raw_text)
                if not sanitized:
                    reason = "empty_transcription"
                    replacement = _format_failed_marker(item, reason)
                    failed_records.append(
                        {
                            "page": item.page_num,
                            "item_id": item.item_id,
                            "kind": item.kind,
                            "reason": reason,
                            "image_path": str(item.image_path),
                        }
                    )
                elif item.kind == "figure":
                    replacement = _format_figure_section(item, raw_text)
                    transcribed_figures += 1
                else:
                    replacement = sanitized
            else:
                reason = "missing_transcription"
                replacement = _format_failed_marker(item, reason)
                failed_records.append(
                    {
                        "page": item.page_num,
                        "item_id": item.item_id,
                        "kind": item.kind,
                        "reason": reason,
                        "image_path": str(item.image_path),
                    }
                )
            md = md.replace(token, replacement)

        md = _IMAGE_LINK_RE.sub("", md).strip()
        if md:
            page_blocks.append(md)

    final_md = "\n\n".join(page_blocks)
    final_md = _MULTI_BLANK_RE.sub("\n\n", final_md).strip()
    if final_md:
        final_md += "\n"

    total_vlm = cache_hits + cache_misses
    hit_rate = round(cache_hits / total_vlm, 4) if total_vlm > 0 else 0.0

    manifest: dict[str, Any] = {
        "source_pdf": str(extraction.pdf_path),
        "source_sha256": _sha256_file(extraction.pdf_path) if extraction.pdf_path.is_file() else "",
        "total_pages": extraction.total_pages,
        "processed_pages": len(extraction.processed_pages),
        "mode": mode,
        "doc_type": doc_type,
        "model": model_id,
        "prompt_version": prompt_version,
        "triage_counts": triage_counts,
        "table_count": total_tables,
        "figure_count": transcribed_figures,
        "skipped_noise": skipped_noise,
        "vlm_work_items": len(item_by_id),
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "cache_hit_rate": hit_rate,
        "elapsed_sec": round(elapsed_sec, 3),
        "failed_items": failed_records,
    }

    return AssemblyResult(markdown=final_md, manifest=manifest)
