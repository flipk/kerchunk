"""End-to-end 3-phase conversion pipeline: Phase 1 (CPU) -> Phase 2 (VLM) -> Phase 3 (CPU)."""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pdf2md.assembler import AssemblyResult, assemble_document
from pdf2md.cache import VLMCache, VLMCacheEntry, compute_cache_key
from pdf2md.config import VLMConfig
from pdf2md.extractor import VLMWorkItem, extract_pdf
from pdf2md.progress import ProgressBar
from pdf2md.prompts import PROMPT_VERSION, DocType
from pdf2md.transcriber import transcribe_item
from pdf2md.vlm_client import VLMClient, VLMError

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """Paths and summary produced by converting a single PDF."""

    markdown_path: Path
    manifest_path: Path
    assembly: AssemblyResult


def convert_pdf(
    pdf_path: str | Path,
    *,
    output_dir: str | Path,
    config: VLMConfig,
    mode: Literal["hybrid", "vlm-all", "text-only"] = "hybrid",
    doc_type: DocType = "hardware",
    max_pages: int | None = None,
    page_range: str | None = None,
    batch_size: int = 50,
    cache_dir: str | Path = ".pdf2md_cache",
    show_progress: bool = True,
    vlm_client: VLMClient | None = None,
) -> PipelineResult:
    """Execute Phase 1 -> Phase 2 -> Phase 3 for a single PDF."""
    start_time = time.perf_counter()
    src_path = Path(pdf_path)
    out_dir = Path(output_dir)
    cache_root = Path(cache_dir)

    # Phase 1: CPU extraction, triage, and figure/page PNG rendering
    logger.info("Phase 1 (CPU): extracting %s (mode=%s)", src_path.name, mode)
    phase1_bar: ProgressBar | None = None

    def _on_page(done: int, total: int) -> None:
        nonlocal phase1_bar
        if not show_progress:
            return
        if phase1_bar is None:
            phase1_bar = ProgressBar("Phase 1 (CPU)", total, unit="pages", enabled=True)
        phase1_bar.advance(1)

    try:
        extraction = extract_pdf(
            src_path,
            mode=mode,
            max_pages=max_pages,
            page_range=page_range,
            batch_size=batch_size,
            max_image_dim=config.max_image_dim,
            render_dir=cache_root / "renders" / src_path.stem,
            on_page=_on_page,
        )
    finally:
        if phase1_bar is not None:
            phase1_bar.finish()

    # Phase 2: Batched VLM transcription with content-addressed caching
    transcriptions: dict[str, str] = {}
    failures: dict[str, str] = {}
    skipped_items: set[str] = set()
    cache_hits = 0
    cache_misses = 0

    if mode != "text-only" and extraction.vlm_items:
        cache = VLMCache(cache_root)

        # Deduplicate identical images/kinds within this document
        key_to_items: dict[str, list[VLMWorkItem]] = {}
        key_to_bytes: dict[str, bytes] = {}
        for item in extraction.vlm_items:
            img_bytes = item.image_path.read_bytes()
            key = compute_cache_key(
                img_bytes,
                prompt_version=PROMPT_VERSION,
                doc_type=doc_type,
                model_id=config.model,
                kind=item.kind,
            )
            key_to_items.setdefault(key, []).append(item)
            key_to_bytes[key] = img_bytes

        pending_keys: list[str] = []
        key_status: dict[str, tuple[str, float]] = {}
        for key, items in key_to_items.items():
            cached = cache.get(key)
            if cached is not None:
                cache_hits += 1
                key_status[key] = ("cached", cached.latency_sec)
                logger.debug(
                    "VLM cache hit (page %d): %s -> %s",
                    items[0].page_num,
                    items[0].image_path,
                    cache._entry_path(key),
                )
                if cached.figure_type == "noise_or_empty":
                    for item in items:
                        skipped_items.add(item.item_id)
                else:
                    for item in items:
                        transcriptions[item.item_id] = cached.content
            else:
                pending_keys.append(key)

        def _write_index() -> None:
            index_lines = [
                "page\tstatus\tlatency_s\tkind\treason\tpng\tjson\tsection"
            ]
            for k, items_for_key in key_to_items.items():
                st, lat = key_status.get(k, ("pending", 0.0))
                jpath = cache._entry_path(k)
                for it in items_for_key:
                    sec = " ".join((it.section_heading or "").split())
                    index_lines.append(
                        f"{it.page_num}\t{st}\t{lat:.2f}\t{it.kind}\t{it.reason}\t"
                        f"{it.image_path}\t{jpath}\t{sec}"
                    )
            cache_root.mkdir(parents=True, exist_ok=True)
            (cache_root / f"{src_path.stem}.index.txt").write_text(
                "\n".join(index_lines) + "\n", encoding="utf-8"
            )

        _write_index()

        logger.info(
            "Phase 2 (VLM): %d unique items (%d cache hits, %d to transcribe, workers=%d)",
            len(key_to_items),
            cache_hits,
            len(pending_keys),
            config.workers,
        )

        if pending_keys:
            owns_client = vlm_client is None
            client = vlm_client if vlm_client is not None else VLMClient(config)
            try:
                def _run_one(key: str) -> tuple[str, str | None, str | None, bool]:
                    rep_item = key_to_items[key][0]
                    try:
                        logger.debug(
                            "Submitting VLM image (page %d, kind=%s, reason=%s): %s -> %s",
                            rep_item.page_num,
                            rep_item.kind,
                            rep_item.reason,
                            rep_item.image_path,
                            cache._entry_path(key),
                        )
                        result = transcribe_item(
                            client,
                            key_to_bytes[key],
                            doc_type=doc_type,
                            kind=rep_item.kind,
                            section_heading=rep_item.section_heading,
                            caption=rep_item.caption,
                            surrounding_text=rep_item.surrounding_text,
                            two_stage=config.two_stage,
                        )
                        entry = VLMCacheEntry(
                            cache_key=key,
                            content=result.content,
                            model=result.model,
                            doc_type=doc_type,
                            prompt_version=PROMPT_VERSION,
                            kind=rep_item.kind,
                            latency_sec=result.latency_sec,
                            prompt_tokens=result.prompt_tokens,
                            completion_tokens=result.completion_tokens,
                            reasoning=result.reasoning,
                            image_path=str(rep_item.image_path),
                            system_prompt=result.system_prompt,
                            user_prompt=result.user_prompt,
                            figure_type=result.figure_type,
                            classification_reason=result.classification_reason,
                        )
                        cache.put(entry)
                        is_noise = result.figure_type == "noise_or_empty"
                        key_status[key] = ("skipped" if is_noise else "ok", result.latency_sec)
                        return key, result.content, None, is_noise
                    except VLMError as exc:
                        logger.error(
                            "VLM failed for page %d item %s: %s",
                            rep_item.page_num,
                            rep_item.item_id,
                            exc,
                        )
                        failed_entry = VLMCacheEntry(
                            cache_key=key,
                            content="",
                            model=config.model,
                            doc_type=doc_type,
                            prompt_version=PROMPT_VERSION,
                            kind=rep_item.kind,
                            latency_sec=exc.latency_sec,
                            prompt_tokens=exc.prompt_tokens,
                            completion_tokens=exc.completion_tokens,
                            reasoning=exc.reasoning,
                            error=str(exc),
                            image_path=str(rep_item.image_path),
                        )
                        cache.put(failed_entry)
                        key_status[key] = ("failed", exc.latency_sec)
                        return key, None, str(exc), False

                with (
                    ProgressBar(
                        "Phase 2 (VLM)",
                        len(pending_keys),
                        unit="images",
                        enabled=show_progress,
                    ) as vlm_bar,
                    ThreadPoolExecutor(max_workers=config.workers) as pool,
                ):
                    futures = [pool.submit(_run_one, key) for key in pending_keys]
                    for fut in as_completed(futures):
                        key, content, err, is_noise = fut.result()
                        cache_misses += 1
                        if is_noise:
                            for item in key_to_items[key]:
                                skipped_items.add(item.item_id)
                        elif content is not None:
                            for item in key_to_items[key]:
                                transcriptions[item.item_id] = content
                        else:
                            for item in key_to_items[key]:
                                failures[item.item_id] = err or "unknown_error"
                        _write_index()
                        vlm_bar.advance(1)

                if config.unload_after_ollama:
                    client.unload_ollama()
            finally:
                if owns_client:
                    client.close()

        _write_index()

    # Phase 3: Kerchunk-native Markdown + audit manifest assembly
    elapsed = time.perf_counter() - start_time
    logger.info("Phase 3 (CPU): assembling Markdown and manifest")
    assembly = assemble_document(
        extraction,
        transcriptions=transcriptions,
        failures=failures,
        skipped_items=skipped_items,
        mode=mode,
        doc_type=doc_type,
        model_id=config.model,
        prompt_version=PROMPT_VERSION,
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        elapsed_sec=elapsed,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{src_path.stem}.md"
    manifest_path = out_dir / f"{src_path.stem}.manifest.json"

    md_path.write_text(assembly.markdown, encoding="utf-8")
    manifest_path.write_text(
        json.dumps(assembly.manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return PipelineResult(
        markdown_path=md_path,
        manifest_path=manifest_path,
        assembly=assembly,
    )
