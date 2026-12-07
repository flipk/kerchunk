"""Command-line interface for pdf2md."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Sequence

from pdf2md import __version__
from pdf2md.config import ConfigError, load_config
from pdf2md.pipeline import convert_pdf
from pdf2md.vlm_client import VLMClient, VLMError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pdf2md",
        description="Convert technical PDFs to Kerchunk-native Markdown.",
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="Path to a single .pdf file, or a directory when --batch is passed.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default="./output_md",
        help="Output directory (default: ./output_md).",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Treat input as a directory of PDFs.",
    )
    parser.add_argument("--profile", help="Named profile from kerchunk.toml.")
    parser.add_argument(
        "--config",
        help="Path to kerchunk.toml (default: KERCHUNK_CONFIG, ./kerchunk.toml, or ~/.config/kerchunk/kerchunk.toml).",
    )
    parser.add_argument("--base-url", help="Override VLM OpenAI-compatible base URL.")
    parser.add_argument("--model", help="Override VLM model name.")
    parser.add_argument("--api-key", help="Override VLM API key.")
    parser.add_argument("--workers", type=int, help="Override concurrent VLM worker count.")
    parser.add_argument("--ca-bundle", help="Path to custom CA bundle PEM file.")
    parser.add_argument(
        "--mode",
        choices=("hybrid", "vlm-all", "text-only"),
        default="hybrid",
        help="Conversion mode (default: hybrid).",
    )
    parser.add_argument(
        "--doc-type",
        choices=("hardware", "general"),
        default="hardware",
        help="Prompt profile for VLM transcription (default: hardware).",
    )
    parser.add_argument("--max-pages", type=int, help="Limit conversion to the first N pages.")
    parser.add_argument(
        "--page-range",
        help="Inclusive 1-based page range, e.g. 1-15.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Pages per checkpoint batch (default: 50).",
    )
    parser.add_argument(
        "--cache-dir",
        default="./.pdf2md_cache",
        help="Directory for content-addressed VLM cache (default: ./.pdf2md_cache).",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Re-run only items recorded as failed in a previous run.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run the VLM endpoint and vision capability preflight probe and exit.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bars.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    if not args.verbose:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)

    cli_overrides = {
        "base_url": args.base_url,
        "model": args.model,
        "api_key": args.api_key,
        "workers": args.workers,
        "ca_bundle": args.ca_bundle,
    }

    try:
        config = load_config(
            config_path=args.config,
            profile=args.profile,
            cli_overrides=cli_overrides,
        )
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.check:
        try:
            with VLMClient(config) as client:
                probe = client.check()
                if config.unload_after_ollama:
                    client.unload_ollama()
        except VLMError as exc:
            print(f"VLM preflight check FAILED: {exc}", file=sys.stderr)
            return 1

        print(f"VLM preflight check OK")
        print(f"  Profile:  {config.profile}")
        print(f"  Endpoint: {probe.base_url}")
        print(f"  Model:    {probe.model}")
        print(f"  Latency:  {probe.latency_sec:.2f}s")
        print(f"  Reply:    {probe.response_preview!r}")
        return 0

    if not args.input:
        parser.error("the following arguments are required: input (unless --check is specified)")

    input_path = Path(args.input)
    if args.batch:
        if not input_path.is_dir():
            print(f"Batch input is not a directory: {input_path}", file=sys.stderr)
            return 1
        pdf_files = sorted(input_path.glob("*.pdf"))
        if not pdf_files:
            print(f"No .pdf files found in {input_path}", file=sys.stderr)
            return 1
    else:
        pdf_files = [input_path]

    exit_code = 0
    for pdf_file in pdf_files:
        try:
            result = convert_pdf(
                pdf_file,
                output_dir=args.output_dir,
                config=config,
                mode=args.mode,
                doc_type=args.doc_type,
                max_pages=args.max_pages,
                page_range=args.page_range,
                batch_size=args.batch_size,
                cache_dir=args.cache_dir,
                show_progress=not args.no_progress,
            )
        except (FileNotFoundError, ValueError, VLMError) as exc:
            print(f"Conversion error for {pdf_file}: {exc}", file=sys.stderr)
            exit_code = 1
            continue

        m = result.assembly.manifest
        print(
            f"Converted {pdf_file.name}: {m['processed_pages']}/{m['total_pages']} pages "
            f"(mode={m['mode']}, doc_type={m['doc_type']}, elapsed={m['elapsed_sec']}s)"
        )
        print(
            f"  Triage:   text_only={m['triage_counts']['text_only']}, "
            f"hybrid_figures={m['triage_counts']['hybrid_figures']}, "
            f"full_page_vlm={m['triage_counts']['full_page_vlm']}"
        )
        print(
            f"  Stats:    tables={m['table_count']}, figures={m['figure_count']}, "
            f"cache_hits={m['cache_hits']}, cache_misses={m['cache_misses']}, "
            f"failed={len(m['failed_items'])}"
        )
        print(f"  Markdown: {result.markdown_path}")
        print(f"  Manifest: {result.manifest_path}")
        if m["failed_items"]:
            exit_code = 1

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
