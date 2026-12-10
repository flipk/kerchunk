"""Standalone CLI tool to transcribe a single PNG figure into Markdown using pdf2md's VLM pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from pdf2md import __version__
from pdf2md.assembler import _sanitize_vlm_markdown
from pdf2md.cache import VLMCacheEntry, compute_cache_key
from pdf2md.config import ConfigError, load_config
from pdf2md.prompts import PROMPT_VERSION, get_prompts
from pdf2md.vlm_client import VLMClient, VLMError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="png2md",
        description="Transcribe a single PNG figure into Markdown using pdf2md's hardware figure prompt.",
    )
    parser.add_argument(
        "image",
        help="Path to the input PNG file.",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Optional path to write output (default: stdout, or <image>.json when --json is set).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Write a VLMCacheEntry-format JSON file to <image>.json (or -o/--output).",
    )
    parser.add_argument(
        "--config",
        help="Path to kerchunk.toml (default: KERCHUNK_CONFIG, ./kerchunk.toml, or ~/.config/kerchunk/kerchunk.toml).",
    )
    parser.add_argument("--profile", help="Named profile from kerchunk.toml.")
    parser.add_argument("--model", help="Override VLM model name.")
    parser.add_argument(
        "--doc-type",
        choices=("hardware", "general"),
        default="hardware",
        help="Prompt profile (default: hardware).",
    )
    parser.add_argument(
        "--kind",
        choices=("figure", "full_page"),
        default="figure",
        help="Prompt kind (default: figure).",
    )
    parser.add_argument("--section", help="Optional section heading context.")
    parser.add_argument("--caption", help="Optional figure caption context.")
    parser.add_argument("--context", default="", help="Optional surrounding text context.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def _write_json_entry(out_path: Path, entry: VLMCacheEntry) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(asdict(entry), indent=2, ensure_ascii=False) + "\n"
    out_path.write_text(payload, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    image_path = Path(args.image)
    if not image_path.is_file():
        print(f"Error: PNG file not found: {image_path}", file=sys.stderr)
        return 2

    cli_overrides: dict[str, object] = {}
    if args.model:
        cli_overrides["model"] = args.model

    try:
        config = load_config(
            config_path=args.config,
            profile=args.profile,
            cli_overrides=cli_overrides,
        )
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    system_prompt, user_prompt = get_prompts(
        args.doc_type,
        args.kind,
        section_heading=args.section,
        caption=args.caption,
        surrounding_text=args.context,
    )

    image_bytes = image_path.read_bytes()
    cache_key = compute_cache_key(
        image_bytes,
        prompt_version=PROMPT_VERSION,
        doc_type=args.doc_type,
        model_id=config.model,
        kind=args.kind,
    )
    json_out_path = Path(args.output) if args.output else image_path.with_suffix(".json")

    try:
        with VLMClient(config) as client:
            try:
                response = client.transcribe_image(
                    image_bytes,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                )
            finally:
                if config.unload_after_ollama:
                    client.unload_ollama()
    except VLMError as exc:
        if args.json:
            error_entry = VLMCacheEntry(
                cache_key=cache_key,
                content="",
                model=config.model,
                doc_type=args.doc_type,
                prompt_version=PROMPT_VERSION,
                kind=args.kind,
                latency_sec=exc.latency_sec,
                prompt_tokens=exc.prompt_tokens,
                completion_tokens=exc.completion_tokens,
                reasoning=exc.reasoning,
                error=str(exc),
                image_path=str(image_path),
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
            _write_json_entry(json_out_path, error_entry)
        print(f"VLM error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        entry = VLMCacheEntry(
            cache_key=cache_key,
            content=response.content,
            model=response.model,
            doc_type=args.doc_type,
            prompt_version=PROMPT_VERSION,
            kind=args.kind,
            latency_sec=response.latency_sec,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            reasoning=response.reasoning,
            error=None,
            image_path=str(image_path),
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        _write_json_entry(json_out_path, entry)
        return 0

    markdown = _sanitize_vlm_markdown(response.content) + "\n"

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(markdown, encoding="utf-8")
    else:
        sys.stdout.write(markdown)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
