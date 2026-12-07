"""Standalone CLI tool to transcribe a single PNG figure into Markdown using pdf2md's VLM pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Sequence

from pdf2md import __version__
from pdf2md.assembler import _sanitize_vlm_markdown
from pdf2md.config import ConfigError, load_config
from pdf2md.prompts import get_prompts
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
        help="Optional path to write Markdown output (default: print to stdout).",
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
        print(f"VLM error: {exc}", file=sys.stderr)
        return 1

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
