"""Command-line interface for querying a `.kerchunk/` database directly.

Mirrors the MCP server tools (`search_code`, `search_docs`, `code_research`,
`doc_research`, `index_status`) in read-only mode without starting a background
watcher or modifying the repository.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Sequence

import duckdb

from .client import InferenceClient
from .config import Config
from .db import DocVectorStore, VectorStore
from .query import format_code_hits, format_doc_hits, search_code_hits, search_doc_hits
from .research import CodeResearcher, DocResearcher
from .telemetry import TimingContext, format_timing_footer


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kerchunk-cli",
        description="Semantic search and multi-hop research over a .kerchunk/ database.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Repository root directory containing .kerchunk/ (default: KERCHUNK_ROOT_DIR or CWD).",
    )
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=None,
        help="Explicit path to a .kerchunk/ directory (overrides --root for database lookup).",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Output structured JSON (supported by search-code, search-docs, and status).",
    )
    parser.add_argument(
        "--timing",
        action="store_true",
        help="Append a timing breakdown footer to text output.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging to stderr.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # search-code
    p_code = subparsers.add_parser(
        "search-code",
        help="Semantic + hybrid AST-aware code search.",
    )
    p_code.add_argument("query", help="Natural-language or symbol query.")
    p_code.add_argument("--limit", type=int, default=8, help="Maximum number of results (default: 8).")
    p_code.add_argument("--language", default=None, help="Filter by language (e.g. python, rust).")
    p_code.add_argument("--path-prefix", default=None, help="Filter by relative file path prefix.")

    # search-docs
    p_docs = subparsers.add_parser(
        "search-docs",
        help="Semantic + hybrid Markdown documentation search.",
    )
    p_docs.add_argument("query", help="Natural-language or technical term query.")
    p_docs.add_argument("--limit", type=int, default=8, help="Maximum number of results (default: 8).")
    p_docs.add_argument("--path-prefix", default=None, help="Filter by relative file path prefix.")
    p_docs.add_argument("--section", default=None, help="Filter by Markdown section breadcrumb substring.")

    # code-research
    p_code_res = subparsers.add_parser(
        "code-research",
        help="Multi-hop architectural code research (requires KERCHUNK_CHAT_MODEL).",
    )
    p_code_res.add_argument("question", help="Architectural or cross-file question.")
    p_code_res.add_argument("--max-hops", type=int, default=2, help="Maximum retrieval hops (default: 2).")
    p_code_res.add_argument("--language", default=None, help="Filter by language.")
    p_code_res.add_argument("--path-prefix", default=None, help="Filter by relative file path prefix.")

    # doc-research
    p_doc_res = subparsers.add_parser(
        "doc-research",
        help="Multi-hop technical documentation research (requires KERCHUNK_CHAT_MODEL).",
    )
    p_doc_res.add_argument("question", help="Complex documentation or specification question.")
    p_doc_res.add_argument("--max-hops", type=int, default=2, help="Maximum retrieval hops (default: 2).")
    p_doc_res.add_argument("--path-prefix", default=None, help="Filter by relative file path prefix.")

    # status
    subparsers.add_parser(
        "status",
        help="Show indexed file/chunk counts and active model configuration.",
    )

    return parser


def _format_duckdb_error(exc: duckdb.IOException, db_path: Path) -> str:
    msg = str(exc)
    if "lock" in msg.lower():
        return (
            f"Error: Could not open '{db_path}' because another process holds a DuckDB lock.\n"
            "If a kerchunk MCP server is currently running for this repository, stop it first "
            "before querying with kerchunk-cli."
        )
    return f"Error: Failed to open DuckDB database '{db_path}': {msg}"


def _open_code_store(cfg: Config) -> VectorStore:
    return VectorStore(cfg.db_path, read_only=True)


def _open_doc_store(cfg: Config) -> DocVectorStore:
    return DocVectorStore(cfg.doc_db_path, read_only=True)


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Execute the kerchunk CLI and return a process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    cfg = Config.from_env(cwd=args.root, read_only=True, db_dir=args.db_dir)
    include_timing = args.timing or cfg.include_timing

    if args.command in {"code-research", "doc-research"} and not cfg.chat_model:
        print(
            f"Error: '{args.command}' requires KERCHUNK_CHAT_MODEL to be configured.",
            file=sys.stderr,
        )
        return 2

    store: VectorStore | None = None
    doc_store: DocVectorStore | None = None
    client: InferenceClient | None = None
    active_db_path: Path = cfg.db_path

    try:
        if args.command == "status":
            code_stats: dict[str, int] | None = None
            doc_stats: dict[str, int] | None = None

            if cfg.db_path.exists():
                active_db_path = cfg.db_path
                store = _open_code_store(cfg)
                code_stats = store.stats()
            if cfg.doc_db_path.exists():
                active_db_path = cfg.doc_db_path
                doc_store = _open_doc_store(cfg)
                doc_stats = doc_store.stats()

            if code_stats is None and doc_stats is None:
                print(
                    f"Error: No kerchunk databases found in '{cfg.db_path.parent}'.",
                    file=sys.stderr,
                )
                return 1

            payload = {
                "indexed_files": code_stats["indexed_files"] if code_stats else 0,
                "total_chunks": code_stats["total_chunks"] if code_stats else 0,
                "doc_files": doc_stats["indexed_files"] if doc_stats else 0,
                "doc_chunks": doc_stats["total_chunks"] if doc_stats else 0,
                "root_dir": str(cfg.root_dir),
                "db_path": str(cfg.db_path),
                "doc_db_path": str(cfg.doc_db_path),
                "embed_model": cfg.embed_model,
                "rerank_model": cfg.rerank_model,
                "chat_model": cfg.chat_model,
            }
            if args.as_json:
                print(json.dumps(payload, indent=2))
            else:
                print(f"Root dir:     {payload['root_dir']}")
                print(
                    f"Code index:   {payload['indexed_files']} files, "
                    f"{payload['total_chunks']} chunks ({payload['db_path']})"
                )
                print(
                    f"Doc index:    {payload['doc_files']} files, "
                    f"{payload['doc_chunks']} chunks ({payload['doc_db_path']})"
                )
                print(f"Embed model:  {payload['embed_model']}")
                print(f"Rerank model: {payload['rerank_model'] or '(disabled)'}")
                print(f"Chat model:   {payload['chat_model'] or '(disabled)'}")
            return 0

        if args.command == "search-code":
            active_db_path = cfg.db_path
            store = _open_code_store(cfg)
            client = InferenceClient(cfg)
            with TimingContext(
                "search_code",
                {"limit": args.limit, "rerank_enabled": bool(cfg.rerank_model)},
            ) as tctx:
                hits = search_code_hits(
                    cfg,
                    store,
                    client,
                    args.query,
                    limit=args.limit,
                    language=args.language,
                    path_prefix=args.path_prefix,
                )
                if args.as_json:
                    output = json.dumps(hits, indent=2)
                elif not hits:
                    stats = store.stats()
                    output = (
                        f"No matches found (indexed_files={stats['indexed_files']}, "
                        f"total_chunks={stats['total_chunks']})."
                    )
                else:
                    output = format_code_hits(hits)
            if include_timing and not args.as_json:
                output += format_timing_footer(tctx.summary())
            print(output)
            return 0

        if args.command == "search-docs":
            active_db_path = cfg.doc_db_path
            doc_store = _open_doc_store(cfg)
            client = InferenceClient(cfg)
            with TimingContext(
                "search_docs",
                {"limit": args.limit, "rerank_enabled": bool(cfg.rerank_model)},
            ) as tctx:
                hits = search_doc_hits(
                    cfg,
                    doc_store,
                    client,
                    args.query,
                    limit=args.limit,
                    path_prefix=args.path_prefix,
                    section=args.section,
                )
                if args.as_json:
                    output = json.dumps(hits, indent=2)
                elif not hits:
                    stats = doc_store.stats()
                    output = (
                        f"No documentation matches found (doc_files={stats['indexed_files']}, "
                        f"doc_chunks={stats['total_chunks']})."
                    )
                else:
                    output = format_doc_hits(hits)
            if include_timing and not args.as_json:
                output += format_timing_footer(tctx.summary())
            print(output)
            return 0

        if args.command == "code-research":
            active_db_path = cfg.db_path
            store = _open_code_store(cfg)
            client = InferenceClient(cfg)
            researcher = CodeResearcher(cfg, store, client)
            with TimingContext(
                "code_research",
                {"max_hops": args.max_hops, "rerank_enabled": bool(cfg.rerank_model)},
            ) as tctx:
                output = researcher.run(
                    question=args.question,
                    max_hops=args.max_hops,
                    language=args.language,
                    path_prefix=args.path_prefix,
                )
            if include_timing:
                output += format_timing_footer(tctx.summary())
            print(output)
            return 0

        if args.command == "doc-research":
            active_db_path = cfg.doc_db_path
            doc_store = _open_doc_store(cfg)
            client = InferenceClient(cfg)
            researcher = DocResearcher(cfg, doc_store, client)
            with TimingContext(
                "doc_research",
                {"max_hops": args.max_hops, "rerank_enabled": bool(cfg.rerank_model)},
            ) as tctx:
                output = researcher.run(
                    question=args.question,
                    max_hops=args.max_hops,
                    path_prefix=args.path_prefix,
                )
            if include_timing:
                output += format_timing_footer(tctx.summary())
            print(output)
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except duckdb.IOException as exc:
        print(_format_duckdb_error(exc, active_db_path), file=sys.stderr)
        return 1
    finally:
        if client is not None:
            client.close()
        if store is not None:
            store.close()
        if doc_store is not None:
            doc_store.close()


def main() -> None:
    sys.exit(run_cli())


if __name__ == "__main__":
    main()
