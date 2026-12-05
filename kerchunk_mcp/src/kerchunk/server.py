"""FastMCP server assembly, tool registration, and process lifecycle entry point.

`create_server()` wires together configuration, the code and documentation
DuckDB stores, the inference HTTP client, the background `RepoIndexer`, and
(when `KERCHUNK_CHAT_MODEL` is set) the multi-hop researchers, then exposes
them as MCP tools:
- `search_code` / `search_docs`: single-hop hybrid search with optional reranking.
- `code_research` / `doc_research`: conditionally registered multi-hop RAG tools.
- `index_status`: health/progress summary for debugging and client inspection.

`main()` configures stderr/file logging, starts background indexing, runs the
MCP stdio event loop, and guarantees ordered resource teardown on exit.
"""

from __future__ import annotations

import logging
import os
import re
import signal
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastmcp import FastMCP
    from .client import InferenceClient
    from .config import Config
    from .db import DocVectorStore, VectorStore
    from .telemetry import TimingContext
    from .watcher import RepoIndexer

log = logging.getLogger("kerchunk.server")


def create_server(
    cfg: Config | None = None,
) -> tuple[FastMCP, VectorStore, DocVectorStore, InferenceClient, RepoIndexer]:
    """Instantiate all kerchunk components and register MCP tools on a `FastMCP` server."""
    from fastmcp import FastMCP
    from .client import InferenceClient
    from .config import Config
    from .db import DocVectorStore, VectorStore
    from .research import CodeResearcher, DocResearcher, extract_doc_tokens
    from .telemetry import (
        MetricsRegistry,
        TimingContext,
        format_debug_spans,
        format_perf_log,
        format_timing_footer,
        span,
    )
    from .watcher import RepoIndexer

    cfg = cfg or Config.from_env()
    metrics = MetricsRegistry()
    store = VectorStore(cfg.db_path)
    doc_store = DocVectorStore(cfg.doc_db_path)
    client = InferenceClient(cfg)
    indexer = RepoIndexer(cfg, store, client, doc_store=doc_store, metrics=metrics)
    # Multi-hop researchers require a chat model; omit their MCP tools when unconfigured
    # so clients are not advertised tools that would fail on invocation.
    researcher = CodeResearcher(cfg, store, client) if cfg.chat_model else None
    doc_researcher = DocResearcher(cfg, doc_store, client) if cfg.chat_model else None

    mcp = FastMCP("kerchunk")

    def _finalize_tool(tctx: TimingContext, result: str) -> str:
        summary = tctx.summary()
        metrics.record_tool(summary)
        log.info("%s", format_perf_log(summary))
        if log.isEnabledFor(logging.DEBUG):
            log.debug("%s", format_debug_spans(summary))
        if cfg.include_timing:
            return result + format_timing_footer(summary)
        return result

    @mcp.tool()
    def search_code(
        query: str,
        limit: int = 8,
        language: str | None = None,
        path_prefix: str | None = None,
    ) -> str:
        """
        Semantic + hybrid AST-aware code search over the current repository.
        Use this first when locating implementations, symbols, architecture, or behavior
        instead of running recursive grep or reading full files.
        """
        log.info(
            "search_code query=%r limit=%d language=%s path_prefix=%s",
            query,
            limit,
            language,
            path_prefix,
        )
        with TimingContext(
            "search_code", {"limit": limit, "rerank_enabled": bool(cfg.rerank_model)}
        ) as tctx:
            query_vec = client.embed([query])[0]
            with span("tokenize", "python_cpu"):
                tokens = [t for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", query)]
            # Over-fetch 3x (at least 24) when a reranker is active so the cross-encoder
            # can promote relevant hits that ranked lower under bi-encoder similarity alone.
            candidate_limit = max(limit * 3, 24) if cfg.rerank_model else limit

            candidates = store.search(
                query_embedding=query_vec,
                keyword_terms=tokens,
                limit=candidate_limit,
                language=language,
                path_prefix=path_prefix,
            )

            if not candidates:
                # Surface index stats so the caller can tell whether the index is still warming up.
                stats = store.stats()
                result = (
                    f"No matches found (indexed_files={stats['indexed_files']}, "
                    f"total_chunks={stats['total_chunks']}, "
                    f"initial_scan_complete={indexer.initial_scan_complete.is_set()})."
                )
            else:
                if cfg.rerank_model and len(candidates) > 1:
                    reranked = client.rerank(query, [c["content"] for c in candidates], top_n=limit)
                    if reranked:
                        # Reorder candidates by reranker score; bounds check guards against malformed responses.
                        candidates = [
                            {**candidates[idx], "score": score}
                            for idx, score in reranked
                            if 0 <= idx < len(candidates)
                        ]
                    else:
                        # Fall back to the original hybrid DuckDB ranking if reranking failed.
                        candidates = candidates[:limit]
                else:
                    candidates = candidates[:limit]

                with span("format_output", "python_cpu"):
                    blocks: list[str] = []
                    for idx, hit in enumerate(candidates, start=1):
                        blocks.append(
                            f"### [{idx}] {hit['file_path']}:{hit['start_line']}-{hit['end_line']} "
                            f"(scope: `{hit['symbol_path']}`, score: {hit['score']:.3f})\n"
                            f"```{hit['language']}\n{hit['content']}\n```"
                        )
                    result = "\n\n".join(blocks)
        return _finalize_tool(tctx, result)

    if researcher is not None:
        @mcp.tool()
        def code_research(
            question: str,
            max_hops: int = 2,
            language: str | None = None,
            path_prefix: str | None = None,
        ) -> str:
            """
            Deep multi-hop architectural code research. Decomposes complex questions into
            multiple semantic/lexical searches, inspects gaps across files, and returns a
            synthesized explanation with exact file:line citations.
            """
            log.info(
                "code_research question=%r max_hops=%d language=%s path_prefix=%s",
                question,
                max_hops,
                language,
                path_prefix,
            )
            with TimingContext(
                "code_research",
                {"max_hops": max_hops, "rerank_enabled": bool(cfg.rerank_model)},
            ) as tctx:
                result = researcher.run(
                    question=question,
                    max_hops=max_hops,
                    language=language,
                    path_prefix=path_prefix,
                )
            return _finalize_tool(tctx, result)

    @mcp.tool()
    def search_docs(
        query: str,
        limit: int = 8,
        path_prefix: str | None = None,
        section: str | None = None,
    ) -> str:
        """
        Semantic + hybrid Markdown documentation search over the current repository.
        Use this for manuals, datasheets, protocol specifications, register definitions,
        and project Markdown docs instead of reading large documentation files in full.
        """
        log.info(
            "search_docs query=%r limit=%d path_prefix=%s section=%s",
            query,
            limit,
            path_prefix,
            section,
        )
        with TimingContext(
            "search_docs", {"limit": limit, "rerank_enabled": bool(cfg.rerank_model)}
        ) as tctx:
            query_vec = client.embed([query])[0]
            with span("tokenize", "python_cpu"):
                tokens = extract_doc_tokens(query)
            candidate_limit = max(limit * 3, 24) if cfg.rerank_model else limit

            candidates = doc_store.search(
                query_embedding=query_vec,
                keyword_terms=tokens,
                limit=candidate_limit,
                path_prefix=path_prefix,
                section=section,
            )

            if not candidates:
                stats = doc_store.stats()
                result = (
                    f"No documentation matches found (doc_files={stats['indexed_files']}, "
                    f"doc_chunks={stats['total_chunks']}, "
                    f"initial_doc_scan_complete={indexer.initial_doc_scan_complete.is_set()})."
                )
            else:
                if cfg.rerank_model and len(candidates) > 1:
                    reranked = client.rerank(query, [c["content"] for c in candidates], top_n=limit)
                    if reranked:
                        candidates = [
                            {**candidates[idx], "score": score}
                            for idx, score in reranked
                            if 0 <= idx < len(candidates)
                        ]
                    else:
                        candidates = candidates[:limit]
                else:
                    candidates = candidates[:limit]

                with span("format_output", "python_cpu"):
                    blocks: list[str] = []
                    for idx, hit in enumerate(candidates, start=1):
                        table_tag = ", table" if hit["has_table"] else ""
                        blocks.append(
                            f"### [{idx}] {hit['file_path']}:{hit['start_line']}-{hit['end_line']} "
                            f"(section: `{hit['section_path']}`{table_tag}, score: {hit['score']:.3f})\n"
                            f"{hit['content']}"
                        )
                    result = "\n\n".join(blocks)
        return _finalize_tool(tctx, result)

    if doc_researcher is not None:
        @mcp.tool()
        def doc_research(
            question: str,
            max_hops: int = 2,
            path_prefix: str | None = None,
        ) -> str:
            """
            Deep multi-hop technical documentation research. Decomposes complex questions
            about manuals, datasheets, or protocol specs into targeted searches, follows
            cross-references, and returns a synthesized answer with file:line and section citations.
            """
            log.info(
                "doc_research question=%r max_hops=%d path_prefix=%s",
                question,
                max_hops,
                path_prefix,
            )
            with TimingContext(
                "doc_research",
                {"max_hops": max_hops, "rerank_enabled": bool(cfg.rerank_model)},
            ) as tctx:
                result = doc_researcher.run(
                    question=question,
                    max_hops=max_hops,
                    path_prefix=path_prefix,
                )
            return _finalize_tool(tctx, result)

    @mcp.tool()
    def index_status() -> dict:
        """Returns current indexing progress, code/doc file & chunk counts, and active model config."""
        log.info("index_status requested")
        code_stats = store.stats()
        doc_stats = doc_store.stats()
        return {
            **code_stats,
            "doc_files": doc_stats["indexed_files"],
            "doc_chunks": doc_stats["total_chunks"],
            "initial_scan_complete": indexer.initial_scan_complete.is_set(),
            "initial_doc_scan_complete": indexer.initial_doc_scan_complete.is_set(),
            "root_dir": str(cfg.root_dir),
            "db_path": str(cfg.db_path),
            "doc_db_path": str(cfg.doc_db_path),
            "embed_model": cfg.embed_model,
            "rerank_model": cfg.rerank_model,
            "chat_model": cfg.chat_model,
            "indexing_perf": metrics.indexing_summary(),
        }

    @mcp.tool()
    def perf_stats(reset: bool = False) -> dict:
        """Returns live in-memory timing breakdowns, p95 latencies, and indexing throughput."""
        log.info("perf_stats requested reset=%s", reset)
        return metrics.snapshot(reset=reset)

    return mcp, store, doc_store, client, indexer


def _early_log_file() -> Path | None:
    """Resolve `.kerchunk/kerchunk.log` before heavy imports if file logging is enabled."""
    if os.getenv("KERCHUNK_LOG_FILE", "").strip().lower() not in {"1", "true", "yes", "on"}:
        return None
    env_root = os.getenv("KERCHUNK_ROOT_DIR", "").strip()
    root = (Path(env_root) if env_root else Path.cwd()).resolve()
    db_dir = root / ".kerchunk"
    try:
        db_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    return db_dir / "kerchunk.log"


def _configure_logging(log_file: Path | None) -> None:
    """Configure logging and Python warnings to target stderr and optional log file only."""
    # Log to stderr (never stdout) because MCP stdio transport owns stdout for JSON-RPC frames.
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_file is not None:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        handlers=handlers,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    logging.captureWarnings(True)


def _install_exception_hooks() -> None:
    """Route uncaught main-thread and worker-thread exceptions into the logger."""
    def _sys_excepthook(exc_type, exc_value, exc_tb) -> None:  # type: ignore[no-untyped-def]
        if issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        log.critical("Uncaught exception", exc_info=(exc_type, exc_value, exc_tb))
        logging.shutdown()
        sys.__excepthook__(exc_type, exc_value, exc_tb)

    def _threading_excepthook(args: threading.ExceptHookArgs) -> None:
        log.error(
            "Uncaught exception in thread %s",
            args.thread.name if args.thread else "<unknown>",
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    sys.excepthook = _sys_excepthook
    threading.excepthook = _threading_excepthook


def main() -> None:
    """CLI entry point: configure logging, launch background indexing, and serve MCP over stdio."""
    # Redirect sys.stdout to sys.stderr during startup/imports so stray prints or
    # third-party library banners can never corrupt the MCP JSON-RPC stream.
    real_stdout = sys.stdout
    sys.stdout = sys.stderr

    _configure_logging(_early_log_file())
    _install_exception_hooks()

    def _handle_sigterm(signum: int, _frame: object) -> None:
        log.info("Received signal %d; shutting down cleanly", signum)
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        from .config import Config

        cfg = Config.from_env()
        # Re-apply logging in case Config.from_env() created `.kerchunk/` or resolved a different path.
        _configure_logging(cfg.log_file)
        log.info("Starting kerchunk server for %s", cfg.root_dir)
        mcp, store, doc_store, client, indexer = create_server(cfg)
        indexer.start()
        try:
            sys.stdout = real_stdout
            mcp.run()
        finally:
            sys.stdout = sys.stderr
            # Stop background indexer threads first so no in-flight work touches the
            # HTTP client or DuckDB connections while they are being closed.
            indexer.stop()
            client.close()
            store.close()
            doc_store.close()
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException:
        log.critical("Fatal error in kerchunk server", exc_info=True)
        raise
    finally:
        log.info("Exiting kerchunk server")
        sys.stdout = real_stdout
        logging.shutdown()


if __name__ == "__main__":
    main()
