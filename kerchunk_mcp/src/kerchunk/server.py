"""FastMCP server assembly, tool registration, and process lifecycle entry point.

`create_server()` registers the Kerchunk MCP tools on a `FastMCP` instance and
delegates all search, research, status, and telemetry calls to the background
`kerchunk.daemon` process over its Unix domain socket:
- `search_code` / `search_docs`: single-hop hybrid search with optional reranking.
- `code_research` / `doc_research`: conditionally registered multi-hop RAG tools.
- `index_status`: health/progress summary for debugging and client inspection.
- `perf_stats`: live in-memory timing breakdowns, p95 latencies, and throughput.

`main()` configures stderr/file logging, ensures the shared background daemon is
running, runs the MCP stdio event loop, and exits cleanly without terminating the
shared daemon (which may still be serving CLI commands or other MCP sessions).
"""

from __future__ import annotations

import logging
import os
import signal
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fastmcp import FastMCP
    from .config import Config

log = logging.getLogger("kerchunk.server")


def create_server(cfg: Config | None = None) -> FastMCP:
    """Register Kerchunk MCP tools on a `FastMCP` server backed by the daemon IPC socket."""
    from fastmcp import FastMCP
    from .config import Config
    from .ipc_client import send_rpc
    from .telemetry import format_timing_footer

    cfg = cfg or Config.from_env()
    mcp = FastMCP("kerchunk")

    def _finalize_tool(resp: dict[str, Any]) -> str:
        result = str(resp.get("result", ""))
        timing = resp.get("timing")
        if cfg.include_timing and timing:
            return result + format_timing_footer(timing)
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
        resp = send_rpc(
            cfg,
            "search_code",
            {
                "query": query,
                "limit": limit,
                "language": language,
                "path_prefix": path_prefix,
            },
        )
        return _finalize_tool(resp)

    if cfg.chat_model:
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
            resp = send_rpc(
                cfg,
                "code_research",
                {
                    "question": question,
                    "max_hops": max_hops,
                    "language": language,
                    "path_prefix": path_prefix,
                },
            )
            return _finalize_tool(resp)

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
        resp = send_rpc(
            cfg,
            "search_docs",
            {
                "query": query,
                "limit": limit,
                "path_prefix": path_prefix,
                "section": section,
            },
        )
        return _finalize_tool(resp)

    if cfg.chat_model:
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
            resp = send_rpc(
                cfg,
                "doc_research",
                {
                    "question": question,
                    "max_hops": max_hops,
                    "path_prefix": path_prefix,
                },
            )
            return _finalize_tool(resp)

    @mcp.tool()
    def index_status() -> dict:
        """Returns current indexing progress, code/doc file & chunk counts, and active model config."""
        log.info("index_status requested")
        return send_rpc(cfg, "status")["result"]

    @mcp.tool()
    def perf_stats(reset: bool = False) -> dict:
        """Returns live in-memory timing breakdowns, p95 latencies, and indexing throughput."""
        log.info("perf_stats requested reset=%s", reset)
        return send_rpc(cfg, "perf_stats", {"reset": reset})["result"]

    return mcp


def _early_log_file() -> Path | None:
    """Resolve `.kerchunk/kerchunk.log` before heavy imports if file logging is enabled."""
    if os.getenv("KERCHUNK_LOG_FILE", "").strip().lower() not in {"1", "true", "yes", "on"}:
        return None
    env_db_dir = os.getenv("KERCHUNK_DB_DIR", "").strip()
    if env_db_dir:
        db_dir = Path(env_db_dir).expanduser().resolve()
    else:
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


def _parse_server_args(
    argv: list[str] | None = None,
) -> tuple[str | None, str | None, Path | None, Path | None]:
    import argparse

    parser = argparse.ArgumentParser(
        prog="kerchunk",
        description="AST-aware semantic code & documentation search MCP server.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to kerchunk.toml (default: KERCHUNK_CONFIG, ./kerchunk.toml, or ~/.config/kerchunk/kerchunk.toml).",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="Named profile from kerchunk.toml (default: KERCHUNK_PROFILE or default_profile).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Repository root directory (default: KERCHUNK_ROOT_DIR or CWD).",
    )
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=None,
        help="Explicit path to a .kerchunk/ directory.",
    )
    args = parser.parse_args(argv)
    return args.config, args.profile, args.root, args.db_dir


def main() -> None:
    """CLI entry point: configure logging, ensure daemon is running, and serve MCP over stdio."""
    # Redirect sys.stdout to sys.stderr during startup/imports so stray prints or
    # third-party library banners can never corrupt the MCP JSON-RPC stream.
    real_stdout = sys.stdout
    sys.stdout = sys.stderr

    config_arg, profile_arg, root_arg, db_dir_arg = _parse_server_args()

    _configure_logging(_early_log_file())
    _install_exception_hooks()

    def _handle_sigterm(signum: int, _frame: object) -> None:
        log.info("Received signal %d; shutting down cleanly", signum)
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        from .config import Config
        from .ipc_client import is_socket_alive, start_daemon_background

        cfg = Config.from_env(
            cwd=root_arg,
            db_dir=db_dir_arg,
            config_path=config_arg,
            profile=profile_arg,
        )
        # Re-apply logging in case kerchunk.toml enabled log_file or Config resolved a different path.
        _configure_logging(cfg.log_file)
        log.info("Starting kerchunk server for %s (profile=%s)", cfg.root_dir, cfg.profile)

        # Ensure the shared background daemon is running so initial indexing starts immediately.
        if not is_socket_alive(cfg.daemon_sock_path):
            start_daemon_background(cfg)

        mcp = create_server(cfg)
        try:
            sys.stdout = real_stdout
            mcp.run()
        finally:
            sys.stdout = sys.stderr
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
