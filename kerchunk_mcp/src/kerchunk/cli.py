"""Command-line interface for querying and scanning via the background kerchunk daemon IPC socket."""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from .config import Config, ConfigError
from .ipc_client import (
    DaemonNotRunningError,
    is_socket_alive,
    send_rpc,
    start_daemon_background,
)
from .telemetry import format_timing_footer

log = logging.getLogger("kerchunk.cli")


def _configure_logging(verbose: bool, log_file: Path | None = None) -> logging.FileHandler | None:
    stderr_level = logging.DEBUG if verbose else logging.WARNING
    stderr_handler = logging.StreamHandler(sys.stderr)
    stderr_handler.setLevel(stderr_level)
    stderr_handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))

    handlers: list[logging.Handler] = [stderr_handler]
    file_handler: logging.FileHandler | None = None
    if log_file is not None and log_file.parent.is_dir():
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG if verbose else logging.INFO)
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        handlers.append(file_handler)

    root_level = (
        logging.DEBUG
        if verbose
        else (logging.INFO if file_handler is not None else logging.WARNING)
    )
    logging.basicConfig(
        level=root_level,
        handlers=handlers,
        force=True,
    )
    return file_handler


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kerchunk-cli",
        description="Semantic search and multi-hop research via the kerchunk daemon server.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to kerchunk.toml.",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="Named profile from kerchunk.toml.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Repository root directory.",
    )
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=None,
        help="Explicit path to a .kerchunk/ directory.",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Output structured JSON.",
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
    p_code = subparsers.add_parser("search-code", help="Semantic + hybrid AST-aware code search.")
    p_code.add_argument("query", help="Natural-language or symbol query.")
    p_code.add_argument("--limit", type=int, default=8, help="Maximum number of results (default: 8).")
    p_code.add_argument("--language", default=None, help="Filter by language.")
    p_code.add_argument("--path-prefix", default=None, help="Filter by relative file path prefix.")

    # search-docs
    p_docs = subparsers.add_parser("search-docs", help="Semantic + hybrid Markdown documentation search.")
    p_docs.add_argument("query", help="Natural-language or technical term query.")
    p_docs.add_argument("--limit", type=int, default=8, help="Maximum number of results (default: 8).")
    p_docs.add_argument("--path-prefix", default=None, help="Filter by relative file path prefix.")
    p_docs.add_argument("--section", default=None, help="Filter by Markdown section breadcrumb substring.")

    # code-research
    p_code_res = subparsers.add_parser("code-research", help="Multi-hop architectural code research.")
    p_code_res.add_argument("question", help="Architectural or cross-file question.")
    p_code_res.add_argument("--max-hops", type=int, default=2, help="Maximum retrieval hops (default: 2).")
    p_code_res.add_argument("--language", default=None, help="Filter by language.")
    p_code_res.add_argument("--path-prefix", default=None, help="Filter by relative file path prefix.")

    # doc-research
    p_doc_res = subparsers.add_parser("doc-research", help="Multi-hop technical documentation research.")
    p_doc_res.add_argument("question", help="Complex documentation or specification question.")
    p_doc_res.add_argument("--max-hops", type=int, default=2, help="Maximum retrieval hops (default: 2).")
    p_doc_res.add_argument("--path-prefix", default=None, help="Filter by relative file path prefix.")

    # status
    subparsers.add_parser("status", help="Show indexed file/chunk counts and active model configuration.")

    # scan
    p_scan = subparsers.add_parser(
        "scan",
        aliases=["index"],
        help="Scan the repository and populate/update databases.",
    )
    p_scan.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="Inactivity timeout in seconds between daemon progress updates (default: 600).",
    )
    p_scan.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Show per-file scan status messages and debug logging.",
    )

    # daemon
    p_daemon = subparsers.add_parser("daemon", help="Manage background kerchunk daemon server.")
    p_daemon_subs = p_daemon.add_subparsers(dest="daemon_command", required=True)
    p_daemon_subs.add_parser("start", help="Start background daemon server if not already running.")
    p_daemon_subs.add_parser("status", help="Show daemon status and PID.")
    p_daemon_subs.add_parser("stop", help="Stop running background daemon server.")

    return parser


def _read_live_pid(pid_path: Path) -> int | None:
    if not pid_path.exists():
        return None
    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
        os.kill(pid, 0)
        return pid
    except (ValueError, OSError):
        return None


def _wait_for_pid_exit(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except OSError:
            return False
        time.sleep(0.05)
    return False


def _wait_for_socket_close(sock_path: Path, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not is_socket_alive(sock_path):
            return True
        time.sleep(0.05)
    return not is_socket_alive(sock_path)


def _handle_daemon_command(cfg: Config, args: argparse.Namespace) -> int:
    if args.daemon_command == "start":
        if not is_socket_alive(cfg.daemon_sock_path):
            start_daemon_background(cfg)
        resp = send_rpc(cfg, "daemon_status", timeout=5.0, auto_start=False)
        res = resp.get("result", {})
        if args.as_json:
            print(json.dumps({"running": True, **res}, indent=2))
        else:
            print(
                f"Kerchunk daemon is running (PID {res.get('pid')}, socket {cfg.daemon_sock_path})."
            )
        return 0

    if args.daemon_command == "status":
        try:
            resp = send_rpc(cfg, "daemon_status", timeout=5.0, auto_start=False)
            res = resp.get("result", {})
            if args.as_json:
                print(json.dumps({"running": True, **res}, indent=2))
            else:
                print(
                    f"Kerchunk daemon is running (PID {res.get('pid')}, "
                    f"uptime {res.get('uptime_s', 0)}s):"
                )
                print(f"  Root: {res.get('root_dir')}")
                print(f"  Indexed Files: {res.get('indexed_files')}")
                print(f"  Total Chunks: {res.get('total_chunks')}")
                print(f"  Socket: {res.get('socket_path', cfg.daemon_sock_path)}")
            return 0
        except DaemonNotRunningError:
            live_pid = _read_live_pid(cfg.daemon_pid_path)
            if args.as_json:
                print(
                    json.dumps(
                        {
                            "running": False,
                            "pid": live_pid,
                            "socket_path": str(cfg.daemon_sock_path),
                        },
                        indent=2,
                    )
                )
            elif live_pid is not None:
                print(
                    f"Kerchunk daemon process (PID {live_pid}) is alive, "
                    f"but socket {cfg.daemon_sock_path} is not responding."
                )
            else:
                print("Kerchunk daemon is stopped.")
            return 0

    if args.daemon_command == "stop":
        try:
            send_rpc(cfg, "daemon_stop", timeout=5.0, auto_start=False)
            _wait_for_socket_close(cfg.daemon_sock_path, timeout=5.0)
            print("Kerchunk daemon stopped successfully.")
            return 0
        except DaemonNotRunningError:
            live_pid = _read_live_pid(cfg.daemon_pid_path)
            if live_pid is not None:
                try:
                    os.kill(live_pid, signal.SIGTERM)
                    _wait_for_pid_exit(live_pid, timeout=5.0)
                    print(f"Sent SIGTERM to daemon PID {live_pid}.")
                except OSError as exc:
                    print(f"Failed to stop daemon PID {live_pid}: {exc}", file=sys.stderr)
                    return 1
            else:
                print("Kerchunk daemon is not running.")
            cfg.daemon_sock_path.unlink(missing_ok=True)
            cfg.daemon_pid_path.unlink(missing_ok=True)
            return 0

    return 1


def _has_existing_index_or_daemon(cfg: Config) -> bool:
    return (
        is_socket_alive(cfg.daemon_sock_path)
        or cfg.db_path.exists()
        or cfg.doc_db_path.exists()
    )


class _ScanProgressReporter:
    """Render streaming scan progress either as per-file lines (-v) or a progress indicator."""

    def __init__(
        self,
        *,
        verbose: bool,
        stream: Any = None,
        bar_width: int = 24,
    ) -> None:
        self._verbose = verbose
        self._stream = stream if stream is not None else sys.stdout
        self._is_tty = bool(getattr(self._stream, "isatty", lambda: False)())
        self._bar_width = bar_width
        self._last_line_len = 0
        self._has_active_bar = False
        self._last_non_tty_bucket = 0
        self._last_non_tty_time = time.monotonic()

    def handle(self, progress: dict[str, Any]) -> None:
        phase = progress.get("phase")
        if self._verbose:
            if phase == "discovered":
                total = int(progress.get("total", 0))
                code_total = int(progress.get("code_total", 0))
                doc_total = int(progress.get("doc_total", 0))
                pruned = int(progress.get("pruned_code", 0)) + int(progress.get("pruned_doc", 0))
                pruned_note = f", pruned {pruned} stale" if pruned > 0 else ""
                print(
                    f"Found {total} files ({code_total} code, {doc_total} docs){pruned_note}",
                    file=self._stream,
                    flush=True,
                )
            elif phase == "file":
                current = int(progress.get("current", 0))
                total = int(progress.get("total", 0))
                kind = progress.get("kind") or "file"
                path = progress.get("path") or ""
                status = progress.get("status") or "unknown"
                chunks = int(progress.get("chunks", 0))
                error = progress.get("error")
                if status == "indexed":
                    unit = "chunk" if chunks == 1 else "chunks"
                    detail = f" ({chunks} {unit})"
                elif status == "skipped":
                    detail = " (unchanged)"
                elif status == "error":
                    detail = f": {error}" if error else ""
                else:
                    detail = ""
                print(
                    f"[{current}/{total}] {status} ({kind}) {path}{detail}",
                    file=self._stream,
                    flush=True,
                )
            return

        if phase == "discovered":
            total = int(progress.get("total", 0))
            if total > 0 and self._is_tty:
                self._render_tty_bar(0, total)
        elif phase == "file":
            current = int(progress.get("current", 0))
            total = int(progress.get("total", 0))
            if total <= 0:
                return
            if self._is_tty:
                self._render_tty_bar(current, total)
            else:
                self._render_non_tty_progress(current, total)

    def _render_tty_bar(self, current: int, total: int) -> None:
        ratio = min(max(current / total, 0.0), 1.0)
        pct = int(ratio * 100)
        filled = int(round(ratio * self._bar_width))
        bar = "#" * filled + "-" * (self._bar_width - filled)
        line = f"  [{bar}] {pct:3d}% ({current}/{total})"
        pad = " " * max(0, self._last_line_len - len(line))
        self._stream.write(f"\r{line}{pad}")
        self._stream.flush()
        self._last_line_len = len(line)
        self._has_active_bar = True

    def _render_non_tty_progress(self, current: int, total: int) -> None:
        pct = int(min(max(current / total, 0.0), 1.0) * 100)
        now = time.monotonic()
        bucket = pct // 10
        should_emit = (
            current == total
            or bucket > self._last_non_tty_bucket
            or (now - self._last_non_tty_time) >= 5.0
        )
        if should_emit:
            print(
                f"  Progress: {pct:3d}% ({current}/{total})",
                file=self._stream,
                flush=True,
            )
            self._last_non_tty_bucket = bucket
            self._last_non_tty_time = now

    def finish(self) -> None:
        if self._has_active_bar:
            self._stream.write("\n")
            self._stream.flush()
            self._has_active_bar = False


def run_cli(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    _configure_logging(args.verbose)

    try:
        cfg = Config.from_env(
            cwd=args.root,
            read_only=True,
            db_dir=args.db_dir,
            config_path=args.config,
            profile=args.profile,
        )
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    file_handler = _configure_logging(args.verbose, cfg.log_file)
    include_timing = args.timing or cfg.include_timing

    try:
        log.info(
            "Running kerchunk-cli %s for %s (profile=%s)",
            args.command,
            cfg.root_dir,
            cfg.profile,
        )

        if args.command == "daemon":
            return _handle_daemon_command(cfg, args)

        if args.command in {"code-research", "doc-research"} and not cfg.chat_model:
            print(
                f"Error: '{args.command}' requires a chat model "
                f"(configure [profiles.{cfg.profile}.chat] or KERCHUNK_CHAT_MODEL).",
                file=sys.stderr,
            )
            return 2

        if args.command in {"status", "search-code", "search-docs", "code-research", "doc-research"}:
            if not _has_existing_index_or_daemon(cfg):
                print(
                    f"Error: No kerchunk databases found in '{cfg.db_path.parent}' "
                    "and no daemon is running. Run 'kerchunk-cli scan' or "
                    "'kerchunk-cli daemon start' first.",
                    file=sys.stderr,
                )
                return 1

        if args.command in {"search-code", "search-docs", "code-research", "doc-research"}:
            if args.command == "search-code":
                params = {
                    "query": args.query,
                    "limit": args.limit,
                    "language": args.language,
                    "path_prefix": args.path_prefix,
                }
                rpc_cmd = "search_code"
            elif args.command == "search-docs":
                params = {
                    "query": args.query,
                    "limit": args.limit,
                    "path_prefix": args.path_prefix,
                    "section": args.section,
                }
                rpc_cmd = "search_docs"
            elif args.command == "code-research":
                params = {
                    "question": args.question,
                    "max_hops": args.max_hops,
                    "language": args.language,
                    "path_prefix": args.path_prefix,
                }
                rpc_cmd = "code_research"
            else:
                params = {
                    "question": args.question,
                    "max_hops": args.max_hops,
                    "path_prefix": args.path_prefix,
                }
                rpc_cmd = "doc_research"

            resp = send_rpc(cfg, rpc_cmd, params)
            text_result = resp["result"]
            timing = resp.get("timing")

            if args.as_json:
                if args.command in {"search-code", "search-docs"}:
                    print(json.dumps(resp.get("hits", []), indent=2))
                else:
                    print(json.dumps({"result": text_result, "timing": timing}, indent=2))
            else:
                if include_timing and timing:
                    print(text_result + format_timing_footer(timing))
                else:
                    print(text_result)
            return 0

        if args.command == "status":
            resp = send_rpc(cfg, "status")
            stats = resp["result"]
            if args.as_json:
                print(json.dumps(stats, indent=2))
            else:
                print("Kerchunk Index Status:")
                print(f"  Root Dir: {stats['root_dir']}")
                if stats.get("profile"):
                    print(f"  Profile: {stats['profile']}")
                if stats.get("config_path"):
                    print(f"  Config File: {stats['config_path']}")
                print(f"  Indexed Files (Code): {stats['indexed_files']}")
                print(f"  Total Chunks (Code): {stats['total_chunks']}")
                print(f"  Indexed Files (Docs): {stats['doc_files']}")
                print(f"  Total Chunks (Docs): {stats['doc_chunks']}")
                print(f"  Initial Code Scan Complete: {stats['initial_scan_complete']}")
                print(f"  Initial Doc Scan Complete: {stats['initial_doc_scan_complete']}")
                print(f"  Embed Model: {stats['embed_model']}")
                print(f"  Rerank Model: {stats['rerank_model'] or '(disabled)'}")
                print(f"  Chat Model: {stats['chat_model'] or '(disabled)'}")
            return 0

        if args.command in {"scan", "index"}:
            reporter: _ScanProgressReporter | None = None
            if args.as_json:
                on_progress: Callable[[dict[str, Any]], None] = lambda _p: None
            else:
                print(f"Scanning {cfg.root_dir} via daemon ...", flush=True)
                reporter = _ScanProgressReporter(verbose=args.verbose)
                on_progress = reporter.handle
            try:
                resp = send_rpc(cfg, "scan", timeout=args.timeout, on_progress=on_progress)
            finally:
                if reporter is not None:
                    reporter.finish()
            summary = resp["result"]
            code = summary["code"]
            docs = summary["docs"]
            if args.as_json:
                print(json.dumps(summary, indent=2))
            else:
                print(f"\nScan complete in {summary['elapsed_s']}s:", flush=True)
                print(
                    f"  Code: {code['total_files']} files "
                    f"({code['indexed_files']} indexed, {code['skipped_files']} unchanged, "
                    f"{code['pruned_files']} pruned, {code['errors']} errors), "
                    f"{code['db_chunks']} total chunks",
                    flush=True,
                )
                print(
                    f"  Docs: {docs['total_files']} files "
                    f"({docs['indexed_files']} indexed, {docs['skipped_files']} unchanged, "
                    f"{docs['pruned_files']} pruned, {docs['errors']} errors), "
                    f"{docs['db_chunks']} total chunks",
                    flush=True,
                )
            return 1 if (code["errors"] + docs["errors"]) > 0 else 0

        parser.print_help()
        return 1

    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        log.error("Error executing CLI command %s: %s", args.command, exc, exc_info=True)
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        if file_handler is not None:
            logging.getLogger().removeHandler(file_handler)
            file_handler.close()


def main() -> int:
    return run_cli()


if __name__ == "__main__":
    sys.exit(main())
