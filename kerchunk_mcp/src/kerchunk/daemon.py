"""Background daemon server hosting DuckDB vector stores and IPC socket for CLI and MCP."""

from __future__ import annotations

from dataclasses import asdict
import argparse
import json
import logging
import os
import signal
import socketserver
import sys
import threading
import time
from pathlib import Path
from typing import IO, Any, Callable

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None  # type: ignore[assignment]

from .client import InferenceClient
from .config import Config, ConfigError
from .db import DocVectorStore, VectorStore
from .query import format_code_hits, format_doc_hits, search_code_hits, search_doc_hits
from .research import CodeResearcher, DocResearcher
from .telemetry import (
    MetricsRegistry,
    TimingContext,
    format_debug_spans,
    format_perf_log,
)
from .watcher import RepoIndexer, ScanProgress

log = logging.getLogger("kerchunk.daemon")

MAX_REQUEST_BYTES = 4 * 1024 * 1024  # 4 MiB


def _configure_logging(log_file: Path | None) -> None:
    """Configure stderr and optional file logging, capturing Python warnings."""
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
        log.critical("Uncaught exception in daemon", exc_info=(exc_type, exc_value, exc_tb))
        logging.shutdown()
        sys.__excepthook__(exc_type, exc_value, exc_tb)

    def _threading_excepthook(args: threading.ExceptHookArgs) -> None:
        log.error(
            "Uncaught exception in daemon thread %s",
            args.thread.name if args.thread else "<unknown>",
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    sys.excepthook = _sys_excepthook
    threading.excepthook = _threading_excepthook


def _acquire_daemon_lock(lock_path: Path) -> IO[str] | None:
    """Acquire an exclusive non-blocking file lock for single-daemon mutual exclusion.

    Returns the open file object (which must remain open for the lifetime of the
    daemon) or `None` if another daemon already holds the lock.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = lock_path.open("a+", encoding="utf-8")
    if fcntl is None:  # pragma: no cover - non-POSIX fallback
        return lock_file
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock_file.close()
        return None
    lock_file.seek(0)
    lock_file.truncate()
    lock_file.write(f"{os.getpid()}\n")
    lock_file.flush()
    return lock_file


def _release_daemon_lock(lock_file: IO[str] | None) -> None:
    """Release and close the daemon lock file without unlinking it."""
    if lock_file is None:
        return
    try:
        if fcntl is not None:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    try:
        lock_file.close()
    except OSError:
        pass


class DaemonBackend:
    """Owns DuckDB stores, inference client, indexer, and RPC command dispatch."""

    def __init__(
        self,
        cfg: Config,
        *,
        shutdown_callback: Callable[[], None] | None = None,
        start_indexer: bool = True,
    ) -> None:
        self.cfg = cfg
        self.start_time = time.time()
        self._shutdown_callback = shutdown_callback
        self.metrics = MetricsRegistry()
        self.store = VectorStore(cfg.db_path)
        self.doc_store = DocVectorStore(cfg.doc_db_path)
        self.client = InferenceClient(cfg)
        self.indexer = RepoIndexer(
            cfg, self.store, self.client, doc_store=self.doc_store, metrics=self.metrics
        )
        self.researcher = CodeResearcher(cfg, self.store, self.client) if cfg.chat_model else None
        self.doc_researcher = (
            DocResearcher(cfg, self.doc_store, self.client) if cfg.chat_model else None
        )
        self._stopped = False
        if start_indexer:
            self.indexer.start()

    def set_shutdown_callback(self, callback: Callable[[], None]) -> None:
        self._shutdown_callback = callback

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        try:
            self.indexer.stop()
        except Exception:
            log.exception("Error stopping RepoIndexer")
        try:
            self.client.close()
        except Exception:
            log.exception("Error closing InferenceClient")
        try:
            self.store.close()
        except Exception:
            log.exception("Error closing VectorStore")
        try:
            self.doc_store.close()
        except Exception:
            log.exception("Error closing DocVectorStore")

    def _record_tool(self, tctx: TimingContext) -> dict[str, Any]:
        summary = tctx.summary()
        self.metrics.record_tool(summary)
        log.info("%s", format_perf_log(summary))
        if log.isEnabledFor(logging.DEBUG):
            log.debug("%s", format_debug_spans(summary))
        return summary

    def dispatch(
        self,
        command: str,
        params: dict[str, Any],
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        if command == "ping":
            return {"status": "success", "result": "pong"}

        if command == "status":
            code_stats = self.store.stats()
            doc_stats = self.doc_store.stats()
            return {
                "status": "success",
                "result": {
                    **code_stats,
                    "doc_files": doc_stats["indexed_files"],
                    "doc_chunks": doc_stats["total_chunks"],
                    "initial_scan_complete": self.indexer.initial_scan_complete.is_set(),
                    "initial_doc_scan_complete": self.indexer.initial_doc_scan_complete.is_set(),
                    "root_dir": str(self.cfg.root_dir),
                    "db_path": str(self.cfg.db_path),
                    "doc_db_path": str(self.cfg.doc_db_path),
                    "profile": self.cfg.profile,
                    "config_path": str(self.cfg.config_path) if self.cfg.config_path else None,
                    "embed_model": self.cfg.embed_model,
                    "rerank_model": self.cfg.rerank_model,
                    "chat_model": self.cfg.chat_model,
                    "indexing_perf": self.metrics.indexing_summary(),
                },
            }

        if command == "daemon_status":
            code_stats = self.store.stats()
            doc_stats = self.doc_store.stats()
            return {
                "status": "success",
                "result": {
                    "pid": os.getpid(),
                    "uptime_s": round(time.time() - self.start_time, 2),
                    "root_dir": str(self.cfg.root_dir),
                    "socket_path": str(self.cfg.daemon_sock_path),
                    "indexed_files": code_stats["indexed_files"] + doc_stats["indexed_files"],
                    "total_chunks": code_stats["total_chunks"] + doc_stats["total_chunks"],
                },
            }

        if command == "daemon_stop":
            callback = self._shutdown_callback

            def _trigger() -> None:
                time.sleep(0.05)
                if callback is not None:
                    callback()
                else:
                    os.kill(os.getpid(), signal.SIGTERM)

            threading.Thread(target=_trigger, name="daemon-stop-rpc", daemon=True).start()
            return {"status": "success", "result": "Daemon stopping"}

        if command == "search_code":
            query = params.get("query", "")
            limit = int(params.get("limit", 8))
            language = params.get("language")
            path_prefix = params.get("path_prefix")
            with TimingContext(
                "search_code",
                {"limit": limit, "rerank_enabled": bool(self.cfg.rerank_model)},
            ) as tctx:
                hits = search_code_hits(
                    self.cfg,
                    self.store,
                    self.client,
                    query,
                    limit=limit,
                    language=language,
                    path_prefix=path_prefix,
                )
                if not hits:
                    stats = self.store.stats()
                    text = (
                        f"No matches found (indexed_files={stats['indexed_files']}, "
                        f"total_chunks={stats['total_chunks']}, "
                        f"initial_scan_complete={self.indexer.initial_scan_complete.is_set()})."
                    )
                else:
                    text = format_code_hits(hits)
            summary = self._record_tool(tctx)
            return {"status": "success", "result": text, "hits": hits, "timing": summary}

        if command == "search_docs":
            query = params.get("query", "")
            limit = int(params.get("limit", 8))
            path_prefix = params.get("path_prefix")
            section = params.get("section")
            with TimingContext(
                "search_docs",
                {"limit": limit, "rerank_enabled": bool(self.cfg.rerank_model)},
            ) as tctx:
                hits = search_doc_hits(
                    self.cfg,
                    self.doc_store,
                    self.client,
                    query,
                    limit=limit,
                    path_prefix=path_prefix,
                    section=section,
                )
                if not hits:
                    stats = self.doc_store.stats()
                    text = (
                        f"No documentation matches found (doc_files={stats['indexed_files']}, "
                        f"doc_chunks={stats['total_chunks']}, "
                        f"initial_doc_scan_complete={self.indexer.initial_doc_scan_complete.is_set()})."
                    )
                else:
                    text = format_doc_hits(hits)
            summary = self._record_tool(tctx)
            return {"status": "success", "result": text, "hits": hits, "timing": summary}

        if command == "code_research":
            if not self.researcher:
                raise RuntimeError("KERCHUNK_CHAT_MODEL is not configured for code research.")
            question = params.get("question", "")
            max_hops = int(params.get("max_hops", 2))
            language = params.get("language")
            path_prefix = params.get("path_prefix")
            with TimingContext(
                "code_research",
                {"max_hops": max_hops, "rerank_enabled": bool(self.cfg.rerank_model)},
            ) as tctx:
                text = self.researcher.run(
                    question=question,
                    max_hops=max_hops,
                    language=language,
                    path_prefix=path_prefix,
                )
            summary = self._record_tool(tctx)
            return {"status": "success", "result": text, "timing": summary}

        if command == "doc_research":
            if not self.doc_researcher:
                raise RuntimeError("KERCHUNK_CHAT_MODEL is not configured for doc research.")
            question = params.get("question", "")
            max_hops = int(params.get("max_hops", 2))
            path_prefix = params.get("path_prefix")
            with TimingContext(
                "doc_research",
                {"max_hops": max_hops, "rerank_enabled": bool(self.cfg.rerank_model)},
            ) as tctx:
                text = self.doc_researcher.run(
                    question=question,
                    max_hops=max_hops,
                    path_prefix=path_prefix,
                )
            summary = self._record_tool(tctx)
            return {"status": "success", "result": text, "timing": summary}

        if command == "scan":
            def _on_scan_progress(progress: ScanProgress) -> None:
                if progress_callback is not None:
                    progress_callback(asdict(progress))

            summary = self.indexer.scan_once(
                progress_callback=_on_scan_progress if progress_callback is not None else None
            )
            code_stats = self.store.stats()
            doc_stats = self.doc_store.stats()
            return {
                "status": "success",
                "result": {
                    "root_dir": str(self.cfg.root_dir),
                    "db_path": str(self.cfg.db_path),
                    "doc_db_path": str(self.cfg.doc_db_path),
                    "elapsed_s": round(summary.elapsed_s, 3),
                    "code": {
                        "total_files": summary.code_files_total,
                        "indexed_files": summary.code_files_indexed,
                        "skipped_files": summary.code_files_skipped,
                        "pruned_files": summary.code_files_pruned,
                        "errors": summary.code_errors,
                        "chunks_indexed": summary.code_chunks_indexed,
                        "db_files": code_stats["indexed_files"],
                        "db_chunks": code_stats["total_chunks"],
                    },
                    "docs": {
                        "total_files": summary.doc_files_total,
                        "indexed_files": summary.doc_files_indexed,
                        "skipped_files": summary.doc_files_skipped,
                        "pruned_files": summary.doc_files_pruned,
                        "errors": summary.doc_errors,
                        "chunks_indexed": summary.doc_chunks_indexed,
                        "db_files": doc_stats["indexed_files"],
                        "db_chunks": doc_stats["total_chunks"],
                    },
                },
            }

        if command == "perf_stats":
            reset = bool(params.get("reset", False))
            return {"status": "success", "result": self.metrics.snapshot(reset=reset)}

        raise ValueError(f"Unknown daemon command: {command}")


class ThreadingUnixServer(socketserver.ThreadingUnixStreamServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: str,
        handler_cls: type[socketserver.BaseRequestHandler],
        backend: DaemonBackend,
    ) -> None:
        self.backend = backend
        super().__init__(server_address, handler_cls)


class KerchunkRequestHandler(socketserver.BaseRequestHandler):
    server: ThreadingUnixServer  # type: ignore[assignment]

    def handle(self) -> None:
        stream = False
        stream_broken = False
        try:
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = self.request.recv(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_REQUEST_BYTES:
                    raise ValueError(
                        f"Request payload exceeds maximum size ({MAX_REQUEST_BYTES} bytes)"
                    )
                chunks.append(chunk)

            raw = b"".join(chunks)
            if not raw:
                return

            req = json.loads(raw.decode("utf-8"))
            if not isinstance(req, dict):
                raise ValueError("Request payload must be a JSON object")
            cmd = req.get("command", "")
            params = req.get("params", {})
            if not isinstance(params, dict):
                raise ValueError("Request 'params' must be a JSON object")

            stream = bool(params.get("stream", False))

            def _send_progress(progress_data: dict[str, Any]) -> None:
                nonlocal stream_broken
                if stream_broken:
                    return
                frame = (
                    json.dumps({"status": "progress", "progress": progress_data}) + "\n"
                ).encode("utf-8")
                try:
                    self.request.sendall(frame)
                except OSError:
                    stream_broken = True

            resp = self.server.backend.dispatch(
                cmd,
                params,
                progress_callback=_send_progress if stream else None,
            )
            if not stream_broken:
                payload = json.dumps(resp) + ("\n" if stream else "")
                try:
                    self.request.sendall(payload.encode("utf-8"))
                except OSError:
                    pass
        except Exception as exc:
            log.error("Error handling daemon request: %s", exc, exc_info=True)
            if not stream_broken:
                err_resp = {"status": "error", "error": str(exc)}
                try:
                    payload = json.dumps(err_resp) + ("\n" if stream else "")
                    self.request.sendall(payload.encode("utf-8"))
                except Exception:
                    pass


def _bind_unix_server(sock_path: Path, backend: DaemonBackend) -> ThreadingUnixServer:
    """Bind the Unix domain socket with restrictive `0o600` permissions."""
    sock_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if sock_path.exists():
        sock_path.unlink(missing_ok=True)
    old_umask = os.umask(0o077)
    try:
        server = ThreadingUnixServer(str(sock_path), KerchunkRequestHandler, backend)
    finally:
        os.umask(old_umask)
    try:
        os.chmod(sock_path, 0o600)
    except OSError:
        pass
    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="kerchunk-daemon",
        description="Kerchunk background daemon server.",
    )
    parser.add_argument("--config", default=None, help="Path to kerchunk.toml.")
    parser.add_argument("--profile", default=None, help="Named profile from kerchunk.toml.")
    parser.add_argument("--root", type=Path, default=None, help="Repository root directory.")
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=None,
        help="Explicit path to a .kerchunk/ directory.",
    )
    args = parser.parse_args(argv)

    try:
        cfg = Config.from_env(
            cwd=args.root,
            db_dir=args.db_dir,
            config_path=args.config,
            profile=args.profile,
        )
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        sys.exit(2)

    _configure_logging(cfg.log_file)
    _install_exception_hooks()

    lock_file = _acquire_daemon_lock(cfg.daemon_lock_path)
    if lock_file is None:
        log.info("Another kerchunk daemon already holds %s; exiting.", cfg.daemon_lock_path)
        return

    backend: DaemonBackend | None = None
    server: ThreadingUnixServer | None = None
    shutdown_event = threading.Event()

    try:
        backend = DaemonBackend(cfg)
        server = _bind_unix_server(cfg.daemon_sock_path, backend)
        cfg.daemon_pid_path.write_text(str(os.getpid()), encoding="utf-8")

        def _shutdown_watcher() -> None:
            shutdown_event.wait()
            if server is not None:
                server.shutdown()

        threading.Thread(
            target=_shutdown_watcher,
            name="daemon-shutdown-watcher",
            daemon=True,
        ).start()

        backend.set_shutdown_callback(shutdown_event.set)

        def _handle_signal(_signum: int, _frame: object) -> None:
            shutdown_event.set()

        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

        log.info(
            "Kerchunk daemon started on socket %s (PID %d, root=%s)",
            cfg.daemon_sock_path,
            os.getpid(),
            cfg.root_dir,
        )
        server.serve_forever()
    finally:
        log.info("Shutting down kerchunk daemon...")
        if server is not None:
            try:
                server.server_close()
            except Exception:
                log.exception("Error closing Unix socket server")
        if backend is not None:
            backend.stop()
        try:
            cfg.daemon_sock_path.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            cfg.daemon_pid_path.unlink(missing_ok=True)
        except OSError:
            pass
        _release_daemon_lock(lock_file)
        logging.shutdown()


if __name__ == "__main__":
    main()
