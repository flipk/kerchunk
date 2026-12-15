"""Background repository scanner and live filesystem watcher (`RepoIndexer`).

Keeps the code (`VectorStore`) and documentation (`DocVectorStore`) indexes in
sync with the working tree using a producer-consumer pipeline:
- Startup: starts dedicated daemon worker threads for code and docs, begins
  watching the repo via `watchdog`, then runs `_initial_scan()` to enqueue all
  eligible files and prune entries for files deleted while offline.
- Real-time updates: `watchdog` callbacks (`on_created`, `on_modified`,
  `on_deleted`, `on_moved`) push `(operation, path)` tuples onto the
  appropriate queue.
- Efficiency: workers coalesce rapid duplicate events for the same path, skip
  unchanged files via SHA-256 content hashes, and batch embedding HTTP calls.
"""

from dataclasses import dataclass
import hashlib
import logging
import os
from pathlib import Path
import queue
import threading
import time
from typing import Callable, Literal
import pathspec
from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from .chunker import chunk_source
from .client import InferenceClient
from .config import Config, DOC_EXTENSIONS, IGNORED_DIRS, detect_code_language
from .db import DocVectorStore, VectorStore
from .doc_chunker import chunk_markdown, chunk_plaintext
from .telemetry import MetricsRegistry, TimingContext, format_debug_spans, record_meta, span

log = logging.getLogger("kerchunk.watcher")


@dataclass(frozen=True)
class ScanProgress:
    """Progress update emitted during a foreground `RepoIndexer.scan_once()` run."""

    phase: Literal["discovered", "file"]
    kind: Literal["code", "doc"] | None = None
    path: str | None = None
    status: Literal["indexed", "skipped", "error"] | None = None
    chunks: int = 0
    error: str | None = None
    current: int = 0
    total: int = 0
    code_total: int = 0
    doc_total: int = 0
    pruned_code: int = 0
    pruned_doc: int = 0


@dataclass(frozen=True)
class ScanSummary:
    """Summary returned by `RepoIndexer.scan_once()`."""

    code_files_total: int
    code_files_indexed: int
    code_files_skipped: int
    code_chunks_indexed: int
    code_files_pruned: int
    code_errors: int
    doc_files_total: int
    doc_files_indexed: int
    doc_files_skipped: int
    doc_chunks_indexed: int
    doc_files_pruned: int
    doc_errors: int
    elapsed_s: float


class RepoIndexer(FileSystemEventHandler):
    def __init__(
        self,
        cfg: Config,
        store: VectorStore,
        client: InferenceClient,
        doc_store: DocVectorStore | None = None,
        metrics: MetricsRegistry | None = None,
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.doc_store = doc_store
        self.client = client
        self.metrics = metrics
        self._scan_start_s: float | None = None
        self._ignore_lock = threading.Lock()
        self._ignore_files: tuple[Path, ...] = (
            self.cfg.root_dir / ".gitignore",
            self.cfg.root_dir / ".kerchunkignore",
            self.cfg.root_dir / ".kerchunk" / "ignore",
        )
        self._ignore_spec = self._load_ignore_spec()
        # Separate queues and worker threads let code and doc indexing progress
        # independently (each writes to its own DuckDB file) so a huge manual
        # does not stall code indexing or vice versa.
        self._code_queue: queue.Queue[tuple[str, Path]] = queue.Queue()
        self._doc_queue: queue.Queue[tuple[str, Path]] = queue.Queue()
        self._stop_event = threading.Event()
        # Coordinate synchronous `scan_once()` with background `_initial_scan()` and workers
        # so foreground scans never race with background indexing or pruning.
        self._scan_lock = threading.Lock()
        self._code_op_lock = threading.Lock()
        self._doc_op_lock = threading.Lock()
        self._workers_resume = threading.Event()
        self._workers_resume.set()
        self._observer = Observer()
        self._code_worker = threading.Thread(
            target=self._run_worker,
            args=(self._code_queue, "code"),
            daemon=True,
        )
        self._doc_worker = threading.Thread(
            target=self._run_worker,
            args=(self._doc_queue, "doc"),
            daemon=True,
        )
        # Set only after all initially discovered files have been processed by
        # their respective worker (signaled via a `"scan_done"` sentinel item).
        self.initial_scan_complete = threading.Event()
        self.initial_doc_scan_complete = threading.Event()

    def _load_ignore_spec(self) -> pathspec.PathSpec:
        """Load merged gitwildmatch rules from ignore files and `KERCHUNK_IGNORE_PATTERNS`."""
        lines: list[str] = []
        for ignore_file in self._ignore_files:
            try:
                if ignore_file.is_file():
                    lines.extend(ignore_file.read_text(encoding="utf-8", errors="replace").splitlines())
            except OSError:
                log.warning("Could not read ignore file: %s", ignore_file)
        if self.cfg.ignore_patterns:
            lines.extend(self.cfg.ignore_patterns)
        return pathspec.PathSpec.from_lines("gitwildmatch", lines)

    def _is_ignore_file(self, path: Path) -> bool:
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        return any(resolved == f for f in self._ignore_files)

    def _is_ignored_dir(self, dir_path: Path) -> bool:
        """Return True if a directory should be pruned during traversal."""
        if dir_path.name in IGNORED_DIRS:
            return True
        try:
            rel = dir_path.relative_to(self.cfg.root_dir).as_posix()
        except ValueError:
            return True
        spec = self._ignore_spec
        return spec.match_file(f"{rel}/")

    def _reload_ignore_rules(self) -> None:
        """Reload ignore specs and enqueue deletions for newly excluded indexed files."""
        with self._ignore_lock:
            self._ignore_spec = self._load_ignore_spec()
            log.info("Reloaded ignore rules")

            for rel in self.store.list_indexed_files():
                path = self.cfg.root_dir / rel
                if self._classify_path(path) is None:
                    log.info("Pruning newly ignored code file: %s", rel)
                    self._enqueue("code", "delete", path)

            if self.doc_store is not None:
                for rel in self.doc_store.list_indexed_files():
                    path = self.cfg.root_dir / rel
                    if self._classify_path(path) is None:
                        log.info("Pruning newly ignored doc file: %s", rel)
                        self._enqueue("doc", "delete", path)

    def _classify_path(self, path: Path) -> str | None:
        """Return `'code'`, `'doc'`, or `None` if the path should be ignored."""
        if detect_code_language(path) is not None:
            kind = "code"
        elif self.doc_store is not None and path.suffix.lower() in DOC_EXTENSIONS:
            kind = "doc"
        else:
            return None

        try:
            rel = path.relative_to(self.cfg.root_dir)
        except ValueError:
            # Path is outside `root_dir` (e.g. a symlink target or unrelated event).
            return None
        if any(part in IGNORED_DIRS for part in rel.parts):
            return None
        spec = self._ignore_spec
        if spec.match_file(rel.as_posix()):
            return None
        return kind

    def _enqueue(self, kind: str, op: str, path: Path) -> None:
        if kind == "code":
            self._code_queue.put((op, path))
        elif kind == "doc" and self.doc_store is not None:
            self._doc_queue.put((op, path))

    def start(self) -> None:
        """Start worker threads, filesystem observer, and background initial scan."""
        self._code_worker.start()
        if self.doc_store is not None:
            self._doc_worker.start()
        else:
            self.initial_doc_scan_complete.set()
        # Start the watchdog observer *before* `_initial_scan` so file edits
        # happening mid-scan are captured rather than missed.
        self._observer.schedule(self, str(self.cfg.root_dir), recursive=True)
        self._observer.start()
        threading.Thread(target=self._initial_scan, daemon=True).start()

    def stop(self) -> None:
        """Signal shutdown and wait briefly for observer and worker threads to exit."""
        self._stop_event.set()
        self._workers_resume.set()
        if self._observer.is_alive():
            self._observer.stop()
            self._observer.join(timeout=2.0)
        if self._code_worker.is_alive():
            self._code_worker.join(timeout=5.0)
        if self._doc_worker.is_alive():
            self._doc_worker.join(timeout=5.0)

    def _initial_scan(self) -> None:
        """Walk the repository, enqueue all indexable files, and prune stale DB entries."""
        with self._scan_lock:
            self._scan_start_s = time.perf_counter()
            log.info("Starting initial scan of %s", self.cfg.root_dir)
            seen_code_paths: set[str] = set()
            seen_doc_paths: set[str] = set()

            for dirpath, dirnames, filenames in os.walk(self.cfg.root_dir):
                if self._stop_event.is_set():
                    return
                current_dir = Path(dirpath)
                # Prune ignored directories in-place so os.walk never descends into them.
                dirnames[:] = [
                    d for d in dirnames if not self._is_ignored_dir(current_dir / d)
                ]
                for filename in filenames:
                    if self._stop_event.is_set():
                        return
                    path = current_dir / filename
                    kind = self._classify_path(path)
                    if kind is None:
                        continue
                    rel = path.relative_to(self.cfg.root_dir).as_posix()
                    if kind == "code":
                        seen_code_paths.add(rel)
                        self._code_queue.put(("upsert", path))
                    elif kind == "doc":
                        seen_doc_paths.add(rel)
                        self._doc_queue.put(("upsert", path))

            # Prune files deleted while kerchunk wasn't running by diffing DB keys against disk.
            existing_code = self.store.list_indexed_files()
            for stale in existing_code - seen_code_paths:
                log.info("Pruning stale code file from index: %s", stale)
                self.store.delete_file(stale)

            if self.doc_store is not None:
                existing_docs = self.doc_store.list_indexed_files()
                for stale in existing_docs - seen_doc_paths:
                    log.info("Pruning stale doc file from index: %s", stale)
                    self.doc_store.delete_file(stale)
                # Push a sentinel after all initial items so the worker marks scan completion
                # only once every queued doc has actually been indexed.
                self._doc_queue.put(("scan_done", Path()))

            self._code_queue.put(("scan_done", Path()))

    def scan_once(
        self,
        progress_callback: Callable[[ScanProgress], None] | None = None,
    ) -> ScanSummary:
        """Synchronously walk and index the repository, coordinating with background workers.

        Prunes stale DB entries for deleted files, indexes all discovered code and
        documentation files (skipping unchanged files via SHA-256), and optionally
        invokes `progress_callback` after discovery and after each file is processed.
        """
        with self._scan_lock:
            # Pause background workers and wait for any in-flight file operation to finish
            # so foreground scanning never races with background indexing or pruning.
            self._workers_resume.clear()
            with self._code_op_lock, self._doc_op_lock:
                try:
                    return self._scan_once_locked(progress_callback=progress_callback)
                finally:
                    self._workers_resume.set()

    def _scan_once_locked(
        self,
        progress_callback: Callable[[ScanProgress], None] | None = None,
    ) -> ScanSummary:
        t0 = time.perf_counter()
        log.info("Starting foreground scan of %s", self.cfg.root_dir)

        code_files: list[tuple[str, Path]] = []
        doc_files: list[tuple[str, Path]] = []
        seen_code_paths: set[str] = set()
        seen_doc_paths: set[str] = set()

        for dirpath, dirnames, filenames in os.walk(self.cfg.root_dir):
            current_dir = Path(dirpath)
            dirnames[:] = sorted(
                d for d in dirnames if not self._is_ignored_dir(current_dir / d)
            )
            for filename in sorted(filenames):
                path = current_dir / filename
                kind = self._classify_path(path)
                if kind is None:
                    continue
                rel = path.relative_to(self.cfg.root_dir).as_posix()
                if kind == "code":
                    seen_code_paths.add(rel)
                    code_files.append((rel, path))
                elif kind == "doc":
                    seen_doc_paths.add(rel)
                    doc_files.append((rel, path))

        pruned_code = 0
        existing_code = self.store.list_indexed_files()
        for stale in sorted(existing_code - seen_code_paths):
            log.info("Pruning stale code file from index: %s", stale)
            self.store.delete_file(stale)
            pruned_code += 1

        pruned_doc = 0
        if self.doc_store is not None:
            existing_docs = self.doc_store.list_indexed_files()
            for stale in sorted(existing_docs - seen_doc_paths):
                log.info("Pruning stale doc file from index: %s", stale)
                self.doc_store.delete_file(stale)
                pruned_doc += 1

        total_code = len(code_files)
        total_doc = len(doc_files)
        total_files = total_code + total_doc

        if progress_callback is not None:
            progress_callback(
                ScanProgress(
                    phase="discovered",
                    total=total_files,
                    code_total=total_code,
                    doc_total=total_doc,
                    pruned_code=pruned_code,
                    pruned_doc=pruned_doc,
                )
            )

        code_indexed = 0
        code_skipped = 0
        code_chunks = 0
        code_errors = 0
        doc_indexed = 0
        doc_skipped = 0
        doc_chunks = 0
        doc_errors = 0
        current = 0

        for rel, path in code_files:
            current += 1
            error_msg: str | None = None
            chunks = 0
            status: Literal["indexed", "skipped", "error"]
            try:
                outcome, chunks = self._process_code("upsert", path)
                if outcome == "indexed":
                    code_indexed += 1
                    code_chunks += chunks
                    status = "indexed"
                else:
                    code_skipped += 1
                    status = "skipped"
            except Exception as exc:
                log.exception("Failed to index code %s", path)
                code_errors += 1
                status = "error"
                error_msg = str(exc)

            if progress_callback is not None:
                progress_callback(
                    ScanProgress(
                        phase="file",
                        kind="code",
                        path=rel,
                        status=status,
                        chunks=chunks,
                        error=error_msg,
                        current=current,
                        total=total_files,
                        code_total=total_code,
                        doc_total=total_doc,
                        pruned_code=pruned_code,
                        pruned_doc=pruned_doc,
                    )
                )

        for rel, path in doc_files:
            current += 1
            error_msg = None
            chunks = 0
            try:
                outcome, chunks = self._process_doc("upsert", path)
                if outcome == "indexed":
                    doc_indexed += 1
                    doc_chunks += chunks
                    status = "indexed"
                else:
                    doc_skipped += 1
                    status = "skipped"
            except Exception as exc:
                log.exception("Failed to index doc %s", path)
                doc_errors += 1
                status = "error"
                error_msg = str(exc)

            if progress_callback is not None:
                progress_callback(
                    ScanProgress(
                        phase="file",
                        kind="doc",
                        path=rel,
                        status=status,
                        chunks=chunks,
                        error=error_msg,
                        current=current,
                        total=total_files,
                        code_total=total_code,
                        doc_total=total_doc,
                        pruned_code=pruned_code,
                        pruned_doc=pruned_doc,
                    )
                )

        self.initial_scan_complete.set()
        self.initial_doc_scan_complete.set()
        elapsed_s = time.perf_counter() - t0
        return ScanSummary(
            code_files_total=total_code,
            code_files_indexed=code_indexed,
            code_files_skipped=code_skipped,
            code_chunks_indexed=code_chunks,
            code_files_pruned=pruned_code,
            code_errors=code_errors,
            doc_files_total=total_doc,
            doc_files_indexed=doc_indexed,
            doc_files_skipped=doc_skipped,
            doc_chunks_indexed=doc_chunks,
            doc_files_pruned=pruned_doc,
            doc_errors=doc_errors,
            elapsed_s=elapsed_s,
        )

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            p = Path(event.src_path)
            if self._is_ignore_file(p):
                self._reload_ignore_rules()
                return
            kind = self._classify_path(p)
            if kind is not None:
                self._enqueue(kind, "upsert", p)

    def on_modified(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            p = Path(event.src_path)
            if self._is_ignore_file(p):
                self._reload_ignore_rules()
                return
            kind = self._classify_path(p)
            if kind is not None:
                self._enqueue(kind, "upsert", p)

    def on_deleted(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            p = Path(event.src_path)
            if self._is_ignore_file(p):
                self._reload_ignore_rules()
                return
            # Route by language/extension directly (skipping `_classify_path`) so any previously
            # indexed entry is still cleaned up even if gitignore rules changed.
            if detect_code_language(p) is not None:
                self._enqueue("code", "delete", p)
            elif self.doc_store is not None and p.suffix.lower() in DOC_EXTENSIONS:
                self._enqueue("doc", "delete", p)

    def on_moved(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            # Model a rename/move as delete(src) + upsert(dest); editors using atomic
            # temp-file-and-rename saves also trigger this path.
            src = Path(event.src_path)
            dest = Path(event.dest_path)
            if self._is_ignore_file(src) or self._is_ignore_file(dest):
                self._reload_ignore_rules()
                return

            if detect_code_language(src) is not None:
                self._enqueue("code", "delete", src)
            elif self.doc_store is not None and src.suffix.lower() in DOC_EXTENSIONS:
                self._enqueue("doc", "delete", src)

            kind = self._classify_path(dest)
            if kind is not None:
                self._enqueue(kind, "upsert", dest)

    def _run_worker(self, work_queue: queue.Queue[tuple[str, Path]], kind: str) -> None:
        """Consume queued file operations, coalescing bursts before indexing."""
        while not self._stop_event.is_set():
            try:
                action, path = work_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            # Drain all currently queued events into a dict keyed by Path to coalesce
            # rapid duplicate events (e.g. an editor firing multiple modify events on save)
            # while preserving the most recent operation for each path.
            pending: dict[Path, str] = {}
            mark_scan_done = False
            if action == "scan_done":
                mark_scan_done = True
            else:
                pending[path] = action

            while True:
                try:
                    next_act, next_path = work_queue.get_nowait()
                    if next_act == "scan_done":
                        mark_scan_done = True
                    else:
                        pending[next_path] = next_act
                except queue.Empty:
                    break

            op_lock = self._code_op_lock if kind == "code" else self._doc_op_lock
            for target_path, op in pending.items():
                while not self._workers_resume.is_set():
                    if self._stop_event.is_set():
                        return
                    self._workers_resume.wait(timeout=0.2)
                if self._stop_event.is_set():
                    return
                with op_lock:
                    if self._stop_event.is_set():
                        return
                    try:
                        if kind == "code":
                            self._process_code(op, target_path)
                        else:
                            self._process_doc(op, target_path)
                    except Exception:
                        log.exception("Failed to %s %s (%s)", op, target_path, kind)

            # Set the completion event only *after* all coalesced items in this batch finish.
            if mark_scan_done:
                wall_ms = (
                    (time.perf_counter() - self._scan_start_s) * 1000.0
                    if self._scan_start_s is not None
                    else 0.0
                )
                if self.metrics is not None:
                    self.metrics.record_initial_scan(kind, wall_ms)  # type: ignore[arg-type]
                    idx_stats = self.metrics.indexing_summary()[kind]
                    log.info(
                        "PERF initial_%s_scan total=%.2fs | files=%d (skipped=%d, %.1f/s) | "
                        "chunks=%d (%.1f/s) | embed=%.1f%% | chunk=%.1f%% | db_write=%.1f%%",
                        kind,
                        wall_ms / 1000.0,
                        idx_stats["files_processed"],
                        idx_stats["files_skipped"],
                        idx_stats["files_per_sec"],
                        idx_stats["chunks_indexed"],
                        idx_stats["chunks_per_sec"],
                        idx_stats["embed_pct"],
                        idx_stats["chunk_pct"],
                        idx_stats["db_write_pct"],
                    )
                if kind == "code":
                    self.initial_scan_complete.set()
                    log.info("Initial code scan complete")
                else:
                    self.initial_doc_scan_complete.set()
                    log.info("Initial doc scan complete")

    def _process_code(self, op: str, path: Path) -> tuple[str, int]:
        """Delete or incrementally re-chunk and re-embed a single source file."""
        try:
            rel = path.relative_to(self.cfg.root_dir).as_posix()
        except ValueError:
            return ("skipped", 0)

        if op == "delete" or not path.exists():
            log.info("Removing deleted code file from index: %s", rel)
            self.store.delete_file(rel)
            return ("deleted", 0)

        with TimingContext("index_code", {"file": rel}) as tctx:
            try:
                with span("file_read", "db_io"):
                    raw = path.read_bytes()
            except OSError:
                # File may have been transiently locked or removed between event and read.
                return ("skipped", 0)

            # Skip unchanged files via SHA-256 so restarts and no-op saves don't re-embed.
            with span("sha256", "python_cpu"):
                digest = hashlib.sha256(raw).hexdigest()
            if self.store.get_file_hash(rel) == digest:
                record_meta(skipped_unchanged=True)
                if self.metrics is not None:
                    self.metrics.record_index_file("code", tctx.summary(), chunks=0, skipped=True)
                return ("skipped", 0)

            lang = detect_code_language(path)
            if lang is None:
                return ("skipped", 0)
            with span("chunk_code", "python_cpu"):
                chunks = chunk_source(
                    rel,
                    raw,
                    lang,
                    max_chars=self.cfg.max_chunk_chars,
                    min_chars=self.cfg.min_chunk_chars,
                    max_ast_depth=self.cfg.max_ast_depth,
                )

            # Batch embedding requests to respect server payload limits and maximize throughput.
            embeddings: list[list[float]] = []
            for i in range(0, len(chunks), self.cfg.embed_batch_size):
                batch = [c.embed_text for c in chunks[i : i + self.cfg.embed_batch_size]]
                embeddings.extend(self.client.embed(batch))

            self.store.replace_file_chunks(rel, digest, chunks, embeddings)
            record_meta(chunks=len(chunks), skipped_unchanged=False)

        summary = tctx.summary()
        if self.metrics is not None:
            self.metrics.record_index_file("code", summary, chunks=len(chunks), skipped=False)
        if log.isEnabledFor(logging.DEBUG):
            log.debug("%s", format_debug_spans(summary))
        log.info("Indexed code %s (%d chunks)", rel, len(chunks))
        return ("indexed", len(chunks))

    def _process_doc(self, op: str, path: Path) -> tuple[str, int]:
        """Delete or incrementally re-chunk and re-embed a single Markdown file."""
        if self.doc_store is None:
            return ("skipped", 0)
        try:
            rel = path.relative_to(self.cfg.root_dir).as_posix()
        except ValueError:
            return ("skipped", 0)

        if op == "delete" or not path.exists():
            log.info("Removing deleted doc file from index: %s", rel)
            self.doc_store.delete_file(rel)
            return ("deleted", 0)

        with TimingContext("index_doc", {"file": rel}) as tctx:
            try:
                with span("file_read", "db_io"):
                    raw = path.read_bytes()
            except OSError:
                return ("skipped", 0)

            with span("sha256", "python_cpu"):
                digest = hashlib.sha256(raw).hexdigest()
            if self.doc_store.get_file_hash(rel) == digest:
                record_meta(skipped_unchanged=True)
                if self.metrics is not None:
                    self.metrics.record_index_file("doc", tctx.summary(), chunks=0, skipped=True)
                return ("skipped", 0)

            with span("chunk_doc", "python_cpu"):
                if path.suffix.lower() == ".txt":
                    chunks = chunk_plaintext(
                        rel,
                        raw,
                        max_chars=self.cfg.doc_max_chunk_chars,
                        min_chars=self.cfg.doc_min_chunk_chars,
                    )
                else:
                    chunks = chunk_markdown(
                        rel,
                        raw,
                        max_chars=self.cfg.doc_max_chunk_chars,
                        min_chars=self.cfg.doc_min_chunk_chars,
                    )

            embeddings: list[list[float]] = []
            for i in range(0, len(chunks), self.cfg.embed_batch_size):
                batch = [c.embed_text for c in chunks[i : i + self.cfg.embed_batch_size]]
                embeddings.extend(self.client.embed(batch))

            self.doc_store.replace_file_chunks(rel, digest, chunks, embeddings)
            record_meta(chunks=len(chunks), skipped_unchanged=False)

        summary = tctx.summary()
        if self.metrics is not None:
            self.metrics.record_index_file("doc", summary, chunks=len(chunks), skipped=False)
        if log.isEnabledFor(logging.DEBUG):
            log.debug("%s", format_debug_spans(summary))
        log.info("Indexed doc %s (%d chunks)", rel, len(chunks))
        return ("indexed", len(chunks))
