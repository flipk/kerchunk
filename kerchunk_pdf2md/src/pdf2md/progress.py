"""Lightweight, zero-dependency terminal progress bar for long-running phases."""

from __future__ import annotations

import sys
import threading
import time
from typing import Any, TextIO


class ProgressBar:
    """Thread-safe single-line progress bar writing to stderr.

    Uses carriage-return updates on interactive TTYs and periodic line updates
    when stderr is redirected to a file/pipe.
    """

    def __init__(
        self,
        label: str,
        total: int,
        *,
        unit: str = "items",
        width: int = 24,
        enabled: bool = True,
        stream: TextIO | None = None,
    ) -> None:
        self.label = label
        self.total = max(0, total)
        self.unit = unit
        self.width = width
        self.enabled = enabled and self.total > 0
        self.stream = sys.stderr if stream is None else stream
        self._is_tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self._lock = threading.Lock()
        self._current = 0
        self._start = time.perf_counter()
        self._last_pct_logged = -1
        self._finished = False

    def __enter__(self) -> ProgressBar:
        if self.enabled:
            self._render(force=True)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.finish()

    def set_total(self, total: int) -> None:
        with self._lock:
            self.total = max(0, total)
            if self.total > 0 and not self._finished:
                self._render(force=True)

    def advance(self, n: int = 1) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._current = min(self.total, self._current + n)
            self._render(force=(self._current >= self.total))

    def finish(self) -> None:
        if not self.enabled or self._finished:
            return
        with self._lock:
            self._finished = True
            if self._is_tty:
                self._render(force=True)
                self.stream.write("\n")
                self.stream.flush()
            elif self._current < self.total:
                self._render(force=True)

    def _render(self, *, force: bool = False) -> None:
        if self.total <= 0:
            return
        ratio = min(1.0, self._current / self.total)
        pct = int(ratio * 100)
        elapsed = time.perf_counter() - self._start

        if self._is_tty:
            filled = int(self.width * ratio)
            bar = "#" * filled + "-" * (self.width - filled)
            line = f"\r{self.label} [{bar}] {self._current}/{self.total} {self.unit} ({pct:3d}%) {elapsed:5.1f}s"
            self.stream.write(line)
            self.stream.flush()
        else:
            # Non-TTY: emit at 0%, every 20%, and 100%
            bucket = (pct // 20) * 20
            if force or bucket > self._last_pct_logged:
                self._last_pct_logged = bucket
                self.stream.write(
                    f"{self.label}: {self._current}/{self.total} {self.unit} ({pct}%) [{elapsed:.1f}s]\n"
                )
                self.stream.flush()
