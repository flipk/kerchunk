"""Lightweight, zero-dependency timing instrumentation and metrics aggregation.

Provides:
- `TimingContext`: root context manager opened at each MCP tool handler and
  background indexing operation, isolated per thread/task via `contextvars`.
- `span()`: child span context manager that records into the active
  `TimingContext` (no-op when none is active), avoiding signature changes in
  lower-level modules.
- `stage()` / `record_meta()`: helpers to tag LLM call stages (e.g. `decompose`,
  `gap_hop_1`, `synthesis`) and attach post-call metadata (token counts,
  fallback flags, result counts).
- `MetricsRegistry`: thread-safe rolling window and cumulative stats exposed via
  the `perf_stats` MCP tool.
- Formatting helpers for `INFO` / `DEBUG` log lines and opt-in inline footers.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import math
import threading
import time
from typing import Any, Iterator, Literal

Category = Literal["model", "db_io", "python_cpu"]
_CATEGORIES: tuple[Category, ...] = ("model", "db_io", "python_cpu")

_active_ctx: ContextVar[TimingContext | None] = ContextVar("kerchunk_timing_ctx", default=None)
_active_stage: ContextVar[str | None] = ContextVar("kerchunk_timing_stage", default=None)


@dataclass
class SpanRecord:
    name: str
    category: Category
    duration_ms: float
    self_ms: float
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class _OpenSpan:
    name: str
    category: Category
    start_s: float
    meta: dict[str, Any]
    child_ms: float = 0.0


class TimingContext:
    """Root timing scope that collects child spans and builds a structured summary."""

    def __init__(self, op: str, meta: dict[str, Any] | None = None) -> None:
        self.op = op
        self.meta: dict[str, Any] = dict(meta) if meta else {}
        self._start_s: float = 0.0
        self._end_s: float | None = None
        self._token: Any = None
        self._stack: list[_OpenSpan] = []
        self._records: list[SpanRecord] = []

    def __enter__(self) -> TimingContext:
        self._start_s = time.perf_counter()
        self._token = _active_ctx.set(self)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._end_s = time.perf_counter()
        if self._token is not None:
            _active_ctx.reset(self._token)
            self._token = None

    @property
    def total_ms(self) -> float:
        if self._start_s == 0.0:
            return 0.0
        end = self._end_s if self._end_s is not None else time.perf_counter()
        return max(0.0, (end - self._start_s) * 1000.0)

    def _open_span(self, name: str, category: Category, meta: dict[str, Any]) -> _OpenSpan:
        open_span = _OpenSpan(name=name, category=category, start_s=time.perf_counter(), meta=meta)
        self._stack.append(open_span)
        return open_span

    def _close_span(self, open_span: _OpenSpan) -> None:
        elapsed_ms = max(0.0, (time.perf_counter() - open_span.start_s) * 1000.0)
        if self._stack and self._stack[-1] is open_span:
            self._stack.pop()
        elif open_span in self._stack:
            self._stack.remove(open_span)

        # Attribute elapsed time to parent's child_ms so nested spans are never double-counted.
        if self._stack:
            self._stack[-1].child_ms += elapsed_ms

        self_ms = max(0.0, elapsed_ms - open_span.child_ms)
        self._records.append(
            SpanRecord(
                name=open_span.name,
                category=open_span.category,
                duration_ms=elapsed_ms,
                self_ms=self_ms,
                meta=open_span.meta,
            )
        )

    def record_meta(self, **kwargs: Any) -> None:
        if self._stack:
            self._stack[-1].meta.update(kwargs)
        else:
            self.meta.update(kwargs)

    def summary(self) -> dict[str, Any]:
        total_ms = self.total_ms
        cat_ms: dict[str, float] = {c: 0.0 for c in _CATEGORIES}
        per_span: dict[str, dict[str, Any]] = {}
        ordered_spans: list[dict[str, Any]] = []

        for rec in self._records:
            cat_ms[rec.category] += rec.self_ms
            entry = per_span.get(rec.name)
            if entry is None:
                entry = {
                    "category": rec.category,
                    "count": 0,
                    "total_ms": 0.0,
                }
                per_span[rec.name] = entry
            entry["count"] += 1
            entry["total_ms"] += rec.duration_ms

            prompt_tokens = rec.meta.get("prompt_tokens")
            completion_tokens = rec.meta.get("completion_tokens")
            if isinstance(prompt_tokens, (int, float)):
                entry["prompt_tokens"] = entry.get("prompt_tokens", 0) + int(prompt_tokens)
            if isinstance(completion_tokens, (int, float)):
                entry["completion_tokens"] = entry.get("completion_tokens", 0) + int(completion_tokens)

            ordered_spans.append(
                {
                    "name": rec.name,
                    "category": rec.category,
                    "duration_ms": round(rec.duration_ms, 3),
                    "meta": dict(rec.meta),
                }
            )

        for entry in per_span.values():
            comp = entry.get("completion_tokens")
            if comp and entry["total_ms"] > 0:
                entry["tokens_per_sec"] = round(comp / (entry["total_ms"] / 1000.0), 2)
            entry["total_ms"] = round(entry["total_ms"], 3)

        recorded_total = sum(cat_ms.values())
        # Clamp total_ms to at least recorded_total so percentages stay in [0, 100].
        denom = max(total_ms, recorded_total)
        other_ms = max(0.0, denom - recorded_total)

        def _pct(ms: float) -> float:
            if denom <= 0.0:
                return 0.0
            return round((ms / denom) * 100.0, 1)

        return {
            "op": self.op,
            "meta": dict(self.meta),
            "total_ms": round(total_ms, 3),
            "model_ms": round(cat_ms["model"], 3),
            "model_pct": _pct(cat_ms["model"]),
            "db_io_ms": round(cat_ms["db_io"], 3),
            "db_io_pct": _pct(cat_ms["db_io"]),
            "python_cpu_ms": round(cat_ms["python_cpu"], 3),
            "python_cpu_pct": _pct(cat_ms["python_cpu"]),
            "other_ms": round(other_ms, 3),
            "other_pct": _pct(other_ms),
            "spans": per_span,
            "ordered_spans": ordered_spans,
        }


def current_context() -> TimingContext | None:
    return _active_ctx.get()


def current_stage() -> str | None:
    return _active_stage.get()


@contextmanager
def stage(name: str) -> Iterator[None]:
    """Tag nested model calls (e.g. `decompose`, `gap_hop_1`, `synthesis`)."""
    token = _active_stage.set(name)
    try:
        yield
    finally:
        _active_stage.reset(token)


@contextmanager
def span(name: str, category: Category, **meta: Any) -> Iterator[dict[str, Any]]:
    """Record a timed span into the active `TimingContext` (no-op if none is active)."""
    ctx = _active_ctx.get()
    if ctx is None:
        yield meta
        return
    open_span = ctx._open_span(name, category, dict(meta))
    try:
        yield open_span.meta
    finally:
        ctx._close_span(open_span)


def record_meta(**kwargs: Any) -> None:
    """Attach metadata to the active span, or to the active `TimingContext` if no span is open."""
    ctx = _active_ctx.get()
    if ctx is not None:
        ctx.record_meta(**kwargs)


def _fmt_sec(ms: float) -> str:
    return f"{ms / 1000.0:.2f}s"


def _format_model_breakdown(spans: dict[str, dict[str, Any]]) -> str:
    parts: list[str] = []
    for key, label in (("chat_http", "chat"), ("embed_http", "embed"), ("rerank_http", "rerank")):
        info = spans.get(key)
        if info and info["count"] > 0:
            parts.append(f"{label}={_fmt_sec(info['total_ms'])}×{info['count']}")
    return ", ".join(parts)


def format_perf_log(summary: dict[str, Any]) -> str:
    """Format a single-line `INFO` log summary for a completed operation."""
    model_sub = _format_model_breakdown(summary.get("spans", {}))
    model_detail = f"{summary['model_pct']:.1f}%: {model_sub}" if model_sub else f"{summary['model_pct']:.1f}%"
    return (
        f"PERF {summary['op']} total={_fmt_sec(summary['total_ms'])} | "
        f"model={_fmt_sec(summary['model_ms'])} ({model_detail}) | "
        f"db={_fmt_sec(summary['db_io_ms'])} ({summary['db_io_pct']:.1f}%) | "
        f"python={_fmt_sec(summary['python_cpu_ms'])} ({summary['python_cpu_pct']:.1f}%) | "
        f"other={_fmt_sec(summary['other_ms'])} ({summary['other_pct']:.1f}%)"
    )


def format_timing_footer(summary: dict[str, Any]) -> str:
    """Format the opt-in inline timing footer appended to MCP tool responses."""
    model_sub = _format_model_breakdown(summary.get("spans", {}))
    model_detail = f"{summary['model_pct']:.1f}%: {model_sub}" if model_sub else f"{summary['model_pct']:.1f}%"
    return (
        "\n\n---\n"
        f"[kerchunk timing: total={_fmt_sec(summary['total_ms'])} | "
        f"model={_fmt_sec(summary['model_ms'])} ({model_detail}) | "
        f"db={_fmt_sec(summary['db_io_ms'])} ({summary['db_io_pct']:.1f}%) | "
        f"python={_fmt_sec(summary['python_cpu_ms'])} ({summary['python_cpu_pct']:.1f}%)]"
    )


def format_debug_spans(summary: dict[str, Any]) -> str:
    """Format ordered per-span details for `DEBUG`-level logging."""
    ordered = summary.get("ordered_spans", [])
    if not ordered:
        return f"PERF_SPANS {summary['op']} (no spans)"
    lines = [f"PERF_SPANS {summary['op']} ({len(ordered)} spans):"]
    for idx, s in enumerate(ordered, start=1):
        meta_str = " ".join(f"{k}={v}" for k, v in s["meta"].items())
        suffix = f" {meta_str}" if meta_str else ""
        lines.append(f"  {idx}. {s['name']} [{s['category']}] {s['duration_ms']:.1f}ms{suffix}")
    return "\n".join(lines)


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (p / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    frac = rank - low
    return ordered[low] + (ordered[high] - ordered[low]) * frac


@dataclass
class _IndexingBucket:
    files_processed: int = 0
    files_skipped: int = 0
    chunks_indexed: int = 0
    total_ms: float = 0.0
    embed_ms: float = 0.0
    chunk_ms: float = 0.0
    db_write_ms: float = 0.0
    initial_scan_wall_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        wall_ms = self.initial_scan_wall_ms if self.initial_scan_wall_ms is not None else self.total_ms
        wall_s = wall_ms / 1000.0 if wall_ms > 0 else 0.0
        denom = self.total_ms if self.total_ms > 0 else 0.0

        def _pct(ms: float) -> float:
            return round((ms / denom) * 100.0, 1) if denom > 0 else 0.0

        return {
            "files_processed": self.files_processed,
            "files_skipped": self.files_skipped,
            "chunks_indexed": self.chunks_indexed,
            "initial_scan_wall_ms": round(self.initial_scan_wall_ms, 2)
            if self.initial_scan_wall_ms is not None
            else None,
            "files_per_sec": round(self.files_processed / wall_s, 2) if wall_s > 0 else 0.0,
            "chunks_per_sec": round(self.chunks_indexed / wall_s, 2) if wall_s > 0 else 0.0,
            "embed_pct": _pct(self.embed_ms),
            "chunk_pct": _pct(self.chunk_ms),
            "db_write_pct": _pct(self.db_write_ms),
        }


class MetricsRegistry:
    """Thread-safe in-memory store for recent tool-call timings and indexing stats."""

    def __init__(self, maxlen: int = 200) -> None:
        self._lock = threading.Lock()
        self._maxlen = maxlen
        self._recent: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self._indexing: dict[str, _IndexingBucket] = {
            "code": _IndexingBucket(),
            "doc": _IndexingBucket(),
        }

    def record_tool(self, summary: dict[str, Any]) -> None:
        compact = {k: v for k, v in summary.items() if k != "ordered_spans"}
        with self._lock:
            self._recent.append(compact)

    def record_index_file(
        self,
        kind: Literal["code", "doc"],
        summary: dict[str, Any],
        chunks: int,
        skipped: bool = False,
    ) -> None:
        with self._lock:
            bucket = self._indexing[kind]
            if skipped:
                bucket.files_skipped += 1
                return
            bucket.files_processed += 1
            bucket.chunks_indexed += chunks
            bucket.total_ms += summary.get("total_ms", 0.0)
            spans = summary.get("spans", {})
            bucket.embed_ms += spans.get("embed_http", {}).get("total_ms", 0.0)
            chunk_span = "chunk_code" if kind == "code" else "chunk_doc"
            bucket.chunk_ms += spans.get(chunk_span, {}).get("total_ms", 0.0)
            bucket.db_write_ms += spans.get("db_write", {}).get("total_ms", 0.0)

    def record_initial_scan(self, kind: Literal["code", "doc"], wall_ms: float) -> None:
        with self._lock:
            self._indexing[kind].initial_scan_wall_ms = wall_ms

    def indexing_summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "code": self._indexing["code"].to_dict(),
                "doc": self._indexing["doc"].to_dict(),
            }

    def snapshot(self, reset: bool = False) -> dict[str, Any]:
        with self._lock:
            recent_list = list(self._recent)
            indexing_data = {
                "code": self._indexing["code"].to_dict(),
                "doc": self._indexing["doc"].to_dict(),
            }
            if reset:
                self._recent.clear()
                self._indexing = {
                    "code": _IndexingBucket(),
                    "doc": _IndexingBucket(),
                }

        by_tool: dict[str, list[dict[str, Any]]] = {}
        for item in recent_list:
            by_tool.setdefault(item["op"], []).append(item)

        tool_aggregates: dict[str, dict[str, Any]] = {}
        for op, items in by_tool.items():
            totals = [i["total_ms"] for i in items]
            sum_total = sum(totals)
            sum_model = sum(i["model_ms"] for i in items)
            sum_db = sum(i["db_io_ms"] for i in items)
            sum_py = sum(i["python_cpu_ms"] for i in items)
            sum_other = sum(i["other_ms"] for i in items)
            denom = sum_total if sum_total > 0 else 1.0

            sub_splits: dict[str, dict[str, Any]] = {}
            prompt_tokens = 0
            completion_tokens = 0
            chat_ms = 0.0

            for span_key, label in (("chat_http", "chat"), ("embed_http", "embed"), ("rerank_http", "rerank")):
                s_ms = sum(i.get("spans", {}).get(span_key, {}).get("total_ms", 0.0) for i in items)
                s_cnt = sum(i.get("spans", {}).get(span_key, {}).get("count", 0) for i in items)
                if s_cnt > 0:
                    sub_splits[label] = {
                        "count": s_cnt,
                        "total_ms": round(s_ms, 2),
                        "pct_of_total": round((s_ms / denom) * 100.0, 1),
                    }
                if span_key == "chat_http":
                    chat_ms = s_ms
                for i in items:
                    sp = i.get("spans", {}).get(span_key)
                    if sp:
                        prompt_tokens += int(sp.get("prompt_tokens", 0))
                        completion_tokens += int(sp.get("completion_tokens", 0))

            agg: dict[str, Any] = {
                "count": len(items),
                "mean_ms": round(sum_total / len(items), 2),
                "p95_ms": round(_percentile(totals, 95.0), 2),
                "model_pct": round((sum_model / denom) * 100.0, 1),
                "db_io_pct": round((sum_db / denom) * 100.0, 1),
                "python_cpu_pct": round((sum_py / denom) * 100.0, 1),
                "other_pct": round((sum_other / denom) * 100.0, 1),
                "model_splits": sub_splits,
            }
            if prompt_tokens or completion_tokens:
                agg["prompt_tokens"] = prompt_tokens
                agg["completion_tokens"] = completion_tokens
                if completion_tokens and chat_ms > 0:
                    agg["completion_tokens_per_sec"] = round(completion_tokens / (chat_ms / 1000.0), 2)

            tool_aggregates[op] = agg

        return {
            "window_size": len(recent_list),
            "max_window_size": self._maxlen,
            "tools": tool_aggregates,
            "indexing": indexing_data,
            "recent": recent_list[-10:],
        }
