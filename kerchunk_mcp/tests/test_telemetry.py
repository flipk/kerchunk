"""Unit tests for kerchunk timing instrumentation, MetricsRegistry, and config toggles."""

from __future__ import annotations

import asyncio
from pathlib import Path
import time
from unittest.mock import MagicMock

import httpx
import pytest

from kerchunk.client import InferenceClient
from kerchunk.config import Config
from kerchunk.server import create_server
from kerchunk.telemetry import (
    MetricsRegistry,
    TimingContext,
    format_perf_log,
    format_timing_footer,
    span,
    stage,
)


def _make_config(tmp_path: Path, include_timing: bool = False) -> Config:
    return Config(
        root_dir=tmp_path,
        db_path=tmp_path / "index.duckdb",
        doc_db_path=tmp_path / "docs.duckdb",
        embed_url="http://localhost:11434/v1",
        embed_model="test-embed",
        embed_api_key="test-key",
        rerank_url="http://localhost:8012/v1",
        rerank_model="test-rerank",
        rerank_api_key="test-key",
        chat_url="http://localhost:8000/v1",
        chat_model="test-chat",
        chat_api_key="test-key",
        include_timing=include_timing,
    )


def test_timing_context_nested_spans_and_percentages() -> None:
    with TimingContext("code_research", {"max_hops": 2}) as ctx:
        with span("embed_http", "model", batch_size=2):
            time.sleep(0.015)
        with span("db_search", "db_io", candidate_limit=10):
            # Nested python_cpu span inside db_io should not double-count parent time.
            with span("dedup_rank", "python_cpu"):
                time.sleep(0.01)
            time.sleep(0.005)
        time.sleep(0.005)

    summary = ctx.summary()
    assert summary["op"] == "code_research"
    assert summary["total_ms"] > 0
    assert summary["model_ms"] > 0
    assert summary["db_io_ms"] > 0
    assert summary["python_cpu_ms"] > 0
    assert summary["other_ms"] >= 0

    pct_sum = (
        summary["model_pct"]
        + summary["db_io_pct"]
        + summary["python_cpu_pct"]
        + summary["other_pct"]
    )
    assert 99.5 <= pct_sum <= 100.5

    log_line = format_perf_log(summary)
    assert log_line.startswith("PERF code_research total=")
    assert "embed=" in log_line

    footer = format_timing_footer(summary)
    assert footer.startswith("\n\n---\n[kerchunk timing: total=")


def test_metrics_registry_window_p95_and_reset() -> None:
    reg = MetricsRegistry(maxlen=5)
    for ms in [10.0, 20.0, 30.0, 40.0, 50.0, 100.0]:
        reg.record_tool(
            {
                "op": "search_code",
                "meta": {},
                "total_ms": ms,
                "model_ms": ms * 0.8,
                "model_pct": 80.0,
                "db_io_ms": ms * 0.1,
                "db_io_pct": 10.0,
                "python_cpu_ms": ms * 0.05,
                "python_cpu_pct": 5.0,
                "other_ms": ms * 0.05,
                "other_pct": 5.0,
                "spans": {
                    "embed_http": {"category": "model", "count": 1, "total_ms": ms * 0.8},
                },
            }
        )

    snap = reg.snapshot(reset=False)
    # maxlen=5 dropped 10.0, keeping [20, 30, 40, 50, 100]
    assert snap["window_size"] == 5
    tool = snap["tools"]["search_code"]
    assert tool["count"] == 5
    assert tool["mean_ms"] == 48.0
    # 95th percentile of [20, 30, 40, 50, 100]: rank = 0.95 * 4 = 3.8 -> 50 + 0.8*(100-50) = 90.0
    assert tool["p95_ms"] == 90.0
    assert tool["model_pct"] == 80.0

    snap_reset = reg.snapshot(reset=True)
    assert snap_reset["window_size"] == 5
    snap_after = reg.snapshot(reset=False)
    assert snap_after["window_size"] == 0
    assert snap_after["tools"] == {}


def test_config_include_timing_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("KERCHUNK_CONFIG", raising=False)
    monkeypatch.delenv("KERCHUNK_INCLUDE_TIMING", raising=False)
    cfg_default = Config.from_env(cwd=tmp_path)
    assert cfg_default.include_timing is False

    monkeypatch.setenv("KERCHUNK_INCLUDE_TIMING", "true")
    cfg_enabled = Config.from_env(cwd=tmp_path)
    assert cfg_enabled.include_timing is True


def test_inference_client_usage_and_rerank_fallback(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    client = InferenceClient(cfg)

    def _mock_post(url: str, **kwargs: object) -> httpx.Response:
        req = httpx.Request("POST", url)
        if url.endswith("/embeddings"):
            return httpx.Response(
                200,
                request=req,
                json={
                    "data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}],
                    "usage": {"prompt_tokens": 12, "total_tokens": 12},
                },
            )
        if url.endswith("/chat/completions"):
            # Response without `usage` field should still succeed cleanly.
            return httpx.Response(
                200,
                request=req,
                json={"choices": [{"message": {"content": "hello"}}]},
            )
        if url.endswith("/rerank"):
            raise httpx.ConnectError("reranker down", request=req)
        raise AssertionError(f"Unexpected URL: {url}")

    client._http.post = MagicMock(side_effect=_mock_post)  # type: ignore[method-assign]

    with TimingContext("test_client") as ctx:
        vecs = client.embed(["hello world"])
        assert vecs == [[0.1, 0.2, 0.3]]
        with stage("synthesis"):
            text = client.chat([{"role": "user", "content": "hi"}])
            assert text == "hello"
        reranked = client.rerank("hi", ["doc1", "doc2"], top_n=1)
        assert reranked is None

    summary = ctx.summary()
    assert summary["spans"]["embed_http"]["prompt_tokens"] == 12
    assert "prompt_tokens" not in summary["spans"]["chat_http"]

    by_name = {s["name"]: s for s in summary["ordered_spans"]}
    assert by_name["chat_http"]["meta"]["stage"] == "synthesis"
    assert by_name["rerank_http"]["meta"]["fallback"] is True
    client.close()


def test_server_include_timing_toggle_and_stdout_safety(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from unittest.mock import patch
    from kerchunk.daemon import DaemonBackend

    def _run_search(include_timing: bool) -> tuple[str, dict]:
        cfg = _make_config(tmp_path / str(include_timing), include_timing=include_timing)
        cfg.root_dir.mkdir(parents=True, exist_ok=True)
        backend = DaemonBackend(cfg, start_indexer=False)
        backend.client.embed = MagicMock(return_value=[[0.1, 0.2, 0.3]])  # type: ignore[method-assign]
        try:
            with patch(
                "kerchunk.ipc_client.send_rpc",
                side_effect=lambda _cfg, cmd, params=None, **kw: backend.dispatch(cmd, params or {}),
            ):
                mcp = create_server(cfg)
                search_tool = asyncio.run(mcp.get_tool("search_code"))
                perf_tool = asyncio.run(mcp.get_tool("perf_stats"))
                out = search_tool.fn(query="foo")
                stats = perf_tool.fn(reset=False)
                return out, stats
        finally:
            backend.stop()

    out_off, stats_off = _run_search(include_timing=False)
    out_on, _stats_on = _run_search(include_timing=True)

    assert "[kerchunk timing:" not in out_off
    assert "[kerchunk timing:" in out_on
    assert out_on.startswith(out_off + "\n\n---\n[kerchunk timing:")
    assert stats_off["tools"]["search_code"]["count"] == 1

    captured = capsys.readouterr()
    assert captured.out == ""
