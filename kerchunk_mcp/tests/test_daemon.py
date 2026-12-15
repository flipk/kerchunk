"""Tests for kerchunk.daemon: Unix socket IPC, framing, locking, permissions, telemetry, and shutdown."""

from __future__ import annotations

import json
import os
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from kerchunk.config import Config
from kerchunk.daemon import (
    DaemonBackend,
    _acquire_daemon_lock,
    _bind_unix_server,
    _release_daemon_lock,
)
from kerchunk.ipc_client import is_socket_alive, send_rpc


class _FakeInferenceClient:
    """Deterministic stub replacing InferenceClient for in-process daemon tests."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]

    def rerank(self, query: str, documents: list[str], top_n: int = 8) -> list[tuple[int, float]]:
        return [(i, 0.9 - 0.05 * i) for i in range(min(len(documents), top_n))]

    def chat(self, messages: list[dict[str, str]], **kwargs) -> str:
        user_msg = messages[-1]["content"]
        if "sub-queries" in user_msg.lower() or "json" in user_msg.lower():
            return '{"queries": ["sample query"], "sufficient": true}'
        return "Synthesized answer with citation src/app.py:1-2."

    def close(self) -> None:
        pass


@pytest.fixture()
def running_inprocess_daemon(tmp_path: Path):
    """Start a real Unix-socket ThreadingUnixServer backed by a DaemonBackend with a fake client."""
    cfg_file = tmp_path / "kerchunk.toml"
    cfg_file.write_text("", encoding="utf-8")
    repo_dir = tmp_path / "repo"
    (repo_dir / "src").mkdir(parents=True)
    (repo_dir / "docs").mkdir(parents=True)
    (repo_dir / "src" / "app.py").write_text(
        "def greet(name: str) -> str:\n    return f'hello {name}'\n",
        encoding="utf-8",
    )
    (repo_dir / "docs" / "manual.md").write_text(
        "# Manual\n\n## Registers\n\n| Bit | Name |\n| --- | --- |\n| 0 | ENABLE |\n",
        encoding="utf-8",
    )

    cfg = Config.from_env(
        cwd=repo_dir,
        config_path=cfg_file,
        env={"KERCHUNK_CHAT_MODEL": "test-chat"},
    )

    shutdown_event = threading.Event()
    with patch("kerchunk.daemon.InferenceClient", _FakeInferenceClient):
        backend = DaemonBackend(cfg, start_indexer=False)

    server = _bind_unix_server(cfg.daemon_sock_path, backend)
    backend.set_shutdown_callback(shutdown_event.set)

    serve_thread = threading.Thread(target=server.serve_forever, daemon=True)
    serve_thread.start()

    def _watcher() -> None:
        shutdown_event.wait()
        server.shutdown()

    threading.Thread(target=_watcher, daemon=True).start()

    try:
        yield cfg, backend, server
    finally:
        shutdown_event.set()
        serve_thread.join(timeout=5.0)
        server.server_close()
        backend.stop()
        cfg.daemon_sock_path.unlink(missing_ok=True)


def test_daemon_socket_permissions_are_0600(running_inprocess_daemon) -> None:
    cfg, _backend, _server = running_inprocess_daemon
    mode = stat.S_IMODE(os.stat(cfg.daemon_sock_path).st_mode)
    assert mode == 0o600


def test_daemon_rpc_round_trip_and_telemetry(running_inprocess_daemon) -> None:
    cfg, _backend, _server = running_inprocess_daemon

    assert send_rpc(cfg, "ping", auto_start=False)["result"] == "pong"

    scan_resp = send_rpc(cfg, "scan", auto_start=False)
    scan = scan_resp["result"]
    assert scan["code"]["indexed_files"] == 1
    assert scan["docs"]["indexed_files"] == 1

    status = send_rpc(cfg, "status", auto_start=False)["result"]
    assert status["indexed_files"] == 1
    assert status["doc_files"] == 1
    assert status["profile"] == cfg.profile
    assert status["config_path"] == str(cfg.config_path)
    assert "indexing_perf" in status

    dstatus = send_rpc(cfg, "daemon_status", auto_start=False)["result"]
    assert dstatus["pid"] == os.getpid()
    assert dstatus["indexed_files"] == 2
    assert dstatus["socket_path"] == str(cfg.daemon_sock_path)

    code_resp = send_rpc(cfg, "search_code", {"query": "greet", "limit": 5}, auto_start=False)
    assert "src/app.py" in code_resp["result"]
    assert len(code_resp["hits"]) == 1
    assert code_resp["hits"][0]["file_path"] == "src/app.py"
    assert "timing" in code_resp

    doc_resp = send_rpc(cfg, "search_docs", {"query": "ENABLE", "limit": 5}, auto_start=False)
    assert "docs/manual.md" in doc_resp["result"]
    assert len(doc_resp["hits"]) >= 1
    assert doc_resp["hits"][0]["has_table"] is True

    code_res = send_rpc(
        cfg, "code_research", {"question": "how does greet work?", "max_hops": 1}, auto_start=False
    )
    assert "Synthesized answer" in code_res["result"]

    doc_res = send_rpc(
        cfg, "doc_research", {"question": "what is bit 0?", "max_hops": 1}, auto_start=False
    )
    assert "Synthesized answer" in doc_res["result"]

    perf = send_rpc(cfg, "perf_stats", {"reset": False}, auto_start=False)["result"]
    assert perf["tools"]["search_code"]["count"] == 1
    assert perf["tools"]["search_docs"]["count"] == 1
    assert perf["tools"]["code_research"]["count"] == 1
    assert perf["tools"]["doc_research"]["count"] == 1


def test_daemon_handles_fragmented_stream_request(running_inprocess_daemon) -> None:
    """Verify KerchunkRequestHandler loops recv() until EOF across fragmented writes."""
    cfg, _backend, _server = running_inprocess_daemon
    payload = json.dumps({"command": "ping", "params": {}}).encode("utf-8")

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(5.0)
        s.connect(str(cfg.daemon_sock_path))
        # Send 2 bytes at a time to force multiple recv() iterations on the server.
        for i in range(0, len(payload), 2):
            s.sendall(payload[i : i + 2])
            time.sleep(0.005)
        s.shutdown(socket.SHUT_WR)

        chunks = []
        while True:
            chunk = s.recv(4096)
            if not chunk:
                break
            chunks.append(chunk)

    resp = json.loads(b"".join(chunks).decode("utf-8"))
    assert resp == {"status": "success", "result": "pong"}


def test_daemon_flock_prevents_second_instance_and_sigterm_cleans_up(tmp_path: Path) -> None:
    """A real daemon subprocess holds flock, blocks a second daemon, and cleans up on SIGTERM."""
    (tmp_path / "kerchunk.toml").write_text("", encoding="utf-8")
    env = os.environ.copy()
    env["KERCHUNK_ROOT_DIR"] = str(tmp_path)
    cfg = Config.from_env(cwd=tmp_path, read_only=True, config_path=tmp_path / "kerchunk.toml", env=env)

    proc1 = subprocess.Popen(
        [sys.executable, "-m", "kerchunk.daemon", "--root", str(tmp_path), "--config", str(tmp_path / "kerchunk.toml")],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and not is_socket_alive(cfg.daemon_sock_path):
            assert proc1.poll() is None, f"daemon1 exited early: {proc1.stderr.read().decode()}"
            time.sleep(0.05)
        assert is_socket_alive(cfg.daemon_sock_path)
        assert cfg.daemon_pid_path.is_file()
        assert int(cfg.daemon_pid_path.read_text().strip()) == proc1.pid

        # A second daemon targeting the same repo must exit 0 cleanly without removing proc1's socket.
        proc2 = subprocess.run(
            [sys.executable, "-m", "kerchunk.daemon", "--root", str(tmp_path), "--config", str(tmp_path / "kerchunk.toml")],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            env=env,
            timeout=10,
        )
        assert proc2.returncode == 0
        assert is_socket_alive(cfg.daemon_sock_path)
        assert send_rpc(cfg, "ping", auto_start=False)["result"] == "pong"

        # Lock file cannot be acquired by another holder while proc1 is alive.
        assert _acquire_daemon_lock(cfg.daemon_lock_path) is None

        # SIGTERM triggers clean single-pass shutdown and removes socket & PID file.
        proc1.send_signal(signal.SIGTERM)
        proc1.wait(timeout=10)
        assert proc1.returncode == 0
        assert not cfg.daemon_sock_path.exists()
        assert not cfg.daemon_pid_path.exists()

        # After shutdown, lock can be acquired again.
        lock = _acquire_daemon_lock(cfg.daemon_lock_path)
        assert lock is not None
        _release_daemon_lock(lock)
    finally:
        if proc1.poll() is None:
            proc1.kill()
            proc1.wait(timeout=5)
        cfg.daemon_sock_path.unlink(missing_ok=True)
        cfg.daemon_pid_path.unlink(missing_ok=True)
