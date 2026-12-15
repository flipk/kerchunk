"""Tests for MCP server startup, stdout protection, config anchoring, and clean shutdown."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from kerchunk.config import Config
from kerchunk.ipc_client import is_socket_alive, send_rpc


def _stop_daemon_for_root(root: Path, env: dict[str, str]) -> None:
    """Stop any background daemon spawned for `root` during lifecycle tests."""
    cfg = Config.from_env(cwd=root, read_only=True, env=env)
    if is_socket_alive(cfg.daemon_sock_path):
        try:
            send_rpc(cfg, "daemon_stop", timeout=5.0, auto_start=False)
        except Exception:
            pass
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and is_socket_alive(cfg.daemon_sock_path):
            time.sleep(0.05)


def test_config_from_env_honors_root_dir_env(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "anchored_repo"
    root.mkdir()
    monkeypatch.setenv("KERCHUNK_ROOT_DIR", str(root))

    cfg = Config.from_env()
    assert cfg.root_dir == root.resolve()
    assert cfg.db_path == root.resolve() / ".kerchunk" / "index.duckdb"

    explicit = tmp_path / "explicit_repo"
    explicit.mkdir()
    cfg_explicit = Config.from_env(cwd=explicit)
    assert cfg_explicit.root_dir == explicit.resolve()


def test_stdio_eof_smoke_test(tmp_path: Path) -> None:
    """Running the MCP server with empty stdin exits 0, emits 0 stdout bytes, and writes kerchunk.log."""
    env = os.environ.copy()
    env["KERCHUNK_ROOT_DIR"] = str(tmp_path)
    env["KERCHUNK_LOG_FILE"] = "1"

    try:
        proc = subprocess.run(
            [sys.executable, "-m", "kerchunk.server"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            env=env,
            cwd=str(tmp_path),
            timeout=25,
        )

        assert proc.returncode == 0, f"stderr:\n{proc.stderr.decode(errors='replace')}"
        assert proc.stdout == b"", f"unexpected stdout bytes: {proc.stdout!r}"

        log_file = tmp_path / ".kerchunk" / "kerchunk.log"
        assert log_file.is_file()
        log_text = log_file.read_text(encoding="utf-8")
        assert "Starting kerchunk server" in log_text
        assert "Exiting kerchunk server" in log_text
    finally:
        _stop_daemon_for_root(tmp_path, env)


def test_sigterm_clean_shutdown(tmp_path: Path) -> None:
    """Sending SIGTERM to the running MCP server triggers a clean exit with 0 stdout bytes."""
    env = os.environ.copy()
    env["KERCHUNK_ROOT_DIR"] = str(tmp_path)
    env["KERCHUNK_LOG_FILE"] = "1"

    proc = subprocess.Popen(
        [sys.executable, "-m", "kerchunk.server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        cwd=str(tmp_path),
    )
    log_file = tmp_path / ".kerchunk" / "kerchunk.log"
    try:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if log_file.is_file() and "Starting kerchunk server" in log_file.read_text(
                encoding="utf-8"
            ):
                break
            time.sleep(0.05)
        else:
            raise AssertionError("Server did not start within 15s")

        proc.send_signal(signal.SIGTERM)
        stdout, stderr = proc.communicate(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        _stop_daemon_for_root(tmp_path, env)

    assert proc.returncode == 0, f"stderr:\n{stderr.decode(errors='replace')}"
    assert stdout == b"", f"unexpected stdout bytes: {stdout!r}"
    log_text = log_file.read_text(encoding="utf-8")
    assert "Received signal" in log_text
    assert "Exiting kerchunk server" in log_text


def test_concurrent_mcp_and_cli_share_daemon_without_lock_errors(tmp_path: Path) -> None:
    """MCP server and kerchunk-cli share one daemon with zero DuckDB lock conflicts,
    and MCP exit leaves the shared daemon running."""
    import json
    from kerchunk.cli import run_cli

    cfg_file = tmp_path / "kerchunk.toml"
    cfg_file.write_text("", encoding="utf-8")
    env = os.environ.copy()
    env["KERCHUNK_ROOT_DIR"] = str(tmp_path)
    cfg = Config.from_env(cwd=tmp_path, read_only=True, config_path=cfg_file, env=env)

    mcp_proc = subprocess.Popen(
        [sys.executable, "-m", "kerchunk.server", "--root", str(tmp_path), "--config", str(cfg_file)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        cwd=str(tmp_path),
    )
    try:
        # Wait for MCP server to ensure the background daemon socket is live.
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and not is_socket_alive(cfg.daemon_sock_path):
            assert mcp_proc.poll() is None, f"MCP exited early: {mcp_proc.stderr.read().decode()}"
            time.sleep(0.05)
        assert is_socket_alive(cfg.daemon_sock_path)

        # Query via RPC and CLI concurrently while MCP server is running.
        daemon_info_1 = send_rpc(cfg, "daemon_status", auto_start=False)["result"]
        cli_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "kerchunk.cli",
                "--root",
                str(tmp_path),
                "--config",
                str(cfg_file),
                "--json",
                "status",
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=15,
        )
        assert cli_proc.returncode == 0, f"cli stderr:\n{cli_proc.stderr}"
        cli_status = json.loads(cli_proc.stdout)
        assert cli_status["root_dir"] == str(tmp_path.resolve())

        daemon_info_2 = send_rpc(cfg, "daemon_status", auto_start=False)["result"]
        assert daemon_info_1["pid"] == daemon_info_2["pid"]

        # Shut down MCP server; shared daemon must remain alive.
        mcp_proc.send_signal(signal.SIGTERM)
        mcp_stdout, mcp_stderr = mcp_proc.communicate(timeout=10)
        assert mcp_proc.returncode == 0, f"mcp stderr:\n{mcp_stderr.decode(errors='replace')}"
        assert mcp_stdout == b""
        assert is_socket_alive(cfg.daemon_sock_path)
        assert send_rpc(cfg, "ping", auto_start=False)["result"] == "pong"

        # Explicit CLI daemon stop shuts the shared daemon down cleanly.
        assert run_cli(["--root", str(tmp_path), "--config", str(cfg_file), "daemon", "stop"]) == 0
        assert not is_socket_alive(cfg.daemon_sock_path)
    finally:
        if mcp_proc.poll() is None:
            mcp_proc.kill()
            mcp_proc.wait(timeout=5)
        _stop_daemon_for_root(tmp_path, env)
