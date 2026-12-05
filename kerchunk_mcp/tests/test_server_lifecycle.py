"""Tests for MCP server startup, stdout protection, config anchoring, and clean shutdown."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from kerchunk.config import Config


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

    proc = subprocess.run(
        [sys.executable, "-m", "kerchunk.server"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        env=env,
        cwd=str(tmp_path),
        timeout=15,
    )

    assert proc.returncode == 0, f"stderr:\n{proc.stderr.decode(errors='replace')}"
    assert proc.stdout == b"", f"unexpected stdout bytes: {proc.stdout!r}"

    log_file = tmp_path / ".kerchunk" / "kerchunk.log"
    assert log_file.is_file()
    log_text = log_file.read_text(encoding="utf-8")
    assert "Starting kerchunk server" in log_text
    assert "Exiting kerchunk server" in log_text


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
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if log_file.is_file() and "Starting kerchunk server" in log_file.read_text(
                encoding="utf-8"
            ):
                break
            time.sleep(0.05)
        else:
            raise AssertionError("Server did not start within 10s")

        proc.send_signal(signal.SIGTERM)
        stdout, stderr = proc.communicate(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    assert proc.returncode == 0, f"stderr:\n{stderr.decode(errors='replace')}"
    assert stdout == b"", f"unexpected stdout bytes: {stdout!r}"
    log_text = log_file.read_text(encoding="utf-8")
    assert "Received signal" in log_text
    assert "Exiting kerchunk server" in log_text
