"""IPC client for communicating with the background kerchunk daemon over a Unix domain socket.

Automatically starts the daemon process on-demand when `auto_start=True`, sends JSON
requests, and handles telemetry and error propagation.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from .config import Config


class DaemonNotRunningError(RuntimeError):
    """Raised when `auto_start=False` and no live daemon socket is available."""


def is_socket_alive(sock_path: Path) -> bool:
    """Return True if `sock_path` accepts a Unix domain socket connection."""
    if not sock_path.exists():
        return False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(1.0)
            s.connect(str(sock_path))
        return True
    except OSError:
        return False


# Preserve private alias for any callers/tests referencing `_is_socket_alive`.
_is_socket_alive = is_socket_alive


def _read_startup_stderr(err_file: Any, max_bytes: int = 4096) -> str:
    try:
        err_file.flush()
        err_file.seek(0)
        data = err_file.read(max_bytes)
        return data.decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


def start_daemon_background(cfg: Config, timeout: float = 20.0) -> None:
    """Spawn the kerchunk daemon in the background and wait until its socket is ready."""
    cmd = [
        sys.executable,
        "-m",
        "kerchunk.daemon",
        "--root",
        str(cfg.root_dir),
        "--db-dir",
        str(cfg.db_path.parent),
    ]
    if cfg.config_path:
        cmd.extend(["--config", str(cfg.config_path)])
    if cfg.profile:
        cmd.extend(["--profile", str(cfg.profile)])

    env = dict(os.environ)
    env["KERCHUNK_ROOT_DIR"] = str(cfg.root_dir)
    env["KERCHUNK_DB_DIR"] = str(cfg.db_path.parent)
    env["KERCHUNK_SOCKET_PATH"] = str(cfg.daemon_sock_path)

    kwargs: dict[str, Any] = {}
    if hasattr(subprocess, "DETACHED_PROCESS"):
        kwargs["creationflags"] = subprocess.DETACHED_PROCESS
    else:
        kwargs["start_new_session"] = True

    with tempfile.TemporaryFile(mode="w+b") as err_file:
        try:
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=err_file,
                **kwargs,
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to start kerchunk daemon background process: {exc}") from exc

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if is_socket_alive(cfg.daemon_sock_path):
                return

            rc = proc.poll()
            if rc is not None and rc != 0:
                stderr_text = _read_startup_stderr(err_file)
                detail = f":\n{stderr_text}" if stderr_text else ""
                raise RuntimeError(
                    f"Kerchunk daemon exited immediately with code {rc}{detail}"
                )
            # If rc == 0, another daemon may have won the flock and is still finishing startup;
            # keep polling until the socket comes up or the deadline expires.
            time.sleep(0.1)

        stderr_text = _read_startup_stderr(err_file)
        detail = f"\nDaemon stderr:\n{stderr_text}" if stderr_text else ""
        raise RuntimeError(
            f"Timed out waiting {timeout:.1f}s for kerchunk daemon socket at "
            f"{cfg.daemon_sock_path}{detail}"
        )


def send_rpc(
    cfg: Config,
    command: str,
    params: dict[str, Any] | None = None,
    timeout: float = 120.0,
    *,
    auto_start: bool = True,
    startup_timeout: float = 20.0,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Send an RPC request to the daemon, optionally starting it on-demand.

    When `on_progress` is provided, requests newline-delimited JSON (NDJSON)
    streaming from the daemon, invoking `on_progress(progress_dict)` for each
    progress frame. Receiving progress frames keeps the socket active so
    `timeout` acts as an inactivity timeout between updates rather than a hard
    cap on total command duration.
    """
    if not is_socket_alive(cfg.daemon_sock_path):
        if not auto_start:
            raise DaemonNotRunningError(
                f"Kerchunk daemon is not running (socket not available: {cfg.daemon_sock_path})"
            )
        start_daemon_background(cfg, timeout=startup_timeout)

    req_params = dict(params or {})
    if on_progress is not None:
        req_params["stream"] = True
    payload = json.dumps({"command": command, "params": req_params}).encode("utf-8")

    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(str(cfg.daemon_sock_path))
            s.sendall(payload)
            s.shutdown(socket.SHUT_WR)

            if on_progress is not None:
                buf = b""
                resp: dict[str, Any] | None = None
                while True:
                    chunk = s.recv(65536)
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        line_str = line.decode("utf-8").strip()
                        if not line_str:
                            continue
                        msg = json.loads(line_str)
                        if msg.get("status") == "progress":
                            on_progress(msg.get("progress", {}))
                        else:
                            resp = msg
                            break
                    if resp is not None:
                        break

                if resp is None and buf.strip():
                    msg = json.loads(buf.decode("utf-8").strip())
                    if msg.get("status") == "progress":
                        on_progress(msg.get("progress", {}))
                    else:
                        resp = msg

                if resp is None:
                    raise RuntimeError("Empty response received from daemon")
            else:
                chunks: list[bytes] = []
                while True:
                    chunk = s.recv(65536)
                    if not chunk:
                        break
                    chunks.append(chunk)

                raw_resp = b"".join(chunks).decode("utf-8")
                if not raw_resp:
                    raise RuntimeError("Empty response received from daemon")
                resp = json.loads(raw_resp)

        if resp.get("status") == "error":
            raise RuntimeError(resp.get("error", "Unknown daemon error"))
        return resp
    except Exception as exc:
        if isinstance(exc, RuntimeError):
            raise
        raise RuntimeError(f"Daemon RPC communication failed for {command}: {exc}") from exc
