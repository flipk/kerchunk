"""Tests for kerchunk.ipc_client: auto_start, concurrent startup, db_dir forwarding, and diagnostics."""

from __future__ import annotations

import concurrent.futures
import time
from pathlib import Path

import pytest

from kerchunk.config import Config
from kerchunk.ipc_client import (
    DaemonNotRunningError,
    is_socket_alive,
    send_rpc,
    start_daemon_background,
)


def _stop_daemon(cfg: Config) -> None:
    if is_socket_alive(cfg.daemon_sock_path):
        try:
            send_rpc(cfg, "daemon_stop", timeout=5.0, auto_start=False)
        except Exception:
            pass
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and is_socket_alive(cfg.daemon_sock_path):
            time.sleep(0.05)


def test_auto_start_false_raises_without_spawning_daemon(tmp_path: Path) -> None:
    cfg_file = tmp_path / "kerchunk.toml"
    cfg_file.write_text("", encoding="utf-8")
    cfg = Config.from_env(cwd=tmp_path, read_only=True, config_path=cfg_file, env={})

    with pytest.raises(DaemonNotRunningError):
        send_rpc(cfg, "ping", auto_start=False)

    assert not is_socket_alive(cfg.daemon_sock_path)
    assert not (tmp_path / ".kerchunk").exists()


def test_concurrent_auto_start_starts_single_daemon_and_all_succeed(tmp_path: Path) -> None:
    cfg_file = tmp_path / "kerchunk.toml"
    cfg_file.write_text("", encoding="utf-8")
    cfg = Config.from_env(cwd=tmp_path, read_only=True, config_path=cfg_file, env={})

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(send_rpc, cfg, "daemon_status") for _ in range(4)]
            results = [f.result(timeout=25.0)["result"] for f in futs]

        pids = {r["pid"] for r in results}
        assert len(pids) == 1
        assert is_socket_alive(cfg.daemon_sock_path)
    finally:
        _stop_daemon(cfg)


def test_db_dir_propagation_and_deep_repo_path(tmp_path: Path) -> None:
    deep_repo = tmp_path / ("deep_nested_segment_" * 6) / "project"
    deep_repo.mkdir(parents=True)
    assert len(str(deep_repo)) > 110

    custom_db_dir = tmp_path / "custom_db"
    cfg_file = deep_repo / "kerchunk.toml"
    cfg_file.write_text("", encoding="utf-8")
    cfg = Config.from_env(
        cwd=deep_repo,
        read_only=True,
        db_dir=custom_db_dir,
        config_path=cfg_file,
        env={},
    )

    try:
        resp = send_rpc(cfg, "status")
        status = resp["result"]
        assert status["root_dir"] == str(deep_repo.resolve())
        assert status["db_path"] == str(custom_db_dir.resolve() / "index.duckdb")
        assert (custom_db_dir / "index.duckdb").is_file()
        assert not (deep_repo / ".kerchunk").exists()
    finally:
        _stop_daemon(cfg)


def test_early_daemon_crash_surfaces_stderr_immediately(tmp_path: Path) -> None:
    bad_toml = tmp_path / "kerchunk.toml"
    bad_toml.write_text("default_profile = 'home'\n[profiles.home]\n", encoding="utf-8")
    cfg = Config.from_env(cwd=tmp_path, read_only=True, config_path=bad_toml, env={})

    # Corrupt the config file after Config.from_env so the spawned daemon fails immediately on startup.
    bad_toml.write_text("this is not valid toml ====\n", encoding="utf-8")

    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="exited immediately"):
        start_daemon_background(cfg, timeout=15.0)
    elapsed = time.monotonic() - t0
    assert elapsed < 5.0
