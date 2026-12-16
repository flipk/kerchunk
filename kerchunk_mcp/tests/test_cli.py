from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from kerchunk.cli import run_cli
from kerchunk.telemetry import TimingContext


@pytest.fixture()
def mock_daemon_rpc():
    with (
        patch("kerchunk.cli.is_socket_alive", return_value=True),
        patch("kerchunk.cli.send_rpc") as mock_rpc,
    ):
        def _dispatch(cfg, command, params=None, timeout=120.0, **kwargs):
            params = params or {}
            if command == "status":
                return {
                    "status": "success",
                    "result": {
                        "indexed_files": 1,
                        "total_chunks": 1,
                        "doc_files": 1,
                        "doc_chunks": 1,
                        "initial_scan_complete": True,
                        "initial_doc_scan_complete": True,
                        "root_dir": str(cfg.root_dir),
                        "db_path": str(cfg.db_path),
                        "doc_db_path": str(cfg.doc_db_path),
                        "embed_model": "qwen3-embedding:0.6b",
                        "rerank_model": "qwen3-reranker-4b",
                        "chat_model": "gemini-3.5-flash",
                    },
                }
            elif command == "search_code":
                with TimingContext("search_code") as tctx:
                    pass
                return {
                    "status": "success",
                    "result": "src/app.py:1-3:\ndef greet(name: str) -> str:\n    return f'hello {name}'",
                    "hits": [
                        {
                            "file_path": "src/app.py",
                            "language": "python",
                            "symbol_path": "greet",
                            "start_line": 1,
                            "end_line": 3,
                            "content": "def greet(name: str) -> str:\n    return f'hello {name}'",
                            "score": 0.95,
                        }
                    ],
                    "timing": tctx.summary(),
                }
            elif command == "search_docs":
                with TimingContext("search_docs") as tctx:
                    pass
                return {
                    "status": "success",
                    "result": "docs/manual.md:10-15 [Registers > CTRL_REG]:\n| Bit | Name |\n| 0 | ENABLE |",
                    "hits": [
                        {
                            "file_path": "docs/manual.md",
                            "section_path": "Registers > CTRL_REG",
                            "start_line": 10,
                            "end_line": 15,
                            "has_table": True,
                            "content": "| Bit | Name |\n| 0 | ENABLE |",
                            "score": 0.92,
                        }
                    ],
                    "timing": tctx.summary(),
                }
            elif command == "code_research":
                if not cfg.chat_model:
                    raise RuntimeError("KERCHUNK_CHAT_MODEL is not configured for code research.")
                with TimingContext("code_research") as tctx:
                    pass
                return {
                    "status": "success",
                    "result": "Synthesized answer with citation src/app.py:1-3.",
                    "timing": tctx.summary(),
                }
            elif command == "doc_research":
                if not cfg.chat_model:
                    raise RuntimeError("KERCHUNK_CHAT_MODEL is not configured for doc research.")
                with TimingContext("doc_research") as tctx:
                    pass
                return {
                    "status": "success",
                    "result": "Synthesized answer with citation docs/manual.md:10-15.",
                    "timing": tctx.summary(),
                }
            elif command == "scan":
                return {
                    "status": "success",
                    "result": {
                        "elapsed_s": 0.45,
                        "code": {
                            "total_files": 1,
                            "indexed_files": 1,
                            "skipped_files": 0,
                            "pruned_files": 0,
                            "errors": 0,
                            "chunks_indexed": 1,
                            "db_files": 1,
                            "db_chunks": 1,
                        },
                        "docs": {
                            "total_files": 1,
                            "indexed_files": 1,
                            "skipped_files": 0,
                            "pruned_files": 0,
                            "errors": 0,
                            "chunks_indexed": 1,
                            "db_files": 1,
                            "db_chunks": 1,
                        },
                    },
                }
            raise ValueError(f"Unknown mock command: {command}")
        mock_rpc.side_effect = _dispatch
        yield mock_rpc


def test_status_text_and_json(tmp_path: Path, mock_daemon_rpc, capsys: pytest.CaptureFixture[str]) -> None:
    rc = run_cli(["--root", str(tmp_path), "status"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Kerchunk Index Status" in out

    rc = run_cli(["--root", str(tmp_path), "--json", "status"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["indexed_files"] == 1
    assert data["total_chunks"] == 1


def test_search_code_text_and_json(
    tmp_path: Path, mock_daemon_rpc, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = run_cli(["--root", str(tmp_path), "search-code", "greet"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "src/app.py:1-3" in out
    assert "def greet" in out

    rc = run_cli(["--root", str(tmp_path), "--timing", "search-code", "greet"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "kerchunk timing" in out

    rc = run_cli(["--root", str(tmp_path), "--json", "search-code", "greet"])
    assert rc == 0
    hits = json.loads(capsys.readouterr().out)
    assert len(hits) == 1
    assert hits[0]["file_path"] == "src/app.py"


def test_search_docs_text_and_json(
    tmp_path: Path, mock_daemon_rpc, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = run_cli(["--root", str(tmp_path), "search-docs", "CTRL_REG"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "docs/manual.md:10-15" in out

    rc = run_cli(["--root", str(tmp_path), "--json", "search-docs", "CTRL_REG"])
    assert rc == 0
    hits = json.loads(capsys.readouterr().out)
    assert len(hits) == 1
    assert hits[0]["file_path"] == "docs/manual.md"
    assert hits[0]["has_table"] is True


def test_research_requires_chat_model(
    tmp_path: Path,
    mock_daemon_rpc,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("KERCHUNK_CHAT_MODEL", "")
    rc = run_cli(["--root", str(tmp_path), "code-research", "how does greet work?"])
    assert rc == 2
    assert "KERCHUNK_CHAT_MODEL" in capsys.readouterr().err
    mock_daemon_rpc.assert_not_called()


def test_code_and_doc_research(
    tmp_path: Path,
    mock_daemon_rpc,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("KERCHUNK_CHAT_MODEL", "test-chat-model")
    rc_code = run_cli(
        ["--root", str(tmp_path), "code-research", "how does greet work?", "--max-hops", "1"]
    )
    out_code = capsys.readouterr().out
    rc_doc = run_cli(
        ["--root", str(tmp_path), "doc-research", "what is CTRL_REG?", "--max-hops", "1"]
    )
    out_doc = capsys.readouterr().out

    assert rc_code == 0
    assert "Synthesized answer" in out_code
    assert rc_doc == 0
    assert "Synthesized answer" in out_doc


def test_scan_populates_databases_and_reports_progress(
    tmp_path: Path, mock_daemon_rpc, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = run_cli(["--root", str(tmp_path), "scan"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Scanning" in out
    assert "Scan complete in 0.45s" in out

    rc_json = run_cli(["--root", str(tmp_path), "--json", "scan"])
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["code"]["total_files"] == 1


def test_scan_returns_nonzero_when_errors_present(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    error_scan = {
        "status": "success",
        "result": {
            "elapsed_s": 0.1,
            "code": {
                "total_files": 1,
                "indexed_files": 0,
                "skipped_files": 0,
                "pruned_files": 0,
                "errors": 1,
                "chunks_indexed": 0,
                "db_files": 0,
                "db_chunks": 0,
            },
            "docs": {
                "total_files": 0,
                "indexed_files": 0,
                "skipped_files": 0,
                "pruned_files": 0,
                "errors": 0,
                "chunks_indexed": 0,
                "db_files": 0,
                "db_chunks": 0,
            },
        },
    }
    with patch("kerchunk.cli.send_rpc", return_value=error_scan):
        rc = run_cli(["--root", str(tmp_path), "scan"])
    assert rc == 1
    capsys.readouterr()


def test_missing_database_does_not_mutate_repo(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_file = tmp_path / "kerchunk.toml"
    cfg_file.write_text("", encoding="utf-8")

    rc = run_cli(["--root", str(tmp_path), "--config", str(cfg_file), "status"])
    assert rc == 1
    assert "no kerchunk databases found" in capsys.readouterr().err.lower()
    assert not (tmp_path / ".kerchunk").exists()


def test_daemon_start_status_stop_and_stale_pid_no_autostart(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from kerchunk.config import Config
    from kerchunk.ipc_client import is_socket_alive

    cfg_file = tmp_path / "kerchunk.toml"
    cfg_file.write_text("", encoding="utf-8")
    cfg = Config.from_env(cwd=tmp_path, read_only=True, config_path=cfg_file)

    try:
        # Initially stopped; status must not auto-start.
        assert run_cli(["--root", str(tmp_path), "--config", str(cfg_file), "daemon", "status"]) == 0
        assert "stopped" in capsys.readouterr().out.lower()
        assert not is_socket_alive(cfg.daemon_sock_path)

        # Start daemon explicitly.
        assert run_cli(["--root", str(tmp_path), "--config", str(cfg_file), "daemon", "start"]) == 0
        assert "running" in capsys.readouterr().out.lower()
        assert is_socket_alive(cfg.daemon_sock_path)

        # Status --json reports running=True and a valid PID.
        assert (
            run_cli(["--root", str(tmp_path), "--config", str(cfg_file), "--json", "daemon", "status"])
            == 0
        )
        status_data = json.loads(capsys.readouterr().out)
        assert status_data["running"] is True
        assert isinstance(status_data["pid"], int)

        # Stop daemon cleanly.
        assert run_cli(["--root", str(tmp_path), "--config", str(cfg_file), "daemon", "stop"]) == 0
        assert "stopped" in capsys.readouterr().out.lower()
        assert not is_socket_alive(cfg.daemon_sock_path)

        # Stopping again with a stale PID file must NOT spawn a new daemon.
        (tmp_path / ".kerchunk").mkdir(exist_ok=True)
        cfg.daemon_pid_path.write_text("999999", encoding="utf-8")
        assert run_cli(["--root", str(tmp_path), "--config", str(cfg_file), "daemon", "stop"]) == 0
        assert "not running" in capsys.readouterr().out.lower()
        assert not is_socket_alive(cfg.daemon_sock_path)
        assert not cfg.daemon_pid_path.exists()
    finally:
        if is_socket_alive(cfg.daemon_sock_path):
            run_cli(["--root", str(tmp_path), "--config", str(cfg_file), "daemon", "stop"])


def test_cli_log_file_handler_cleaned_up(
    tmp_path: Path, mock_daemon_rpc, capsys: pytest.CaptureFixture[str]
) -> None:
    import logging

    (tmp_path / ".kerchunk").mkdir()
    toml_path = tmp_path / "kerchunk.toml"
    toml_path.write_text("[kerchunk]\nlog_file = true\n", encoding="utf-8")

    rc = run_cli(["--root", str(tmp_path), "--config", str(toml_path), "status"])
    assert rc == 0
    capsys.readouterr()

    log_file = tmp_path / ".kerchunk" / "kerchunk.log"
    assert log_file.is_file()
    assert "Running kerchunk-cli status" in log_file.read_text(encoding="utf-8")
    # FileHandler must have been detached from the root logger in finally:.
    assert not any(isinstance(h, logging.FileHandler) for h in logging.getLogger().handlers)


def _fake_scan_rpc_with_progress(events: list[dict], errors: int = 0):
    def _dispatch(cfg, command, params=None, timeout=120.0, **kwargs):
        assert command == "scan"
        on_progress = kwargs.get("on_progress")
        assert on_progress is not None
        for event in events:
            on_progress(event)
        return {
            "status": "success",
            "result": {
                "elapsed_s": 1.25,
                "code": {
                    "total_files": 2,
                    "indexed_files": 1,
                    "skipped_files": 1,
                    "pruned_files": 0,
                    "errors": 0,
                    "chunks_indexed": 2,
                    "db_files": 2,
                    "db_chunks": 4,
                },
                "docs": {
                    "total_files": 1,
                    "indexed_files": 0 if errors else 1,
                    "skipped_files": 0,
                    "pruned_files": 0,
                    "errors": errors,
                    "chunks_indexed": 0 if errors else 1,
                    "db_files": 0 if errors else 1,
                    "db_chunks": 0 if errors else 1,
                },
            },
        }

    return _dispatch


@pytest.mark.parametrize(
    "argv_suffix",
    [
        ["-v", "scan"],
        ["scan", "-v"],
    ],
)
def test_scan_verbose_shows_per_file_messages(
    tmp_path: Path,
    argv_suffix: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    events = [
        {
            "phase": "discovered",
            "total": 3,
            "code_total": 2,
            "doc_total": 1,
            "pruned_code": 1,
            "pruned_doc": 0,
        },
        {
            "phase": "file",
            "kind": "code",
            "path": "src/app.py",
            "status": "indexed",
            "chunks": 2,
            "current": 1,
            "total": 3,
        },
        {
            "phase": "file",
            "kind": "code",
            "path": "src/util.py",
            "status": "skipped",
            "chunks": 0,
            "current": 2,
            "total": 3,
        },
        {
            "phase": "file",
            "kind": "doc",
            "path": "docs/bad.md",
            "status": "error",
            "chunks": 0,
            "error": "boom",
            "current": 3,
            "total": 3,
        },
    ]
    with patch("kerchunk.cli.send_rpc", side_effect=_fake_scan_rpc_with_progress(events, errors=1)):
        rc = run_cli(["--root", str(tmp_path), *argv_suffix])

    assert rc == 1
    out = capsys.readouterr().out
    assert "Found 3 files (2 code, 1 docs), pruned 1 stale" in out
    assert "[1/3] indexed (code) src/app.py (2 chunks)" in out
    assert "[2/3] skipped (code) src/util.py (unchanged)" in out
    assert "[3/3] error (doc) docs/bad.md: boom" in out
    assert "Scan complete in 1.25s" in out


def test_scan_non_verbose_shows_progress_indicator_without_filenames(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    events = [
        {"phase": "discovered", "total": 2, "code_total": 1, "doc_total": 1},
        {
            "phase": "file",
            "kind": "code",
            "path": "src/app.py",
            "status": "indexed",
            "chunks": 2,
            "current": 1,
            "total": 2,
        },
        {
            "phase": "file",
            "kind": "doc",
            "path": "docs/manual.md",
            "status": "indexed",
            "chunks": 1,
            "current": 2,
            "total": 2,
        },
    ]
    with patch("kerchunk.cli.send_rpc", side_effect=_fake_scan_rpc_with_progress(events)):
        rc = run_cli(["--root", str(tmp_path), "scan"])

    assert rc == 0
    out = capsys.readouterr().out
    assert "Progress:  50% (1/2)" in out
    assert "Progress: 100% (2/2)" in out
    assert "src/app.py" not in out
    assert "docs/manual.md" not in out
    assert "Scan complete in 1.25s" in out


def test_scan_progress_reporter_tty_renders_inplace_bar() -> None:
    import io
    from kerchunk.cli import _ScanProgressReporter

    class _FakeTTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    buf = _FakeTTY()
    reporter = _ScanProgressReporter(verbose=False, stream=buf, bar_width=10)
    reporter.handle({"phase": "discovered", "total": 2, "code_total": 2, "doc_total": 0})
    reporter.handle(
        {
            "phase": "file",
            "kind": "code",
            "path": "src/a.py",
            "status": "indexed",
            "chunks": 1,
            "current": 1,
            "total": 2,
        }
    )
    reporter.handle(
        {
            "phase": "file",
            "kind": "code",
            "path": "src/b.py",
            "status": "skipped",
            "chunks": 0,
            "current": 2,
            "total": 2,
        }
    )
    reporter.finish()

    rendered = buf.getvalue()
    assert "\r  [----------]   0% (0/2)" in rendered
    assert "\r  [#####-----]  50% (1/2)" in rendered
    assert "\r  [##########] 100% (2/2)" in rendered
    assert rendered.endswith("\n")
    assert "src/a.py" not in rendered


def test_scan_json_keeps_streaming_enabled_and_prints_only_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    events = [
        {"phase": "discovered", "total": 1, "code_total": 1, "doc_total": 0},
        {
            "phase": "file",
            "kind": "code",
            "path": "src/app.py",
            "status": "indexed",
            "chunks": 1,
            "current": 1,
            "total": 1,
        },
    ]
    with patch("kerchunk.cli.send_rpc", side_effect=_fake_scan_rpc_with_progress(events)):
        rc = run_cli(["--root", str(tmp_path), "--json", "scan"])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["elapsed_s"] == 1.25
