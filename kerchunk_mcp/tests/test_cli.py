from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from kerchunk.chunker import CodeChunk
from kerchunk.cli import run_cli
from kerchunk.db import DocVectorStore, VectorStore
from kerchunk.doc_chunker import DocChunk


class _FakeClient:
    """Minimal InferenceClient stub for deterministic CLI tests."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]

    def rerank(self, query: str, documents: list[str], top_n: int = 8) -> list[tuple[int, float]]:
        return [(i, 0.9 - 0.05 * i) for i in range(min(len(documents), top_n))]

    def chat(self, messages: list[dict[str, str]], **kwargs) -> str:
        user_msg = messages[-1]["content"]
        if "sub-queries" in user_msg.lower() or "json" in user_msg.lower():
            return '{"queries": ["sample query"], "sufficient": true}'
        return "Synthesized answer with citation src/app.py:1-5."

    def close(self) -> None:
        pass


@pytest.fixture()
def populated_repo(tmp_path: Path) -> Path:
    db_dir = tmp_path / ".kerchunk"
    db_dir.mkdir()

    code_store = VectorStore(db_dir / "index.duckdb")
    try:
        chunk = CodeChunk(
            file_path="src/app.py",
            language="python",
            symbol_path="greet",
            start_line=1,
            end_line=3,
            content="def greet(name: str) -> str:\n    return f'hello {name}'",
            embed_text="def greet(name: str) -> str:\n    return f'hello {name}'",
        )
        code_store.replace_file_chunks("src/app.py", "sha_app", [chunk], [[1.0, 0.0, 0.0]])
    finally:
        code_store.close()

    doc_store = DocVectorStore(db_dir / "docs.duckdb")
    try:
        dchunk = DocChunk(
            file_path="docs/manual.md",
            section_path="Registers > CTRL_REG",
            start_line=10,
            end_line=15,
            has_table=True,
            content="| Bit | Name |\n| 0 | ENABLE |",
            embed_text="| Bit | Name |\n| 0 | ENABLE |",
        )
        doc_store.replace_file_chunks("docs/manual.md", "sha_doc", [dchunk], [[1.0, 0.0, 0.0]])
    finally:
        doc_store.close()

    return tmp_path


def test_status_text_and_json(populated_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = run_cli(["--root", str(populated_repo), "status"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "1 files, 1 chunks" in out

    rc = run_cli(["--root", str(populated_repo), "--json", "status"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["indexed_files"] == 1
    assert data["total_chunks"] == 1
    assert data["doc_files"] == 1
    assert data["doc_chunks"] == 1


def test_search_code_text_and_json(
    populated_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with patch("kerchunk.cli.InferenceClient", _FakeClient):
        rc = run_cli(["--root", str(populated_repo), "search-code", "greet"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "src/app.py:1-3" in out
    assert "def greet" in out

    with patch("kerchunk.cli.InferenceClient", _FakeClient):
        rc = run_cli(["--root", str(populated_repo), "--json", "search-code", "greet"])
    assert rc == 0
    hits = json.loads(capsys.readouterr().out)
    assert len(hits) == 1
    assert hits[0]["file_path"] == "src/app.py"


def test_search_docs_text_and_json(
    populated_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with patch("kerchunk.cli.InferenceClient", _FakeClient):
        rc = run_cli(["--root", str(populated_repo), "search-docs", "CTRL_REG"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "docs/manual.md:10-15" in out
    assert "Registers > CTRL_REG" in out

    with patch("kerchunk.cli.InferenceClient", _FakeClient):
        rc = run_cli(["--root", str(populated_repo), "--json", "search-docs", "CTRL_REG"])
    assert rc == 0
    hits = json.loads(capsys.readouterr().out)
    assert len(hits) == 1
    assert hits[0]["has_table"] is True


def test_research_requires_chat_model(
    populated_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("KERCHUNK_CHAT_MODEL", "")
    rc = run_cli(["--root", str(populated_repo), "code-research", "how does greet work?"])
    assert rc == 2
    assert "KERCHUNK_CHAT_MODEL" in capsys.readouterr().err


def test_code_and_doc_research(
    populated_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("KERCHUNK_CHAT_MODEL", "test-chat-model")
    with patch("kerchunk.cli.InferenceClient", _FakeClient):
        rc_code = run_cli(
            ["--root", str(populated_repo), "code-research", "how does greet work?", "--max-hops", "1"]
        )
        out_code = capsys.readouterr().out
        rc_doc = run_cli(
            ["--root", str(populated_repo), "doc-research", "what is CTRL_REG?", "--max-hops", "1"]
        )
        out_doc = capsys.readouterr().out

    assert rc_code == 0
    assert "Synthesized answer" in out_code
    assert rc_doc == 0
    assert "Synthesized answer" in out_doc


def test_missing_database_does_not_mutate_repo(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = run_cli(["--root", str(tmp_path), "search-code", "anything"])
    assert rc == 1
    assert "not found" in capsys.readouterr().err.lower()
    assert not (tmp_path / ".kerchunk").exists()


def test_lock_conflict_exits_cleanly(
    populated_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = populated_repo / ".kerchunk" / "index.duckdb"
    # Hold a read-write DuckDB lock in a child process to simulate a running MCP server.
    locker = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import duckdb, sys, time; "
                "conn = duckdb.connect(sys.argv[1]); "
                "print('LOCKED', flush=True); "
                "time.sleep(30)"
            ),
            str(db_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert locker.stdout is not None
        ready = locker.stdout.readline().strip()
        assert ready == "LOCKED"

        with patch("kerchunk.cli.InferenceClient", _FakeClient):
            rc = run_cli(["--root", str(populated_repo), "search-code", "greet"])
        err = capsys.readouterr().err
        assert rc == 1
        assert "lock" in err.lower()
        assert "mcp server" in err.lower()
    finally:
        locker.terminate()
        try:
            locker.wait(timeout=5)
        except subprocess.TimeoutExpired:
            locker.kill()


def test_scan_populates_databases_and_reports_progress(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "src" / "app.py").write_text(
        "def greet(name: str) -> str:\n    return f'hello {name}'\n",
        encoding="utf-8",
    )
    (tmp_path / "docs" / "guide.md").write_text(
        "# Guide\n\n## Setup\n\nRun kerchunk-cli scan to index the repository.\n",
        encoding="utf-8",
    )

    with patch("kerchunk.cli.InferenceClient", _FakeClient):
        rc = run_cli(["--root", str(tmp_path), "scan"])

    assert rc == 0
    out = capsys.readouterr().out
    assert f"Scanning {tmp_path.resolve()} ..." in out
    assert "Discovered 1 code files and 1 doc files (pruned 0 stale)" in out
    assert "[1/2] ( 50%) [code] indexed src/app.py" in out
    assert "[2/2] (100%) [doc ] indexed docs/guide.md" in out
    assert "Scan complete in " in out
    assert (tmp_path / ".kerchunk" / "index.duckdb").exists()
    assert (tmp_path / ".kerchunk" / "docs.duckdb").exists()

    # Re-running scan should skip unchanged files.
    with patch("kerchunk.cli.InferenceClient", _FakeClient):
        rc_again = run_cli(["--root", str(tmp_path), "index"])

    assert rc_again == 0
    out_again = capsys.readouterr().out
    assert "[1/2] ( 50%) [code] skipped src/app.py (unchanged)" in out_again
    assert "[2/2] (100%) [doc ] skipped docs/guide.md (unchanged)" in out_again

    # Deleting a file should prune it on the next scan.
    (tmp_path / "docs" / "guide.md").unlink()
    with patch("kerchunk.cli.InferenceClient", _FakeClient):
        rc_prune = run_cli(["--root", str(tmp_path), "--json", "scan"])

    assert rc_prune == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["code"]["total_files"] == 1
    assert payload["code"]["skipped_files"] == 1
    assert payload["docs"]["total_files"] == 0
    assert payload["docs"]["pruned_files"] == 1
    assert payload["docs"]["db_files"] == 0


def test_toml_log_file_enabled_writes_log_without_stderr_noise(
    populated_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    toml_path = populated_repo / "kerchunk.toml"
    toml_path.write_text("[kerchunk]\nlog_file = true\n", encoding="utf-8")

    rc = run_cli(["--root", str(populated_repo), "--config", str(toml_path), "status"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "INFO" not in captured.err

    log_file = populated_repo / ".kerchunk" / "kerchunk.log"
    assert log_file.is_file()
    log_text = log_file.read_text(encoding="utf-8")
    assert "Running kerchunk-cli status" in log_text


def test_toml_log_file_disabled_does_not_create_log(
    populated_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    toml_path = populated_repo / "kerchunk.toml"
    toml_path.write_text("[kerchunk]\nlog_file = false\n", encoding="utf-8")

    rc = run_cli(["--root", str(populated_repo), "--config", str(toml_path), "status"])
    assert rc == 0
    capsys.readouterr()
    assert not (populated_repo / ".kerchunk" / "kerchunk.log").exists()


def test_toml_log_file_does_not_create_db_dir_on_readonly_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    toml_path = tmp_path / "kerchunk.toml"
    toml_path.write_text("[kerchunk]\nlog_file = true\n", encoding="utf-8")

    rc = run_cli(["--root", str(tmp_path), "--config", str(toml_path), "status"])
    assert rc == 1
    capsys.readouterr()
    assert not (tmp_path / ".kerchunk").exists()
