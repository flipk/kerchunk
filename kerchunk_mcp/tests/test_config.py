"""Tests for kerchunk.config unified kerchunk.toml loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from kerchunk.config import Config, ConfigError

SAMPLE_TOML = """
default_profile = "home"

[kerchunk]
log_file = true
include_timing = true
max_chunk_chars = 2000
min_chunk_chars = 250
max_ast_depth = 150
doc_max_chunk_chars = 3000
doc_min_chunk_chars = 200
embed_batch_size = 16
ignore_patterns = ["*.gen.py", "vendor/"]

[profiles.home]
verify_ssl = true

[profiles.home.embed]
base_url = "http://localhost:11434/v1"
model = "qwen3-embedding:0.6b"
api_key = "not-needed"

[profiles.home.rerank]
base_url = "http://127.0.0.1:8012/v1"
model = "qwen3-reranker-4b"
api_key = "not-needed"

[profiles.home.chat]
base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
model = "gemini-3.5-flash"
api_key = "env:GEMINI_API_KEY"

[profiles.work]
base_url = "https://llm.internal.corp/v1"
api_key = "env:WORK_LLM_API_KEY"
verify_ssl = true
ca_bundle = "/etc/ssl/certs/corp-root-ca.pem"

[profiles.work.embed]
model = "qwen3-embedding:4b"

[profiles.work.rerank]
model = "qwen3-reranker-4b"

[profiles.work.chat]
model = "nemotron-3-550B"
"""


def test_loads_home_profile_from_root_kerchunk_toml(tmp_path: Path) -> None:
    (tmp_path / "kerchunk.toml").write_text(SAMPLE_TOML, encoding="utf-8")

    cfg = Config.from_env(
        cwd=tmp_path,
        read_only=True,
        env={"GEMINI_API_KEY": "gem-secret"},
    )
    assert cfg.profile == "home"
    assert cfg.config_path == (tmp_path / "kerchunk.toml").resolve()
    assert cfg.embed_url == "http://localhost:11434/v1"
    assert cfg.embed_model == "qwen3-embedding:0.6b"
    assert cfg.rerank_url == "http://127.0.0.1:8012/v1"
    assert cfg.rerank_model == "qwen3-reranker-4b"
    assert cfg.chat_url == "https://generativelanguage.googleapis.com/v1beta/openai"
    assert cfg.chat_model == "gemini-3.5-flash"
    assert cfg.chat_api_key == "gem-secret"
    assert cfg.log_file == tmp_path / ".kerchunk" / "kerchunk.log"
    assert cfg.include_timing is True
    assert cfg.max_chunk_chars == 2000
    assert cfg.min_chunk_chars == 250
    assert cfg.max_ast_depth == 150
    assert cfg.doc_max_chunk_chars == 3000
    assert cfg.doc_min_chunk_chars == 200
    assert cfg.embed_batch_size == 16
    assert cfg.ignore_patterns == ("*.gen.py", "vendor/")
    assert cfg.verify_ssl is True
    assert cfg.ca_bundle is None


def test_loads_work_profile_with_shared_defaults(tmp_path: Path) -> None:
    cfg_file = tmp_path / "kerchunk.toml"
    cfg_file.write_text(SAMPLE_TOML, encoding="utf-8")

    cfg = Config.from_env(
        cwd=tmp_path,
        read_only=True,
        config_path=cfg_file,
        profile="work",
        env={"WORK_LLM_API_KEY": "work-secret"},
    )
    assert cfg.profile == "work"
    assert cfg.embed_url == "https://llm.internal.corp/v1"
    assert cfg.embed_model == "qwen3-embedding:4b"
    assert cfg.embed_api_key == "work-secret"
    assert cfg.rerank_url == "https://llm.internal.corp/v1"
    assert cfg.rerank_model == "qwen3-reranker-4b"
    assert cfg.rerank_api_key == "work-secret"
    assert cfg.chat_url == "https://llm.internal.corp/v1"
    assert cfg.chat_model == "nemotron-3-550B"
    assert cfg.chat_api_key == "work-secret"
    assert cfg.ca_bundle == "/etc/ssl/certs/corp-root-ca.pem"


def test_env_overrides_toml(tmp_path: Path) -> None:
    (tmp_path / "kerchunk.toml").write_text(SAMPLE_TOML, encoding="utf-8")

    cfg = Config.from_env(
        cwd=tmp_path,
        read_only=True,
        env={
            "KERCHUNK_PROFILE": "home",
            "KERCHUNK_EMBED_MODEL": "override-embed",
            "KERCHUNK_CHAT_API_KEY": "override-key",
            "KERCHUNK_INCLUDE_TIMING": "false",
        },
    )
    assert cfg.embed_model == "override-embed"
    assert cfg.chat_api_key == "override-key"
    assert cfg.include_timing is False


def test_missing_env_indirection_raises(tmp_path: Path) -> None:
    cfg_file = tmp_path / "kerchunk.toml"
    cfg_file.write_text(SAMPLE_TOML, encoding="utf-8")

    with pytest.raises(ConfigError, match="WORK_LLM_API_KEY"):
        Config.from_env(cwd=tmp_path, read_only=True, config_path=cfg_file, profile="work", env={})


def test_unknown_profile_raises(tmp_path: Path) -> None:
    cfg_file = tmp_path / "kerchunk.toml"
    cfg_file.write_text(SAMPLE_TOML, encoding="utf-8")

    with pytest.raises(ConfigError, match="Available profiles: home, work"):
        Config.from_env(cwd=tmp_path, read_only=True, config_path=cfg_file, profile="staging", env={})


def test_daemon_socket_uses_xdg_runtime_dir_and_handles_deep_repo_paths(tmp_path: Path) -> None:
    import tempfile

    deep_repo = tmp_path / ("nested_directory_segment_" * 5) / "repo"
    deep_repo.mkdir(parents=True)
    cfg_file = deep_repo / "kerchunk.toml"
    cfg_file.write_text("", encoding="utf-8")

    # Use a short directory under /tmp so XDG_RUNTIME_DIR/kerchunk/<hash>.sock fits in AF_UNIX limit.
    with tempfile.TemporaryDirectory(prefix="kc-xdg-", dir="/tmp") as xdg_str:
        xdg_dir = Path(xdg_str)
        cfg = Config.from_env(
            cwd=deep_repo,
            read_only=True,
            config_path=cfg_file,
            env={"XDG_RUNTIME_DIR": str(xdg_dir)},
        )
        assert cfg.daemon_sock_path.parent == (xdg_dir / "kerchunk").resolve()
        assert cfg.daemon_sock_path.suffix == ".sock"
        assert len(str(cfg.daemon_sock_path).encode("utf-8")) <= 107
        assert cfg.daemon_pid_path == deep_repo.resolve() / ".kerchunk" / "daemon.pid"
        assert cfg.daemon_lock_path == deep_repo.resolve() / ".kerchunk" / "daemon.lock"
        # Read-only mode must not create .kerchunk/ or the socket directory.
        assert not (deep_repo / ".kerchunk").exists()
        assert not (xdg_dir / "kerchunk").exists()

        # Deterministic across repeated calls for the same db_dir.
        cfg2 = Config.from_env(
            cwd=deep_repo,
            read_only=True,
            config_path=cfg_file,
            env={"XDG_RUNTIME_DIR": str(xdg_dir)},
        )
        assert cfg2.daemon_sock_path == cfg.daemon_sock_path


def test_daemon_socket_falls_back_to_tmp_when_xdg_unset_or_too_long(tmp_path: Path) -> None:
    cfg_file = tmp_path / "kerchunk.toml"
    cfg_file.write_text("", encoding="utf-8")

    cfg_unset = Config.from_env(cwd=tmp_path, read_only=True, config_path=cfg_file, env={})
    assert cfg_unset.daemon_sock_path.parent.name.startswith("kerchunk-")
    assert len(str(cfg_unset.daemon_sock_path).encode("utf-8")) <= 107

    long_xdg = tmp_path / ("x" * 100)
    long_xdg.mkdir()
    cfg_long = Config.from_env(
        cwd=tmp_path,
        read_only=True,
        config_path=cfg_file,
        env={"XDG_RUNTIME_DIR": str(long_xdg)},
    )
    assert cfg_long.daemon_sock_path.parent != (long_xdg / "kerchunk").resolve()
    assert len(str(cfg_long.daemon_sock_path).encode("utf-8")) <= 107


def test_explicit_socket_path_override_and_length_validation(tmp_path: Path) -> None:
    cfg_file = tmp_path / "kerchunk.toml"
    cfg_file.write_text("", encoding="utf-8")

    custom_sock = Path("/tmp/kerchunk-test-custom.sock")
    cfg = Config.from_env(
        cwd=tmp_path,
        read_only=True,
        config_path=cfg_file,
        env={"KERCHUNK_SOCKET_PATH": str(custom_sock)},
    )
    assert cfg.daemon_sock_path == custom_sock.resolve()

    too_long_sock = tmp_path / ("a" * 120) / "daemon.sock"
    with pytest.raises(ConfigError, match="AF_UNIX path length limit"):
        Config.from_env(
            cwd=tmp_path,
            read_only=True,
            config_path=cfg_file,
            env={"KERCHUNK_SOCKET_PATH": str(too_long_sock)},
        )


def test_db_dir_env_and_explicit_precedence(tmp_path: Path) -> None:
    cfg_file = tmp_path / "kerchunk.toml"
    cfg_file.write_text("", encoding="utf-8")

    env_db = tmp_path / "from_env"
    arg_db = tmp_path / "from_arg"

    cfg_env = Config.from_env(
        cwd=tmp_path,
        read_only=True,
        config_path=cfg_file,
        env={"KERCHUNK_DB_DIR": str(env_db)},
    )
    assert cfg_env.db_path == env_db.resolve() / "index.duckdb"
    assert cfg_env.doc_db_path == env_db.resolve() / "docs.duckdb"
    assert cfg_env.daemon_pid_path == env_db.resolve() / "daemon.pid"
    assert cfg_env.daemon_lock_path == env_db.resolve() / "daemon.lock"

    cfg_arg = Config.from_env(
        cwd=tmp_path,
        read_only=True,
        db_dir=arg_db,
        config_path=cfg_file,
        env={"KERCHUNK_DB_DIR": str(env_db)},
    )
    assert cfg_arg.db_path == arg_db.resolve() / "index.duckdb"
    assert cfg_arg.daemon_lock_path == arg_db.resolve() / "daemon.lock"
    assert cfg_arg.daemon_sock_path != cfg_env.daemon_sock_path
