"""Tests for pdf2md.config."""

from __future__ import annotations

from pathlib import Path

import pytest

from pdf2md.config import ConfigError, load_config

SAMPLE_TOML = """
default_profile = "home"

[profiles.home]
base_url = "http://localhost:11434/v1"
model = "qwen3.8:27b"
api_key = "ollama"
workers = 1
timeout_sec = 240
max_image_dim = 1600
unload_after_ollama = true
verify_ssl = true

[profiles.work]
base_url = "https://llm.internal.corp/v1"
model = "nemotron-3-550B"
api_key = "env:WORK_LLM_API_KEY"
workers = 8
timeout_sec = 180
max_image_dim = 2048
unload_after_ollama = false
verify_ssl = true
ca_bundle = "/etc/ssl/certs/corp-root-ca.pem"
"""


def test_defaults_without_config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = load_config(env={})
    assert cfg.profile == "home"
    assert cfg.base_url == "http://localhost:11434/v1"
    assert cfg.model == "qwen3.8:27b"
    assert cfg.api_key == "ollama"
    assert cfg.workers == 1
    assert cfg.unload_after_ollama is True
    assert cfg.config_path is None


def test_toml_profile_selection_and_env_indirection(tmp_path: Path) -> None:
    cfg_file = tmp_path / "pdf2md.toml"
    cfg_file.write_text(SAMPLE_TOML, encoding="utf-8")

    cfg = load_config(
        config_path=cfg_file,
        profile="work",
        env={"WORK_LLM_API_KEY": "secret-work-token"},
    )
    assert cfg.profile == "work"
    assert cfg.base_url == "https://llm.internal.corp/v1"
    assert cfg.model == "nemotron-3-550B"
    assert cfg.api_key == "secret-work-token"
    assert cfg.workers == 8
    assert cfg.unload_after_ollama is False
    assert cfg.ca_bundle == "/etc/ssl/certs/corp-root-ca.pem"


def test_missing_env_indirection_raises(tmp_path: Path) -> None:
    cfg_file = tmp_path / "pdf2md.toml"
    cfg_file.write_text(SAMPLE_TOML, encoding="utf-8")

    with pytest.raises(ConfigError, match="WORK_LLM_API_KEY"):
        load_config(config_path=cfg_file, profile="work", env={})


def test_precedence_cli_over_env_over_toml(tmp_path: Path) -> None:
    cfg_file = tmp_path / "pdf2md.toml"
    cfg_file.write_text(SAMPLE_TOML, encoding="utf-8")

    env = {
        "PDF2MD_PROFILE": "home",
        "PDF2MD_BASE_URL": "http://env-host:11434/v1/",
        "PDF2MD_MODEL": "env-model",
        "PDF2MD_WORKERS": "4",
        "PDF2MD_API_KEY": "env-key",
    }
    cli = {
        "model": "cli-model",
        "workers": 2,
    }
    cfg = load_config(config_path=cfg_file, cli_overrides=cli, env=env)
    assert cfg.base_url == "http://env-host:11434/v1"
    assert cfg.model == "cli-model"
    assert cfg.workers == 2
    assert cfg.api_key == "env-key"


def test_unknown_profile_raises(tmp_path: Path) -> None:
    cfg_file = tmp_path / "pdf2md.toml"
    cfg_file.write_text(SAMPLE_TOML, encoding="utf-8")

    with pytest.raises(ConfigError, match="Available profiles: home, work"):
        load_config(config_path=cfg_file, profile="staging", env={})
