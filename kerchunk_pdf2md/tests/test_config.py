"""Tests for pdf2md.config with unified kerchunk.toml."""

from __future__ import annotations

from pathlib import Path

import pytest

from pdf2md.config import ConfigError, load_config

SAMPLE_TOML = """
default_profile = "home"

[profiles.home]
verify_ssl = true

[profiles.home.vlm]
base_url = "http://localhost:11434/v1"
model = "qwen3-vl:8b"
api_key = "ollama"
workers = 1
timeout_sec = 240
max_image_dim = 1600
unload_after_ollama = true

[profiles.work]
base_url = "https://llm.internal.corp/v1"
api_key = "env:WORK_LLM_API_KEY"
verify_ssl = true
ca_bundle = "/etc/ssl/certs/corp-root-ca.pem"

[profiles.work.vlm]
model = "nemotron-3-550B"
workers = 1
timeout_sec = 180
max_retries = 2
max_image_dim = 2048
unload_after_ollama = false
"""


def test_defaults_without_config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = load_config(env={})
    assert cfg.profile == "home"
    assert cfg.base_url == "http://localhost:11434/v1"
    assert cfg.model == "qwen3.8:27b"
    assert cfg.api_key == "ollama"
    assert cfg.workers == 1
    assert cfg.max_retries == 4
    assert cfg.unload_after_ollama is True
    assert cfg.config_path is None


def test_toml_profile_selection_and_inheritance(tmp_path: Path) -> None:
    cfg_file = tmp_path / "kerchunk.toml"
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
    assert cfg.workers == 1
    assert cfg.max_retries == 2
    assert cfg.unload_after_ollama is False
    assert cfg.ca_bundle == "/etc/ssl/certs/corp-root-ca.pem"


def test_kerchunk_env_vars_for_config_and_profile(tmp_path: Path) -> None:
    cfg_file = tmp_path / "custom.toml"
    cfg_file.write_text(SAMPLE_TOML, encoding="utf-8")

    cfg = load_config(
        env={
            "KERCHUNK_CONFIG": str(cfg_file),
            "KERCHUNK_PROFILE": "work",
            "WORK_LLM_API_KEY": "secret-work-token",
        },
    )
    assert cfg.profile == "work"
    assert cfg.config_path == cfg_file.resolve()
    assert cfg.model == "nemotron-3-550B"


def test_missing_env_indirection_raises(tmp_path: Path) -> None:
    cfg_file = tmp_path / "kerchunk.toml"
    cfg_file.write_text(SAMPLE_TOML, encoding="utf-8")

    with pytest.raises(ConfigError, match="WORK_LLM_API_KEY"):
        load_config(config_path=cfg_file, profile="work", env={})


def test_precedence_cli_over_env_over_toml(tmp_path: Path) -> None:
    cfg_file = tmp_path / "kerchunk.toml"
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
    cfg_file = tmp_path / "kerchunk.toml"
    cfg_file.write_text(SAMPLE_TOML, encoding="utf-8")

    with pytest.raises(ConfigError, match="Available profiles: home, work"):
        load_config(config_path=cfg_file, profile="staging", env={})


def test_max_retries_env_and_validation(tmp_path: Path) -> None:
    cfg_file = tmp_path / "kerchunk.toml"
    cfg_file.write_text(SAMPLE_TOML, encoding="utf-8")

    cfg = load_config(config_path=cfg_file, env={"PDF2MD_MAX_RETRIES": "0"})
    assert cfg.max_retries == 0

    with pytest.raises(ConfigError, match="max_retries must be >= 0"):
        load_config(config_path=cfg_file, env={"PDF2MD_MAX_RETRIES": "-1"})


def test_penalty_settings_from_toml_and_env(tmp_path: Path) -> None:
    cfg_file = tmp_path / "kerchunk.toml"
    cfg_file.write_text(
        """
default_profile = "home"

[profiles.home.vlm]
base_url = "http://localhost:11434/v1"
model = "qwen3-vl:8b"
frequency_penalty = 0.4
presence_penalty = 0.2
repeat_penalty = 1.15
repeat_last_n = 512

[profiles.work.vlm]
base_url = "https://llm.internal/v1"
model = "nemotron-3-550B"
frequency_penalty = 0.4
repetition_penalty = 1.12
""",
        encoding="utf-8",
    )

    home = load_config(config_path=cfg_file, profile="home", env={})
    assert home.frequency_penalty == 0.4
    assert home.presence_penalty == 0.2
    assert home.repeat_penalty == 1.15
    assert home.repeat_last_n == 512
    assert home.repetition_penalty is None

    work = load_config(config_path=cfg_file, profile="work", env={})
    assert work.frequency_penalty == 0.4
    assert work.repeat_penalty is None
    assert work.repeat_last_n is None
    assert work.repetition_penalty == 1.12

    env_override = load_config(
        config_path=cfg_file,
        profile="home",
        env={
            "PDF2MD_FREQUENCY_PENALTY": "0.6",
            "PDF2MD_REPEAT_LAST_N": "-1",
            "PDF2MD_REPETITION_PENALTY": "1.1",
        },
    )
    assert env_override.frequency_penalty == 0.6
    assert env_override.repeat_last_n == -1
    assert env_override.repetition_penalty == 1.1

    with pytest.raises(ConfigError, match="repeat_last_n must be >= -1"):
        load_config(config_path=cfg_file, profile="home", env={"PDF2MD_REPEAT_LAST_N": "-2"})


def test_api_format_from_toml_env_and_validation(tmp_path: Path) -> None:
    cfg_file = tmp_path / "kerchunk.toml"
    cfg_file.write_text(
        """
default_profile = "home"

[profiles.home.vlm]
api_format = "ollama"
base_url = "http://localhost:11434/v1"
model = "qwen3-vl:8b"

[profiles.work.vlm]
api_format = "openai"
base_url = "https://llm.internal/v1"
model = "nemotron-3-550B"
""",
        encoding="utf-8",
    )

    home = load_config(config_path=cfg_file, profile="home", env={})
    assert home.api_format == "ollama"

    work = load_config(config_path=cfg_file, profile="work", env={})
    assert work.api_format == "openai"

    env_override = load_config(
        config_path=cfg_file,
        profile="home",
        env={"PDF2MD_API_FORMAT": "openai"},
    )
    assert env_override.api_format == "openai"

    gemini_override = load_config(
        config_path=cfg_file,
        profile="home",
        env={"PDF2MD_API_FORMAT": "gemini"},
    )
    assert gemini_override.api_format == "gemini"

    with pytest.raises(ConfigError, match="Invalid api_format"):
        load_config(config_path=cfg_file, profile="home", env={"PDF2MD_API_FORMAT": "anthropic"})


def test_thinking_flag_from_toml_env_and_validation(tmp_path: Path) -> None:
    cfg_file = tmp_path / "kerchunk.toml"
    cfg_file.write_text(
        """
default_profile = "home"

[profiles.home.vlm]
api_format = "ollama"
base_url = "http://localhost:11434/v1"
model = "qwen3-vl:8b"
thinking = true

[profiles.work.vlm]
api_format = "openai"
base_url = "https://llm.internal/v1"
model = "nemotron-3-550B"
thinking = false
""",
        encoding="utf-8",
    )

    home = load_config(config_path=cfg_file, profile="home", env={})
    assert home.thinking is True

    work = load_config(config_path=cfg_file, profile="work", env={})
    assert work.thinking is False

    env_override = load_config(
        config_path=cfg_file,
        profile="work",
        env={"PDF2MD_THINKING": "true"},
    )
    assert env_override.thinking is True

    with pytest.raises(ConfigError, match="Invalid boolean value for thinking"):
        load_config(config_path=cfg_file, profile="home", env={"PDF2MD_THINKING": "maybe"})


def test_two_stage_flag_from_toml_env_and_validation(tmp_path: Path) -> None:
    cfg_file = tmp_path / "kerchunk.toml"
    cfg_file.write_text(
        """
default_profile = "home"

[profiles.home.vlm]
api_format = "gemini"
base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
model = "gemini-4-carbon"
two_stage = false

[profiles.work.vlm]
api_format = "openai"
base_url = "https://llm.internal/v1"
model = "nemotron3_omni_VL_nvfp4"
""",
        encoding="utf-8",
    )

    home = load_config(config_path=cfg_file, profile="home", env={})
    assert home.two_stage is False

    work = load_config(config_path=cfg_file, profile="work", env={})
    assert work.two_stage is True

    env_override = load_config(
        config_path=cfg_file,
        profile="home",
        env={"PDF2MD_TWO_STAGE": "true"},
    )
    assert env_override.two_stage is True

    with pytest.raises(ConfigError, match="Invalid boolean value for two_stage"):
        load_config(config_path=cfg_file, profile="home", env={"PDF2MD_TWO_STAGE": "sometimes"})
