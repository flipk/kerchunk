"""Configuration resolution for pdf2md and png2md.

Precedence (highest to lowest):
  1. CLI flags
  2. Environment variables (PDF2MD_* / KERCHUNK_*)
  3. Selected profile in kerchunk.toml ([profiles.<name>.vlm] with [profiles.<name>] fallback)
  4. Built-in defaults
"""

from __future__ import annotations

import os
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


class ConfigError(ValueError):
    """Raised when configuration is invalid or cannot be resolved."""


VALID_API_FORMATS = ("openai", "ollama", "gemini")

DEFAULTS: dict[str, Any] = {
    "profile": "home",
    "api_format": "openai",
    "base_url": "http://localhost:11434/v1",
    "model": "qwen3.8:27b",
    "api_key": "ollama",
    "workers": 1,
    "timeout_sec": 240.0,
    "max_retries": 4,
    "max_tokens": 8192,
    "temperature": 0.2,
    "frequency_penalty": 0.0,
    "presence_penalty": 0.2,
    "repeat_penalty": None,
    "repeat_last_n": None,
    "repetition_penalty": None,
    "thinking": False,
    "two_stage": True,
    "max_image_dim": 1600,
    "unload_after_ollama": True,
    "verify_ssl": True,
    "ca_bundle": None,
}

DEFAULT_CONFIG_LOCATIONS = (
    Path("kerchunk.toml"),
    Path.home() / ".config" / "kerchunk" / "kerchunk.toml",
)


@dataclass(frozen=True, slots=True)
class VLMConfig:
    """Resolved runtime configuration for the Vision LLM client."""

    profile: str
    base_url: str
    model: str
    api_key: str
    workers: int
    timeout_sec: float
    max_image_dim: int
    unload_after_ollama: bool
    verify_ssl: bool
    api_format: str = "openai"
    max_retries: int = 4
    max_tokens: int = 8192
    temperature: float = 0.2
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.2
    repeat_penalty: float | None = None
    repeat_last_n: int | None = None
    repetition_penalty: float | None = None
    thinking: bool = False
    two_stage: bool = True
    ca_bundle: str | None = None
    config_path: Path | None = None


def _parse_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    raise ConfigError(f"Invalid boolean value for {name}: {value!r}")


def _parse_int(value: Any, name: str, *, minimum: int = 1) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid integer value for {name}: {value!r}") from exc
    if parsed < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {parsed}")
    return parsed


def _parse_float(value: Any, name: str, *, minimum: float = 1.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid numeric value for {name}: {value!r}") from exc
    if parsed < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {parsed}")
    return parsed


def _discover_config_path(
    explicit_path: str | Path | None,
    env: Mapping[str, str],
) -> Path | None:
    if explicit_path is not None:
        path = Path(explicit_path).expanduser()
        if not path.is_file():
            raise ConfigError(f"Config file not found: {path}")
        return path.resolve()

    env_path = env.get("KERCHUNK_CONFIG", "").strip()
    if env_path:
        path = Path(env_path).expanduser()
        if not path.is_file():
            raise ConfigError(f"Config file from KERCHUNK_CONFIG not found: {path}")
        return path.resolve()

    for candidate in DEFAULT_CONFIG_LOCATIONS:
        resolved = candidate.expanduser().resolve()
        if resolved.is_file():
            return resolved
    return None


def _load_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Failed to read config file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Config file {path} must contain a TOML table")
    return data


def _resolve_api_key_indirection(raw_key: str, env: Mapping[str, str]) -> str:
    if raw_key.startswith("env:"):
        var_name = raw_key[4:].strip()
        if not var_name:
            raise ConfigError("Invalid api_key indirection 'env:' without variable name")
        resolved = env.get(var_name)
        if not resolved:
            raise ConfigError(
                f"Environment variable {var_name!r} referenced by api_key={raw_key!r} is not set"
            )
        return resolved
    return raw_key


def load_config(
    *,
    config_path: str | Path | None = None,
    profile: str | None = None,
    cli_overrides: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> VLMConfig:
    """Resolve configuration from CLI overrides, environment variables, TOML profile, and defaults."""
    environ = os.environ if env is None else env
    cli = dict(cli_overrides or {})

    resolved_config_path = _discover_config_path(config_path, environ)
    toml_data: dict[str, Any] = _load_toml(resolved_config_path) if resolved_config_path else {}

    profiles_table = toml_data.get("profiles", {})
    if profiles_table and not isinstance(profiles_table, dict):
        raise ConfigError("'profiles' in config file must be a TOML table")

    explicit_profile = (
        profile
        or environ.get("PDF2MD_PROFILE", "").strip()
        or environ.get("KERCHUNK_PROFILE", "").strip()
        or None
    )
    selected_profile = explicit_profile or toml_data.get("default_profile") or DEFAULTS["profile"]

    profile_values: dict[str, Any] = {}
    vlm_values: dict[str, Any] = {}
    if profiles_table:
        if selected_profile in profiles_table:
            raw_profile = profiles_table[selected_profile]
            if not isinstance(raw_profile, dict):
                raise ConfigError(f"Profile {selected_profile!r} must be a TOML table")
            profile_values = dict(raw_profile)
            raw_vlm = profile_values.get("vlm", {})
            if raw_vlm is not None:
                if not isinstance(raw_vlm, dict):
                    raise ConfigError(f"'[profiles.{selected_profile}.vlm]' must be a TOML table")
                vlm_values = dict(raw_vlm)
        elif explicit_profile is not None or resolved_config_path is not None:
            available = ", ".join(sorted(profiles_table.keys())) or "(none)"
            raise ConfigError(
                f"Profile {selected_profile!r} not found in {resolved_config_path}. "
                f"Available profiles: {available}"
            )

    def pick(key: str, env_var: str | None = None) -> Any:
        if key in cli and cli[key] is not None:
            return cli[key]
        if env_var and env_var in environ and environ[env_var] != "":
            return environ[env_var]
        if key in vlm_values and vlm_values[key] is not None:
            return vlm_values[key]
        if key in profile_values and profile_values[key] is not None:
            return profile_values[key]
        return DEFAULTS[key]

    api_format = str(pick("api_format", "PDF2MD_API_FORMAT")).strip().lower()
    if api_format not in VALID_API_FORMATS:
        raise ConfigError(
            f"Invalid api_format {api_format!r}; must be one of: {', '.join(VALID_API_FORMATS)}"
        )

    base_url = str(pick("base_url", "PDF2MD_BASE_URL")).strip().rstrip("/")
    if not base_url:
        raise ConfigError("base_url must not be empty")

    model = str(pick("model", "PDF2MD_MODEL")).strip()
    if not model:
        raise ConfigError("model must not be empty")

    raw_api_key = str(pick("api_key", "PDF2MD_API_KEY"))
    api_key = _resolve_api_key_indirection(raw_api_key, environ)

    workers = _parse_int(pick("workers", "PDF2MD_WORKERS"), "workers", minimum=1)
    timeout_sec = _parse_float(pick("timeout_sec", "PDF2MD_TIMEOUT_SEC"), "timeout_sec", minimum=1.0)
    max_retries = _parse_int(pick("max_retries", "PDF2MD_MAX_RETRIES"), "max_retries", minimum=0)
    max_tokens = _parse_int(pick("max_tokens", "PDF2MD_MAX_TOKENS"), "max_tokens", minimum=1)
    temperature = _parse_float(pick("temperature", "PDF2MD_TEMPERATURE"), "temperature", minimum=0.0)
    frequency_penalty = _parse_float(
        pick("frequency_penalty", "PDF2MD_FREQUENCY_PENALTY"), "frequency_penalty", minimum=-2.0
    )
    presence_penalty = _parse_float(
        pick("presence_penalty", "PDF2MD_PRESENCE_PENALTY"), "presence_penalty", minimum=-2.0
    )
    repeat_penalty_raw = pick("repeat_penalty", "PDF2MD_REPEAT_PENALTY")
    repeat_penalty = (
        _parse_float(repeat_penalty_raw, "repeat_penalty", minimum=0.0)
        if repeat_penalty_raw is not None and repeat_penalty_raw != ""
        else None
    )
    repeat_last_n_raw = pick("repeat_last_n", "PDF2MD_REPEAT_LAST_N")
    repeat_last_n = (
        _parse_int(repeat_last_n_raw, "repeat_last_n", minimum=-1)
        if repeat_last_n_raw is not None and repeat_last_n_raw != ""
        else None
    )
    repetition_penalty_raw = pick("repetition_penalty", "PDF2MD_REPETITION_PENALTY")
    repetition_penalty = (
        _parse_float(repetition_penalty_raw, "repetition_penalty", minimum=0.0)
        if repetition_penalty_raw is not None and repetition_penalty_raw != ""
        else None
    )
    thinking = _parse_bool(pick("thinking", "PDF2MD_THINKING"), "thinking")
    two_stage = _parse_bool(pick("two_stage", "PDF2MD_TWO_STAGE"), "two_stage")
    max_image_dim = _parse_int(
        pick("max_image_dim", "PDF2MD_MAX_IMAGE_DIM"), "max_image_dim", minimum=64
    )
    unload_after_ollama = _parse_bool(
        pick("unload_after_ollama", "PDF2MD_UNLOAD_AFTER_OLLAMA"), "unload_after_ollama"
    )
    verify_ssl = _parse_bool(pick("verify_ssl", "PDF2MD_VERIFY_SSL"), "verify_ssl")

    ca_bundle_raw = pick("ca_bundle", "PDF2MD_CA_BUNDLE")
    ca_bundle = str(Path(ca_bundle_raw).expanduser()) if ca_bundle_raw else None

    return VLMConfig(
        profile=selected_profile,
        api_format=api_format,
        base_url=base_url,
        model=model,
        api_key=api_key,
        workers=workers,
        timeout_sec=timeout_sec,
        max_retries=max_retries,
        max_tokens=max_tokens,
        temperature=temperature,
        frequency_penalty=frequency_penalty,
        presence_penalty=presence_penalty,
        repeat_penalty=repeat_penalty,
        repeat_last_n=repeat_last_n,
        repetition_penalty=repetition_penalty,
        thinking=thinking,
        two_stage=two_stage,
        max_image_dim=max_image_dim,
        unload_after_ollama=unload_after_ollama,
        verify_ssl=verify_ssl,
        ca_bundle=ca_bundle,
        config_path=resolved_config_path,
    )
