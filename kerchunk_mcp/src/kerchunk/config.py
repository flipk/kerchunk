"""Runtime configuration, file classification constants, and git-exclude setup.

This module defines:
- File extension mappings used to route files to either the tree-sitter code
  chunker (`EXTENSION_TO_LANG`) or the Markdown doc chunker (`DOC_EXTENSIONS`).
- Directory names skipped during repository traversal (`IGNORED_DIRS`).
- The immutable `Config` dataclass loaded from environment variables via
  `Config.from_env()`, which also initializes the `.kerchunk/` storage directory
  and registers it in `.git/info/exclude`.
"""

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Mapping
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


# Conservative AF_UNIX sun_path byte limits (excluding trailing NUL):
# 104 bytes on macOS/BSD (103 + NUL), 108 bytes on Linux (107 + NUL).
_MAX_UNIX_SOCKET_PATH_BYTES = 103 if sys.platform == "darwin" else 107


class ConfigError(ValueError):
    """Raised when kerchunk configuration is invalid or cannot be resolved."""

# Maps lowercase file extensions to language names.
# Most languages use individual prebuilt `tree-sitter-<lang>` wheels; languages
# without a PyPI wheel (such as `proto` and `ini`) use blank-line block chunking.
# Note that `.tsx` uses its own grammar distinct from `.ts`, while `.jsx` shares `javascript`.
EXTENSION_TO_LANG: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".rs": "rust",
    ".go": "go",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".tcc": "cpp",
    ".java": "java",
    ".cs": "csharp",
    ".sh": "bash",
    ".bash": "bash",
    ".mk": "make",
    ".am": "make",
    ".proto": "proto",
    ".json": "json",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".xml": "xml",
    ".ini": "ini",
    ".cfg": "ini",
    ".conf": "ini",
    ".pl": "perl",
    ".pm": "perl",
}

# Maps lowercase exact filenames (for extensionless or special-suffix build files)
# to language names. Checked before `EXTENSION_TO_LANG`.
FILENAME_TO_LANG: dict[str, str] = {
    "makefile": "make",
    "gnumakefile": "make",
    "makefile.in": "make",
    "dockerfile": "dockerfile",
}


def detect_code_language(path: Path) -> str | None:
    """Return the code language for `path`, or `None` if it is not a supported code file."""
    lang = FILENAME_TO_LANG.get(path.name.lower())
    if lang is not None:
        return lang
    return EXTENSION_TO_LANG.get(path.suffix.lower())


# Documentation extensions indexed into the separate documentation vector store.
DOC_EXTENSIONS: frozenset[str] = frozenset({".md", ".markdown", ".txt"})

# Directory names always excluded from scanning and watching, regardless of .gitignore.
IGNORED_DIRS: frozenset[str] = frozenset({
    ".git", ".kerchunk", ".hg", ".svn", "node_modules", "__pycache__",
    ".venv", "venv", "target", "build", "dist", ".next", ".cache", "bin", "obj",
})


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


def _discover_config_path(
    explicit_path: str | Path | None,
    root: Path,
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

    candidates = [
        root / "kerchunk.toml",
        Path("kerchunk.toml"),
        Path.home() / ".config" / "kerchunk" / "kerchunk.toml",
    ]
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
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


def _parse_ignore_patterns(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, (list, tuple)):
        return tuple(str(p).strip() for p in raw if str(p).strip())
    if isinstance(raw, str):
        return tuple(
            p.strip()
            for line in raw.splitlines()
            for p in line.split(",")
            if p.strip()
        )
    raise ConfigError(f"Invalid ignore_patterns value: {raw!r}")


# Frozen so a single Config instance can be safely shared across the MCP server
# thread and background indexer worker threads without locking.
@dataclass(frozen=True)
class Config:
    root_dir: Path
    db_path: Path
    doc_db_path: Path
    embed_url: str
    embed_model: str
    embed_api_key: str
    rerank_url: str
    rerank_model: str | None
    rerank_api_key: str
    chat_url: str
    chat_model: str | None
    chat_api_key: str
    log_file: Path | None = None
    include_timing: bool = False
    max_chunk_chars: int = 2400
    min_chunk_chars: int = 300
    max_ast_depth: int = 200
    doc_max_chunk_chars: int = 3600
    doc_min_chunk_chars: int = 300
    embed_batch_size: int = 32
    ignore_patterns: tuple[str, ...] = ()
    verify_ssl: bool = True
    ca_bundle: str | None = None
    profile: str = "home"
    config_path: Path | None = None
    daemon_sock_path: Path = Path()
    daemon_pid_path: Path = Path()
    daemon_lock_path: Path = Path()

    @classmethod
    def from_env(
        cls,
        cwd: Path | None = None,
        *,
        read_only: bool = False,
        db_dir: Path | None = None,
        config_path: str | Path | None = None,
        profile: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> "Config":
        """Build a Config from env vars and kerchunk.toml, optionally preparing `.kerchunk/` storage.

        Precedence (highest to lowest):
          1. Explicit arguments (`cwd`, `db_dir`, `config_path`, `profile`)
          2. Environment variables (`KERCHUNK_*`)
          3. `kerchunk.toml` (`[kerchunk]` and `[profiles.<profile>]`)
          4. Built-in defaults
        """
        environ = os.environ if env is None else env
        env_root = environ.get("KERCHUNK_ROOT_DIR", "").strip()
        root = (cwd or (Path(env_root) if env_root else Path.cwd())).resolve()
        env_db_dir = environ.get("KERCHUNK_DB_DIR", "").strip()
        if db_dir is not None:
            resolved_db_dir = db_dir.expanduser().resolve()
        elif env_db_dir:
            resolved_db_dir = Path(env_db_dir).expanduser().resolve()
        else:
            resolved_db_dir = root / ".kerchunk"
        daemon_sock_path = _resolve_daemon_sock_path(resolved_db_dir, environ)
        if not read_only:
            resolved_db_dir.mkdir(parents=True, exist_ok=True)
            _ensure_git_exclude(root)
            daemon_sock_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)

        resolved_config_path = _discover_config_path(config_path, root, environ)
        toml_data: dict[str, Any] = _load_toml(resolved_config_path) if resolved_config_path else {}

        kerchunk_section = toml_data.get("kerchunk", {})
        if kerchunk_section and not isinstance(kerchunk_section, dict):
            raise ConfigError("'[kerchunk]' in config file must be a TOML table")

        profiles_table = toml_data.get("profiles", {})
        if profiles_table and not isinstance(profiles_table, dict):
            raise ConfigError("'[profiles]' in config file must be a TOML table")

        explicit_profile = profile or environ.get("KERCHUNK_PROFILE", "").strip() or None
        selected_profile = explicit_profile or toml_data.get("default_profile") or "home"

        profile_values: dict[str, Any] = {}
        if profiles_table:
            if selected_profile in profiles_table:
                raw_profile = profiles_table[selected_profile]
                if not isinstance(raw_profile, dict):
                    raise ConfigError(f"Profile {selected_profile!r} must be a TOML table")
                profile_values = dict(raw_profile)
            elif explicit_profile is not None or resolved_config_path is not None:
                available = ", ".join(sorted(profiles_table.keys())) or "(none)"
                raise ConfigError(
                    f"Profile {selected_profile!r} not found in {resolved_config_path}. "
                    f"Available profiles: {available}"
                )

        def _service_table(name: str) -> dict[str, Any]:
            raw = profile_values.get(name, {})
            if raw is None:
                return {}
            if not isinstance(raw, dict):
                raise ConfigError(f"'[profiles.{selected_profile}.{name}]' must be a TOML table")
            return raw

        embed_tbl = _service_table("embed")
        rerank_tbl = _service_table("rerank")
        chat_tbl = _service_table("chat")

        env_base_url = environ.get("KERCHUNK_BASE_URL", "").strip()
        env_api_key = environ.get("KERCHUNK_API_KEY", "").strip()
        profile_base_url = str(profile_values.get("base_url") or "").strip()
        profile_api_key = str(profile_values.get("api_key") or "").strip()

        def _resolve_url(env_var: str, svc_tbl: dict[str, Any]) -> str:
            raw = (
                environ.get(env_var, "").strip()
                or env_base_url
                or str(svc_tbl.get("base_url") or "").strip()
                or profile_base_url
                or "http://localhost:8000/v1"
            )
            return raw.rstrip("/")

        def _resolve_model(env_var: str, svc_tbl: dict[str, Any], default: str | None) -> str | None:
            if env_var in environ:
                val = environ[env_var].strip()
                return val or None
            if "model" in svc_tbl and svc_tbl["model"] is not None:
                val = str(svc_tbl["model"]).strip()
                return val or None
            return default

        def _resolve_key(env_var: str, svc_tbl: dict[str, Any], *, required: bool) -> str:
            raw = (
                environ.get(env_var, "").strip()
                or env_api_key
                or str(svc_tbl.get("api_key") or "").strip()
                or profile_api_key
                or "not-needed"
            )
            if not required and raw.startswith("env:"):
                # Don't fail on an unused optional service's missing env var.
                return "not-needed"
            return _resolve_api_key_indirection(raw, environ)

        embed_model = _resolve_model("KERCHUNK_EMBED_MODEL", embed_tbl, "qwen3-embedding:4b") or "qwen3-embedding:4b"
        rerank_model = _resolve_model("KERCHUNK_RERANK_MODEL", rerank_tbl, None)
        chat_model = _resolve_model("KERCHUNK_CHAT_MODEL", chat_tbl, None)

        def _pick_kerchunk(key: str, env_var: str, default: Any) -> Any:
            if env_var in environ and environ[env_var] != "":
                return environ[env_var]
            if key in kerchunk_section and kerchunk_section[key] is not None:
                return kerchunk_section[key]
            return default

        log_enabled = _parse_bool(_pick_kerchunk("log_file", "KERCHUNK_LOG_FILE", False), "log_file")
        include_timing = _parse_bool(
            _pick_kerchunk("include_timing", "KERCHUNK_INCLUDE_TIMING", False), "include_timing"
        )
        ignore_patterns = _parse_ignore_patterns(
            _pick_kerchunk("ignore_patterns", "KERCHUNK_IGNORE_PATTERNS", ())
        )

        verify_ssl_raw = (
            environ["KERCHUNK_VERIFY_SSL"]
            if environ.get("KERCHUNK_VERIFY_SSL", "") != ""
            else profile_values.get("verify_ssl", True)
        )
        verify_ssl = _parse_bool(verify_ssl_raw, "verify_ssl")

        ca_bundle_raw = (
            environ.get("KERCHUNK_CA_BUNDLE", "").strip()
            or (str(profile_values["ca_bundle"]).strip() if profile_values.get("ca_bundle") else "")
        )
        ca_bundle = str(Path(ca_bundle_raw).expanduser()) if ca_bundle_raw else None

        return cls(
            root_dir=root,
            db_path=resolved_db_dir / "index.duckdb",
            doc_db_path=resolved_db_dir / "docs.duckdb",
            embed_url=_resolve_url("KERCHUNK_EMBED_URL", embed_tbl),
            embed_model=embed_model,
            embed_api_key=_resolve_key("KERCHUNK_EMBED_API_KEY", embed_tbl, required=True),
            rerank_url=_resolve_url("KERCHUNK_RERANK_URL", rerank_tbl),
            rerank_model=rerank_model,
            rerank_api_key=_resolve_key("KERCHUNK_RERANK_API_KEY", rerank_tbl, required=bool(rerank_model)),
            chat_url=_resolve_url("KERCHUNK_CHAT_URL", chat_tbl),
            chat_model=chat_model,
            chat_api_key=_resolve_key("KERCHUNK_CHAT_API_KEY", chat_tbl, required=bool(chat_model)),
            log_file=resolved_db_dir / "kerchunk.log" if log_enabled else None,
            include_timing=include_timing,
            max_chunk_chars=_parse_int(
                _pick_kerchunk("max_chunk_chars", "KERCHUNK_MAX_CHUNK_CHARS", 2400), "max_chunk_chars"
            ),
            min_chunk_chars=_parse_int(
                _pick_kerchunk("min_chunk_chars", "KERCHUNK_MIN_CHUNK_CHARS", 300), "min_chunk_chars", minimum=0
            ),
            max_ast_depth=_parse_int(
                _pick_kerchunk("max_ast_depth", "KERCHUNK_MAX_AST_DEPTH", 200), "max_ast_depth"
            ),
            doc_max_chunk_chars=_parse_int(
                _pick_kerchunk("doc_max_chunk_chars", "KERCHUNK_DOC_MAX_CHUNK_CHARS", 3600), "doc_max_chunk_chars"
            ),
            doc_min_chunk_chars=_parse_int(
                _pick_kerchunk("doc_min_chunk_chars", "KERCHUNK_DOC_MIN_CHUNK_CHARS", 300),
                "doc_min_chunk_chars",
                minimum=0,
            ),
            embed_batch_size=_parse_int(
                _pick_kerchunk("embed_batch_size", "KERCHUNK_EMBED_BATCH_SIZE", 32), "embed_batch_size"
            ),
            ignore_patterns=ignore_patterns,
            verify_ssl=verify_ssl,
            ca_bundle=ca_bundle,
            profile=selected_profile,
            config_path=resolved_config_path,
            daemon_sock_path=daemon_sock_path,
            daemon_pid_path=resolved_db_dir / "daemon.pid",
            daemon_lock_path=resolved_db_dir / "daemon.lock",
        )


def _resolve_daemon_sock_path(resolved_db_dir: Path, environ: Mapping[str, str]) -> Path:
    """Resolve a short, deterministic Unix domain socket path for `resolved_db_dir`.

    Uses `KERCHUNK_SOCKET_PATH` if explicitly set. Otherwise hashes `resolved_db_dir`
    into `$XDG_RUNTIME_DIR/kerchunk/<hash>.sock` (or `/tmp/kerchunk-<uid>/<hash>.sock`)
    so deeply nested repositories never exceed the OS `AF_UNIX` path length limit.
    """
    explicit = environ.get("KERCHUNK_SOCKET_PATH", "").strip()
    if explicit:
        sock_path = Path(explicit).expanduser().resolve()
        encoded_len = len(str(sock_path).encode("utf-8"))
        if encoded_len > _MAX_UNIX_SOCKET_PATH_BYTES:
            raise ConfigError(
                f"KERCHUNK_SOCKET_PATH exceeds the OS AF_UNIX path length limit "
                f"({encoded_len} > {_MAX_UNIX_SOCKET_PATH_BYTES} bytes): {sock_path}"
            )
        return sock_path

    digest = hashlib.sha256(str(resolved_db_dir).encode("utf-8")).hexdigest()[:16]
    sock_name = f"{digest}.sock"

    xdg_runtime = environ.get("XDG_RUNTIME_DIR", "").strip()
    if xdg_runtime:
        xdg_base = Path(xdg_runtime).expanduser()
        if xdg_base.is_dir():
            candidate = (xdg_base / "kerchunk" / sock_name).resolve()
            if len(str(candidate).encode("utf-8")) <= _MAX_UNIX_SOCKET_PATH_BYTES:
                return candidate

    uid = os.getuid() if hasattr(os, "getuid") else 0
    tmp_root = Path("/tmp") if Path("/tmp").is_dir() else Path(tempfile.gettempdir())
    candidate = (tmp_root / f"kerchunk-{uid}" / sock_name).resolve()
    encoded_len = len(str(candidate).encode("utf-8"))
    if encoded_len > _MAX_UNIX_SOCKET_PATH_BYTES:
        raise ConfigError(
            f"Resolved daemon socket path exceeds the OS AF_UNIX path length limit "
            f"({encoded_len} > {_MAX_UNIX_SOCKET_PATH_BYTES} bytes): {candidate}"
        )
    return candidate


def _ensure_git_exclude(root: Path) -> None:
    """Add `.kerchunk/` to `.git/info/exclude` if `root` is a git repository.

    Using `.git/info/exclude` instead of `.gitignore` keeps local index files
    invisible to `git status` without modifying the repository's tracked files.
    """
    git_dir = root / ".git"
    if not git_dir.is_dir():
        return
    exclude_file = git_dir / "info" / "exclude"
    exclude_file.parent.mkdir(parents=True, exist_ok=True)
    existing = exclude_file.read_text(encoding="utf-8") if exclude_file.exists() else ""
    if ".kerchunk/" not in existing.splitlines():
        # Insert a leading newline only if the file is non-empty and lacks a trailing one.
        prefix = "" if (not existing or existing.endswith("\n")) else "\n"
        exclude_file.write_text(f"{existing}{prefix}.kerchunk/\n", encoding="utf-8")
