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
from pathlib import Path
import os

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

    @classmethod
    def from_env(
        cls,
        cwd: Path | None = None,
        *,
        read_only: bool = False,
        db_dir: Path | None = None,
    ) -> "Config":
        """Build a Config from environment variables and optionally prepare `.kerchunk/` storage."""
        env_root = os.getenv("KERCHUNK_ROOT_DIR", "").strip()
        root = (cwd or (Path(env_root) if env_root else Path.cwd())).resolve()
        resolved_db_dir = db_dir.resolve() if db_dir is not None else (root / ".kerchunk")
        if not read_only:
            resolved_db_dir.mkdir(parents=True, exist_ok=True)
            _ensure_git_exclude(root)

        # Shared defaults allow pointing all services at one OpenAI-compatible proxy,
        # while per-service env vars (EMBED/RERANK/CHAT) override them individually.
        # Trailing slashes are stripped so endpoint paths can be joined cleanly.
        default_url = os.getenv("KERCHUNK_BASE_URL", "http://localhost:8000/v1").rstrip("/")
        default_key = os.getenv("KERCHUNK_API_KEY", "not-needed")
        log_enabled = os.getenv("KERCHUNK_LOG_FILE", "").strip().lower() in {"1", "true", "yes", "on"}
        include_timing = os.getenv("KERCHUNK_INCLUDE_TIMING", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        raw_ignore = os.getenv("KERCHUNK_IGNORE_PATTERNS", "")
        ignore_patterns = tuple(
            p.strip()
            for line in raw_ignore.splitlines()
            for p in line.split(",")
            if p.strip()
        )

        return cls(
            root_dir=root,
            db_path=resolved_db_dir / "index.duckdb",
            doc_db_path=resolved_db_dir / "docs.duckdb",
            embed_url=(os.getenv("KERCHUNK_EMBED_URL") or default_url).rstrip("/"),
            embed_model=os.getenv("KERCHUNK_EMBED_MODEL", "qwen3-embedding:4b"),
            embed_api_key=os.getenv("KERCHUNK_EMBED_API_KEY") or default_key,
            rerank_url=(os.getenv("KERCHUNK_RERANK_URL") or default_url).rstrip("/"),
            # Leaving rerank_model or chat_model unset disables reranking / multi-hop research.
            rerank_model=os.getenv("KERCHUNK_RERANK_MODEL") or None,
            rerank_api_key=os.getenv("KERCHUNK_RERANK_API_KEY") or default_key,
            chat_url=(os.getenv("KERCHUNK_CHAT_URL") or default_url).rstrip("/"),
            chat_model=os.getenv("KERCHUNK_CHAT_MODEL") or None,
            chat_api_key=os.getenv("KERCHUNK_CHAT_API_KEY") or default_key,
            log_file=resolved_db_dir / "kerchunk.log" if log_enabled else None,
            include_timing=include_timing,
            max_chunk_chars=int(os.getenv("KERCHUNK_MAX_CHUNK_CHARS", "2400")),
            min_chunk_chars=int(os.getenv("KERCHUNK_MIN_CHUNK_CHARS", "300")),
            max_ast_depth=int(os.getenv("KERCHUNK_MAX_AST_DEPTH", "200")),
            doc_max_chunk_chars=int(os.getenv("KERCHUNK_DOC_MAX_CHUNK_CHARS", "3600")),
            doc_min_chunk_chars=int(os.getenv("KERCHUNK_DOC_MIN_CHUNK_CHARS", "300")),
            ignore_patterns=ignore_patterns,
        )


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
