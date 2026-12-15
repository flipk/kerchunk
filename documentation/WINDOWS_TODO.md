# Windows Support TODO

This document tracks the code changes, packaging/documentation updates, and design decisions needed to officially support running Kerchunk (`kerchunk_mcp` and `kerchunk_pdf2md`) on Python for Windows (3.11+).

---

## 1. Code Changes Needed

### Path & Query Normalization
- **Normalize `path_prefix` separators in DuckDB queries** (`kerchunk_mcp/src/kerchunk/db.py:166-168`, `341-343`):
  - Indexed `file_path` values are stored with POSIX forward slashes (`.as_posix()`).
  - Normalize incoming `path_prefix` values (`path_prefix.replace("\\", "/")`) before `starts_with(file_path, ?)` so Windows-style prefixes (e.g. `src\kerchunk`) match stored paths.

### File Locking & Atomic Writes
- **Retry/handle `PermissionError` on atomic cache replacement** (`kerchunk_pdf2md/src/pdf2md/cache.py:89-93`):
  - On Windows, `os.replace(tmp_name, target)` can raise `PermissionError` if antivirus or another process briefly holds a handle on `target`. Add a short bounded retry with backoff (or handle gracefully).
- **Graceful error message for DuckDB lock contention** (`kerchunk_mcp/src/kerchunk/db.py:47`, `232`):
  - Windows enforces mandatory file locks. Catch DuckDB lock errors on startup and emit a clear message explaining that another `kerchunk` instance already has `.kerchunk/*.duckdb` open.

### Line Endings (CRLF)
- **Preserve or normalize line endings in `.git/info/exclude`** (`kerchunk_mcp/src/kerchunk/config.py:177-181`):
  - Avoid mixing LF and CRLF when appending `.kerchunk/` to an existing CRLF `.git/info/exclude`.
- **Normalize CRLF in Markdown chunking** (`kerchunk_mcp/src/kerchunk/doc_chunker.py:78-99`):
  - Decide whether to normalize `\r\n` to `\n` before prepending LF breadcrumb headers so chunks don't contain mixed line endings.

### IPC, Unix Domain Sockets & Daemon Locking
- **Unix domain sockets and `fcntl.flock` are POSIX-specific** (`kerchunk_mcp/src/kerchunk/config.py`, `daemon.py`, `ipc_client.py`):
  - The background daemon binds a Unix domain socket (`$XDG_RUNTIME_DIR/kerchunk/<hash>.sock` or `/tmp/kerchunk-<uid>/<hash>.sock`, overridable via `KERCHUNK_SOCKET_PATH`) with `0o600` permissions and enforces single-instance exclusion via `fcntl.flock` on `.kerchunk/daemon.lock`.
  - Standard Python on Windows lacks `socketserver.ThreadingUnixStreamServer` and `fcntl.flock`.
  - To support Windows in the future, add a platform abstraction for:
    1. Daemon IPC transport: Windows named pipes (`\\.\pipe\kerchunk-<hash>`) or a loopback TCP socket (`127.0.0.1` with a port + auth token file in `.kerchunk/`).
    2. Single-instance locking: `msvcrt.locking` or a named Windows mutex (`CreateMutexW`) in place of `fcntl.flock`.

### Tests
- **Make `ca_bundle` path assertion OS-agnostic** (`kerchunk_pdf2md/tests/test_config.py:61`):
  - `Path("/etc/ssl/certs/corp-root-ca.pem").expanduser()` resolves to `\etc\ssl\certs\corp-root-ca.pem` on Windows. Compare against `str(Path("/etc/ssl/certs/corp-root-ca.pem"))` or use a `tmp_path`-based path.
- **Adapt `test_sigterm_clean_shutdown` for Windows** (`kerchunk_mcp/tests/test_server_lifecycle.py`):
  - `proc.send_signal(signal.SIGTERM)` terminates the process abruptly on Windows (`TerminateProcess`). Skip the `SIGTERM` test on `sys.platform == "win32"` (or test `stdin.close()` EOF / `CTRL_BREAK_EVENT` instead).

---

## 2. Packaging, Docs & Sample Configs

- **`INSTALL.md`**:
  - Add Windows (PowerShell) equivalents for both Stage 1 (online wheel download) and Stage 2 (offline install using `py -m venv venv` and `.\venv\Scripts\pip.exe`).
  - Document enforcing `--only-binary=:all:` during Stage 1 on Windows so an sdist (`.tar.gz`) does not silently slip into `wheels/` and fail on an airgapped machine without MSVC Build Tools.
- **`sample_opencode_json.txt`**:
  - Document the Windows executable path (`"./venv/Scripts/kerchunk.exe"` instead of `"./venv/bin/kerchunk"`), and note the `opencode_mcp_process_management.md:154-156` caveat: pip's `kerchunk.exe` launcher spawns `python.exe` as a child process (via a Windows Job Object), so if OpenCode ever leaves orphaned `python.exe` processes on Windows, invoke `["./venv/Scripts/python.exe", "-m", "kerchunk.server"]` directly instead.
  - Document how to handle `SSL_CERT_FILE` on Windows (since `/etc/ssl/certs/ca-certificates.crt` does not exist on Windows).
- **`docs/command.sh`**:
  - Provide a PowerShell equivalent (e.g. `docs/command.ps1`) or document the Windows invocation (`..\venv\Scripts\pdf2md.exe`).

---

## 3. Decisions to Make

1. **Corporate TLS / CA Certificate Strategy on Windows**
   - *Option A*: Require Windows users to export their corporate root CA to a `.pem` file and set `SSL_CERT_FILE` / `ca_bundle`.
   - *Option B*: Add `truststore` to `requirements.txt` (and `pyproject.toml`) and call `truststore.inject_into_ssl()` (or pass a `truststore.SSLContext` to `httpx.Client`) so Python automatically trusts the Windows OS certificate store without manual `.pem` exports.

2. **Supported Python Versions & Prebuilt Wheel Policy**
   - Decide which Python minor versions (e.g., 3.11, 3.12, 3.13) are officially supported on Windows.
   - Verify that every `tree-sitter-*` grammar in `requirements.txt` publishes prebuilt `win_amd64` wheels for the chosen Python version(s), or decide whether to pin/drop grammars that lack Windows wheels.

3. **Case-Insensitive Path Matching in `path_prefix`**
   - Windows filesystems are case-insensitive, while DuckDB `starts_with(file_path, ?)` is case-sensitive.
   - Decide whether `path_prefix` filtering should remain case-sensitive (matching stored repo paths) or become case-insensitive on Windows.

4. **Windows CI / Testing**
   - Decide whether to add a Windows test runner (e.g., GitHub Actions `windows-latest`) to run `pytest` for both `kerchunk_mcp` and `kerchunk_pdf2md` and verify `--only-binary=:all:` wheel availability.
