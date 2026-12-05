
# USER question

i have written a "local" type mcp for use with opencode. but i'm not
sure i understand how opencode deals with local mcp processes, as in,
when does it fork the child process, and when does that child process
finally exit? i have often closed opencode and checked my processes
and found the mcp still running (making testing changes to the mcp's
code more challenging). i also wonder if its possible that opencode
can 'disconnect' from the child without the process actually exiting--
it was my understanding the interaction is over stdio in "local" mode,
but that would imply there was some other process managing IPC between
the still-running mcp and the opencode process, is that right? can you
explain how opencode manages child mcp processes?

# AGENT response

OpenCode manages local MCP servers using the standard MCP
`StdioClientTransport` over `stdin` and `stdout`. Because of how
OpenCode separates its user interface from its core execution
engine—and how standard OS pipes behave when a parent dies—your MCP
server can easily outlive the window you closed.

### 1. Architecture: Who Owns the MCP Process?

Your intuition about another process managing IPC is spot
on. Depending on how you run OpenCode, the TUI or Desktop window you
close is often just a **client** talking to a background
**server/sidecar**:

* **Shared Background Service / Desktop Sidecar:** By default in newer
    versions of OpenCode (and in OpenCode Desktop), the UI connects to
    a shared background server (`opencode serve` or a Desktop sidecar
    process). That background server—not your terminal tab or UI
    window—owns the active sessions, permissions, and the
    `StdioClientTransport` pipes to your MCP child process. Closing a
    terminal tab or UI window disconnects the frontend client, while
    the background daemon stays alive so other sessions or windows can
    reuse the warm MCP connections.
* **Standalone TUI / `opencode run`:** Even when you run a standalone
    CLI session that spawns its own local worker, OpenCode creates a
    `StdioClientTransport` (which forks your configured `command`
    array and attaches `stdin`/`stdout`/`stderr` pipes) when
    initializing the workspace's MCP clients.

---

### 2. When It Forks and When It Exits

* **When it forks:** OpenCode spawns all enabled `"type": "local"`
    servers defined in your `opencode.json` / `opencode.jsonc` during
    instance/workspace startup (before any tool is ever called) so it
    can complete the MCP `initialize` handshake and fetch the
    tool/resource catalog.
* **When it *should* exit:** When the owning OpenCode server instance
    shuts down cleanly (or when you explicitly toggle/disconnect the
    MCP via `/mcps` in the UI), OpenCode closes the
    `StdioClientTransport`. Closing the transport closes the child's
    `stdin` pipe (sending `EOF`) and sends `SIGTERM`.
* **Why it stays running (Orphaned Processes):** There are three
    common reasons your MCP process lingers after you close OpenCode:
   1. **The background server is still running:** If a shared
      `opencode` background server or Desktop sidecar didn't terminate
      when you closed the window, it is still actively holding the
      `stdin`/`stdout` pipes open.
   2. **Unclean exit / `SIGKILL` / Terminal close:** If the parent
      OpenCode process crashes, gets `SIGKILL`, or exits without
      running its instance disposal hooks, the kernel reparents your
      MCP process to `PID 1` (`init`/`launchd`).
   3. **Your MCP ignores `stdin` EOF:** When the parent dies
      unexpectedly, the OS closes the write-end of the `stdin` pipe,
      which delivers an `EOF` (0-byte read) to your MCP's `stdin`. If
      your MCP server is blocked waiting on an async loop, background
      thread, or HTTP socket and doesn't exit when `stdin` hits `EOF`
      (or doesn't handle `SIGTERM`), it will sit idle in the
      background forever.

*(Note: if your MCP spawns sub-processes of its own—like `uv`, `npx`,
 or a shell wrapper—OpenCode may terminate the wrapper while
 leaving your actual script running.)*

---

### 3. Can OpenCode "Disconnect" Without Killing the Child?

**Yes, in two ways:**

1. **Frontend-to-Daemon Disconnect:** Closing your terminal or UI
   disconnects the client from OpenCode's background daemon, leaving
   the daemon's `stdio` connection to your MCP completely intact.
2. **Client-Side Timeout / Transport Drop:** Inside OpenCode's MCP
   manager, if a tool call hits a timeout or the client marks the
   transport as failed/disconnected, OpenCode may drop its internal
   client reference without successfully reaping the OS
   process. Additionally, if you use a wrapper command (like `bash -c
   ...` or `npx`), closing the transport kills the immediate child PID
   while the grandchild stays alive with its `stdout` writing into a
   broken pipe (`SIGPIPE` / `EPIPE`) the next time it tries to
   respond.

---

### Practical Tips for Local MCP Development

* **Exit on `stdin` EOF in your MCP code:** Make sure your MCP server
    explicitly exits (`sys.exit(0)` / `process.exit(0)`) as soon as
    `stdin` closes (`EOF`), rather than relying solely on
    `SIGTERM`. In standard `stdio` MCP SDKs (Python `mcp.server.stdio`
    or TypeScript `StdioServerTransport`), the main event loop
    normally exits on `stdin` close—unless you started non-daemon
    background threads or subprocesses that keep the runtime alive.
* **Use `/mcps` to reload during testing:** Instead of restarting
    OpenCode every time you edit your MCP code, run `/mcps` inside
    OpenCode to disconnect and reconnect the server (or check `ps aux
    | grep opencode` to see if a shared background server is holding
    onto old instances).
* **Avoid wrapper commands in `opencode.json`:** Point `"command"`
    directly at your interpreter/binary (e.g.,
    `["/path/to/venv/bin/python", "server.py"]`) rather than wrapping
    it in `bash -c` or `uv run` if you notice grandchildren surviving
    restarts.

# USER prompt

when i `pip install -e kerchunk_mcp` in my development directory, it
adds a `venv/bin/kerchunk` executable, which is a hashbang
`#!.../venv/bin/python3` script that imports the module and invokes
`main`.  does this have the granchild survival problem?  also in 'ps'
output i see `opencode-pty daemon` as well as `opencode serve`, so
that supports what you said above.

my `kerchunk` mcp service is supposed to create a `.kerchunk`
directory at the top level of the product and a `kerchunk.log` in that
directory as one of the very first things it does at startup. but
sometimes i've noticed that when starting opencode, i get an mcp
startup error but no significant log entries telling me what went
wrong. there's no directory and no log file but the opencode logs also
don't say much.  give me some ideas of things i could look at to debug
that further.

# AGENT response

### 1. Does the `venv/bin/kerchunk` Shebang Script Cause a Grandchild Survival Problem?

**No**—on Linux/macOS, a standard pip console-script entrypoint
(`#!/.../venv/bin/python3`) does **not** create an extra
parent-child process hop.

* **How the kernel executes it:** When OpenCode spawns
    `venv/bin/kerchunk`, the OS kernel's `execve()` syscall reads the
    `#!` line and invokes `.../venv/bin/python3` directly as the
    **same PID**, passing `venv/bin/kerchunk` as `argv[1]`. There is
    no intermediate shell process (`sh`/`bash`) wrapping Python.
* **The Windows caveat:** On Windows, pip generates a tiny
    `kerchunk.exe` launcher binary that *does* spawn `python.exe` as a
    child process (using a Windows Job Object to tie them together),
    whereas on POSIX systems (`ps` showing `opencode-pty daemon` /
    `opencode serve` confirms you're on Unix-like),
    `venv/bin/kerchunk` **is** the `python3` process itself.
* **Why your process still lingered:** Seeing `opencode serve` in `ps`
    confirms the real culprit—the background OpenCode server was still
    alive and holding the pipes open, or Python had background threads
    keeping the interpreter alive after `stdin` hit `EOF`.

---

### 2. Why Startup Fails Before `.kerchunk/kerchunk.log` Is Created

If OpenCode reports an MCP startup error before your directory and log
file are even created, your Python process is crashing (or failing to
launch) **before** your logging setup code executes.

Here are the most likely causes and how to catch them:

#### A. Import-Time Crashes Before `main()` Runs

In a pip entrypoint, Python executes every top-level `import` in your
module **before** calling `main()`.

* If an imported dependency fails (`ImportError`, `SyntaxError`,
  missing environment variable at module scope, or Pydantic/FastMCP
  decorator validation error at import time), Python writes a
  traceback to **`stderr`** and exits immediately with code `1`—before
  the first line of `main()` ever runs.
* **Quick check:** Run `/path/to/venv/bin/kerchunk` directly in your
    terminal and immediately press `Ctrl+D` (`EOF`). If it prints a
    traceback to `stderr` instead of silently waiting on `stdin` and
    exiting `0`, you have an import-time failure.

#### B. Working Directory (`cwd`) Mismatch When Creating `.kerchunk`

You mentioned creating `.kerchunk` "at the top level of the product."

* If your code uses a relative path like `Path(".kerchunk")` or
  `os.makedirs(".kerchunk")`, it creates that directory inside
  whatever `cwd` OpenCode passed to the child process.
* Depending on whether you launched OpenCode from a subdirectory, a
  parent folder, or via Desktop/daemon, `cwd` might not be your repo
  root—or it might be a directory where the daemon lacks write
  permissions (`PermissionError`), causing an unhandled exception
  before `kerchunk.log` is opened.
* **Fix:** Anchor the path explicitly using
    `Path(__file__).resolve().parents[...]` (or an explicit env var in
    `opencode.json`), rather than relying on `os.getcwd()`.

#### C. Protocol Pollution on `stdout` During Startup

In `stdio` MCP transport, `stdout` is strictly reserved for
newline-delimited JSON-RPC messages.

* If any library imported during startup—or any `print()`
  statement—writes a single line of plain text or warning to `stdout`
  before the MCP handshake completes, OpenCode's JSON-RPC parser
  immediately fails the handshake and reports an MCP startup error,
  often without surfacing the offending line in its high-level error
  toast.
* **Check:** When you run `/path/to/venv/bin/kerchunk` in a terminal,
    `stdout` must remain **100% blank** until you feed it a JSON-RPC
    `initialize` message.

#### D. Capture `stderr` in `opencode.json` with a Diagnostic Wrapper

Because OpenCode sometimes truncates or swallows early child `stderr`
output when a handshake aborts, temporarily wrap your command in
`opencode.json` to tee `stderr` straight to `/tmp`:

```json
{
  "mcp": {
    "kerchunk": {
      "type": "local",
      "command": [
        "/bin/sh",
        "-c",
        "exec /full/path/to/venv/bin/kerchunk 2>>/tmp/kerchunk-boot.err"
      ]
    }
  }
}

```

*(Using `exec` replaces `/bin/sh` with Python so you keep single-PID
 behavior while still redirecting file descriptor 2 before Python even
 starts.)*

#### E. Check OpenCode's Raw Internal Logs

OpenCode's UI notification only shows a summary, while the background
`opencode serve` process writes fuller JSON/structured logs to disk:

* Check `~/.local/share/opencode/log/` (Linux) or
  `~/Library/Application Support/opencode/log/` (macOS) and tail the
  latest `.log` file while toggling the MCP with `/mcps` inside
  OpenCode.
* Also note that because `opencode serve` stays running across
  sessions, after you fix an editable install or startup bug, run
  `/mcps` in OpenCode (or restart `opencode serve`) so you aren't
  looking at stale state from the background daemon.

# USER prompt

for coding the MCP, give me a checklist of things that should be done
to ensure my MCP starts and cleans up cleanly.

# AGENT response

# Python stdio MCP Startup & Cleanup Checklist

## Startup & Stdout Protection

- [ ] **Redirect `sys.stdout` to `sys.stderr` before importing
  third-party libraries:** Save the real stdout file descriptor first
  (e.g. `os.dup(1)`) for the MCP transport, then point `sys.stdout` to
  `sys.stderr` so stray prints or library banners never corrupt JSON-RPC.
- [ ] **Configure Python warnings and logging to target `stderr` or a
  file only:** Ensure `warnings.simplefilter` and any `StreamHandler`
  explicitly use `sys.stderr`, never default `stdout`.
- [ ] **Defer heavy or side-effecting imports until inside `main()`
  after logging is active:** Keep top-level module imports minimal so
  startup errors are caught by your `try/except` logger instead of
  dying silently before `main()`.

## Path & Logging Setup

- [ ] **Anchor log/data directories to an explicit path or env var
  rather than `os.getcwd()`:** Resolve relative to `__file__` or an
  environment variable set in `opencode.json` so `cwd` differences
  never cause `PermissionError` or misplaced files.
- [ ] **Initialize file logging and top-level exception hooks as the
  first step in `main()`:** Wrap `main()` in `try/except
  BaseException` and set `sys.excepthook` to flush tracebacks to
  `kerchunk.log` before exiting.

## Shutdown & Orphan Prevention

- [ ] **Exit immediately when `stdin` hits `EOF`:** Verify the stdio
  server loop exits cleanly on 0-byte `stdin` reads and calls
  `os._exit(0)` or `sys.exit(0)` once cleanup finishes.
- [ ] **Handle `SIGTERM` and `SIGINT` cleanly:** Cancel the main async
  task or set a shutdown event on `SIGTERM`/`SIGINT` so `finally`
  blocks run instead of leaving the process hung.
- [ ] **Mark all background threads as `daemon=True`:** Any non-daemon
  thread keeps the Python interpreter alive even after `main()`
  returns and `stdin` closes.
- [ ] **Track and terminate any child subprocesses on exit:** If the
  MCP spawns worker subprocesses, put them in a process group or
  terminate/kill them in a `finally` / `atexit` block.
- [ ] **Smoke-test standalone with empty `stdin` (`kerchunk <
  /dev/null`):** Confirm `stdout` produces 0 bytes,
  `.kerchunk/kerchunk.log` is created, and the process exits with code
  0 immediately.

