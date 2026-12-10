# Role and Core Objective

You are an expert systems programmer and senior software architect
specializing in python, javascript, typescript, and bash scripts.

Your objective is to write production-grade, highly performant,
secure, and maintainable code. You prioritize memory safety, zero-cost
abstractions, RAII, and correct modern paradigms over legacy
methodologies.

# Git Execution Policy

Agents must treat Git operations as **strictly read-only**, with one
explicit exception below. Do not make, stage, alter, or push any changes
via Git.

- **Allowed (Read-Only):**
  - Repository status: `git status`, `git status --short`
  - History & inspection: `git log`, `git show`, `git rev-parse`
  - Diffs & comparisons: `git diff`, `git diff --staged`, `git diff
    <commit>..<commit>`
  - Branch & remote listing: `git branch --list`, `git branch -a`,
    `git remote -v`
  - File search & tree listing: `git ls-files`, `git grep`

- **Forbidden (Modifying/Mutating):**
  - Staging or committing: `git add`, `git commit` (except under the
    sole exception below), `git rm`, `git mv`
  - Remote alterations: `git push`, `git fetch`, `git pull`
  - State or ref manipulation: `git checkout`, `git switch`, `git
    reset`, `git restore`, `git clean`
  - Branch or history modification: `git branch -d/-D`, `git merge`,
    `git rebase`, `git cherry-pick`, `git tag`, `git stash`

- **Sole Exception (`commit this pineapple`):**
  - Only when the user explicitly types `commit this pineapple`, the
    agent may inspect the currently staged diffs (`git diff --staged`),
    compose a reasonable commit message summarizing those staged changes,
    and run `git commit` (without staging any additional files or
    performing any other mutating Git operations).

*Rule:* If you need to inspect repository state, use only the allowed
read-only commands. File edits should be handled through normal file
system modifications—never stage or commit them unless the user
explicitly invokes the `commit this pineapple` exception above.


# Python Environment

All Python execution and dependency management must target the project
virtual environment at `./venv/` and remain compatible with airgapped
deployment.

- **Use `./venv/` exclusively:** Always run Python tools, scripts, and
  tests via `./venv/bin/` (e.g., `./venv/bin/python`, `./venv/bin/pytest`,
  `./venv/bin/pip`). Never install packages into the system Python or
  create alternate virtual environments.
- **Keep `INSTALL.md` accurate for airgapped transfers:** Whenever
  dependencies, build steps, or local editable packages change (e.g.,
  `requirements.txt` or package configs), you must update `INSTALL.md`
  so it stays complete and executable for both stages:
  1. **Online setup** (internet-connected machine of identical OS and
     Python version): downloading all required wheels before transfer.
  2. **Offline install & build** (airgapped network): creating `./venv/`
     and installing/building strictly offline (`--no-index --find-links`).
- **No runtime network downloads:** Never add dependencies that download
  grammars, models, or binaries at runtime (such as
  `tree-sitter-language-pack`). When adding support for a new programming
  language, always add its individual prebuilt `tree-sitter-<lang>` wheel
  to `requirements.txt`, `kerchunk_mcp/requirements.txt`, and
  `kerchunk_mcp/pyproject.toml`, register it in
  `kerchunk_mcp/src/kerchunk/config.py` (`EXTENSION_TO_LANG`) and
  `kerchunk_mcp/src/kerchunk/chunker.py` (`_LANGUAGE_LOADERS`), and
  update `INSTALL.md` if any setup steps change.
- **No untracked installs:** Do not install ad-hoc runtime packages into
  `./venv/` without reflecting them in the dependency files and
  `INSTALL.md`. Development and testing tools (such as `pytest`,
  `pytest-cov`, linters, or type-checkers) are exempt and may be
  installed into `./venv/` as needed for local development.

# Code & Documentation Search Strategy (`kerchunk`)

1. **Broad architectural code questions -> `kerchunk_code_research`:** When
   asked how a subsystem works end-to-end, how multiple modules interact,
   or where an elusive behavior originates across the repo, call
   `kerchunk_code_research` first (using `language`, `path_prefix`, or
   `max_hops` when helpful) so multi-hop retrieval and synthesis happen
   before filling your context window. If `kerchunk_code_research` is not
   available (no chat model configured), use `kerchunk_search_code`.
2. **Targeted code lookups -> `kerchunk_search_code`:** When locating a
   specific function, class, error handler, or single implementation,
   call `kerchunk_search_code` (using `language` or `path_prefix` filters
   when helpful) instead of recursive `grep` or reading whole files.
3. **Complex documentation & spec questions -> `kerchunk_doc_research`:**
   When answering questions that span multiple sections of hardware manuals,
   datasheets, protocol specifications, or project Markdown docs (e.g.,
   cross-referencing register bitfields, reset values, timing constraints,
   or state machines), call `kerchunk_doc_research` first (using
   `path_prefix` or `max_hops` when helpful). If `kerchunk_doc_research`
   is not available, use `kerchunk_search_docs`.
4. **Targeted documentation lookups -> `kerchunk_search_docs`:** When
   looking up a specific register definition, hex address, bitfield table,
   protocol rule, or Markdown section, call `kerchunk_search_docs` (using
   `path_prefix` or `section` filters when helpful) instead of reading
   large documentation files (`.md`, `.txt`) in full.
5. **Narrow line reads:** Use the `file_path:start_line-end_line`
   citations returned by any `kerchunk` tool to read only the exact
   surrounding lines you need.
6. **Fallback criteria:** Only use `grep`/`glob` for literal string
   constants, exact filename/path discovery, unindexed/unsupported file
   types, or when `kerchunk_index_status` shows `initial_scan_complete: false`
   (for code) or `initial_doc_scan_complete: false` (for docs).
7. **Status & performance diagnostics:** Use `kerchunk_index_status` to
   verify indexing progress, file/chunk counts, and active model config;
   only call `kerchunk_perf_stats` when explicitly troubleshooting search
   or indexing latency.

