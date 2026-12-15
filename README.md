# kerchunk

**kerchunk** is a local, airgap-friendly toolkit for giving AI coding agents (such as [OpenCode](https://opencode.ai/)) fast, high-precision semantic search and multi-hop research over both **source code** and **technical documentation**.

This repository combines two complementary tools:

| Component | Directory | Role |
| --- | --- | --- |
| **`kerchunk` MCP Server** | `kerchunk_mcp/` | AST- and Markdown-aware semantic code and documentation search [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) server backed by Tree-sitter, `markdown-it-py`, and DuckDB. |
| **`pdf2md` Converter** | `kerchunk_pdf2md/` | Airgap-friendly hybrid CPU + Vision LLM converter that turns large technical PDFs (hardware reference manuals, datasheets, specs) into clean, self-contained Markdown optimized for `kerchunk`'s structure-aware chunker. |

### How They Work Together

```text
Technical PDFs (datasheets, reference manuals, specs)
   │
   ▼  kerchunk_pdf2md (pdf2md)
Clean, chunker-native UTF-8 Markdown (normalized headings, top-level GFM tables, verbatim register maps)
   │
   ▼  kerchunk_mcp (kerchunk)
Local DuckDB vector + lexical index (source code AST chunks + Markdown section chunks)
   │
   ▼  MCP over stdio
AI Coding Agent (search_code, code_research, search_docs, doc_research)
```

---

## Prerequisites & Installation

Both packages require **Python 3.11+** and can be installed into a single virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip

# Install the MCP server, daemon, and CLI (provides `kerchunk`, `kerchunk-daemon`, and `kerchunk-cli`)
pip install -e ./kerchunk_mcp

# Install the PDF-to-Markdown converter (provides the `pdf2md` and `png2md` commands)
pip install -e ./kerchunk_pdf2md
```

For standard (non-editable) installs, omit `-e`. To include development/test dependencies for `kerchunk_pdf2md`, run:

```bash
pip install -e "./kerchunk_pdf2md[dev]"
```

---

## Part 1: `kerchunk_mcp` — Semantic Code & Documentation MCP Server

`kerchunk` indexes your repository locally using Tree-sitter, `markdown-it-py`, and DuckDB, watches for file changes in the background, and exposes fast hybrid search and multi-hop research tools to AI coding agents over stdio.

### What It Does

- **AST-Aware Code Chunking:** Uses `tree-sitter` and prebuilt per-language grammar packages to split source files along semantic syntax boundaries (functions, classes, methods, blocks) rather than arbitrary line counts.
  - **Supported languages:** Python, JavaScript, TypeScript / TSX, Rust, Go, C, C++, Java, C#, and Bash.
- **Structure-Aware Markdown Chunking:** Uses `markdown-it-py` to chunk `.md` and `.markdown` files along headings, sections, code fences, and tables while preserving section hierarchy paths.
- **Local Vector & Hybrid Search:** Stores code embeddings in `.kerchunk/index.duckdb` and documentation embeddings in `.kerchunk/docs.duckdb`. Automatically adds `.kerchunk/` to `.git/info/exclude` so your repository stays clean.
- **Live File Watching:** Runs a background `watchdog` observer to incrementally re-index code and documentation files as they are created, modified, or deleted, while respecting `.gitignore`, `.kerchunkignore`, `.kerchunk/ignore`, and `KERCHUNK_IGNORE_PATTERNS` (reloading ignore files automatically when edited) and skipping common build/dependency directories.
- **Optional Reranking:** Supports an OpenAI-compatible reranker endpoint to re-score top hybrid search candidates for higher precision.
- **Multi-Hop Code & Doc Research:** When a chat model is configured, enables iterative, multi-hop research that decomposes complex questions into multiple searches and synthesizes answers with exact `file_path:start_line-end_line` (and section) citations.

### MCP Tools Exposed

| Tool | Description |
| --- | --- |
| `search_code` | Hybrid semantic + lexical AST-aware search over the repository, with optional `language`, `path_prefix`, and `limit` filters. |
| `code_research` | Deep multi-hop architectural research across the codebase (enabled when `KERCHUNK_CHAT_MODEL` is set). |
| `search_docs` | Hybrid semantic + lexical Markdown documentation search, with optional `limit`, `path_prefix`, and `section` filters. |
| `doc_research` | Deep multi-hop technical documentation research across manuals, datasheets, specs, and Markdown docs (enabled when `KERCHUNK_CHAT_MODEL` is set). |
| `index_status` | Reports code and documentation indexing progress, file/chunk counts, database paths, and active model configuration. |
| `perf_stats` | Reports live in-memory timing breakdowns (model vs. DuckDB I/O vs. Python CPU), p95 latencies, and indexing throughput; accepts `reset=True` to clear stats. |

### Background Daemon Architecture (`kerchunk-daemon`)

`kerchunk` separates storage/indexing from client transports using a single per-repository background daemon (`kerchunk-daemon`):

- **Single DuckDB Owner:** The daemon owns `.kerchunk/index.duckdb`, `.kerchunk/docs.duckdb`, the `watchdog` file watcher (`RepoIndexer`), the inference HTTP client, and in-memory telemetry (`MetricsRegistry`).
- **Concurrent MCP & CLI Access:** Both the `kerchunk` MCP server and `kerchunk-cli` act as thin IPC clients over a private (`0o600`) Unix domain socket, allowing multiple MCP sessions and CLI commands to query and scan the same repository concurrently without DuckDB lock conflicts.
- **Socket & Lock Lifecycle:**
  - By default, the socket is placed at `$XDG_RUNTIME_DIR/kerchunk/<hash>.sock` (falling back to `/tmp/kerchunk-<uid>/<hash>.sock`)—hashed from the `.kerchunk/` directory path—so deeply nested repositories never exceed the OS `AF_UNIX` path length limit. Override with `KERCHUNK_SOCKET_PATH`.
  - Single-instance mutual exclusion is enforced via `fcntl.flock` on `.kerchunk/daemon.lock`, with the daemon PID recorded in `.kerchunk/daemon.pid`.
  - The daemon is started automatically by the MCP server (`kerchunk`) and by `kerchunk-cli scan` / `kerchunk-cli daemon start`. Closing an MCP session leaves the shared daemon running; stop it explicitly with `kerchunk-cli daemon stop`.

### Standalone CLI (`kerchunk-cli`)

`kerchunk_mcp` also installs `kerchunk-cli`, a command-line interface for scanning, querying, and managing the background daemon over its Unix domain socket. It uses the same `kerchunk.toml` configuration (and `KERCHUNK_*` environment variable overrides) as the MCP server.

#### Subcommands

| Subcommand | Description | Options |
| --- | --- | --- |
| `scan` *(alias: `index`)* | Perform a foreground initial or incremental scan of the repository via the daemon, populating/updating `.kerchunk/`. | `--timeout SECS` (default: `600`) |
| `search-code <query>` | Hybrid semantic + lexical AST-aware code search. | `--limit N` (default: `8`), `--language LANG`, `--path-prefix PREFIX` |
| `search-docs <query>` | Hybrid semantic + lexical Markdown documentation search. | `--limit N` (default: `8`), `--path-prefix PREFIX`, `--section SUBSTR` |
| `code-research <question>` | Multi-hop architectural code research (requires a configured chat model). | `--max-hops N` (default: `2`), `--language LANG`, `--path-prefix PREFIX` |
| `doc-research <question>` | Multi-hop technical documentation research (requires a configured chat model). | `--max-hops N` (default: `2`), `--path-prefix PREFIX` |
| `status` | Show indexed file/chunk counts, scan completion state, and active model configuration. | *(none)* |
| `daemon start` | Start the background daemon server for the repository if not already running. | *(none)* |
| `daemon status` | Show daemon running state, PID, uptime, indexed counts, and socket path (never auto-starts). | *(none)* |
| `daemon stop` | Gracefully stop the running background daemon and clean up stale PID/socket files (never auto-starts). | *(none)* |

#### Global Options

| Option | Description |
| --- | --- |
| `--config PATH` | Explicit path to `kerchunk.toml` (default: `KERCHUNK_CONFIG`, `<root>/kerchunk.toml`, `./kerchunk.toml`, or `~/.config/kerchunk/kerchunk.toml`). |
| `--profile NAME` | Named profile from `kerchunk.toml` (default: `KERCHUNK_PROFILE` or `default_profile`). |
| `--root PATH` | Repository root directory containing `.kerchunk/` (default: `KERCHUNK_ROOT_DIR` or current working directory). |
| `--db-dir PATH` | Explicit path to a `.kerchunk/` directory (overrides `--root` and `KERCHUNK_DB_DIR` for database lookup). |
| `--json` | Output structured JSON (supported by `scan`, `search-code`, `search-docs`, `status`, `daemon start`, and `daemon status`). |
| `--timing` | Append a timing breakdown footer to text output. |
| `-v, --verbose` | Enable debug logging to `stderr`. |

#### Examples

```bash
# Run an initial (or incremental) scan of the current repository
kerchunk-cli scan

# Scan a specific repository root
kerchunk-cli --root /path/to/repo scan

# Check index counts and active model configuration
kerchunk-cli status

# Manage the background daemon
kerchunk-cli daemon status
kerchunk-cli daemon stop

# Search code with language and path filters
kerchunk-cli search-code "reranker retry logic" --language python --limit 5

# Search documentation and output structured JSON hits
kerchunk-cli --json search-docs "reset value" --section "Registers"

# Run multi-hop research against a specific repo root
kerchunk-cli --root /path/to/repo code-research "How does incremental re-indexing work?"
```

> **Note:** `kerchunk-cli` and the `kerchunk` MCP server communicate through the same background daemon and can run concurrently against the same repository without DuckDB lock conflicts. Read-only query commands (`status`, `search-*`, `*-research`) will not create `.kerchunk/` in an unindexed directory—run `kerchunk-cli scan` or `kerchunk-cli daemon start` first.

### Model Requirements

- An OpenAI-compatible **embedding** endpoint (e.g., Ollama, vLLM, llama.cpp, or a hosted API).
- *(Optional)* An OpenAI-compatible **reranker** endpoint for improved search ranking.
- *(Optional)* An OpenAI-compatible **chat** endpoint (e.g., Gemini, OpenAI, or a local LLM) to enable `code_research` and `doc_research`.

### Configuration (`kerchunk.toml`)

All four tools (`kerchunk`, `kerchunk-cli`, `pdf2md`, and `png2md`) share a single unified `kerchunk.toml` configuration file with named profiles (such as `home` and `work`).

**Precedence (highest to lowest):**
`CLI flags > Environment variables (KERCHUNK_* / PDF2MD_*) > Selected profile in kerchunk.toml > Built-in defaults`

**Discovery order:**
1. `--config PATH` or `KERCHUNK_CONFIG`
2. `<root>/kerchunk.toml` or `./kerchunk.toml`
3. `~/.config/kerchunk/kerchunk.toml`

Copy `sample_kerchunk_toml.txt` to `kerchunk.toml` (or `~/.config/kerchunk/kerchunk.toml`) and customize your `home` and `work` profiles. API keys support `env:VAR_NAME` indirection so secrets never need to be stored in plaintext.

Environment variables can still override any `kerchunk.toml` setting:

| Variable | Default | Description |
| --- | --- | --- |
| `KERCHUNK_CONFIG` | *(auto-discovered)* | Explicit path to `kerchunk.toml`. |
| `KERCHUNK_PROFILE` | `default_profile` / `home` | Named profile to select from `kerchunk.toml`. |
| `KERCHUNK_ROOT_DIR` | *(current directory)* | Repository root directory to index and query. |
| `KERCHUNK_DB_DIR` | `<root>/.kerchunk` | Explicit directory for DuckDB files, PID file, lock file, and log file. |
| `KERCHUNK_SOCKET_PATH` | `$XDG_RUNTIME_DIR/kerchunk/<hash>.sock` | Override path for the daemon Unix domain socket (falls back to `/tmp/kerchunk-<uid>/<hash>.sock`). |
| `KERCHUNK_BASE_URL` | `http://localhost:8000/v1` | Fallback base URL for embed, rerank, and chat endpoints. |
| `KERCHUNK_API_KEY` | `not-needed` | Fallback API key for all endpoints (supports `env:VAR_NAME`). |
| `KERCHUNK_EMBED_URL` | `KERCHUNK_BASE_URL` | Embedding API base URL. |
| `KERCHUNK_EMBED_MODEL` | `qwen3-embedding:4b` | Embedding model name. |
| `KERCHUNK_EMBED_API_KEY` | `KERCHUNK_API_KEY` | API key for the embedding endpoint. |
| `KERCHUNK_RERANK_URL` | `KERCHUNK_BASE_URL` | Reranker API base URL. |
| `KERCHUNK_RERANK_MODEL` | *(disabled)* | Reranker model name. Leave unset to skip reranking. |
| `KERCHUNK_RERANK_API_KEY` | `KERCHUNK_API_KEY` | API key for the reranker endpoint. |
| `KERCHUNK_CHAT_URL` | `KERCHUNK_BASE_URL` | Chat API base URL for `code_research` and `doc_research`. |
| `KERCHUNK_CHAT_MODEL` | *(disabled)* | Chat model name. Leave unset to disable `code_research` and `doc_research`. |
| `KERCHUNK_CHAT_API_KEY` | `KERCHUNK_API_KEY` | API key for the chat endpoint. |
| `KERCHUNK_VERIFY_SSL` | `true` | Enable/disable TLS certificate verification. |
| `KERCHUNK_CA_BUNDLE` | *(none)* | Custom CA bundle PEM file path for internal TLS. |
| `KERCHUNK_LOG_FILE` | `false` | Set to `true`/`1`/`yes`/`on` to also write logs to `.kerchunk/kerchunk.log`. |
| `KERCHUNK_INCLUDE_TIMING` | `false` | Set to `true`/`1`/`yes`/`on` to append a compact one-line timing footer to search and research tool responses. |
| `KERCHUNK_MAX_CHUNK_CHARS` | `2400` | Maximum character size per AST code chunk. |
| `KERCHUNK_MIN_CHUNK_CHARS` | `300` | Minimum character size per AST code chunk. |
| `KERCHUNK_DOC_MAX_CHUNK_CHARS` | `3600` | Maximum character size per Markdown documentation chunk. |
| `KERCHUNK_DOC_MIN_CHUNK_CHARS` | `300` | Minimum character size per Markdown documentation chunk. |
| `KERCHUNK_IGNORE_PATTERNS` | *(empty)* | Comma- or newline-separated `gitwildmatch` patterns to exclude from indexing (merged with `.gitignore`, `.kerchunkignore`, and `.kerchunk/ignore`). |

### Excluding Files & Directories

`kerchunk` excludes paths using the following sources, all evaluated with Git's `gitwildmatch` syntax:

1. **Built-in ignored directories:** `.git`, `.kerchunk`, `.hg`, `.svn`, `node_modules`, `__pycache__`, `.venv`, `venv`, `target`, `build`, `dist`, `.next`, `.cache`, `bin`, and `obj` are always skipped.
2. **`.gitignore`** (repo root): Standard repository ignore rules.
3. **`.kerchunkignore`** (repo root): Shareable, repo-specific exclusions for git-tracked files you don't want indexed (e.g., vendored code, generated files, large test fixtures).
4. **`.kerchunk/ignore`**: Local-only personal exclusions. Because `.kerchunk/` is automatically added to `.git/info/exclude`, this file stays untracked.
5. **`KERCHUNK_IGNORE_PATTERNS`**: Comma- or newline-separated patterns passed via environment variable (useful for global or per-client overrides in `opencode.json`).

Edits to `.gitignore`, `.kerchunkignore`, or `.kerchunk/ignore` are detected automatically while `kerchunk` is running—rules reload live and newly excluded files are pruned from the index without requiring a restart.

### Custom / Airgapped TLS Certificates

`kerchunk`, `kerchunk-cli`, `pdf2md`, and `png2md` all use `httpx` for API requests. On an airgapped or internal network with locally installed CA certificates, set `ca_bundle` in your `[profiles.work]` section of `kerchunk.toml` (or set `KERCHUNK_CA_BUNDLE` / `PDF2MD_CA_BUNDLE` / `SSL_CERT_FILE`):

- **Debian / Ubuntu:** `ca_bundle = "/etc/ssl/certs/ca-certificates.crt"`
- **RHEL / Fedora / CentOS:** `ca_bundle = "/etc/pki/tls/certs/ca-bundle.crt"`
- **Custom CA bundle:** `ca_bundle = "/path/to/custom-ca-bundle.pem"`

### Sample Configuration & OpenCode Integration Files

The repository root includes sample files to get started quickly:

- **`sample_kerchunk_toml.txt`** — Unified `kerchunk.toml` template with `[kerchunk]` settings and `home`/`work` profiles covering `embed`, `rerank`, `chat`, and `vlm`. Copy to `kerchunk.toml` or `~/.config/kerchunk/kerchunk.toml`.
- **`sample_opencode_json.txt`** — Minimal `opencode.json` showing how to register `kerchunk` as a local MCP server in OpenCode using `kerchunk.toml` and `KERCHUNK_PROFILE`.
- **`sample_AGENTS_md.md`** — A recommended snippet to add to your project's `AGENTS.md`. It guides coding agents on when to use `kerchunk_code_research` vs. `kerchunk_search_code` and `kerchunk_doc_research` vs. `kerchunk_search_docs`, how to use returned line-range citations for narrow file reads, and when to fall back to `grep`/`glob`.

---

## Part 2: `kerchunk_pdf2md` — Chunker-Optimized PDF-to-Markdown Converter

`pdf2md` turns complex, 1,500+ page technical PDFs into clean, self-contained, RAG-ready Markdown—tailored for `kerchunk_mcp`'s Markdown chunker—using a **hybrid CPU + Vision LLM** pipeline with **zero PyTorch**, **zero HuggingFace downloads**, and **full OpenAI-compatible VLM support**.

### What Makes `pdf2md` Special

- **Airgap-Ready & Minimal Footprint:** No PyTorch, no Docling, and no HuggingFace weight downloads. PDF parsing, layout inspection, table extraction, and figure rendering run 100% on CPU using just four lightweight dependencies (`pymupdf`, `pdfplumber`, `httpx`, `pillow`) plus the Python 3.11+ standard library.
- **3-Phase VRAM-Safe Architecture:** Strictly separates CPU extraction, GPU/VLM transcription, and CPU Markdown assembly on disk. Supports automatic Ollama VRAM unloading (`keep_alive: 0`) at the end of Phase 2 so a single 24 GB GPU can run a Vision LLM for conversion and immediately free VRAM for downstream embedding/reranker models.
- **Smart Hybrid Page Triage:** Instead of blindly sending every page to a Vision LLM, `hybrid` mode extracts clean text and bordered tables directly on CPU, escalating only embedded figures, clustered vector diagrams, complex register bitfields, and scanned or low-text pages to the VLM.
- **Content-Addressed SHA-256 Disk Cache:** Every VLM request is keyed by `SHA-256(image_bytes + prompt_version + doc_type + model_id + kind)`. Interrupted runs on massive manuals resume instantly, repeated diagrams deduplicate automatically, and switching models or prompt versions never causes stale cache collisions.
- **Verbatim Hardware-Engineering Transcription:** Includes specialized `hardware` and `general` prompt profiles. In `hardware` mode, the VLM is instructed to transcribe register maps, bitfields, bus widths, signal names, clock trees, reset values, access types (`R/W`, `RO`, `W1C`), active-low/high polarity, and timing constraints verbatim—never paraphrasing or summarizing.
- **Chunker-Native, Self-Contained Output:** Emits pure UTF-8 Markdown with normalized heading hierarchies, top-level GFM pipe tables (never trapped inside blockquotes), zero external image links, and a companion `.manifest.json` audit report.
- **Transportable Home & Enterprise Profiles:** Switch seamlessly between a local Ollama instance and an internal corporate OpenAI-compatible cluster (custom CA bundles, `env:` secret indirection) via `kerchunk.toml`.

### How It Works

```text
PDF Input
   │
   ▼
Phase 1: CPU Extraction & Triage (PyMuPDF + pdfplumber)
   ├── Reads PDF TOC/bookmarks (or infers heading levels from typography)
   ├── Strips repeating headers, footers, page numbers, and decorative logos
   ├── Extracts clean text & bordered GFM tables directly on CPU
   └── Crops figures/vector diagrams & escalates complex/scanned pages to PNG
   │
   ▼
Phase 2: Batched Vision LLM Transcription (OpenAI-compatible API)
   ├── Deduplicates & checks SHA-256 content-addressed cache (.pdf2md_cache/)
   ├── Transcribes pending PNGs concurrently with retries & exponential backoff
   └── Optionally unloads Ollama model (keep_alive: 0) to free GPU VRAM
   │
   ▼
Phase 3: Markdown & Manifest Assembly (CPU)
   ├── Splices VLM transcriptions into exact document positions
   ├── Emits self-contained <name>.md with clean headings & top-level GFM tables
   └── Writes <name>.manifest.json with triage stats, cache hits, and any failures
```

### Dependencies

| Package | Purpose |
| --- | --- |
| `pymupdf` (`fitz`) | Fast C/MuPDF PDF parsing, TOC/bookmarks, text blocks, vector drawings, PNG rendering |
| `pdfplumber` | High-precision bordered table extraction |
| `httpx` | OpenAI-compatible `/v1/chat/completions` client with custom TLS/CA bundles and retries |
| `pillow` | Image cropping, resizing, PNG optimization, and blank/decorative filtering |

### Quick Start

#### 1. Configure a Profile

Copy the example config and edit it for your Vision LLM endpoint:

```bash
cp sample_kerchunk_toml.txt kerchunk.toml
```

#### 2. Verify Connectivity & Vision Support

Run the built-in preflight probe (sends a tiny 16x16 test PNG to verify endpoint reachability, TLS/auth, and vision capability before starting a long job):

```bash
pdf2md --check
# or target a specific profile:
pdf2md --profile work --check
```

#### 3. Convert PDFs

```bash
# Convert a single hardware manual (default: hybrid mode, hardware prompts)
pdf2md docs/stm32_reference_manual.pdf -o ./output_md

# Quick test on a specific page range
pdf2md docs/stm32_reference_manual.pdf --page-range 1-15

# Convert an entire directory of PDFs
pdf2md docs/ --batch -o ./output_md

# General technical documentation (RFCs, architecture docs, software specs)
pdf2md spec.pdf --doc-type general

# Pure CPU preview with zero VLM calls
pdf2md manual.pdf --mode text-only

# Transcribe every page with the VLM (scanned or heavily visual PDFs)
pdf2md scanned_manual.pdf --mode vlm-all --profile work
```

Once converted, drop the resulting `.md` files into your repository so `kerchunk` automatically indexes them for `search_docs` and `doc_research`.

### Configuration

`pdf2md` and `png2md` resolve VLM settings from `[profiles.<name>.vlm]` (inheriting `base_url`, `api_key`, `verify_ssl`, and `ca_bundle` from `[profiles.<name>]`) in `kerchunk.toml`:

**CLI flags > Environment variables (`PDF2MD_*` / `KERCHUNK_*`) > Selected profile in `kerchunk.toml` > Built-in defaults**

Config files are discovered automatically at `./kerchunk.toml` or `~/.config/kerchunk/kerchunk.toml` (or explicitly via `--config` / `KERCHUNK_CONFIG`). See `sample_kerchunk_toml.txt` for a complete example.

#### Environment Variables

- `KERCHUNK_CONFIG`
- `PDF2MD_PROFILE` / `KERCHUNK_PROFILE`
- `PDF2MD_BASE_URL`
- `PDF2MD_MODEL`
- `PDF2MD_API_KEY`
- `PDF2MD_WORKERS`
- `PDF2MD_CA_BUNDLE`

### CLI Reference

| Option | Description |
| --- | --- |
| `input` | Path to a single `.pdf` file, or a directory when `--batch` is set |
| `-o, --output-dir DIR` | Output directory (default: `./output_md`) |
| `--batch` | Process all `*.pdf` files in the input directory |
| `--mode {hybrid,vlm-all,text-only}` | Conversion strategy (default: `hybrid`) |
| `--doc-type {hardware,general}` | VLM prompt profile (default: `hardware`) |
| `--profile NAME` | Named profile from `kerchunk.toml` |
| `--config PATH` | Explicit path to `kerchunk.toml` |
| `--base-url URL` | Override OpenAI-compatible VLM base URL |
| `--model NAME` | Override VLM model name |
| `--api-key KEY` | Override VLM API key |
| `--workers N` | Override concurrent VLM worker threads |
| `--ca-bundle PATH` | Custom CA bundle PEM file for internal TLS |
| `--max-pages N` | Limit conversion to the first `N` pages |
| `--page-range START-END` | Inclusive 1-based page range (e.g., `10-25`) |
| `--batch-size N` | Pages per checkpoint batch (default: `50`) |
| `--cache-dir DIR` | Content-addressed VLM cache directory (default: `./.pdf2md_cache`) |
| `--check` | Run VLM endpoint and vision preflight probe and exit |
| `--no-progress` | Disable progress bars |
| `-v, --verbose` | Enable verbose debug logging |

### Output Format

For each input `manual.pdf`, `pdf2md` writes two files to `--output-dir`:

1. **`manual.md`** — Self-contained UTF-8 Markdown with:
   - Normalized heading hierarchy (`#`, `##`, `###`) derived from PDF bookmarks or typography.
   - Clean prose and top-level GFM pipe tables.
   - Transcribed figures emitted as dedicated sub-headings with top-level lists and GFM tables (so `kerchunk_mcp` preserves `section_path` breadcrumbs and row-aware table splitting).
   - Explicit `<!-- VLM_FAILED: ... -->` markers if any item fails after retries.
2. **`manual.manifest.json`** — Machine-readable audit report containing source PDF SHA-256, page counts, triage breakdown (`text_only`, `hybrid_figures`, `full_page_vlm`), table/figure counts, cache hit/miss stats, elapsed time, and any failed items.

### Standalone Image Transcription (`png2md`)

`kerchunk_pdf2md` also installs `png2md`, a standalone CLI tool for transcribing a single PNG image (such as an isolated schematic, register bitfield diagram, or scanned page) directly into sanitized Markdown using `pdf2md`'s Vision LLM pipeline, prompt profiles, and `kerchunk.toml` configuration (including automatic Ollama VRAM unloading when `unload_after_ollama = true`).

#### Usage

```bash
png2md <image> [options]
```

| Option | Description |
| --- | --- |
| `image` | Path to the input PNG file |
| `-o, --output PATH` | Write Markdown output to a file (default: print to `stdout`) |
| `--config PATH` | Explicit path to `kerchunk.toml` (auto-discovered if omitted) |
| `--profile NAME` | Named profile from `kerchunk.toml` |
| `--model NAME` | Override VLM model name |
| `--doc-type {hardware,general}` | VLM prompt profile (default: `hardware`) |
| `--kind {figure,full_page}` | Prompt kind (default: `figure`) |
| `--section TEXT` | Optional section heading context |
| `--caption TEXT` | Optional figure caption context |
| `--context TEXT` | Optional surrounding text context |
| `-v, --verbose` | Enable debug logging |
| `--version` | Show version and exit |

#### Examples

```bash
# Transcribe a hardware diagram to stdout using the default profile
png2md diagrams/clock_tree.png

# Save Markdown output with section and caption context using a named profile
png2md figures/reg_map.png \
  --profile work \
  --section "Control Registers" \
  --caption "Figure 4.2: CTRL_REG Bitfields" \
  -o ctrl_reg.md

# Transcribe a full scanned page with the general prompt profile
png2md scans/page_03.png --doc-type general --kind full_page -o page_03.md
```

### Development & Testing

Run the `kerchunk_pdf2md` test suite with `pytest`:

```bash
pytest kerchunk_pdf2md
```

---

## License

This project is released into the public domain under [The Unlicense](LICENSE.md).
