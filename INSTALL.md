# Installation Guide

Kerchunk is designed to install and run completely offline on an airgapped network. All runtime dependencies—including compiled tree-sitter language grammars—are packaged as standard Python wheels with no runtime internet access required.

## Prerequisites

- **Identical OS, CPU architecture, and Python version** (Python 3.11+) on both the internet-connected machine and the airgapped target machine.
- `python3`, `venv`, and `pip` available on both machines.

---

## Stage 1: Prepare Wheels (Internet-Connected Machine)

From the root of the repository, download all required wheels (including `pip` and `setuptools` for editable builds) into a local `wheels/` directory:

```bash
pip download -d wheels -r requirements.txt
pip download -d wheels setuptools pip
```

Transfer the entire repository directory—including the populated `wheels/` folder—to the airgapped network.

---

## Stage 2: Offline Install & Build (Airgapped Network)

From the root of the transferred repository, create the project virtual environment at `./venv/`, install all dependencies strictly offline, and install the local `kerchunk_mcp` and `kerchunk_pdf2md` packages in editable mode:

```bash
python3 -m venv venv
pip="./venv/bin/pip"
args="--no-index --find-links wheels"

# Install/upgrade build tooling and runtime dependencies offline
$pip install $args --upgrade pip setuptools
$pip install $args -r requirements.txt

# Install local packages in editable mode without network access
$pip install $args --no-build-isolation -e kerchunk_mcp
$pip install $args --no-build-isolation -e kerchunk_pdf2md
```

Once complete, the `kerchunk` (MCP server), `kerchunk-daemon`, `kerchunk-cli`, `pdf2md`, and `png2md` executables are available under `./venv/bin/`.

If you pull updates that add or modify package entry points (such as `kerchunk-daemon`), refresh the editable installs offline with:

```bash
./venv/bin/pip install --no-index --find-links wheels --no-build-isolation --no-deps -e kerchunk_mcp
```
