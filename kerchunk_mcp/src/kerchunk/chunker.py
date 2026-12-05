"""AST-aware source code chunker using tree-sitter (cAST-style split & merge).

Instead of slicing source files at arbitrary character or line intervals—which
often severs functions and classes mid-body—this module parses each file into a
concrete syntax tree and builds chunks in three stages:
1. Top-down split (`_split_node`): recursively descends into AST nodes larger
   than `max_chars` while tracking the active symbol scope (e.g. `Class.method`).
   Oversized leaf nodes (such as large multiline literals) fall back to line
   splitting (`_split_by_lines`).
2. Bottom-up merge (`_merge_adjacent`): coalesces adjacent small spans (imports,
   short helpers, fields) so chunks reach at least `min_chars` when possible
   without exceeding `max_chars`.
3. Context enrichment (`chunk_source`): prepends a `# File | Scope | Lines`
   header to `embed_text` so embeddings capture location and scope metadata
   while `content` remains clean source code for display.
"""

import importlib
import logging
from dataclasses import dataclass
from functools import lru_cache
from tree_sitter import Language, Node, Parser

log = logging.getLogger(__name__)

# Maps language names (from `config.EXTENSION_TO_LANG` / `FILENAME_TO_LANG`) to
# `(module_name, factory_fn)` for the individual prebuilt `tree-sitter-<lang>` wheel packages.
_LANGUAGE_LOADERS: dict[str, tuple[str, str]] = {
    "python": ("tree_sitter_python", "language"),
    "javascript": ("tree_sitter_javascript", "language"),
    "typescript": ("tree_sitter_typescript", "language_typescript"),
    "tsx": ("tree_sitter_typescript", "language_tsx"),
    "rust": ("tree_sitter_rust", "language"),
    "go": ("tree_sitter_go", "language"),
    "c": ("tree_sitter_c", "language"),
    "cpp": ("tree_sitter_cpp", "language"),
    "java": ("tree_sitter_java", "language"),
    "csharp": ("tree_sitter_c_sharp", "language"),
    "bash": ("tree_sitter_bash", "language"),
    "make": ("tree_sitter_make", "language"),
    "json": ("tree_sitter_json", "language"),
    "toml": ("tree_sitter_toml", "language"),
    "yaml": ("tree_sitter_yaml", "language"),
    "html": ("tree_sitter_html", "language"),
    "css": ("tree_sitter_css", "language"),
    "xml": ("tree_sitter_xml", "language_xml"),
    "dockerfile": ("tree_sitter_dockerfile", "language"),
    "perl": ("tree_sitter_perl", "language"),
}

# Languages without a prebuilt PyPI tree-sitter wheel; chunked by blank-line blocks.
_FALLBACK_LANGUAGES: frozenset[str] = frozenset({"proto", "ini"})


@lru_cache(maxsize=None)
def _get_language(language: str) -> Language:
    """Load and cache a compiled tree-sitter `Language` from its installed wheel."""
    loader = _LANGUAGE_LOADERS.get(language)
    if loader is None:
        raise ValueError(f"Unsupported tree-sitter language: {language!r}")
    module_name, fn_name = loader
    module = importlib.import_module(module_name)
    return Language(getattr(module, fn_name)())


def _get_parser(language: str) -> Parser:
    """Return a fresh `Parser` configured for `language` (safe for concurrent use)."""
    return Parser(_get_language(language))


@dataclass(frozen=True)
class CodeChunk:
    file_path: str
    language: str
    symbol_path: str
    start_line: int
    end_line: int
    # Raw source text displayed in search results and LLM prompts.
    content: str
    # Source text prefixed with file/scope/line metadata, sent to the embedding model.
    embed_text: str


# Tree-sitter node types across supported languages that introduce a named scope
# (e.g. Python `class_definition`, Rust `impl_item`/`struct_item`, JS `method_definition`).
SCOPE_NODE_TYPES: frozenset[str] = frozenset({
    "function_definition", "function_declaration", "method_definition",
    "method_declaration", "class_definition", "class_declaration",
    "struct_item", "struct_specifier", "impl_item", "trait_item",
    "interface_declaration", "namespace_definition", "module",
})


def chunk_source(
    file_path: str,
    source_bytes: bytes,
    language: str,
    max_chars: int = 2400,
    min_chars: int = 300,
    max_ast_depth: int = 200,
) -> list[CodeChunk]:
    """Parse `source_bytes` with tree-sitter and return merged, scope-annotated `CodeChunk`s."""
    if not source_bytes.strip():
        return []

    if language in _FALLBACK_LANGUAGES:
        raw_spans = _split_by_blank_lines(source_bytes, max_chars)
    else:
        parser = _get_parser(language)
        tree = parser.parse(source_bytes)
        raw_spans = _split_node(
            tree.root_node, source_bytes, max_chars, max_ast_depth=max_ast_depth
        )
        if raw_spans is None:
            log.warning("Skipping %s: AST depth exceeds %d", file_path, max_ast_depth)
            return []
    merged = _merge_adjacent(raw_spans, max_chars, min_chars)

    chunks: list[CodeChunk] = []
    for start_byte, end_byte, start_line, end_line, symbol in merged:
        # Decode using byte offsets from tree-sitter; `errors="replace"` avoids crashes
        # on non-UTF-8 comments or binary-ish string literals.
        text = source_bytes[start_byte:end_byte].decode("utf-8", errors="replace").strip()
        if not text:
            continue
        scope_label = symbol or "module"
        # Including file path and enclosing symbol in the embedded text helps semantic
        # search match queries that mention filenames, classes, or method names.
        header = f"# File: {file_path} | Scope: {scope_label} | Lines: {start_line}-{end_line}\n"
        chunks.append(
            CodeChunk(
                file_path=file_path,
                language=language,
                symbol_path=scope_label,
                start_line=start_line,
                end_line=end_line,
                content=text,
                embed_text=header + text,
            )
        )
    return chunks


def _extract_name(node: Node, source: bytes) -> str | None:
    """Return the identifier text of a named AST node via tree-sitter's `name` field."""
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return source[name_node.start_byte:name_node.end_byte].decode("utf-8", errors="replace")
    return None


def _split_node(
    root: Node,
    source: bytes,
    max_chars: int,
    max_ast_depth: int = 200,
) -> list[tuple[int, int, int, int, str]] | None:
    """Iteratively partition an AST into `(start_byte, end_byte, start_line, end_line, symbol)` spans.

    Returns `None` if traversal exceeds `max_ast_depth`.
    """
    results: list[tuple[int, int, int, int, str]] = []
    stack: list[tuple[Node, list[str], int]] = [(root, [], 0)]

    while stack:
        node, scope_stack, depth = stack.pop()
        if depth > max_ast_depth:
            return None

        # Copy the stack so pushing a scope name only affects descendants, not sibling branches.
        current_scope = list(scope_stack)
        if node.type in SCOPE_NODE_TYPES:
            name = _extract_name(node, source)
            if name:
                current_scope.append(name)

        symbol = ".".join(current_scope)
        span_len = node.end_byte - node.start_byte

        if span_len <= max_chars or node.child_count == 0:
            if span_len <= max_chars:
                # Tree-sitter row numbers in `start_point`/`end_point` are 0-based; convert to 1-based.
                results.append(
                    (node.start_byte, node.end_byte, node.start_point[0] + 1, node.end_point[0] + 1, symbol)
                )
            else:
                # A leaf node still exceeds `max_chars` (e.g., a huge docstring or table literal):
                # cannot descend further into AST children, so split along line boundaries instead.
                results.extend(
                    _split_by_lines(node.start_byte, node.end_byte, node.start_point[0] + 1, source, max_chars, symbol)
                )
            continue

        next_depth = depth + 1
        # Push children in reverse so popping preserves left-to-right source order.
        for child in reversed(node.children):
            # Skip zero-width synthetic/error nodes occasionally emitted by tree-sitter recovery.
            if child.end_byte > child.start_byte:
                stack.append((child, current_scope, next_depth))

    return results


def _split_by_lines(
    start_byte: int,
    end_byte: int,
    start_line: int,
    source: bytes,
    max_chars: int,
    symbol: str,
) -> list[tuple[int, int, int, int, str]]:
    """Fallback line-boundary splitter for giant single leaf nodes (e.g. huge multiline strings)."""
    lines = source[start_byte:end_byte].splitlines(keepends=True)
    spans: list[tuple[int, int, int, int, str]] = []
    cur_start = start_byte
    cur_line = start_line
    acc_bytes = 0
    acc_lines = 0

    for line in lines:
        # Check `acc_bytes > 0` so a single line longer than `max_chars` is still emitted
        # as its own span rather than causing an empty flush.
        if acc_bytes > 0 and acc_bytes + len(line) > max_chars:
            spans.append((cur_start, cur_start + acc_bytes, cur_line, cur_line + acc_lines - 1, symbol))
            cur_start += acc_bytes
            cur_line += acc_lines
            acc_bytes = 0
            acc_lines = 0
        acc_bytes += len(line)
        acc_lines += 1

    if acc_bytes > 0:
        spans.append((cur_start, cur_start + acc_bytes, cur_line, cur_line + acc_lines - 1, symbol))
    return spans


def _split_by_blank_lines(
    source: bytes,
    max_chars: int,
) -> list[tuple[int, int, int, int, str]]:
    """Split source bytes into blank-line-delimited blocks for languages without a grammar."""
    spans: list[tuple[int, int, int, int, str]] = []
    lines = source.splitlines(keepends=True)
    offset = 0
    block_start_byte: int | None = None
    block_start_line = 1
    block_end_byte = 0
    block_end_line = 0

    def _flush() -> None:
        nonlocal block_start_byte
        if block_start_byte is None:
            return
        if block_end_byte - block_start_byte <= max_chars:
            spans.append((block_start_byte, block_end_byte, block_start_line, block_end_line, ""))
        else:
            spans.extend(_split_by_lines(block_start_byte, block_end_byte, block_start_line, source, max_chars, ""))
        block_start_byte = None

    for line_no, line in enumerate(lines, start=1):
        line_len = len(line)
        if not line.strip():
            _flush()
        else:
            if block_start_byte is None:
                block_start_byte = offset
                block_start_line = line_no
            block_end_byte = offset + line_len
            block_end_line = line_no
        offset += line_len

    _flush()
    return spans


def _merge_adjacent(
    spans: list[tuple[int, int, int, int, str]],
    max_chars: int,
    min_chars: int,
) -> list[tuple[int, int, int, int, str]]:
    """Coalesce adjacent sibling AST nodes up to max_chars (cAST merge phase)."""
    if not spans:
        return []
    merged: list[tuple[int, int, int, int, str]] = [spans[0]]
    for sb, eb, sl, el, sym in spans[1:]:
        prev_sb, prev_eb, prev_sl, prev_el, prev_sym = merged[-1]
        # Measuring `eb - prev_sb` covers any inter-node whitespace/comments between siblings,
        # so slicing `source_bytes[prev_sb:eb]` later reproduces the exact original text.
        combined_len = eb - prev_sb
        # Merge when either neighbor is smaller than `min_chars` and their combined span fits.
        if combined_len <= max_chars and (prev_eb - prev_sb < min_chars or eb - sb < min_chars):
            # Prefer the first non-empty symbol label when merging adjacent spans.
            new_sym = prev_sym if prev_sym == sym else (prev_sym or sym)
            merged[-1] = (prev_sb, eb, prev_sl, el, new_sym)
        else:
            merged.append((sb, eb, sl, el, sym))
    return merged
