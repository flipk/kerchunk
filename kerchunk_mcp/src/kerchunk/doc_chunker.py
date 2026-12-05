"""Structure-aware Markdown documentation chunker with heading and table support.

Designed for technical manuals, datasheets, protocol specs, and project docs,
this module parses CommonMark + GFM tables with `markdown-it-py` and builds
self-contained `DocChunk`s in three stages:
1. Block extraction (`_extract_blocks`): walks top-level Markdown tokens while
   maintaining a hierarchical heading breadcrumb stack (e.g. `12 UART > 12.4
   Register Map`).
2. Oversized block splitting:
   - Tables (`_split_table_block`) are split across rows while repeating the
     2-line GFM header + separator row in every chunk so each slice remains a
     valid, readable table.
   - Other oversized blocks (`_split_lines_block`) split cleanly on line bounds.
3. Section-bounded merging (`_merge_blocks`): coalesces small adjacent blocks
   within the same section (and attaches standalone headings to their following
   content) up to `max_chars`, without ever merging across section boundaries.
"""

from dataclasses import dataclass
from markdown_it import MarkdownIt


@dataclass(frozen=True)
class DocChunk:
    file_path: str
    section_path: str
    start_line: int
    end_line: int
    has_table: bool
    # Clean Markdown text displayed in search results and LLM prompts.
    content: str
    # Text prefixed with file/section/line metadata, sent to the embedding model.
    embed_text: str


@dataclass
class _Block:
    """Intermediate block representation used between extraction and merging."""
    section_path: str
    start_line: int
    end_line: int
    text: str
    has_table: bool = False
    # Marks standalone heading blocks so `_merge_blocks` attaches them to the
    # immediately following body block instead of emitting orphan headings.
    is_heading: bool = False


# Reuse a single parser instance configured for CommonMark plus GFM pipe tables.
_MD_PARSER = MarkdownIt("commonmark").enable("table")

# Container blocks that markdown-it emits as paired `*_open` / `*_close` tokens
# with nested child tokens in between.
_BLOCK_OPEN_TYPES: frozenset[str] = frozenset({
    "heading_open",
    "paragraph_open",
    "bullet_list_open",
    "ordered_list_open",
    "blockquote_open",
    "table_open",
})

# Leaf blocks that markdown-it emits as a single token with no matching `*_close`.
_SELF_CONTAINED_BLOCK_TYPES: frozenset[str] = frozenset({
    "fence",
    "code_block",
    "html_block",
    "hr",
})


def chunk_markdown(
    file_path: str,
    source_bytes: bytes,
    max_chars: int = 3600,
    min_chars: int = 300,
) -> list[DocChunk]:
    """Parse Markdown bytes into heading-aware, table-preserving `DocChunk`s."""
    source_text = source_bytes.decode("utf-8", errors="replace")
    if not source_text.strip():
        return []

    lines = source_text.splitlines(keepends=True)
    tokens = _MD_PARSER.parse(source_text)

    raw_blocks = _extract_blocks(tokens, lines, max_chars)
    merged_blocks = _merge_blocks(raw_blocks, max_chars, min_chars)

    chunks: list[DocChunk] = []
    for block in merged_blocks:
        text = block.text.strip()
        if not text:
            continue
        # Prepending file + section breadcrumb lets embeddings associate body text
        # (and split table slices) with their enclosing chapter/section titles.
        header = (
            f"# File: {file_path} | Section: {block.section_path} "
            f"| Lines: {block.start_line}-{block.end_line}\n"
        )
        chunks.append(
            DocChunk(
                file_path=file_path,
                section_path=block.section_path,
                start_line=block.start_line,
                end_line=block.end_line,
                has_table=block.has_table,
                content=text,
                embed_text=header + text,
            )
        )
    return chunks


def chunk_plaintext(
    file_path: str,
    source_bytes: bytes,
    max_chars: int = 3600,
    min_chars: int = 300,
) -> list[DocChunk]:
    """Split plain text bytes into paragraph-bounded `DocChunk`s."""
    source_text = source_bytes.decode("utf-8", errors="replace")
    if not source_text.strip():
        return []

    lines = source_text.splitlines(keepends=True)
    raw_blocks: list[_Block] = []
    para_lines: list[str] = []
    para_start = 1

    def _flush_para(end_line: int) -> None:
        nonlocal para_lines
        if not para_lines:
            return
        text = "".join(para_lines).strip()
        if text:
            if len(text) <= max_chars:
                raw_blocks.append(
                    _Block(
                        section_path="Document",
                        start_line=para_start,
                        end_line=end_line,
                        text=text,
                        has_table=False,
                    )
                )
            else:
                raw_blocks.extend(_split_lines_block(para_lines, para_start, "Document", max_chars))
        para_lines = []

    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            _flush_para(line_no - 1)
        else:
            if not para_lines:
                para_start = line_no
            para_lines.append(line)
    _flush_para(len(lines))

    merged_blocks = _merge_blocks(raw_blocks, max_chars, min_chars)
    chunks: list[DocChunk] = []
    for block in merged_blocks:
        text = block.text.strip()
        if not text:
            continue
        header = (
            f"# File: {file_path} | Section: {block.section_path} "
            f"| Lines: {block.start_line}-{block.end_line}\n"
        )
        chunks.append(
            DocChunk(
                file_path=file_path,
                section_path=block.section_path,
                start_line=block.start_line,
                end_line=block.end_line,
                has_table=False,
                content=text,
                embed_text=header + text,
            )
        )
    return chunks


def _extract_blocks(tokens: list, lines: list[str], max_chars: int) -> list[_Block]:
    """Walk top-level markdown-it tokens to produce `_Block`s with heading breadcrumbs."""
    blocks: list[_Block] = []
    # Stack of `(heading_level, heading_title)` representing the active section path.
    heading_stack: list[tuple[int, str]] = []
    i = 0
    n = len(tokens)

    while i < n:
        tok = tokens[i]
        # Only inspect top-level (`level == 0`) blocks; nested tokens (e.g. list items or
        # paragraphs inside blockquotes) are already covered by their outer block's `map`.
        if tok.level != 0:
            i += 1
            continue

        if tok.type in _BLOCK_OPEN_TYPES and tok.map is not None:
            # `tok.map` is a 0-based half-open line range `[start_idx, end_idx)`, so
            # 1-based inclusive line numbers are `start_idx + 1` through `end_idx`.
            start_idx, end_idx = tok.map
            block_lines = lines[start_idx:end_idx]
            block_text = "".join(block_lines).strip()

            if tok.type == "heading_open":
                # `tok.tag` is `"h1"`..`"h6"`; extract the numeric depth.
                level = int(tok.tag[1]) if len(tok.tag) == 2 and tok.tag[1].isdigit() else 1
                title = ""
                # In markdown-it, the token right after `heading_open` is an `inline`
                # token containing the heading's raw text.
                if i + 1 < n and tokens[i + 1].type == "inline":
                    title = tokens[i + 1].content.strip()
                # Pop any same-level or deeper headings so the stack reflects only
                # true ancestors of this heading (e.g. entering H2 pops prior H2/H3).
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                if title:
                    heading_stack.append((level, title))
                section = " > ".join(t for _, t in heading_stack) or "Document"
                if block_text:
                    blocks.append(
                        _Block(
                            section_path=section,
                            start_line=start_idx + 1,
                            end_line=end_idx,
                            text=block_text,
                            has_table=False,
                            is_heading=True,
                        )
                    )
            else:
                section = " > ".join(t for _, t in heading_stack) or "Document"
                if tok.type == "table_open":
                    blocks.extend(_split_table_block(block_lines, start_idx + 1, section, max_chars))
                elif block_text:
                    if len(block_text) <= max_chars:
                        blocks.append(
                            _Block(
                                section_path=section,
                                start_line=start_idx + 1,
                                end_line=end_idx,
                                text=block_text,
                                has_table=False,
                            )
                        )
                    else:
                        blocks.extend(_split_lines_block(block_lines, start_idx + 1, section, max_chars))

            # Advance past matching close token at level 0 so nested blocks aren't
            # visited again in the outer loop.
            close_type = tok.type.replace("_open", "_close")
            i += 1
            while i < n and not (tokens[i].level == 0 and tokens[i].type == close_type):
                i += 1
            i += 1
            continue

        if tok.type in _SELF_CONTAINED_BLOCK_TYPES and tok.map is not None:
            start_idx, end_idx = tok.map
            block_lines = lines[start_idx:end_idx]
            block_text = "".join(block_lines).strip()
            section = " > ".join(t for _, t in heading_stack) or "Document"
            if block_text:
                if len(block_text) <= max_chars:
                    blocks.append(
                        _Block(
                            section_path=section,
                            start_line=start_idx + 1,
                            end_line=end_idx,
                            text=block_text,
                            has_table=False,
                        )
                    )
                else:
                    blocks.extend(_split_lines_block(block_lines, start_idx + 1, section, max_chars))

        i += 1

    return blocks


def _split_table_block(
    table_lines: list[str],
    start_line: int,
    section: str,
    max_chars: int,
) -> list[_Block]:
    """Split a large GFM table across rows while repeating its 2-line header in every chunk."""
    full_text = "".join(table_lines).strip()
    if not full_text:
        return []
    # Keep small tables (or degenerate <=2-line tables with no body rows) intact.
    if len(full_text) <= max_chars or len(table_lines) <= 2:
        return [
            _Block(
                section_path=section,
                start_line=start_line,
                end_line=start_line + len(table_lines) - 1,
                text=full_text,
                has_table=True,
            )
        ]

    # Preserve GFM table header + separator row (`| col | ...` and `| --- | ...`)
    # on every split chunk so column names remain visible in each slice.
    header_lines = table_lines[:2]
    header_text = "".join(header_lines)
    body_lines = table_lines[2:]

    chunks: list[_Block] = []
    cur_rows: list[str] = []
    # First chunk's start_line points to the table header; subsequent chunks start
    # at their first body row's actual line number in the source file.
    cur_start_line = start_line
    cur_len = len(header_text)

    for offset, row in enumerate(body_lines):
        # `+ 2` skips the two header lines when computing the body row's 1-based line number.
        row_line_no = start_line + 2 + offset
        if cur_rows and cur_len + len(row) > max_chars:
            chunk_text = (header_text + "".join(cur_rows)).strip()
            chunks.append(
                _Block(
                    section_path=section,
                    start_line=cur_start_line,
                    end_line=row_line_no - 1,
                    text=chunk_text,
                    has_table=True,
                )
            )
            cur_rows = []
            cur_start_line = row_line_no
            cur_len = len(header_text)

        cur_rows.append(row)
        cur_len += len(row)

    if cur_rows:
        chunk_text = (header_text + "".join(cur_rows)).strip()
        chunks.append(
            _Block(
                section_path=section,
                start_line=cur_start_line,
                end_line=start_line + len(table_lines) - 1,
                text=chunk_text,
                has_table=True,
            )
        )

    return chunks


def _split_lines_block(
    block_lines: list[str],
    start_line: int,
    section: str,
    max_chars: int,
) -> list[_Block]:
    """Greedily split an oversized non-table block along line boundaries."""
    chunks: list[_Block] = []
    cur_lines: list[str] = []
    cur_start = start_line
    cur_len = 0

    for offset, line in enumerate(block_lines):
        line_no = start_line + offset
        # `if cur_lines` guarantees progress even when a single line exceeds `max_chars`.
        if cur_lines and cur_len + len(line) > max_chars:
            text = "".join(cur_lines).strip()
            if text:
                chunks.append(
                    _Block(
                        section_path=section,
                        start_line=cur_start,
                        end_line=line_no - 1,
                        text=text,
                        has_table=False,
                    )
                )
            cur_lines = []
            cur_start = line_no
            cur_len = 0
        cur_lines.append(line)
        cur_len += len(line)

    if cur_lines:
        text = "".join(cur_lines).strip()
        if text:
            chunks.append(
                _Block(
                    section_path=section,
                    start_line=cur_start,
                    end_line=start_line + len(block_lines) - 1,
                    text=text,
                    has_table=False,
                )
            )

    return chunks


def _merge_blocks(blocks: list[_Block], max_chars: int, min_chars: int) -> list[_Block]:
    """Coalesce adjacent blocks within the same section up to `max_chars`."""
    if not blocks:
        return []
    merged: list[_Block] = [blocks[0]]
    for blk in blocks[1:]:
        prev = merged[-1]
        # Never merge across heading/section boundaries so each chunk belongs to one section.
        same_section = prev.section_path == blk.section_path
        combined_text = f"{prev.text}\n\n{blk.text}"
        # Always attach a standalone heading (`prev.is_heading`) to its first following block
        # when it fits; otherwise merge only when at least one side is below `min_chars`.
        should_merge = (
            same_section
            and len(combined_text) <= max_chars
            and (prev.is_heading or len(prev.text) < min_chars or len(blk.text) < min_chars)
        )
        if should_merge:
            merged[-1] = _Block(
                section_path=prev.section_path,
                start_line=prev.start_line,
                end_line=blk.end_line,
                text=combined_text,
                has_table=prev.has_table or blk.has_table,
                # Once a heading has been combined with body text, it is no longer a bare heading.
                is_heading=False,
            )
        else:
            merged.append(blk)
    return merged
