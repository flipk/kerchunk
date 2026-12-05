"""Unit tests for `kerchunk.doc_chunker` (Markdown and plaintext chunking)."""

from kerchunk.doc_chunker import chunk_markdown, chunk_plaintext


class TestChunkMarkdown:
    def test_empty_returns_empty(self) -> None:
        assert chunk_markdown("empty.md", b"  \n\n") == []

    def test_heading_breadcrumbs_and_section_boundaries(self) -> None:
        md = (
            "# Chapter 1\n\n"
            "Intro text for chapter one.\n\n"
            "## Section 1.1\n\n"
            "Details for section 1.1.\n\n"
            "## Section 1.2\n\n"
            "Details for section 1.2.\n"
        ).encode("utf-8")
        chunks = chunk_markdown("manual.md", md, max_chars=3600, min_chars=50)
        sections = [c.section_path for c in chunks]
        assert "Chapter 1" in sections
        assert "Chapter 1 > Section 1.1" in sections
        assert "Chapter 1 > Section 1.2" in sections
        # Section boundaries must not be merged together
        assert len(chunks) == 3

    def test_large_gfm_table_repeats_header_in_every_slice(self) -> None:
        header = "| Reg | Offset | Description |\n| --- | --- | --- |\n"
        rows = "".join(f"| REG_{i} | 0x{i:04X} | Control register number {i} |\n" for i in range(25))
        md = ("# Registers\n\n" + header + rows).encode("utf-8")
        chunks = chunk_markdown("regs.md", md, max_chars=300, min_chars=50)
        table_chunks = [c for c in chunks if c.has_table]
        assert len(table_chunks) >= 2
        for tc in table_chunks:
            assert "| Reg | Offset | Description |" in tc.content
            assert "| --- | --- | --- |" in tc.content

    def test_oversized_code_fence_splits_on_lines(self) -> None:
        fence = "```c\n" + "".join(f"int var_{i} = {i};\n" for i in range(40)) + "```\n"
        chunks = chunk_markdown("code.md", fence.encode("utf-8"), max_chars=200, min_chars=50)
        assert len(chunks) >= 2
        assert chunks[0].start_line == 1


class TestChunkPlaintext:
    def test_empty_returns_empty(self) -> None:
        assert chunk_plaintext("empty.txt", b"\n  \t \n") == []

    def test_paragraph_splitting_and_merging(self) -> None:
        txt = (
            "First short paragraph.\n\n"
            "Second short paragraph.\n\n"
            "Third paragraph with enough text to exceed the minimum merge threshold easily "
            "when combined or standing on its own.\n"
        ).encode("utf-8")
        chunks = chunk_plaintext("notes.txt", txt, max_chars=120, min_chars=40)
        assert len(chunks) >= 2
        assert all(c.section_path == "Document" for c in chunks)
        assert all(not c.has_table for c in chunks)
        assert chunks[0].start_line == 1
        assert "# File: notes.txt | Section: Document" in chunks[0].embed_text

    def test_oversized_paragraph_splits_on_lines(self) -> None:
        txt = "".join(f"Line number {i} of a very long paragraph.\n" for i in range(30)).encode("utf-8")
        chunks = chunk_plaintext("long.txt", txt, max_chars=200, min_chars=50)
        assert len(chunks) >= 4
        assert chunks[0].start_line == 1
        assert chunks[-1].end_line == 30
