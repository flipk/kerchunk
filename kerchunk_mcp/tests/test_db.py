"""Unit tests for DuckDB-backed `VectorStore` and `DocVectorStore`."""

from pathlib import Path

from kerchunk.chunker import CodeChunk
from kerchunk.db import DocVectorStore, VectorStore
from kerchunk.doc_chunker import DocChunk


class TestVectorStore:
    def test_upsert_search_filters_and_delete(self, tmp_path: Path) -> None:
        store = VectorStore(tmp_path / "index.duckdb")
        try:
            c1 = CodeChunk(
                file_path="src/auth.py",
                language="python",
                symbol_path="verify_token",
                start_line=1,
                end_line=10,
                content="def verify_token(tok): return True",
                embed_text="# File: src/auth.py\ndef verify_token(tok): return True",
            )
            c2 = CodeChunk(
                file_path="lib/net.cc",
                language="cpp",
                symbol_path="Socket::connect",
                start_line=5,
                end_line=20,
                content="void Socket::connect() {}",
                embed_text="# File: lib/net.cc\nvoid Socket::connect() {}",
            )
            store.replace_file_chunks("src/auth.py", "hash1", [c1], [[1.0, 0.0, 0.0]])
            store.replace_file_chunks("lib/net.cc", "hash2", [c2], [[0.0, 1.0, 0.0]])

            assert store.get_file_hash("src/auth.py") == "hash1"
            assert store.get_file_hash("missing.py") is None
            assert store.list_indexed_files() == {"src/auth.py", "lib/net.cc"}
            assert store.stats() == {"indexed_files": 2, "total_chunks": 2}

            # Vector similarity ranks c1 first
            hits = store.search([1.0, 0.0, 0.0], keyword_terms=["verify_token"], limit=5)
            assert len(hits) == 2
            assert hits[0]["file_path"] == "src/auth.py"

            # Language filter
            cpp_hits = store.search([1.0, 0.0, 0.0], keyword_terms=[], limit=5, language="cpp")
            assert [h["file_path"] for h in cpp_hits] == ["lib/net.cc"]

            # Path prefix filter
            src_hits = store.search([0.0, 1.0, 0.0], keyword_terms=[], limit=5, path_prefix="src/")
            assert [h["file_path"] for h in src_hits] == ["src/auth.py"]

            # Delete file
            store.delete_file("src/auth.py")
            assert store.get_file_hash("src/auth.py") is None
            assert store.stats() == {"indexed_files": 1, "total_chunks": 1}
        finally:
            store.close()


class TestDocVectorStore:
    def test_upsert_search_section_filter_and_delete(self, tmp_path: Path) -> None:
        store = DocVectorStore(tmp_path / "docs.duckdb")
        try:
            d1 = DocChunk(
                file_path="docs/uart.md",
                section_path="12 UART > 12.4 Register Map",
                start_line=10,
                end_line=25,
                has_table=True,
                content="| UART_CR1 | 0x00 | Control register |",
                embed_text="# File: docs/uart.md\n| UART_CR1 | 0x00 | Control register |",
            )
            d2 = DocChunk(
                file_path="notes/todo.txt",
                section_path="Document",
                start_line=1,
                end_line=5,
                has_table=False,
                content="Remember to check DMA reset values.",
                embed_text="# File: notes/todo.txt\nRemember to check DMA reset values.",
            )
            store.replace_file_chunks("docs/uart.md", "h1", [d1], [[1.0, 0.0]])
            store.replace_file_chunks("notes/todo.txt", "h2", [d2], [[0.0, 1.0]])

            assert store.get_file_hash("docs/uart.md") == "h1"
            assert store.list_indexed_files() == {"docs/uart.md", "notes/todo.txt"}
            assert store.stats() == {"indexed_files": 2, "total_chunks": 2}

            # Section filter
            reg_hits = store.search([0.5, 0.5], keyword_terms=["UART_CR1"], limit=5, section="register map")
            assert len(reg_hits) == 1
            assert reg_hits[0]["file_path"] == "docs/uart.md"
            assert reg_hits[0]["has_table"] is True

            # Path prefix filter
            txt_hits = store.search([1.0, 0.0], keyword_terms=[], limit=5, path_prefix="notes/")
            assert [h["file_path"] for h in txt_hits] == ["notes/todo.txt"]

            store.delete_file("notes/todo.txt")
            assert store.stats() == {"indexed_files": 1, "total_chunks": 1}
        finally:
            store.close()
