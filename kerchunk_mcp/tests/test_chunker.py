"""Unit tests for `kerchunk.config.detect_code_language` and `kerchunk.chunker`."""

from pathlib import Path
import pytest

from kerchunk.chunker import chunk_source
from kerchunk.config import DOC_EXTENSIONS, detect_code_language


class TestDetectCodeLanguage:
    @pytest.mark.parametrize(
        "filename,expected",
        [
            ("app.py", "python"),
            ("types.pyi", "python"),
            ("main.cpp", "cpp"),
            ("main.cc", "cpp"),
            ("main.cxx", "cpp"),
            ("header.hpp", "cpp"),
            ("header.hh", "cpp"),
            ("impl.tcc", "cpp"),
            ("legacy.c", "c"),
            ("legacy.h", "c"),
            # Uppercase .C and .H intentionally remain lowercased to 'c'
            ("legacy.C", "c"),
            ("legacy.H", "c"),
            ("rules.mk", "make"),
            ("Makefile.am", "make"),
            ("Makefile", "make"),
            ("GNUmakefile", "make"),
            ("Makefile.in", "make"),
            ("Dockerfile", "dockerfile"),
            ("schema.proto", "proto"),
            ("package.json", "json"),
            ("pyproject.toml", "toml"),
            ("config.yaml", "yaml"),
            ("ci.yml", "yaml"),
            ("index.html", "html"),
            ("index.htm", "html"),
            ("style.css", "css"),
            ("config.xml", "xml"),
            ("settings.ini", "ini"),
            ("theme.cfg", "ini"),
            ("nginx.conf", "ini"),
            ("tool.pl", "perl"),
            ("Lib.pm", "perl"),
            ("config.fish", None),
            ("notes.txt", None),
            ("README.md", None),
        ],
    )
    def test_detect_code_language(self, filename: str, expected: str | None) -> None:
        assert detect_code_language(Path(filename)) == expected

    def test_doc_extensions(self) -> None:
        assert {".md", ".markdown", ".txt"}.issubset(DOC_EXTENSIONS)


class TestChunkSource:
    @pytest.mark.parametrize(
        "language,filename,source",
        [
            ("python", "mod.py", b"def add(a, b):\n    return a + b\n"),
            ("cpp", "vec.hh", b"class Vec {\npublic:\n    int size() const { return 0; }\n};\n"),
            ("make", "Makefile", b"CC = gcc\n\nall: app\n\napp: main.o\n\t$(CC) -o app main.o\n"),
            ("json", "data.json", b'{"name": "kerchunk", "enabled": true}\n'),
            ("toml", "pyproject.toml", b'[project]\nname = "kerchunk"\nversion = "0.1.0"\n'),
            ("yaml", "config.yaml", b"server:\n  host: 127.0.0.1\n  port: 8000\n"),
            ("html", "index.html", b"<!DOCTYPE html><html><body><h1>Hi</h1></body></html>\n"),
            ("css", "app.css", b"body { margin: 0; }\n.btn { color: red; }\n"),
            ("xml", "cfg.xml", b'<?xml version="1.0"?><root><item id="1">ok</item></root>\n'),
            ("dockerfile", "Dockerfile", b"FROM python:3.11-slim\nWORKDIR /app\nCOPY . .\n"),
            ("perl", "run.pl", b"sub greet {\n    my ($n) = @_;\n    print $n;\n}\n"),
            ("proto", "api.proto", b'syntax = "proto3";\n\nmessage Ping {\n  int32 seq = 1;\n}\n'),
            ("ini", "app.ini", b"[server]\nhost = 127.0.0.1\n\n[log]\nlevel = info\n"),
        ],
    )
    def test_all_languages_produce_chunks(self, language: str, filename: str, source: bytes) -> None:
        chunks = chunk_source(filename, source, language)
        assert len(chunks) >= 1
        assert chunks[0].language == language
        assert chunks[0].file_path == filename
        assert f"# File: {filename}" in chunks[0].embed_text

    def test_empty_or_whitespace_returns_empty(self) -> None:
        assert chunk_source("empty.py", b"   \n\t\n", "python") == []

    def test_unsupported_language_raises(self) -> None:
        with pytest.raises(ValueError, match="Unsupported tree-sitter language"):
            chunk_source("foo.xyz", b"hello", "not_a_lang")

    def test_python_scope_and_splitting(self) -> None:
        body = "\n".join(f"        x_{i} = {i}" for i in range(40))
        src = f"class Worker:\n    def run(self):\n{body}\n".encode("utf-8")
        chunks = chunk_source("worker.py", src, "python", max_chars=200, min_chars=50)
        assert len(chunks) >= 2
        assert any("Worker" in c.symbol_path for c in chunks)

    def test_max_ast_depth_skips_deeply_nested_file(self) -> None:
        # Deeply nested parentheses exceed a tiny max_ast_depth when forced to descend
        src = (b"(" * 40 + b"1" + b")" * 40)
        assert chunk_source("deep.py", src, "python", max_chars=10, max_ast_depth=5) == []

    def test_fallback_blank_line_splitting_and_oversized_block(self) -> None:
        big_msg = "message Big {\n" + "".join(f"  string field_{i} = {i + 1};\n" for i in range(30)) + "}\n"
        src = ('syntax = "proto3";\n\n' + big_msg + "\nmessage Small {\n  int32 id = 1;\n}\n").encode("utf-8")
        chunks = chunk_source("big.proto", src, "proto", max_chars=200, min_chars=40)
        assert len(chunks) >= 3
        assert chunks[0].start_line == 1
        assert all(c.language == "proto" for c in chunks)
