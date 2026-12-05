"""Unit tests for `kerchunk.research` helpers and multi-hop pipelines."""

from pathlib import Path
from unittest.mock import MagicMock

from kerchunk.chunker import CodeChunk
from kerchunk.config import Config
from kerchunk.db import DocVectorStore, VectorStore
from kerchunk.doc_chunker import DocChunk
from kerchunk.research import CodeResearcher, DocResearcher, _parse_json_list, extract_doc_tokens


def _make_config(tmp_path: Path) -> Config:
    return Config(
        root_dir=tmp_path,
        db_path=tmp_path / "index.duckdb",
        doc_db_path=tmp_path / "docs.duckdb",
        embed_url="http://localhost:8000/v1",
        embed_model="embed",
        embed_api_key="k",
        rerank_url="http://localhost:8000/v1",
        rerank_model=None,
        rerank_api_key="k",
        chat_url="http://localhost:8000/v1",
        chat_model="chat",
        chat_api_key="k",
    )


def test_extract_doc_tokens_handles_hex_compounds_and_stopwords() -> None:
    tokens = extract_doc_tokens("What is the reset value of UART0.CR1 at 0x40013800 for ERR-42?")
    assert "UART0.CR1" in tokens
    assert "0x40013800" in tokens
    assert "ERR-42" in tokens
    assert "reset" in tokens
    assert "the" not in [t.lower() for t in tokens]
    assert "what" not in [t.lower() for t in tokens]


def test_parse_json_list_handles_fences_and_think_tags() -> None:
    assert _parse_json_list('["q1", "q2"]') == ["q1", "q2"]
    assert _parse_json_list('<think>reasoning [ignored]</think>\n```json\n["a", "b"]\n```') == ["a", "b"]
    assert _parse_json_list("no json here") == []
    assert _parse_json_list("[invalid json]") == []


def test_code_researcher_end_to_end(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    store = VectorStore(cfg.db_path)
    try:
        chunk = CodeChunk(
            file_path="src/auth.py",
            language="python",
            symbol_path="login",
            start_line=1,
            end_line=5,
            content="def login(user): return True",
            embed_text="# File: src/auth.py\ndef login(user): return True",
        )
        store.replace_file_chunks("src/auth.py", "h1", [chunk], [[1.0, 0.0]])

        client = MagicMock()
        client.embed.side_effect = lambda texts: [[1.0, 0.0] for _ in texts]
        # 1) decompose -> ["login"], 2) gap check -> [], 3) synthesis -> answer
        client.chat.side_effect = ['["login"]', "[]", "Login is implemented in `src/auth.py:1-5`."]

        researcher = CodeResearcher(cfg, store, client)
        answer = researcher.run("How does login work?", max_hops=2)
        assert "src/auth.py:1-5" in answer
        assert client.chat.call_count == 3
    finally:
        store.close()


def test_doc_researcher_end_to_end(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    doc_store = DocVectorStore(cfg.doc_db_path)
    try:
        chunk = DocChunk(
            file_path="docs/manual.md",
            section_path="12 UART > 12.4 CR1",
            start_line=10,
            end_line=20,
            has_table=True,
            content="CR1 reset value is 0x0000.",
            embed_text="# File: docs/manual.md\nCR1 reset value is 0x0000.",
        )
        doc_store.replace_file_chunks("docs/manual.md", "h1", [chunk], [[1.0, 0.0]])

        client = MagicMock()
        client.embed.side_effect = lambda texts: [[1.0, 0.0] for _ in texts]
        client.chat.side_effect = ['["UART CR1 reset"]', "[]", "Reset value is `0x0000` (`docs/manual.md:10-20`)."]

        researcher = DocResearcher(cfg, doc_store, client)
        answer = researcher.run("What is the UART CR1 reset value?", max_hops=2)
        assert "0x0000" in answer
        assert client.chat.call_count == 3
    finally:
        doc_store.close()
