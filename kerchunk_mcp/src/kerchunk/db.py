"""DuckDB-backed persistent vector stores for source code and Markdown chunks.

Provides two parallel store classes backed by separate `.duckdb` files inside
`.kerchunk/`:
- `VectorStore` (`index.duckdb`): stores AST-chunked source code with language
  and symbol-path metadata.
- `DocVectorStore` (`docs.duckdb`): stores Markdown documentation chunks with
  section breadcrumbs and a `has_table` flag.

Key design details:
- Thread safety: DuckDB connections are not safe for concurrent access across
  threads, so every query/write acquires a per-store `threading.Lock` (the MCP
  server thread runs searches while background watcher threads write updates).
- Atomic re-indexing: `replace_file_chunks()` wraps chunk deletion, insertion,
  and SHA-256 metadata upsert in a single SQL transaction.
- Hybrid search: combines DuckDB's native `list_cosine_similarity()` with an
  additive lexical bonus (`+0.08` per matched keyword) so exact identifiers,
  error codes, and register names rank alongside semantic matches.
"""

from contextlib import contextmanager
from pathlib import Path
import threading
from typing import Iterator
import duckdb
from .chunker import CodeChunk
from .doc_chunker import DocChunk
from .telemetry import span


@contextmanager
def _locked(lock: threading.Lock) -> Iterator[None]:
    """Acquire `lock` while timing lock contention separately from SQL execution."""
    with span("db_lock_wait", "db_io"):
        lock.acquire()
    try:
        yield
    finally:
        lock.release()


class VectorStore:
    def __init__(self, db_path: Path, *, read_only: bool = False) -> None:
        self.db_path = db_path
        self.read_only = read_only
        if read_only and not db_path.exists():
            raise FileNotFoundError(f"Code index database not found: {db_path}")
        # Serialize all access to `_conn` across the server thread and watcher worker thread.
        self._lock = threading.Lock()
        self._conn = duckdb.connect(str(db_path), read_only=read_only)
        if not read_only:
            self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS indexed_files (
                    file_path VARCHAR PRIMARY KEY,
                    sha256 VARCHAR NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS code_chunks (
                    chunk_id VARCHAR PRIMARY KEY,
                    file_path VARCHAR NOT NULL,
                    language VARCHAR NOT NULL,
                    symbol_path VARCHAR NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    content VARCHAR NOT NULL,
                    embedding FLOAT[] NOT NULL
                );
            """)
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_file ON code_chunks(file_path);")

    def get_file_hash(self, file_path: str) -> str | None:
        with _locked(self._lock):
            with span("db_hash_check", "db_io"):
                row = self._conn.execute(
                    "SELECT sha256 FROM indexed_files WHERE file_path = ?", [file_path]
                ).fetchone()
                return row[0] if row else None

    def replace_file_chunks(
        self,
        file_path: str,
        sha256: str,
        chunks: list[CodeChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Atomically replace all stored chunks and the SHA-256 hash for a single file."""
        with _locked(self._lock):
            with span("db_write", "db_io", chunk_count=len(chunks)):
                # Explicit transaction ensures readers never see a file mid-update
                # (with old chunks deleted before new ones are inserted).
                self._conn.execute("BEGIN TRANSACTION")
                try:
                    self._conn.execute("DELETE FROM code_chunks WHERE file_path = ?", [file_path])
                    if chunks:
                        rows = [
                            (
                                # Append `idx` to guarantee uniqueness even if two chunks
                                # happen to share the same start/end line range.
                                f"{c.file_path}:{c.start_line}:{c.end_line}:{idx}",
                                c.file_path,
                                c.language,
                                c.symbol_path,
                                c.start_line,
                                c.end_line,
                                c.content,
                                emb,
                            )
                            for idx, (c, emb) in enumerate(zip(chunks, embeddings))
                        ]
                        self._conn.executemany(
                            "INSERT INTO code_chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            rows,
                        )
                    # Upsert the file's content hash so unchanged files are skipped on restart.
                    self._conn.execute(
                        """
                        INSERT INTO indexed_files (file_path, sha256, chunk_count, updated_at)
                        VALUES (?, ?, ?, now())
                        ON CONFLICT (file_path) DO UPDATE SET
                            sha256 = excluded.sha256,
                            chunk_count = excluded.chunk_count,
                            updated_at = excluded.updated_at
                        """,
                        [file_path, sha256, len(chunks)],
                    )
                    self._conn.execute("COMMIT")
                except Exception:
                    self._conn.execute("ROLLBACK")
                    raise

    def delete_file(self, file_path: str) -> None:
        with _locked(self._lock):
            with span("db_write", "db_io", chunk_count=0):
                self._conn.execute("DELETE FROM code_chunks WHERE file_path = ?", [file_path])
                self._conn.execute("DELETE FROM indexed_files WHERE file_path = ?", [file_path])

    def list_indexed_files(self) -> set[str]:
        with self._lock:
            rows = self._conn.execute("SELECT file_path FROM indexed_files").fetchall()
            return {r[0] for r in rows}

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def search(
        self,
        query_embedding: list[float],
        keyword_terms: list[str],
        limit: int = 20,
        language: str | None = None,
        path_prefix: str | None = None,
    ) -> list[dict]:
        """Run hybrid vector cosine similarity + lexical substring boost search."""
        # Guard against dimension mismatches (e.g., if the user changed embedding models
        # without wiping `.kerchunk/`), which would otherwise make `list_cosine_similarity` error.
        where_clauses = ["length(embedding) = ?"]
        where_params: list = [len(query_embedding)]

        if language:
            where_clauses.append("language = ?")
            where_params.append(language.lower())
        if path_prefix:
            where_clauses.append("starts_with(file_path, ?)")
            where_params.append(path_prefix)

        # Lexical boost rewards exact identifier/error-code hits alongside cosine similarity.
        # Capped at 6 terms so long queries cannot overwhelm the semantic similarity score.
        lexical_expr = "0.0"
        lexical_params: list = []
        if keyword_terms:
            term_checks = []
            for term in keyword_terms[:6]:
                term_checks.append("CASE WHEN contains(lower(content), ?) THEN 0.08 ELSE 0.0 END")
                lexical_params.append(term.lower())
            lexical_expr = "(" + " + ".join(term_checks) + ")"

        sql = f"""
            SELECT
                file_path,
                language,
                symbol_path,
                start_line,
                end_line,
                content,
                list_cosine_similarity(embedding, ?::FLOAT[]) AS vec_score,
                (list_cosine_similarity(embedding, ?::FLOAT[]) + {lexical_expr}) AS hybrid_score
            FROM code_chunks
            WHERE {' AND '.join(where_clauses)}
            ORDER BY hybrid_score DESC
            LIMIT ?
        """
        # Parameter order must match `?` placeholders left-to-right:
        # SELECT vec_score, SELECT hybrid_score vec, SELECT lexical terms, WHERE clauses, LIMIT.
        full_params = [query_embedding, query_embedding, *lexical_params, *where_params, limit]

        with _locked(self._lock):
            with span("db_search", "db_io", candidate_limit=limit) as meta:
                rows = self._conn.execute(sql, full_params).fetchall()
                meta["result_count"] = len(rows)

        return [
            {
                "file_path": r[0],
                "language": r[1],
                "symbol_path": r[2],
                "start_line": r[3],
                "end_line": r[4],
                "content": r[5],
                "vec_score": float(r[6]),
                "score": float(r[7]),
            }
            for r in rows
        ]

    def stats(self) -> dict[str, int]:
        with self._lock:
            files = self._conn.execute("SELECT COUNT(*) FROM indexed_files").fetchone()[0]
            chunks = self._conn.execute("SELECT COUNT(*) FROM code_chunks").fetchone()[0]
            return {"indexed_files": files, "total_chunks": chunks}


class DocVectorStore:
    """DuckDB vector store for Markdown documentation chunks (mirrors `VectorStore`)."""

    def __init__(self, db_path: Path, *, read_only: bool = False) -> None:
        self.db_path = db_path
        self.read_only = read_only
        if read_only and not db_path.exists():
            raise FileNotFoundError(f"Documentation index database not found: {db_path}")
        self._lock = threading.Lock()
        self._conn = duckdb.connect(str(db_path), read_only=read_only)
        if not read_only:
            self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS indexed_files (
                    file_path VARCHAR PRIMARY KEY,
                    sha256 VARCHAR NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS doc_chunks (
                    chunk_id VARCHAR PRIMARY KEY,
                    file_path VARCHAR NOT NULL,
                    section_path VARCHAR NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    has_table BOOLEAN NOT NULL,
                    content VARCHAR NOT NULL,
                    embedding FLOAT[] NOT NULL
                );
            """)
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_doc_chunks_file ON doc_chunks(file_path);")

    def get_file_hash(self, file_path: str) -> str | None:
        with _locked(self._lock):
            with span("db_hash_check", "db_io"):
                row = self._conn.execute(
                    "SELECT sha256 FROM indexed_files WHERE file_path = ?", [file_path]
                ).fetchone()
                return row[0] if row else None

    def replace_file_chunks(
        self,
        file_path: str,
        sha256: str,
        chunks: list[DocChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Atomically replace all stored documentation chunks and hash for a single file."""
        with _locked(self._lock):
            with span("db_write", "db_io", chunk_count=len(chunks)):
                self._conn.execute("BEGIN TRANSACTION")
                try:
                    self._conn.execute("DELETE FROM doc_chunks WHERE file_path = ?", [file_path])
                    if chunks:
                        rows = [
                            (
                                f"{c.file_path}:{c.start_line}:{c.end_line}:{idx}",
                                c.file_path,
                                c.section_path,
                                c.start_line,
                                c.end_line,
                                c.has_table,
                                c.content,
                                emb,
                            )
                            for idx, (c, emb) in enumerate(zip(chunks, embeddings))
                        ]
                        self._conn.executemany(
                            "INSERT INTO doc_chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            rows,
                        )
                    self._conn.execute(
                        """
                        INSERT INTO indexed_files (file_path, sha256, chunk_count, updated_at)
                        VALUES (?, ?, ?, now())
                        ON CONFLICT (file_path) DO UPDATE SET
                            sha256 = excluded.sha256,
                            chunk_count = excluded.chunk_count,
                            updated_at = excluded.updated_at
                        """,
                        [file_path, sha256, len(chunks)],
                    )
                    self._conn.execute("COMMIT")
                except Exception:
                    self._conn.execute("ROLLBACK")
                    raise

    def delete_file(self, file_path: str) -> None:
        with _locked(self._lock):
            with span("db_write", "db_io", chunk_count=0):
                self._conn.execute("DELETE FROM doc_chunks WHERE file_path = ?", [file_path])
                self._conn.execute("DELETE FROM indexed_files WHERE file_path = ?", [file_path])

    def list_indexed_files(self) -> set[str]:
        with self._lock:
            rows = self._conn.execute("SELECT file_path FROM indexed_files").fetchall()
            return {r[0] for r in rows}

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def search(
        self,
        query_embedding: list[float],
        keyword_terms: list[str],
        limit: int = 20,
        path_prefix: str | None = None,
        section: str | None = None,
    ) -> list[dict]:
        """Run hybrid vector + lexical search over doc chunks, optionally filtered by section."""
        where_clauses = ["length(embedding) = ?"]
        where_params: list = [len(query_embedding)]

        if path_prefix:
            where_clauses.append("starts_with(file_path, ?)")
            where_params.append(path_prefix)
        if section:
            where_clauses.append("contains(lower(section_path), ?)")
            where_params.append(section.lower())

        # Unlike code search, match lexical terms against both body `content` and
        # `section_path` (up to 8 terms) so register/chapter names in headings get boosted.
        lexical_expr = "0.0"
        lexical_params: list = []
        if keyword_terms:
            term_checks = []
            for term in keyword_terms[:8]:
                term_checks.append(
                    "CASE WHEN contains(lower(content), ?) OR contains(lower(section_path), ?) THEN 0.08 ELSE 0.0 END"
                )
                lowered = term.lower()
                lexical_params.extend([lowered, lowered])
            lexical_expr = "(" + " + ".join(term_checks) + ")"

        sql = f"""
            SELECT
                file_path,
                section_path,
                start_line,
                end_line,
                has_table,
                content,
                list_cosine_similarity(embedding, ?::FLOAT[]) AS vec_score,
                (list_cosine_similarity(embedding, ?::FLOAT[]) + {lexical_expr}) AS hybrid_score
            FROM doc_chunks
            WHERE {' AND '.join(where_clauses)}
            ORDER BY hybrid_score DESC
            LIMIT ?
        """
        full_params = [query_embedding, query_embedding, *lexical_params, *where_params, limit]

        with _locked(self._lock):
            with span("db_search", "db_io", candidate_limit=limit) as meta:
                rows = self._conn.execute(sql, full_params).fetchall()
                meta["result_count"] = len(rows)

        return [
            {
                "file_path": r[0],
                "section_path": r[1],
                "start_line": r[2],
                "end_line": r[3],
                "has_table": bool(r[4]),
                "content": r[5],
                "vec_score": float(r[6]),
                "score": float(r[7]),
            }
            for r in rows
        ]

    def stats(self) -> dict[str, int]:
        with self._lock:
            files = self._conn.execute("SELECT COUNT(*) FROM indexed_files").fetchone()[0]
            chunks = self._conn.execute("SELECT COUNT(*) FROM doc_chunks").fetchone()[0]
            return {"indexed_files": files, "total_chunks": chunks}
