"""Unit tests for user-configured exclusion lists, directory pruning, and live reload."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from watchdog.events import FileCreatedEvent, FileModifiedEvent, FileMovedEvent

from kerchunk.config import Config
from kerchunk.watcher import RepoIndexer


def _make_config(root: Path, ignore_patterns: tuple[str, ...] = ()) -> Config:
    db_dir = root / ".kerchunk"
    db_dir.mkdir(parents=True, exist_ok=True)
    return Config(
        root_dir=root,
        db_path=db_dir / "index.duckdb",
        doc_db_path=db_dir / "docs.duckdb",
        embed_url="http://localhost:8000/v1",
        embed_model="test-embed",
        embed_api_key="not-needed",
        rerank_url="http://localhost:8000/v1",
        rerank_model=None,
        rerank_api_key="not-needed",
        chat_url="http://localhost:8000/v1",
        chat_model=None,
        chat_api_key="not-needed",
        ignore_patterns=ignore_patterns,
    )


def _make_indexer(root: Path, ignore_patterns: tuple[str, ...] = ()) -> tuple[RepoIndexer, MagicMock, MagicMock]:
    cfg = _make_config(root, ignore_patterns=ignore_patterns)
    store = MagicMock()
    store.list_indexed_files.return_value = set()
    doc_store = MagicMock()
    doc_store.list_indexed_files.return_value = set()
    client = MagicMock()
    indexer = RepoIndexer(cfg, store, client, doc_store=doc_store)
    return indexer, store, doc_store


class TestConfigIgnorePatterns(unittest.TestCase):
    def test_from_env_parses_comma_and_newline_patterns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = {
                "KERCHUNK_IGNORE_PATTERNS": " vendor/ , *.min.js \n generated/**\n , docs/old/ ",
            }
            with patch.dict(os.environ, env, clear=False):
                cfg = Config.from_env(cwd=root)
            self.assertEqual(
                cfg.ignore_patterns,
                ("vendor/", "*.min.js", "generated/**", "docs/old/"),
            )

    def test_from_env_empty_ignore_patterns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, {"KERCHUNK_IGNORE_PATTERNS": ""}, clear=False):
                cfg = Config.from_env(cwd=root)
            self.assertEqual(cfg.ignore_patterns, ())


class TestExclusions(unittest.TestCase):
    def test_merges_gitignore_kerchunkignore_local_ignore_and_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / ".kerchunk").mkdir(parents=True, exist_ok=True)
            (root / ".gitignore").write_text("from_git/\n", encoding="utf-8")
            (root / ".kerchunkignore").write_text("vendor/\n*.gen.py\n", encoding="utf-8")
            (root / ".kerchunk" / "ignore").write_text("local_only.md\n", encoding="utf-8")

            indexer, _, _ = _make_indexer(root, ignore_patterns=("env_ignored/**",))

            self.assertIsNone(indexer._classify_path(root / "from_git" / "a.py"))
            self.assertIsNone(indexer._classify_path(root / "vendor" / "lib.py"))
            self.assertIsNone(indexer._classify_path(root / "src" / "foo.gen.py"))
            self.assertIsNone(indexer._classify_path(root / "local_only.md"))
            self.assertIsNone(indexer._classify_path(root / "env_ignored" / "nested" / "x.py"))
            self.assertIsNone(indexer._classify_path(root / "venv" / "pkg" / "mod.py"))

            self.assertEqual(indexer._classify_path(root / "src" / "app.py"), "code")
            self.assertEqual(indexer._classify_path(root / "docs" / "guide.md"), "doc")

    def test_initial_scan_prunes_ignored_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / ".kerchunkignore").write_text("vendor/\n", encoding="utf-8")
            (root / "src").mkdir()
            (root / "src" / "main.py").write_text("print('ok')\n", encoding="utf-8")
            (root / "vendor" / "deep").mkdir(parents=True)
            (root / "vendor" / "deep" / "skip.py").write_text("x = 1\n", encoding="utf-8")
            (root / "venv" / "lib").mkdir(parents=True)
            (root / "venv" / "lib" / "skip.py").write_text("y = 2\n", encoding="utf-8")

            indexer, _, _ = _make_indexer(root)
            visited_dirs: list[Path] = []
            orig_walk = os.walk

            def tracking_walk(top: Path, *args, **kwargs):
                for dirpath, dirnames, filenames in orig_walk(top, *args, **kwargs):
                    visited_dirs.append(Path(dirpath))
                    yield dirpath, dirnames, filenames

            with patch("kerchunk.watcher.os.walk", side_effect=tracking_walk):
                indexer._initial_scan()

            visited_names = {p.name for p in visited_dirs}
            self.assertNotIn("vendor", visited_names)
            self.assertNotIn("venv", visited_names)
            self.assertIn("src", visited_names)

            queued_code: list[tuple[str, Path]] = []
            while not indexer._code_queue.empty():
                queued_code.append(indexer._code_queue.get_nowait())
            self.assertEqual(
                queued_code,
                [("upsert", root / "src" / "main.py"), ("scan_done", Path())],
            )

    def test_live_reload_prunes_newly_ignored_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "src").mkdir()
            (root / "docs").mkdir()
            keep_py = root / "src" / "keep.py"
            drop_py = root / "src" / "drop.py"
            drop_md = root / "docs" / "drop.md"
            keep_py.write_text("a = 1\n", encoding="utf-8")
            drop_py.write_text("b = 2\n", encoding="utf-8")
            drop_md.write_text("# drop\n", encoding="utf-8")

            indexer, store, doc_store = _make_indexer(root)
            store.list_indexed_files.return_value = {"src/keep.py", "src/drop.py"}
            doc_store.list_indexed_files.return_value = {"docs/drop.md"}

            # Initially all are classified normally.
            self.assertEqual(indexer._classify_path(drop_py), "code")
            self.assertEqual(indexer._classify_path(drop_md), "doc")

            # Write .kerchunkignore and fire a modified event.
            ignore_file = root / ".kerchunkignore"
            ignore_file.write_text("src/drop.py\ndocs/drop.md\n", encoding="utf-8")
            indexer.on_modified(FileModifiedEvent(str(ignore_file)))

            self.assertEqual(indexer._classify_path(keep_py), "code")
            self.assertIsNone(indexer._classify_path(drop_py))
            self.assertIsNone(indexer._classify_path(drop_md))

            self.assertEqual(indexer._code_queue.get_nowait(), ("delete", drop_py))
            self.assertTrue(indexer._code_queue.empty())
            self.assertEqual(indexer._doc_queue.get_nowait(), ("delete", drop_md))
            self.assertTrue(indexer._doc_queue.empty())

    def test_live_reload_on_local_ignore_created_and_atomic_move(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            indexer, store, _ = _make_indexer(root)
            store.list_indexed_files.return_value = {"secret.py"}

            local_ignore = root / ".kerchunk" / "ignore"
            local_ignore.write_text("secret.py\n", encoding="utf-8")
            indexer.on_created(FileCreatedEvent(str(local_ignore)))
            self.assertIsNone(indexer._classify_path(root / "secret.py"))
            self.assertEqual(indexer._code_queue.get_nowait(), ("delete", root / "secret.py"))

            # Atomic save (temp file moved onto .kerchunkignore)
            ki = root / ".kerchunkignore"
            ki.write_text("other.py\n", encoding="utf-8")
            indexer.on_moved(FileMovedEvent(str(root / ".kerchunkignore.tmp"), str(ki)))
            self.assertIsNone(indexer._classify_path(root / "other.py"))


if __name__ == "__main__":
    unittest.main()
