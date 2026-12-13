"""Tests for pdf2md.cache."""

from __future__ import annotations

from pathlib import Path

from pdf2md.cache import VLMCache, VLMCacheEntry, compute_cache_key


def test_compute_cache_key_changes_with_inputs() -> None:
    k1 = compute_cache_key(b"png-a", prompt_version="v1", doc_type="hardware", model_id="m1")
    k2 = compute_cache_key(b"png-b", prompt_version="v1", doc_type="hardware", model_id="m1")
    k3 = compute_cache_key(b"png-a", prompt_version="v2", doc_type="hardware", model_id="m1")
    k4 = compute_cache_key(b"png-a", prompt_version="v1", doc_type="general", model_id="m1")
    k5 = compute_cache_key(b"png-a", prompt_version="v1", doc_type="hardware", model_id="m2")
    assert len({k1, k2, k3, k4, k5}) == 5


def test_vlm_cache_put_get_and_corrupt_entry(tmp_path: Path) -> None:
    cache = VLMCache(tmp_path)
    assert cache.get("nonexistent") is None

    entry = VLMCacheEntry(
        cache_key="abc123",
        content="| Bit | Name |\n| --- | --- |\n| 0 | EN |",
        model="qwen3.8:27b",
        doc_type="hardware",
        prompt_version="v1",
        kind="figure",
        latency_sec=1.25,
        prompt_tokens=100,
        completion_tokens=40,
        system_prompt="You are a technical document parser.",
        user_prompt="Transcribe this figure.",
    )
    path = cache.put(entry)
    assert path.is_file()

    loaded = cache.get("abc123")
    assert loaded == entry
    assert loaded.system_prompt == "You are a technical document parser."
    assert loaded.user_prompt == "Transcribe this figure."

    # Corrupt file should return None instead of crashing
    path.write_text("{not valid json", encoding="utf-8")
    assert cache.get("abc123") is None


def test_vlm_cache_allows_empty_content_for_noise_or_empty(tmp_path: Path) -> None:
    cache = VLMCache(tmp_path)
    entry = VLMCacheEntry(
        cache_key="noise123",
        content="",
        model="qwen3-vl:8b",
        doc_type="hardware",
        prompt_version="v7",
        kind="figure",
        latency_sec=0.3,
        figure_type="noise_or_empty",
        classification_reason="Blank page divider",
    )
    cache.put(entry)
    loaded = cache.get("noise123")
    assert loaded == entry
