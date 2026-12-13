"""Content-addressed SHA-256 disk cache for Phase 2 VLM transcriptions."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class VLMCacheEntry:
    """Cached transcription record stored on disk."""

    cache_key: str
    content: str
    model: str
    doc_type: str
    prompt_version: str
    kind: str
    latency_sec: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning: str | None = None
    error: str | None = None
    image_path: str | None = None
    system_prompt: str | None = None
    user_prompt: str | None = None
    figure_type: str | None = None
    classification_reason: str | None = None


def compute_cache_key(
    image_bytes: bytes,
    *,
    prompt_version: str,
    doc_type: str,
    model_id: str,
    kind: str = "figure",
) -> str:
    """Compute a content-addressed SHA-256 cache key for a VLM work item."""
    hasher = hashlib.sha256()
    hasher.update(image_bytes)
    hasher.update(b"\x00")
    hasher.update(prompt_version.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(doc_type.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(model_id.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(kind.encode("utf-8"))
    return hasher.hexdigest()


class VLMCache:
    """Disk-backed content-addressed cache under <cache_dir>/vlm/<sha256>.json."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.root = Path(cache_dir)
        self.vlm_dir = self.root / "vlm"

    def _entry_path(self, cache_key: str) -> Path:
        return self.vlm_dir / f"{cache_key}.json"

    def get(self, cache_key: str) -> VLMCacheEntry | None:
        path = self._entry_path(cache_key)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            entry = VLMCacheEntry(
                cache_key=str(data["cache_key"]),
                content=str(data["content"]),
                model=str(data["model"]),
                doc_type=str(data["doc_type"]),
                prompt_version=str(data["prompt_version"]),
                kind=str(data.get("kind", "figure")),
                latency_sec=float(data.get("latency_sec", 0.0)),
                prompt_tokens=data.get("prompt_tokens"),
                completion_tokens=data.get("completion_tokens"),
                reasoning=data.get("reasoning"),
                error=data.get("error"),
                image_path=data.get("image_path"),
                system_prompt=data.get("system_prompt"),
                user_prompt=data.get("user_prompt"),
                figure_type=data.get("figure_type"),
                classification_reason=data.get("classification_reason"),
            )
            if entry.error or (not entry.content.strip() and entry.figure_type != "noise_or_empty"):
                logger.warning("Ignoring failed/empty cache entry %s", path)
                return None
            return entry
        except (OSError, KeyError, TypeError, ValueError) as exc:
            logger.warning("Ignoring corrupt cache entry %s: %s", path, exc)
            return None

    def put(self, entry: VLMCacheEntry) -> Path:
        if (
            not entry.error
            and not entry.content.strip()
            and entry.figure_type != "noise_or_empty"
        ):
            raise ValueError(f"Refusing to cache empty VLM transcription for {entry.cache_key}")
        self.vlm_dir.mkdir(parents=True, exist_ok=True)
        target = self._entry_path(entry.cache_key)
        payload = json.dumps(asdict(entry), indent=2, ensure_ascii=False)

        fd, tmp_name = tempfile.mkstemp(dir=self.vlm_dir, prefix=".tmp_", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_name, target)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return target
