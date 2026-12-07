"""HTTP client for OpenAI-compatible embedding, reranking, and chat endpoints.

`InferenceClient` wraps a shared `httpx.Client` connection pool and exposes the
three model operations used by kerchunk:
- `embed()`: converts text chunks or queries into dense float vectors.
- `rerank()`: optionally re-scores candidate chunks with a cross-encoder model,
  degrading gracefully to `None` on errors so search never fails.
- `chat()`: calls `/chat/completions` for multi-hop research planning and synthesis.
"""

import logging
import httpx
from .config import Config
from .telemetry import current_stage, span

log = logging.getLogger("kerchunk.client")


def _extract_usage(payload: dict, meta: dict) -> None:
    """Attach token usage counts from an OpenAI-compatible JSON payload if present."""
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return
    if isinstance(usage.get("prompt_tokens"), (int, float)):
        meta["prompt_tokens"] = int(usage["prompt_tokens"])
    if isinstance(usage.get("completion_tokens"), (int, float)):
        meta["completion_tokens"] = int(usage["completion_tokens"])


class InferenceClient:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        # Reuse a single pooled HTTP client across calls; 120s accommodates local
        # inference servers that may cold-load models on the first request.
        verify: bool | str = cfg.ca_bundle if cfg.ca_bundle else cfg.verify_ssl
        self._http = httpx.Client(timeout=120.0, verify=verify)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input string, preserving input order."""
        if not texts:
            return []
        with span("embed_http", "model", batch_size=len(texts), model=self.cfg.embed_model) as meta:
            resp = self._http.post(
                f"{self.cfg.embed_url}/embeddings",
                headers={"Authorization": f"Bearer {self.cfg.embed_api_key}"},
                json={"model": self.cfg.embed_model, "input": texts},
            )
            resp.raise_for_status()
            payload = resp.json()
            _extract_usage(payload, meta)
            # The OpenAI embeddings spec does not guarantee response items are returned
            # in input order, so sort by `index` to keep positional alignment with `texts`.
            data = sorted(payload["data"], key=lambda item: item["index"])
            return [item["embedding"] for item in data]

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]] | None:
        """Call `/rerank` if configured; returns `[(doc_index, score), ...]` or `None` on fallback."""
        if not self.cfg.rerank_model or not documents:
            return None
        with span(
            "rerank_http", "model", doc_count=len(documents), model=self.cfg.rerank_model
        ) as meta:
            try:
                resp = self._http.post(
                    f"{self.cfg.rerank_url}/rerank",
                    headers={"Authorization": f"Bearer {self.cfg.rerank_api_key}"},
                    json={
                        "model": self.cfg.rerank_model,
                        "query": query,
                        "documents": documents,
                        "top_n": top_n,
                    },
                    timeout=30.0,
                )
                resp.raise_for_status()
                payload = resp.json()
                _extract_usage(payload, meta)
                results = payload.get("results", [])
                return [(int(r["index"]), float(r["relevance_score"])) for r in results]
            except Exception as exc:
                # Treat reranker failures as non-fatal so callers fall back to hybrid DB scores.
                meta["fallback"] = True
                log.warning("Rerank request to %s/rerank failed: %s", self.cfg.rerank_url, exc)
                return None

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ) -> str:
        """Call OpenAI-compatible `/chat/completions` and return the stripped assistant text."""
        if not self.cfg.chat_model:
            raise RuntimeError("KERCHUNK_CHAT_MODEL is not configured.")
        span_meta: dict[str, object] = {"model": self.cfg.chat_model}
        stg = current_stage()
        if stg:
            span_meta["stage"] = stg
        with span("chat_http", "model", **span_meta) as meta:
            resp = self._http.post(
                f"{self.cfg.chat_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.cfg.chat_api_key}"},
                json={
                    "model": self.cfg.chat_model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
                # Synthesis prompts can produce long responses on local hardware.
                timeout=180.0,
            )
            resp.raise_for_status()
            payload = resp.json()
            _extract_usage(payload, meta)
            # Guard against providers that return `"content": null` when a response is empty.
            content = payload["choices"][0]["message"].get("content") or ""
            return content.strip()

    def close(self) -> None:
        self._http.close()
