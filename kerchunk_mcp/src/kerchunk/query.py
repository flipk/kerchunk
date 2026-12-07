"""Shared single-hop search, reranking, and Markdown formatting helpers.

Used by both the MCP server (`server.py`) and the command-line tool (`cli.py`)
so both interfaces produce identical retrieval ranking and output formatting.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .research import extract_doc_tokens
from .telemetry import span

if TYPE_CHECKING:
    from .client import InferenceClient
    from .config import Config
    from .db import DocVectorStore, VectorStore


def _apply_rerank(
    cfg: Config,
    client: InferenceClient,
    query: str,
    candidates: list[dict],
    limit: int,
) -> list[dict]:
    """Rerank candidates when a reranker model is configured, then truncate to `limit`."""
    if cfg.rerank_model and len(candidates) > 1:
        reranked = client.rerank(query, [c["content"] for c in candidates], top_n=limit)
        if reranked:
            return [
                {**candidates[idx], "score": score}
                for idx, score in reranked
                if 0 <= idx < len(candidates)
            ]
    return candidates[:limit]


def search_code_hits(
    cfg: Config,
    store: VectorStore,
    client: InferenceClient,
    query: str,
    *,
    limit: int = 8,
    language: str | None = None,
    path_prefix: str | None = None,
) -> list[dict]:
    """Run hybrid semantic + lexical code search with optional cross-encoder reranking."""
    query_vec = client.embed([query])[0]
    with span("tokenize", "python_cpu"):
        tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", query)
    # Over-fetch 3x (at least 24) when a reranker is active so the cross-encoder
    # can promote relevant hits that ranked lower under bi-encoder similarity alone.
    candidate_limit = max(limit * 3, 24) if cfg.rerank_model else limit

    candidates = store.search(
        query_embedding=query_vec,
        keyword_terms=tokens,
        limit=candidate_limit,
        language=language,
        path_prefix=path_prefix,
    )
    if not candidates:
        return []
    return _apply_rerank(cfg, client, query, candidates, limit)


def format_code_hits(hits: list[dict]) -> str:
    """Format code search hits into Markdown blocks with file:line citations."""
    with span("format_output", "python_cpu"):
        blocks: list[str] = []
        for idx, hit in enumerate(hits, start=1):
            blocks.append(
                f"### [{idx}] {hit['file_path']}:{hit['start_line']}-{hit['end_line']} "
                f"(scope: `{hit['symbol_path']}`, score: {hit['score']:.3f})\n"
                f"```{hit['language']}\n{hit['content']}\n```"
            )
        return "\n\n".join(blocks)


def search_doc_hits(
    cfg: Config,
    doc_store: DocVectorStore,
    client: InferenceClient,
    query: str,
    *,
    limit: int = 8,
    path_prefix: str | None = None,
    section: str | None = None,
) -> list[dict]:
    """Run hybrid semantic + lexical documentation search with optional reranking."""
    query_vec = client.embed([query])[0]
    with span("tokenize", "python_cpu"):
        tokens = extract_doc_tokens(query)
    candidate_limit = max(limit * 3, 24) if cfg.rerank_model else limit

    candidates = doc_store.search(
        query_embedding=query_vec,
        keyword_terms=tokens,
        limit=candidate_limit,
        path_prefix=path_prefix,
        section=section,
    )
    if not candidates:
        return []
    return _apply_rerank(cfg, client, query, candidates, limit)


def format_doc_hits(hits: list[dict]) -> str:
    """Format documentation search hits into Markdown blocks with section citations."""
    with span("format_output", "python_cpu"):
        blocks: list[str] = []
        for idx, hit in enumerate(hits, start=1):
            table_tag = ", table" if hit["has_table"] else ""
            blocks.append(
                f"### [{idx}] {hit['file_path']}:{hit['start_line']}-{hit['end_line']} "
                f"(section: `{hit['section_path']}`{table_tag}, score: {hit['score']:.3f})\n"
                f"{hit['content']}"
            )
        return "\n\n".join(blocks)
