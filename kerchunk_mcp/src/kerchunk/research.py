"""Multi-hop RAG research pipelines for source code and technical documentation.

`CodeResearcher` and `DocResearcher` implement an iterative Plan -> Retrieve ->
Gap-Check -> Synthesize loop using an OpenAI-compatible chat model:
1. Query decomposition: asks the LLM to break a complex question into 2-4
   focused search queries.
2. Hybrid retrieval + optional reranking: embeds all sub-queries in one batch,
   queries DuckDB with vector + lexical scoring, optionally reranks an
   over-fetched candidate pool, and deduplicates overlapping hits.
3. Multi-hop gap analysis: shows the top evidence to the LLM to identify missing
   symbols, callers, or cross-referenced sections, running follow-up searches
   until `max_hops` is reached or no gaps remain.
4. Synthesis: formats the highest-scoring evidence within a character budget and
   produces a grounded answer with exact `file:line` (and section) citations.
"""

import json
import re
from .client import InferenceClient
from .config import Config
from .db import DocVectorStore, VectorStore
from .telemetry import record_meta, span, stage

# Three-stage system prompts for code research (plan -> gap check -> synthesis).
_DECOMPOSE_PROMPT = """You are a code search planner. Given a developer's question about a codebase, generate 2 to 4 focused search queries to locate the relevant implementations, data structures, and call paths.
Include both conceptual descriptions and likely function/class/variable names.
Respond ONLY with a JSON array of strings, e.g. ["query one", "query two"]."""

_GAP_PROMPT = """You are analyzing retrieved code snippets to answer a developer's question.
Identify if key referenced functions, types, interfaces, or callers are missing from the context.
If enough context is present to answer accurately, respond ONLY with: []
Otherwise, respond ONLY with a JSON array of 1 to 2 targeted follow-up search queries for the missing symbols or files."""

_SYNTHESIS_PROMPT = """You are a senior software engineer answering a codebase architecture question using ONLY the provided code chunks.
Rules:
1. Cite exact file paths and line ranges (e.g., `src/auth/session.py:42-88`) for every claim.
2. Trace execution flow, data structures, and edge cases clearly and concisely.
3. If the retrieved snippets do not contain enough evidence for part of the question, state what is missing rather than guessing."""

# Parallel three-stage system prompts tailored for hardware manuals and specs.
_DOC_DECOMPOSE_PROMPT = """You are a technical documentation search planner. Given a question about hardware manuals, datasheets, protocol specifications, or project documentation, generate 2 to 4 focused search queries.
Include both conceptual descriptions and exact register names, bitfield names, hex addresses, opcodes, or section titles where relevant.
Respond ONLY with a JSON array of strings, e.g. ["query one", "query two"]."""

_DOC_GAP_PROMPT = """You are analyzing retrieved documentation snippets to answer a technical specification question.
Identify if key cross-referenced sections, register bitfield definitions, reset values, timing constraints, or error codes are missing from the context.
If enough context is present to answer accurately, respond ONLY with: []
Otherwise, respond ONLY with a JSON array of 1 to 2 targeted follow-up search queries for the missing sections or identifiers."""

_DOC_SYNTHESIS_PROMPT = """You are a senior systems engineer answering a technical documentation question using ONLY the provided documentation chunks.
Rules:
1. Cite exact file paths, line ranges, and section breadcrumbs (e.g., `docs/manual.md:412-458` — `12 UART > 12.4 Register Map`) for every claim.
2. Preserve register names, bit ranges, hex addresses, reset values, and protocol constraints verbatim.
3. If the retrieved snippets do not contain enough evidence for part of the question, state what is missing rather than guessing."""

# Common English function words excluded from lexical boosting in doc searches.
_DOC_STOPWORDS: frozenset[str] = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "will", "what", "when", "where",
    "which", "how", "does", "into", "about", "using", "used", "use", "its",
})


def extract_doc_tokens(query: str) -> list[str]:
    """Extract technical terms including hex addresses, dotted/hyphenated IDs, and short register names."""
    # Three-branch pattern (ordered most-specific first):
    # 1. `0x[0-9a-fA-F]+`                      -> hex addresses/masks (e.g. 0x40013800)
    # 2. `[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)+`  -> compound IDs (e.g. UART0.CR1, ERR-42, v1.2)
    # 3. `[A-Za-z_][A-Za-z0-9_]{1,}`           -> 2+ char identifiers/acronyms (e.g. TX, DMA_EN)
    raw = re.findall(
        r"0x[0-9a-fA-F]+|[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)+|[A-Za-z_][A-Za-z0-9_]{1,}",
        query,
    )
    seen: set[str] = set()
    tokens: list[str] = []
    for tok in raw:
        low = tok.lower()
        if low in _DOC_STOPWORDS or low in seen:
            continue
        seen.add(low)
        tokens.append(tok)
    return tokens


def _parse_json_list(raw: str) -> list[str]:
    """Extract a JSON list of strings even if wrapped in markdown fences or `<think>` tags."""
    with span("parse_json", "python_cpu"):
        # Reasoning models (e.g. Qwen3, DeepSeek-R1) may emit `<think>...</think>` reasoning
        # blocks before the JSON answer; strip them before searching for the `[...]` array.
        cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        match = re.search(r"\[.*?\]", cleaned, flags=re.DOTALL)
        if not match:
            return []
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except json.JSONDecodeError:
            pass
        return []


class CodeResearcher:
    def __init__(self, cfg: Config, store: VectorStore, client: InferenceClient) -> None:
        self.cfg = cfg
        self.store = store
        self.client = client

    def _retrieve_for_queries(
        self,
        queries: list[str],
        per_query_limit: int = 6,
        language: str | None = None,
        path_prefix: str | None = None,
    ) -> list[dict]:
        """Embed `queries` in one batch, search/rerank each, and return deduplicated hits."""
        if not queries:
            return []
        embeddings = self.client.embed(queries)
        deduped: dict[str, dict] = {}

        for query, q_vec in zip(queries, embeddings):
            # Extract identifier-like tokens (3+ chars) for DuckDB's lexical boost.
            tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", query)
            # Over-fetch candidates when a reranker is enabled so the cross-encoder
            # has a broader pool to re-score before trimming to `per_query_limit`.
            cand_limit = max(per_query_limit * 2, 16) if self.cfg.rerank_model else per_query_limit
            hits = self.store.search(
                query_embedding=q_vec,
                keyword_terms=tokens,
                limit=cand_limit,
                language=language,
                path_prefix=path_prefix,
            )
            if self.cfg.rerank_model and len(hits) > 1:
                reranked = self.client.rerank(query, [h["content"] for h in hits], top_n=per_query_limit)
                if reranked:
                    hits = [
                        {**hits[idx], "score": score}
                        for idx, score in reranked
                        if 0 <= idx < len(hits)
                    ]
                else:
                    hits = hits[:per_query_limit]
            else:
                hits = hits[:per_query_limit]

            # Deduplicate identical chunks retrieved by multiple sub-queries, keeping the best score.
            with span("dedup_rank", "python_cpu"):
                for hit in hits:
                    key = f"{hit['file_path']}:{hit['start_line']}:{hit['end_line']}"
                    if key not in deduped or hit["score"] > deduped[key]["score"]:
                        deduped[key] = hit

        with span("dedup_rank", "python_cpu"):
            return sorted(deduped.values(), key=lambda h: h["score"], reverse=True)

    @staticmethod
    def _format_context(chunks: list[dict], max_total_chars: int = 36000) -> str:
        """Render chunks into Markdown code fences up to a character budget."""
        with span("format_context", "python_cpu", evidence_chunks=len(chunks)):
            blocks: list[str] = []
            used = 0
            for c in chunks:
                block = (
                    f"### {c['file_path']}:{c['start_line']}-{c['end_line']} "
                    f"(scope: `{c['symbol_path']}`)\n"
                    f"```{c['language']}\n{c['content']}\n```"
                )
                # Stop once adding the next chunk would exceed the prompt context budget.
                if used + len(block) > max_total_chars:
                    break
                blocks.append(block)
                used += len(block)
            return "\n\n".join(blocks)

    def run(
        self,
        question: str,
        max_hops: int = 2,
        language: str | None = None,
        path_prefix: str | None = None,
    ) -> str:
        """Execute multi-hop code research and return a cited architectural explanation."""
        # Step 1: Decompose question into targeted sub-queries (fall back to raw question on parse failure).
        with stage("decompose"):
            raw_plan = self.client.chat(
                [
                    {"role": "system", "content": _DECOMPOSE_PROMPT},
                    {"role": "user", "content": question},
                ],
                temperature=0.1,
                max_tokens=1024,
            )
        sub_queries = _parse_json_list(raw_plan)[:4] or [question]
        record_meta(sub_queries=len(sub_queries))

        # Hop 1: Initial retrieval across all planned sub-queries.
        evidence: dict[str, dict] = {}
        for hit in self._retrieve_for_queries(sub_queries, per_query_limit=6, language=language, path_prefix=path_prefix):
            key = f"{hit['file_path']}:{hit['start_line']}:{hit['end_line']}"
            evidence[key] = hit

        if not evidence:
            record_meta(evidence_chunks=0)
            return "No relevant code chunks were found in the index to answer this question."

        # Hop 2+: Gap detection and follow-up retrieval (`max_hops - 1` because Hop 1 already ran).
        for hop_idx in range(1, max(0, max_hops - 1) + 1):
            ranked = sorted(evidence.values(), key=lambda h: h["score"], reverse=True)[:14]
            context_preview = self._format_context(ranked, max_total_chars=24000)
            with stage(f"gap_hop_{hop_idx}"):
                raw_gaps = self.client.chat(
                    [
                        {"role": "system", "content": _GAP_PROMPT},
                        {
                            "role": "user",
                            "content": f"Question: {question}\n\nRetrieved Snippets:\n{context_preview}",
                        },
                    ],
                    temperature=0.1,
                    max_tokens=1024,
                )
            followup_queries = _parse_json_list(raw_gaps)[:2]
            if not followup_queries:
                # Model reported `[]` (sufficient context); stop hopping early.
                break
            for hit in self._retrieve_for_queries(
                followup_queries, per_query_limit=5, language=language, path_prefix=path_prefix
            ):
                key = f"{hit['file_path']}:{hit['start_line']}:{hit['end_line']}"
                if key not in evidence or hit["score"] > evidence[key]["score"]:
                    evidence[key] = hit

        # Final Step: Synthesize architectural answer with exact file:line citations.
        record_meta(evidence_chunks=len(evidence))
        final_chunks = sorted(evidence.values(), key=lambda h: h["score"], reverse=True)[:18]
        final_context = self._format_context(final_chunks, max_total_chars=36000)
        with stage("synthesis"):
            answer = self.client.chat(
                [
                    {"role": "system", "content": _SYNTHESIS_PROMPT},
                    {
                        "role": "user",
                        "content": f"Question: {question}\n\nCode Context:\n{final_context}",
                    },
                ],
                temperature=0.1,
                max_tokens=8192,
            )
        return answer


class DocResearcher:
    """Multi-hop RAG researcher over `DocVectorStore` (parallels `CodeResearcher`)."""

    def __init__(self, cfg: Config, store: DocVectorStore, client: InferenceClient) -> None:
        self.cfg = cfg
        self.store = store
        self.client = client

    def _retrieve_for_queries(
        self,
        queries: list[str],
        per_query_limit: int = 6,
        path_prefix: str | None = None,
    ) -> list[dict]:
        """Embed `queries`, run hybrid doc search with optional reranking, and deduplicate."""
        if not queries:
            return []
        embeddings = self.client.embed(queries)
        deduped: dict[str, dict] = {}

        for query, q_vec in zip(queries, embeddings):
            tokens = extract_doc_tokens(query)
            cand_limit = max(per_query_limit * 2, 16) if self.cfg.rerank_model else per_query_limit
            hits = self.store.search(
                query_embedding=q_vec,
                keyword_terms=tokens,
                limit=cand_limit,
                path_prefix=path_prefix,
            )
            if self.cfg.rerank_model and len(hits) > 1:
                reranked = self.client.rerank(query, [h["content"] for h in hits], top_n=per_query_limit)
                if reranked:
                    hits = [
                        {**hits[idx], "score": score}
                        for idx, score in reranked
                        if 0 <= idx < len(hits)
                    ]
                else:
                    hits = hits[:per_query_limit]
            else:
                hits = hits[:per_query_limit]

            with span("dedup_rank", "python_cpu"):
                for hit in hits:
                    key = f"{hit['file_path']}:{hit['start_line']}:{hit['end_line']}"
                    if key not in deduped or hit["score"] > deduped[key]["score"]:
                        deduped[key] = hit

        with span("dedup_rank", "python_cpu"):
            return sorted(deduped.values(), key=lambda h: h["score"], reverse=True)

    @staticmethod
    def _format_context(chunks: list[dict], max_total_chars: int = 36000) -> str:
        """Render doc chunks with file:line and section breadcrumbs up to a character budget."""
        with span("format_context", "python_cpu", evidence_chunks=len(chunks)):
            blocks: list[str] = []
            used = 0
            for c in chunks:
                block = (
                    f"### {c['file_path']}:{c['start_line']}-{c['end_line']} "
                    f"(section: `{c['section_path']}`)\n"
                    f"{c['content']}"
                )
                if used + len(block) > max_total_chars:
                    break
                blocks.append(block)
                used += len(block)
            return "\n\n".join(blocks)

    def run(
        self,
        question: str,
        max_hops: int = 2,
        path_prefix: str | None = None,
    ) -> str:
        """Execute multi-hop documentation research and return a cited specification answer."""
        with stage("decompose"):
            raw_plan = self.client.chat(
                [
                    {"role": "system", "content": _DOC_DECOMPOSE_PROMPT},
                    {"role": "user", "content": question},
                ],
                temperature=0.1,
                max_tokens=1024,
            )
        sub_queries = _parse_json_list(raw_plan)[:4] or [question]
        record_meta(sub_queries=len(sub_queries))

        evidence: dict[str, dict] = {}
        for hit in self._retrieve_for_queries(sub_queries, per_query_limit=6, path_prefix=path_prefix):
            key = f"{hit['file_path']}:{hit['start_line']}:{hit['end_line']}"
            evidence[key] = hit

        if not evidence:
            record_meta(evidence_chunks=0)
            return "No relevant documentation chunks were found in the index to answer this question."

        for hop_idx in range(1, max(0, max_hops - 1) + 1):
            ranked = sorted(evidence.values(), key=lambda h: h["score"], reverse=True)[:14]
            context_preview = self._format_context(ranked, max_total_chars=24000)
            with stage(f"gap_hop_{hop_idx}"):
                raw_gaps = self.client.chat(
                    [
                        {"role": "system", "content": _DOC_GAP_PROMPT},
                        {
                            "role": "user",
                            "content": f"Question: {question}\n\nRetrieved Snippets:\n{context_preview}",
                        },
                    ],
                    temperature=0.1,
                    max_tokens=1024,
                )
            followup_queries = _parse_json_list(raw_gaps)[:2]
            if not followup_queries:
                break
            for hit in self._retrieve_for_queries(
                followup_queries, per_query_limit=5, path_prefix=path_prefix
            ):
                key = f"{hit['file_path']}:{hit['start_line']}:{hit['end_line']}"
                if key not in evidence or hit["score"] > evidence[key]["score"]:
                    evidence[key] = hit

        record_meta(evidence_chunks=len(evidence))
        final_chunks = sorted(evidence.values(), key=lambda h: h["score"], reverse=True)[:18]
        final_context = self._format_context(final_chunks, max_total_chars=36000)
        with stage("synthesis"):
            answer = self.client.chat(
                [
                    {"role": "system", "content": _DOC_SYNTHESIS_PROMPT},
                    {
                        "role": "user",
                        "content": f"Question: {question}\n\nDocumentation Context:\n{final_context}",
                    },
                ],
                temperature=0.1,
                max_tokens=8192,
            )
        return answer
