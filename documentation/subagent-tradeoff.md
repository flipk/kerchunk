
# Mcp subagent tradeoff

## USER

i'm working on an MCP that gives a coding agent a RAG semantic search (cosine similarity) and multi-hop research (semantic search plus reranker) capability for large technical documents (e.g. STM32 reference manual) which were parsed and chunked in an AST-aware fashion. it returns very good results but what i'm wondering is with modern coding agents' (opencode 2.x and recent claude code) ability to do subagents, is there still a benefit to the multi-hop capability? e.g. would it make more sense for the MCP to do the research or would it make more sense for the agent to spawn a sub-agent and use just the semantic search function in a few iterations? discuss the trade-offs.

## AGENT

Both architectures solve the retrieval problem, but they optimize for fundamentally different bottlenecks: **server-side multi-hop** optimizes for latency, token cost, and deterministic reranking precision, while **subagent-driven iteration** optimizes for dynamic query reformulation and semantic reasoning across distant concepts.

For dense hardware documentation like STM32 reference manuals—where cross-references (RM0090, register bitfields, clock tree dependencies, errata) are rigid and exact—keeping a dedicated multi-hop/reranking tool inside the MCP remains highly valuable, even when agents can spawn subagents.

### **Architectural Trade-offs**

| Dimension | MCP-Side Multi-Hop (Search \+ Reranker) | Agent-Side Subagent (Iterative Semantic Search) |
| :---- | :---- | :---- |
| **Token & Context Cost** | **Low.** Reranking happens out-of-band using a lightweight cross-encoder; only the top\-k pruned chunks enter any LLM context. | **High.** Every hop injects raw top\-k chunks into the subagent’s context window, burning input tokens on near-misses before synthesizing. |
| **Latency** | **Fast (100ms–1.5s).** Vector search \+ local/API cross-encoder pass executes in a single tool round-trip without LLM generation overhead. | **Slow (5s–30s+).** Requires spinning up a subagent context, multiple LLM inference turns to read chunks, formulate new queries, and summarize. |
| **Reranking Precision** | **High on lexical/structural match.** Cross-encoders jointly score (query, chunk) pairs, catching exact register names (e.g., RCC\_CFGR) that bi-encoder cosine similarity blurs. | **Lower on raw retrieval.** Relies purely on cosine similarity per hop; LLMs must manually filter out false positives from noisy embedding neighborhoods. |
| **Reasoning & Hop Logic** | **Static / Heuristic.** Follows fixed expansion rules (e.g., graph edges, AST parent/sibling chunks, or query expansion) without deep comprehension of *why* a chunk matters. | **Adaptive / Semantic.** Can read a peripheral datasheet section, realize a clock prescaler depends on a power mode in another chapter, and pivot its search strategy. |
| **Main Agent Context Hygiene** | **Clean.** Returns a compact, high-signal bundle directly to the main agent. | **Clean.** Subagent absorbs the intermediate search noise and returns a synthesized answer to the parent agent. |

### **Why STM32 Manuals Specifically Favor Keeping the Reranker**

1. **Bi-encoder blindness to hardware identifiers:** Cosine similarity models struggle to distinguish TIM1\_CCMR1 from TIM2\_CCMR2 or DMA1\_Stream0 from DMA2\_Stream7 because their surrounding prose is nearly identical. A cross-encoder reranker evaluates token-level attention between the query and the chunk, reliably elevating the exact peripheral and register definition. Even if a subagent runs the search, giving it a **reranked** search primitive prevents it from wasting turns reading the wrong timer chapter.  
2. **AST-aware structural traversal is deterministic:** In technical manuals, "multi-hop" often means traversing document hierarchy—fetching a register summary table, then pulling the specific bitfield descriptions or parent section constraints. Doing this deterministically inside the MCP (via AST parent/child links or cross-reference regexes \+ reranking) is orders of magnitude cheaper and faster than having an LLM subagent guess queries to find adjacent sections.  
3. **Subagent spawning overhead:** Spawning a subagent in Claude Code or OpenCode incurs system prompt overhead, tool schema injection, and multiple round-trip inference calls. Using a subagent just to compensate for missing a reranker turns a 300ms deterministic lookup into a 15-second multi-turn agent loop.

### **Recommended Hybrid Pattern**

Rather than choosing one over the other, decouple **retrieval precision** from **investigative reasoning**:

* **Keep** semantic\_search **\+** rerank **as your core primitive:** Make sure even single-hop searches pass through the reranker (e.g., retrieve top-50 via cosine similarity, rerank down to top-5 or top-8). The computational cost of reranking 50 chunks is negligible compared to a single LLM turn.  
* **Keep the MCP's multi-hop deterministic and structural:** Limit MCP-side multi-hop to fast, non-LLM graph/AST expansions—such as automatically pulling parent section headers, referenced register tables, or See Section X.Y cross-references alongside the reranked hits.  
* **Let subagents handle open-ended synthesis:** Reserve subagents for multi-system architectural questions (e.g., *"How do I configure DMA circular mode with ADC1 triggered by TIM3 without CPU intervention?"*). In that workflow, the subagent orchestrates 3–4 calls to your fast, reranked MCP tool across different peripherals, synthesizes the register configuration sequence, and hands a clean specification back to the main coding agent.

