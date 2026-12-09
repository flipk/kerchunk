## Code & Documentation Search Strategy (`kerchunk`)

1. **Broad architectural code questions -> `kerchunk_code_research`:** When
   asked how a subsystem works end-to-end, how multiple modules interact,
   or where an elusive behavior originates across the repo, call
   `kerchunk_code_research` first (using `language`, `path_prefix`, or
   `max_hops` when helpful) so multi-hop retrieval and synthesis happen
   before filling your context window. If `kerchunk_code_research` is not
   available (no chat model configured), use `kerchunk_search_code`.
2. **Targeted code lookups -> `kerchunk_search_code`:** When locating a
   specific function, class, error handler, or single implementation,
   call `kerchunk_search_code` (using `language` or `path_prefix` filters
   when helpful) instead of recursive `grep` or reading whole files.
3. **Complex documentation & spec questions -> `kerchunk_doc_research`:**
   When answering questions that span multiple sections of hardware manuals,
   datasheets, protocol specifications, or project Markdown docs (e.g.,
   cross-referencing register bitfields, reset values, timing constraints,
   or state machines), call `kerchunk_doc_research` first (using
   `path_prefix` or `max_hops` when helpful). If `kerchunk_doc_research`
   is not available, use `kerchunk_search_docs`.
4. **Targeted documentation lookups -> `kerchunk_search_docs`:** When
   looking up a specific register definition, hex address, bitfield table,
   protocol rule, or Markdown section, call `kerchunk_search_docs` (using
   `path_prefix` or `section` filters when helpful) instead of reading
   large documentation files (`.md`, `.txt`) in full.
5. **Narrow line reads:** Use the `file_path:start_line-end_line`
   citations returned by any `kerchunk` tool to read only the exact
   surrounding lines you need.
6. **Fallback criteria:** Only use `grep`/`glob` for literal string
   constants, exact filename/path discovery, unindexed/unsupported file
   types, or when `kerchunk_index_status` shows `initial_scan_complete: false`
   (for code) or `initial_doc_scan_complete: false` (for docs).
7. **Status & performance diagnostics:** Use `kerchunk_index_status` to
   verify indexing progress, file/chunk counts, and active model config;
   only call `kerchunk_perf_stats` when explicitly troubleshooting search
   or indexing latency.

