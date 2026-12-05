
## Code & Documentation Search Strategy (`kerchunk`)

1. **Broad architectural code questions -> `kerchunk_code_research`:** When
   asked how a subsystem works end-to-end, how multiple modules interact,
   or where an elusive behavior originates across the repo, call
   `kerchunk_code_research` first so multi-hop retrieval and synthesis
   happen before filling your context window.
2. **Targeted code lookups -> `kerchunk_search_code`:** When locating a
   specific function, class, error handler, or single implementation,
   call `kerchunk_search_code` instead of recursive `grep` or reading
   whole files.
3. **Complex documentation & spec questions -> `kerchunk_doc_research`:**
   When answering questions that span multiple sections of hardware manuals,
   datasheets, protocol specifications, or project Markdown docs (e.g.,
   cross-referencing register bitfields, reset values, timing constraints,
   or state machines), call `kerchunk_doc_research` first.
4. **Targeted documentation lookups -> `kerchunk_search_docs`:** When
   looking up a specific register definition, hex address, bitfield table,
   protocol rule, or Markdown section, call `kerchunk_search_docs` (using
   `path_prefix` or `section` filters when helpful) instead of reading
   large `.md` files in full.
5. **Narrow line reads:** Use the `file_path:start_line-end_line`
   citations returned by any `kerchunk` tool to read only the exact
   surrounding lines you need.
6. **Fallback criteria:** Only use `grep`/`glob` for literal string
   constants, non-Markdown config files (`.json`, `.yaml`, `.toml`), or
   when `kerchunk_index_status` shows `initial_scan_complete: false` (for
   code) or `initial_doc_scan_complete: false` (for docs).

