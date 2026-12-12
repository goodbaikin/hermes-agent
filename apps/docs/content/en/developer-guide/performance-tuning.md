# Task performance and lightweight context

These changes reuse Hermes' agent loop, tools, SessionDB and Inspector. They do not replace memory, skills, remote execution, the selected model or reasoning effort. Enable optional behavior only after a controlled comparison; no speedup is implied by reduced prompt text.

## Content-free performance records

`GET /api/sessions/{session_id}/inspector` includes `performance` for the latest user turn. Existing message `display_metadata` stores request records and tool timings; no new database or extra synchronous per-request DB write is introduced. Metadata is excluded from model requests and context estimates.

Request records identify task, turn, request and retry ordinal. They include start/end, duration, first model progress when observed, and canonical input/output/reasoning/cache buckets. Reasoning is included in output, not added to it. Unknown buckets remain `null`; totals include observation counts. Uncached input is unknown when a provider reports total prompt tokens without cache usage.

Both session chat handlers (`/chat` and `/chat/stream`) record authenticated acceptance, worker submission and worker start. The facade records turn admission after the durable lease; normal text completion records end before the final flush. Queue wait is worker start minus submission, not model generation time. Non-session-chat surfaces have no HTTP admission measurement. Recovery/interrupt paths without normal text completion may have no end measurement.

Tool execution timestamps cover the authorized invocation after policy and ordering gates. They are persisted beside results, separately from transcript spans. The Inspector reports unions of overlapping intervals, not sums of concurrent tool durations. A timed-out/abandoned tool has no measured completion; later worker completion cannot mutate already-persisted metadata. Blocked calls have no execution timer.

Requests carry the last observed compression attempt ID and an allowlisted snapshot of its existing phase timings. This is an observation link, not proof that compression caused that request or retry. Do not sum that repeated snapshot across requests.

Coverage gaps are explicit: provider-internal retries, non-streaming first progress, native Codex app-server turns, MoA advisor fanout, responses bypassing normal usage accounting, and attempts without a later durable assistant row. Existing session-level auxiliary accounting remains separate. The Inspector's old `usage` counters retain their original semantics.

## Staged skill catalogs

The backward-compatible default is `skills.catalog_mode: full`. To summarize infrequent categories in newly built conversations:

```yaml
skills:
  catalog_mode: discovery
  compact_categories: [media, mlops, creative]
```

Other categories retain names and concise descriptions. Summarized categories retain a description, count and `skills_list(category=...)` discovery route. If `skills_list` is unavailable, names remain visible. This option does not alter the toolset or remove any skill.

Search checks names, full descriptions and category paths. If a multi-term AND query finds no result, it broadens to OR while retaining the category restriction, reporting `match_mode: any_term`. `total_matches`, `has_more`, `omitted_count` and `description_truncated` disclose limits. Omit query and limit to list an entire category. Known names load directly with `skill_view`.

Tools discover new or edited skills immediately via file signatures. Catalog caches distinguish modes and source manifests. A restored conversation keeps its pinned system prompt: skill updates are discoverable through tools without rebuilding that prefix. Optional catalog changes apply to new conversations or existing explicit compaction/rebuild boundaries, not every turn.

## Compact execution guidance

The live-grounding supplement removes repeated explanation and examples while retaining prerequisite lookup, tool-based calculations/current-state checks, missing-context recovery, literal identifiers, count reconciliation, external read-back and completion verification. Action-scope policy remains separate and unchanged. Valid unchanged evidence should be reused, not repeatedly fetched. The toolset-aware rendering avoids advertising `web_search` when unavailable.

## Mechanical read-only batches

The bundled `productivity/batch-readonly` skill includes `scripts/collect.py`. Use it inside `execute_code` for explicit `read_file`, `search_files`, `web_search` and `web_extract` jobs. This reduces model round trips; calls inside this helper are sequential, not claimed to be parallel.

Each result is saved to a private atomic local checkpoint. Re-running an unchanged manifest reuses successful snapshots and retries failures; changing arguments invalidates that job, and `refresh=True` re-reads changing sources. Filter locally and return only relevant excerpts with origins. The helper rejects writes and shell commands. Checkpoint results may contain sensitive material and must not be published.

## Optional compression prefix replay

`compression.preserve_cache_prefix: true` opts into exact safe-prefix replay only for the standard compressor and standard direct OpenAI Chat Completions transport at `api.openai.com`. The default is `false`. ChatGPT Codex, Responses, relays and unsupported context engines keep existing behavior, as do native compaction routes.

The optional request uses the main request builder with pinned system/developer messages, tools and a continuous original history prefix, then adds the summary instruction. `tool_choice: none` prevents tool dispatch. Secret-redaction candidates, images, reasoning blocks, altered history, different wire-only content, alternate pinned routes, invalid tool pairing, ephemeral prompts, prefills and oversized requests fall back to the serialized auxiliary path. Empty, truncated, invalid-provenance, failed or tool-requesting summaries also fall back. Explicit cancellation still stops the attempt. Live history is not changed before successful compaction.

Local tests capture real OpenAI SDK HTTP bodies and compare prefix/tool/cache-key equality. This verifies request construction, not provider cache hits, cost or speed. An inexpensive auxiliary summary can still outperform a cached main-model summary.

## Verification and rollout

Use `scripts/run_tests.sh` for the new metrics, staged-catalog, compression-prefix and batch-skill tests plus adjacent loop, persistence, tool execution and API lifecycle tests. Local tests need no paid provider calls. Compare identical model, reasoning, task, toolset and history with and without each optional change; assess success/quality, wall time, request count, uncached input, output/reasoning, retries and compaction separately.

Code verification is not live deployment. Restart a serving process only after verifying the initiating turn is idle; read back the exact running route after restart. Do not change another profile, silently lower reasoning, alter memory or claim a throughput improvement from prompt character counts alone.
