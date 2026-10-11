---
name: batch-readonly
description: Use when batching read-only lookups with saved results.
version: 1.0.0
author: goodbaikin, Hermes Agent
license: MIT
platforms: [linux, macos, windows]
tags: [batch, research, execute-code]
---

# Batch Read-only Skill

Combine mechanical lookups in one `execute_code` call, then return only the evidence needed for a decision. This does not automate writes, approvals, or decisions requiring intermediate model judgment.

## When to Use

Use for several independent file, log, search, or page reads whose intermediate outputs would otherwise fill the conversation. Use ordinary tools when one result needs full inspection before the next operation.

## Prerequisites

`execute_code` and the requested read-only tools must be available. Checkpoints are private local files and can contain sensitive source material; never publish them or put them in a shared directory.

## How to Run

Load `scripts/collect.py` by its skill-relative path in `execute_code`. Pass explicit jobs and a checkpoint path in the current private work directory. Each job has a unique `id`, an allowlisted `tool`, and an `arguments` dictionary. `collect()` returns rows in input order. Read-only calls run sequentially inside one model round; this helper does not claim parallel execution.

## Quick Reference

Allowed tools: `read_file`, `search_files`, `web_search`, `web_extract`.

```python
from pathlib import Path
import runpy
collect = runpy.run_path(str(Path(skill_dir) / "scripts/collect.py"))["collect"]
jobs = [
    {"id": "alpha", "tool": "read_file", "arguments": {"path": alpha_path}},
    {"id": "beta", "tool": "read_file", "arguments": {"path": beta_path}},
    {"id": "sources", "tool": "web_extract", "arguments": {"urls": source_urls}},
]
rows = collect(jobs, Path(private_workdir) / "read-results.json")
print({"count": len(rows), "failed": [r["id"] for r in rows if not r["ok"]]})
```

## Procedure

Choose explicit source paths or URLs; do not scan unrelated directories. Save every completed lookup before moving on. Summarize only after checking all expected IDs and failures.

For logs, filter the returned `content` in Python for relevant times, error strings, and surrounding lines. For sources, retain the URL beside each extracted fact. Print small excerpts with their origin, not complete documents or secret values.

After interruption or tool failure, run the same job manifest again: successful unchanged jobs are reused, failed jobs are retried. Changed arguments invalidate that job's previous result. Use `refresh=True` when a source may have changed even if its arguments did not; a checkpoint is a snapshot, not a freshness guarantee.

## Pitfalls

Do not batch state-changing tools or shell commands. Do not treat cached results as proof of current external state. Checkpoint writes are atomic local replacements, not a shared multi-writer store. Provider failures are retained as failures, including errors returned without raising exceptions. Stop on checkpoint corruption rather than silently discarding evidence.

## Verification

Check the returned count against the manifest, inspect failed IDs, and preserve source citations in the final analysis. A completed lookup is not proof that the user's task succeeded. The helper's tests exercise failure retry, changed arguments, freshness, allowlisting, and partial progress without live network access.
