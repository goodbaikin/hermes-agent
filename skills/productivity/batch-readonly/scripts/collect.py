"""Mechanical read-only lookups; private atomic checkpoints, no model calls."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

ALLOWED = frozenset({"read_file", "search_files", "web_search", "web_extract"})


def _ok(result):
    if not isinstance(result, dict):
        return False
    if result.get("error") or result.get("success") is False:
        return False
    if isinstance(result.get("results"), list):
        return all(not row.get("error") for row in result["results"])
    return True


def _save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(rows, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def collect(jobs, checkpoint, *, refresh=False, tools=None):
    """Reuse successful exact jobs, retry failures, save progress after every call.

    Source contents may change without argument changes: refresh explicitly for freshness.
    tools is a dependency seam for tests; production uses Hermes' existing tool gateway.
    """
    jobs = list(jobs)
    ids = [job["id"] for job in jobs]
    if any(not isinstance(i, str) or not i for i in ids) or len(ids) != len(set(ids)):
        raise ValueError("Job IDs must be unique non-empty strings")
    if any(job["tool"] not in ALLOWED or not isinstance(job["arguments"], dict) for job in jobs):
        raise ValueError("Only allowlisted read-only tools with explicit arguments are supported")
    if tools is None:
        import hermes_tools
        tools = {name: getattr(hermes_tools, name) for name in ALLOWED}
    checkpoint = Path(checkpoint)
    rows = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists() else []
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Invalid checkpoint")
    old = {row["id"]: row for row in rows}
    output = []
    for job in jobs:
        fingerprint = hashlib.sha256(json.dumps(job, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        cached = old.get(job["id"])
        if not refresh and cached and cached.get("fingerprint") == fingerprint and cached.get("ok") is True:
            row = cached
        else:
            try:
                result = tools[job["tool"]](**job["arguments"])
                row = {"id": job["id"], "fingerprint": fingerprint, "ok": _ok(result), "result": result}
            except Exception as error:
                row = {"id": job["id"], "fingerprint": fingerprint, "ok": False, "error_type": type(error).__name__}
        output.append(row)
        # Keep not-yet-visited successes so an interruption cannot erase them.
        old[job["id"]] = row
        _save(checkpoint, list(old.values()))
    return output
