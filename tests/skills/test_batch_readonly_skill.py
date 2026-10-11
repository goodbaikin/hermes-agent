"""Private checkpointing of explicitly requested read-only jobs."""
import json
import runpy
from pathlib import Path

import pytest

collect = runpy.run_path(str(Path(__file__).resolve().parents[2] /
                            "skills/productivity/batch-readonly/scripts/collect.py"))["collect"]


def test_partial_failure_retry_changed_job_and_refresh(tmp_path):
    first, second = tmp_path / "first.txt", tmp_path / "second.txt"
    first.write_text("alpha")
    calls = []
    def read_file(path):
        calls.append(path)
        file = Path(path)
        return {"content": file.read_text()} if file.exists() else {"error": "missing"}
    jobs = [{"id": "a", "tool": "read_file", "arguments": {"path": str(first)}},
            {"id": "b", "tool": "read_file", "arguments": {"path": str(second)}}]
    checkpoint = tmp_path / "checkpoint.json"
    rows = collect(jobs, checkpoint, tools={"read_file": read_file})
    assert [r["ok"] for r in rows] == [True, False]
    assert len(json.loads(checkpoint.read_text())) == len(jobs)
    second.write_text("beta")
    rows = collect(jobs, checkpoint, tools={"read_file": read_file})
    assert all(r["ok"] for r in rows) and calls == [str(first), str(second), str(second)]
    first.write_text("new alpha")
    assert collect(jobs, checkpoint, tools={"read_file": read_file})[0]["result"]["content"] == "alpha"
    assert collect(jobs, checkpoint, refresh=True, tools={"read_file": read_file})[0]["result"]["content"] == "new alpha"
    jobs[0]["arguments"]["path"] = str(second)
    before = len(calls)
    assert collect(jobs, checkpoint, tools={"read_file": read_file})[0]["result"]["content"] == "beta"
    assert len(calls) == before + 1


@pytest.mark.parametrize("jobs", [
    [{"id": "a", "tool": "terminal", "arguments": {"command": "write"}}],
    [{"id": "a", "tool": "read_file", "arguments": {}}, {"id": "a", "tool": "read_file", "arguments": {}}],
])
def test_invalid_jobs_never_dispatch(tmp_path, jobs):
    with pytest.raises(ValueError):
        collect(jobs, tmp_path / "checkpoint.json", tools={})
    assert not (tmp_path / "checkpoint.json").exists()


def test_interruption_retains_progress_and_does_not_erase_future_cache(tmp_path):
    jobs = [{"id": name, "tool": "web_search", "arguments": {"query": name}} for name in ("a", "b")]
    checkpoint = tmp_path / "checkpoint.json"
    collect(jobs, checkpoint, tools={"web_search": lambda query: {"data": query}})
    def stop(query):
        if query == "b": raise KeyboardInterrupt()
        return {"data": "fresh"}
    with pytest.raises(KeyboardInterrupt): collect(jobs, checkpoint, refresh=True, tools={"web_search": stop})
    rows = json.loads(checkpoint.read_text())
    assert rows[0]["result"]["data"] == "fresh" and rows[1]["result"]["data"] == "b"
    checkpoint.write_text("{}")
    with pytest.raises(ValueError): collect(jobs, checkpoint, tools={})
