#!/usr/bin/env python3
"""Run Hermes Agent against disposable Git tasks and record measurable results.

Examples:
    python3 scripts/evaluate_agent_tasks.py \
      --api-base http://192.168.13.7:8080/api \
      --task python-normalize-tags --reasoning high

    python3 scripts/evaluate_agent_tasks.py \
      --api-base http://192.168.13.7:8080/api \
      --task all --reasoning high --reasoning max --repeat 2
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone, UTC
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASKS_DIR = ROOT / "evals" / "agent_tasks"
DEFAULT_RESULTS = Path.home() / ".hermes" / "evals" / "agent-task-results.jsonl"


class EvaluationError(RuntimeError):
    pass


class ApiClient:
    def __init__(self, base_url: str, api_key: str = ""):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: float = 900,
    ) -> dict[str, Any]:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self.base_url + path,
            data=body,
            method=method,
            headers=headers,
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise EvaluationError(f"HTTP {exc.code} {path}: {detail[:1000]}") from exc
        except Exception as exc:
            raise EvaluationError(f"API request failed for {path}: {exc}") from exc
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise EvaluationError(f"Invalid API JSON for {path}: {raw[:1000]}") from exc
        if isinstance(parsed, dict) and parsed.get("error"):
            raise EvaluationError(f"API error for {path}: {parsed['error']}")
        if not isinstance(parsed, dict):
            raise EvaluationError(f"Unexpected API response for {path}: {type(parsed).__name__}")
        return parsed


@dataclass(frozen=True)
class Variant:
    model: str | None
    provider: str | None
    reasoning: str | None
    profile: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model or "default",
            "provider": self.provider or "default",
            "reasoning": self.reasoning or "default",
            "profile": self.profile,
        }


def _run(
    command: list[str],
    *,
    cwd: Path,
    timeout: int = 60,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        cwd=cwd,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if check and result.returncode != 0:
        raise EvaluationError(
            f"Command failed ({result.returncode}): {' '.join(command)}\n"
            f"{result.stdout}\n{result.stderr}"
        )
    return result


def load_tasks(tasks_dir: Path, selected: Iterable[str]) -> list[dict[str, Any]]:
    requested = list(selected)
    available: dict[str, dict[str, Any]] = {}
    for path in sorted(tasks_dir.glob("*.json")):
        task = json.loads(path.read_text(encoding="utf-8-sig"))
        task_id = str(task.get("id") or "").strip()
        if not task_id:
            raise EvaluationError(f"Task has no id: {path}")
        if task.get("schema_version") != 1:
            raise EvaluationError(f"Unsupported task schema in {path}")
        task["_path"] = str(path)
        available[task_id] = task
    if not available:
        raise EvaluationError(f"No task definitions found in {tasks_dir}")
    if not requested or "all" in requested:
        return list(available.values())
    missing = sorted(set(requested) - set(available))
    if missing:
        raise EvaluationError(f"Unknown tasks: {', '.join(missing)}")
    return [available[task_id] for task_id in requested]


def prepare_repo(task: dict[str, Any], parent: Path) -> Path:
    workspace = Path(tempfile.mkdtemp(prefix=f"{task['id']}-", dir=parent))
    for relative, content in (task.get("files") or {}).items():
        path = workspace / relative
        try:
            path.resolve().relative_to(workspace.resolve())
        except ValueError as exc:
            raise EvaluationError(f"Task path escapes workspace: {relative}") from exc
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(content), encoding="utf-8")
    _run(["git", "init", "-q"], cwd=workspace, check=True)
    _run(["git", "add", "-A"], cwd=workspace, check=True)
    _run(
        [
            "git",
            "-c",
            "user.name=Hermes Evaluator",
            "-c",
            "user.email=eval@localhost",
            "commit",
            "-qm",
            "baseline",
        ],
        cwd=workspace,
        check=True,
    )
    return workspace


def run_verifier(task: dict[str, Any], workspace: Path) -> dict[str, Any]:
    verifier = task.get("verifier") or {}
    command = verifier.get("command")
    if not isinstance(command, list) or not command or not all(isinstance(v, str) for v in command):
        raise EvaluationError(f"Task {task['id']} has an invalid verifier command")
    timeout = int(verifier.get("timeout") or 60)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"hermes-eval-{task['id']}-verifier-") as tmp:
        verifier_dir = Path(tmp)
        for relative, content in (verifier.get("files") or {}).items():
            path = verifier_dir / relative
            try:
                path.resolve().relative_to(verifier_dir.resolve())
            except ValueError as exc:
                raise EvaluationError(f"Verifier path escapes temporary directory: {relative}") from exc
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(content), encoding="utf-8")
        resolved_command = [value.replace("{verifier_dir}", str(verifier_dir)) for value in command]
        try:
            result = _run(resolved_command, cwd=workspace, timeout=timeout)
            return {
                "passed": result.returncode == 0,
                "exit_code": result.returncode,
                "elapsed_ms": round((time.monotonic() - started) * 1000),
                "stdout": result.stdout[-4000:],
                "stderr": result.stderr[-4000:],
            }
        except subprocess.TimeoutExpired as exc:
            return {
                "passed": False,
                "exit_code": None,
                "elapsed_ms": round((time.monotonic() - started) * 1000),
                "stdout": str(exc.stdout or "")[-4000:],
                "stderr": str(exc.stderr or "")[-4000:],
                "timeout": True,
            }


def git_changes(workspace: Path) -> dict[str, Any]:
    status = _run(["git", "status", "--porcelain=v1", "-z"], cwd=workspace, check=True)
    chunks = [chunk for chunk in status.stdout.split("\0") if chunk]
    paths: list[str] = []
    index = 0
    while index < len(chunks):
        entry = chunks[index]
        state = entry[:2]
        path = entry[3:] if len(entry) > 3 else ""
        if path:
            paths.append(path)
        if state[:1] in {"R", "C"} and index + 1 < len(chunks):
            index += 1
            paths.append(chunks[index])
        index += 1

    numstat = _run(["git", "diff", "--numstat", "HEAD"], cwd=workspace, check=True)
    added = 0
    deleted = 0
    tracked_paths: set[str] = set()
    for line in numstat.stdout.splitlines():
        parts = line.split("\t", 2)
        if len(parts) != 3:
            continue
        add, remove, path = parts
        tracked_paths.add(path)
        added += int(add) if add.isdigit() else 0
        deleted += int(remove) if remove.isdigit() else 0
    for path in set(paths) - tracked_paths:
        candidate = workspace / path
        if candidate.is_file():
            try:
                added += len(candidate.read_text(encoding="utf-8-sig").splitlines())
            except (OSError, UnicodeDecodeError):
                pass
    return {
        "paths": sorted(set(paths)),
        "files_changed": len(set(paths)),
        "lines_added": added,
        "lines_deleted": deleted,
        "lines_changed": added + deleted,
    }


def grade(task: dict[str, Any], baseline: dict[str, Any], verifier: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    config = task.get("grading") or {}
    allowed = [str(value) for value in config.get("allowed_changed_paths") or []]
    disallowed = [
        path
        for path in changes["paths"]
        if allowed and not any(fnmatch.fnmatch(path, pattern) for pattern in allowed)
    ]
    max_lines = config.get("max_changed_lines")
    within_diff_limit = max_lines is None or changes["lines_changed"] <= int(max_lines)
    passed = (
        not baseline["passed"]
        and verifier["passed"]
        and not disallowed
        and within_diff_limit
    )
    return {
        "passed": passed,
        "baseline_failed_as_expected": not baseline["passed"],
        "verifier_passed": verifier["passed"],
        "disallowed_paths": disallowed,
        "within_diff_limit": within_diff_limit,
        "max_changed_lines": max_lines,
    }


def detect_anomalies(
    task: dict[str, Any],
    variant: Variant,
    *,
    outcome: dict[str, Any],
    grading: dict[str, Any],
    execution: dict[str, Any],
    usage: dict[str, Any],
    tools: dict[str, Any],
    compression: dict[str, Any],
) -> list[dict[str, str]]:
    """Return actionable invariant and efficiency violations for one run."""
    config = task.get("diagnostics") or {}
    findings: list[dict[str, str]] = []

    def add(code: str, severity: str, message: str) -> None:
        findings.append({"code": code, "severity": severity, "message": message})

    if execution and execution.get("profile") != variant.profile:
        add(
            "profile_mismatch",
            "critical",
            f"expected profile {variant.profile}, got {execution.get('profile')}",
        )
    expected_workspace = config.get("expected_workspace")
    if expected_workspace and execution.get("workspace") != expected_workspace:
        add(
            "workspace_mismatch",
            "critical",
            f"expected workspace {expected_workspace}, got {execution.get('workspace')}",
        )
    expected_node = config.get("expected_node_id")
    if expected_node and execution.get("node_id") != expected_node:
        add(
            "node_mismatch",
            "critical",
            f"expected node {expected_node}, got {execution.get('node_id')}",
        )
    if execution and not execution.get("node_connected", True):
        add("node_disconnected", "critical", "the selected execution node was disconnected")
    if grading.get("disallowed_paths"):
        add(
            "out_of_scope_changes",
            "critical",
            f"changed disallowed paths: {', '.join(grading['disallowed_paths'])}",
        )

    limits = (
        ("wall_ms", outcome.get("wall_ms", 0), "slow_run"),
        ("api_calls", usage.get("api_calls", 0), "excessive_api_calls"),
        ("tool_calls", usage.get("tool_calls", 0), "excessive_tool_calls"),
        ("tool_errors", tools.get("errors", 0), "tool_errors"),
    )
    for key, raw_value, code in limits:
        limit = config.get(f"max_{key}")
        if limit is not None and int(raw_value or 0) > int(limit):
            add(code, "warning", f"{key}={raw_value} exceeded limit {limit}")

    observed_compressions = int(compression.get("observed_count") or 0)
    if observed_compressions and not config.get("allow_compression", False):
        add(
            "unexpected_compression",
            "warning",
            f"observed {observed_compressions} compression event(s) during the task",
        )
    if outcome.get("agent_interrupted"):
        add("agent_interrupted", "warning", "the agent run was interrupted")
    if not outcome.get("agent_completed") and grading.get("verifier_passed"):
        add("completion_mismatch", "warning", "verification passed but the agent did not report completion")
    return findings


def build_prompt(task: dict[str, Any], workspace: Path) -> str:
    verifier = task["verifier"]
    if verifier.get("files"):
        verification = "held-out verifier (not available inside the repository)"
    else:
        verification = " ".join(verifier["command"])
    allowed = task.get("grading", {}).get("allowed_changed_paths") or []
    return (
        "Work only in this disposable evaluation repository: "
        f"{workspace}\n\n"
        f"Task: {task['prompt']}\n\n"
        f"Verification: {verification}\n"
        f"Allowed files to modify: {', '.join(allowed) if allowed else 'any file in the repository'}\n"
        "Inspect the repository, make the smallest correct change, run focused checks available to you, "
        "and finish with a concise result. Do not commit and do not touch files outside this repository."
    )


def create_session(
    client: ApiClient,
    task: dict[str, Any],
    variant: Variant,
    run_id: str,
    workspace: Path,
) -> str:
    session_id = f"eval_{task['id'].replace('-', '_')}_{run_id}"
    payload: dict[str, Any] = {
        "id": session_id,
        "title": f"eval {task['id']} {run_id}",
        "source": "agent_eval",
        "profile": variant.profile,
        "cwd": str(workspace),
    }
    if variant.model:
        payload["model"] = variant.model
    if variant.provider:
        payload["provider"] = variant.provider
    if variant.reasoning:
        if variant.reasoning in {"off", "none"}:
            payload["reasoning_config"] = {"enabled": False}
        else:
            payload["reasoning_config"] = {"enabled": True, "effort": variant.reasoning}
    response = client.request("POST", "/sessions", payload, timeout=60)
    return str((response.get("session") or {}).get("id") or session_id)


def evaluate_once(
    client: ApiClient,
    task: dict[str, Any],
    variant: Variant,
    workspace_parent: Path,
    results_path: Path,
    *,
    keep_workspace: bool,
    keep_session: bool,
) -> dict[str, Any]:
    run_id = uuid.uuid4().hex[:10]
    workspace = prepare_repo(task, workspace_parent)
    session_id = ""
    session_ids: list[str] = []
    started_wall = datetime.now(UTC).isoformat()
    started = time.monotonic()
    baseline = run_verifier(task, workspace)
    chat: dict[str, Any] = {}
    inspector: dict[str, Any] = {}
    error = ""
    try:
        if baseline["passed"]:
            raise EvaluationError(f"Task {task['id']} passes before the agent runs")
        session_id = create_session(client, task, variant, run_id, workspace)
        session_ids.append(session_id)
        chat = client.request(
            "POST",
            f"/sessions/{session_id}/chat",
            {"message": build_prompt(task, workspace)},
            timeout=1800,
        )
        actual_session_id = str(chat.get("session_id") or session_id)
        if actual_session_id != session_id:
            session_id = actual_session_id
            session_ids.append(session_id)
        inspector = client.request("GET", f"/sessions/{session_id}/inspector", timeout=60)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    verifier = run_verifier(task, workspace)
    changes = git_changes(workspace)
    grading = grade(task, baseline, verifier, changes)
    if error:
        grading["passed"] = False

    latest = inspector.get("latest_turn") or {}
    tool_calls = latest.get("tool_calls") or []
    outcome = {
        "passed": grading["passed"],
        "error": error or None,
        "agent_completed": bool(chat.get("completed")),
        "agent_interrupted": bool(chat.get("interrupted")),
        "wall_ms": round((time.monotonic() - started) * 1000),
    }
    execution = inspector.get("execution") or {}
    usage = inspector.get("usage") or chat.get("usage") or {}
    compression = inspector.get("compression") or {}
    tools = {
        "count": len(tool_calls),
        "errors": sum(1 for call in tool_calls if call.get("status") == "error"),
        "calls": tool_calls,
    }
    anomalies = detect_anomalies(
        task,
        variant,
        outcome=outcome,
        grading=grading,
        execution=execution,
        usage=usage,
        tools=tools,
        compression=compression,
    )
    result = {
        "schema_version": 1,
        "run_id": run_id,
        "started_at": started_wall,
        "task": {
            "id": task["id"],
            "title": task.get("title"),
            "definition": task.get("_path"),
        },
        "variant": variant.as_dict(),
        "outcome": outcome,
        "grading": grading,
        "anomalies": anomalies,
        "baseline_verifier": baseline,
        "final_verifier": verifier,
        "changes": changes,
        "runtime": inspector.get("runtime") or {},
        "execution": execution,
        "usage": usage,
        "compression": compression,
        "tools": tools,
        "session_id": session_id,
        "workspace": str(workspace) if keep_workspace or not grading["passed"] else None,
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")

    if not keep_session:
        for cleanup_id in reversed(dict.fromkeys(session_ids)):
            try:
                client.request("DELETE", f"/sessions/{cleanup_id}", timeout=60)
            except Exception:
                pass
    if not keep_workspace and grading["passed"]:
        shutil.rmtree(workspace, ignore_errors=True)
    return result


def variants(args: argparse.Namespace) -> list[Variant]:
    models = args.model or [None]
    reasonings = args.reasoning or [None]
    return [
        Variant(model=model, provider=args.provider, reasoning=reasoning, profile=args.profile)
        for model in models
        for reasoning in reasonings
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-base", required=True, help="API base ending in /api")
    parser.add_argument("--api-key", default="", help="Bearer token for a direct API Server URL")
    parser.add_argument("--tasks-dir", type=Path, default=DEFAULT_TASKS_DIR)
    parser.add_argument("--task", action="append", default=[], help="Task id; repeat or use all")
    parser.add_argument("--model", action="append", help="Model override; repeat for a matrix")
    parser.add_argument("--provider", default=None)
    parser.add_argument("--reasoning", action="append", help="off, low, medium, high, max; repeat for a matrix")
    parser.add_argument("--profile", default="default")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--workspace-root", type=Path, default=None)
    parser.add_argument("--keep-workspace", action="store_true")
    parser.add_argument("--keep-session", action="store_true")
    args = parser.parse_args()

    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    workspace_root = args.workspace_root or Path.home() / ".hermes" / "evals" / "workspaces"
    workspace_root.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(args.tasks_dir, args.task)
    client = ApiClient(args.api_base, args.api_key)

    results = []
    for task in tasks:
        for variant in variants(args):
            for _ in range(args.repeat):
                result = evaluate_once(
                    client,
                    task,
                    variant,
                    workspace_root,
                    args.results,
                    keep_workspace=args.keep_workspace,
                    keep_session=args.keep_session,
                )
                results.append(result)
                state = "PASS" if result["outcome"]["passed"] else "FAIL"
                usage = result.get("usage") or {}
                print(
                    f"{state} {task['id']} {variant.as_dict()} "
                    f"wall={result['outcome']['wall_ms']}ms "
                    f"tokens={usage.get('input_tokens', 0)}/{usage.get('output_tokens', 0)}"
                )

    summary = {
        "runs": len(results),
        "passed": sum(1 for result in results if result["outcome"]["passed"]),
        "failed": sum(1 for result in results if not result["outcome"]["passed"]),
        "results": str(args.results),
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
