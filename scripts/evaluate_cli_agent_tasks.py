#!/usr/bin/env python3
"""Compare coding CLI harnesses against disposable held-out tasks."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone, UTC
from pathlib import Path
from typing import Any

import evaluate_agent_tasks as base

DEFAULT_MODEL = "poolside/laguna-s-2.1:free"
DEFAULT_RESULTS = Path.home() / ".hermes" / "evals" / "cli-harness-results.jsonl"
HARNESSES = ("hermes", "codex", "omp", "opencode")


@dataclass(frozen=True)
class AgentRun:
    completed: bool
    exit_code: int | None
    usage: dict[str, Any]
    tools: dict[str, Any]
    stdout: str
    stderr: str


def _events(text: str) -> list[dict[str, Any]]:
    events = []
    for line in text.splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            events.append(value)
    return events


def summarize_output(harness: str, stdout: str, usage_file: Path | None = None) -> tuple[dict[str, Any], dict[str, Any], bool]:
    events = _events(stdout)
    usage: dict[str, Any] = {}
    tool_count = 0
    tool_errors = 0
    completed = False

    if harness == "hermes":
        if usage_file and usage_file.exists():
            usage = json.loads(usage_file.read_text(encoding="utf-8-sig"))
            completed = bool(usage.get("completed")) and not bool(usage.get("failed"))
        tool_count = None
        tool_errors = None
    elif harness == "codex":
        for event in events:
            if event.get("type") == "turn.completed":
                usage = dict(event.get("usage") or {})
                completed = True
            item = event.get("item") or {}
            if event.get("type") == "item.completed" and item.get("type") in {
                "command_execution", "file_change", "mcp_tool_call", "web_search"
            }:
                tool_count += 1
                tool_errors += int(item.get("status") in {"failed", "error"})
    elif harness == "omp":
        totals = {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "totalTokens": 0}
        for event in events:
            if event.get("type") == "turn_end":
                message = event.get("message") or {}
                turn_usage = message.get("usage") or {}
                for key in totals:
                    totals[key] += int(turn_usage.get(key) or 0)
                results = event.get("toolResults") or []
                tool_count += len(results)
                tool_errors += sum(1 for result in results if result.get("isError"))
            if event.get("type") == "agent_end":
                completed = True
        usage = totals
    elif harness == "opencode":
        totals = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0,
                  "cache_read_tokens": 0, "cache_write_tokens": 0}
        for event in events:
            part = event.get("part") or {}
            if event.get("type") == "step_finish":
                tokens = part.get("tokens") or {}
                cache = tokens.get("cache") or {}
                totals["input_tokens"] += int(tokens.get("input") or 0)
                totals["output_tokens"] += int(tokens.get("output") or 0)
                totals["reasoning_tokens"] += int(tokens.get("reasoning") or 0)
                totals["cache_read_tokens"] += int(cache.get("read") or 0)
                totals["cache_write_tokens"] += int(cache.get("write") or 0)
                completed = part.get("reason") == "stop"
            if event.get("type") == "tool_use":
                tool_count += 1
                tool_errors += int(bool(part.get("error")))
        usage = totals

    return usage, {"count": tool_count, "errors": tool_errors}, completed


def _binary(name: str) -> str:
    candidates = [
        shutil.which(name),
        str(Path.home() / ".hermes" / "node" / "bin" / name),
        str(Path.home() / ".local" / "bin" / name),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    raise base.EvaluationError(f"Required harness executable not found: {name}")


def _run_agent(
    harness: str,
    *,
    model: str,
    reasoning: str,
    prompt: str,
    workspace: Path,
    config_root: Path,
    timeout: int,
) -> AgentRun:
    env = os.environ.copy()
    if not env.get("OPENROUTER_API_KEY"):
        raise base.EvaluationError("OPENROUTER_API_KEY is required")

    with tempfile.TemporaryDirectory(prefix=f"{harness}-", dir=config_root) as raw_tmp:
        tmp = Path(raw_tmp)
        usage_file: Path | None = None
        if harness == "hermes":
            (tmp / "config.yaml").write_text(
                "model:\n"
                f"  default: {model}\n"
                "  provider: openrouter\n"
                "agent:\n"
                f"  reasoning_effort: {reasoning}\n",
                encoding="utf-8",
            )
            usage_file = tmp / "usage.json"
            env["HERMES_HOME"] = str(tmp)
            command = [
                _binary("hermes"), "--ignore-rules", "--provider", "openrouter",
                "-m", model, "--usage-file", str(usage_file), "-z", prompt,
            ]
        elif harness == "codex":
            (tmp / "config.toml").write_text(
                f'model = "{model}"\n'
                'model_provider = "openrouter"\n'
                f'model_reasoning_effort = "{reasoning}"\n'
                'approval_policy = "never"\n'
                'sandbox_mode = "workspace-write"\n\n'
                '[model_providers.openrouter]\n'
                'name = "OpenRouter"\n'
                'base_url = "https://openrouter.ai/api/v1"\n'
                'env_key = "OPENROUTER_API_KEY"\n'
                'wire_api = "responses"\n',
                encoding="utf-8",
            )
            env["CODEX_HOME"] = str(tmp)
            command = [
                _binary("codex"), "exec", "--ephemeral", "--ignore-rules", "--json",
                "-C", str(workspace), prompt,
            ]
        elif harness == "omp":
            command = [
                _binary("omp"), "-p", "--model", f"openrouter/{model}",
                "--thinking", reasoning, "--mode", "json", "--no-session",
                "--no-extensions", "--no-skills", "--no-rules", "--no-title",
                "--auto-approve", prompt,
            ]
        elif harness == "opencode":
            env.update({
                "XDG_DATA_HOME": str(tmp / "data"),
                "XDG_CONFIG_HOME": str(tmp / "config"),
                "XDG_CACHE_HOME": str(tmp / "cache"),
                "OPENCODE_DISABLE_AUTOUPDATE": "1",
                "OPENCODE_DISABLE_DEFAULT_PLUGINS": "1",
                "OPENCODE_DISABLE_LSP_DOWNLOAD": "1",
            })
            command = [
                _binary("opencode"), "--pure", "run", "--format", "json",
                "--model", f"openrouter/{model}", "--variant", reasoning,
                "--auto", "--dir", str(workspace), prompt,
            ]
        else:
            raise base.EvaluationError(f"Unknown harness: {harness}")

        try:
            process = subprocess.run(
                command,
                cwd=workspace,
                env=env,
                stdin=subprocess.DEVNULL,
                text=True,
                capture_output=True,
                timeout=timeout,
                check=False,
            )
            exit_code = process.returncode
            stdout = process.stdout
            stderr = process.stderr
        except subprocess.TimeoutExpired as exc:
            exit_code = None
            stdout = str(exc.stdout or "")
            stderr = str(exc.stderr or "") + "\nTIMEOUT"

        usage, tools, completed = summarize_output(harness, stdout, usage_file)
        return AgentRun(completed and exit_code == 0, exit_code, usage, tools, stdout, stderr)


def evaluate_once(
    harness: str,
    task: dict[str, Any],
    *,
    model: str,
    reasoning: str,
    workspace_parent: Path,
    config_root: Path,
    results_path: Path,
    raw_root: Path,
    timeout: int,
    keep_workspace: bool,
) -> dict[str, Any]:
    run_id = uuid.uuid4().hex[:10]
    workspace = base.prepare_repo(task, workspace_parent)
    baseline = base.run_verifier(task, workspace)
    started_at = datetime.now(UTC).isoformat()
    started = time.monotonic()
    error = ""
    agent = AgentRun(False, None, {}, {"count": 0, "errors": 0}, "", "")
    try:
        if baseline["passed"]:
            raise base.EvaluationError(f"Task {task['id']} passes before the agent runs")
        agent = _run_agent(
            harness,
            model=model,
            reasoning=reasoning,
            prompt=base.build_prompt(task, workspace),
            workspace=workspace,
            config_root=config_root,
            timeout=timeout,
        )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    verifier = base.run_verifier(task, workspace)
    changes = base.git_changes(workspace)
    grading = base.grade(task, baseline, verifier, changes)
    if error or not agent.completed:
        grading["passed"] = False
    outcome = {
        "passed": grading["passed"],
        "error": error or (None if agent.completed else f"harness exit={agent.exit_code}"),
        "agent_completed": agent.completed,
        "wall_ms": round((time.monotonic() - started) * 1000),
    }

    raw_root.mkdir(parents=True, exist_ok=True)
    stdout_path = raw_root / f"{run_id}-{harness}.stdout"
    stderr_path = raw_root / f"{run_id}-{harness}.stderr"
    stdout_path.write_text(agent.stdout, encoding="utf-8")
    stderr_path.write_text(agent.stderr, encoding="utf-8")
    result = {
        "schema_version": 1,
        "run_id": run_id,
        "started_at": started_at,
        "harness": harness,
        "task": {"id": task["id"], "title": task.get("title"), "definition": task.get("_path")},
        "variant": {"model": model, "provider": "openrouter", "reasoning": reasoning},
        "outcome": outcome,
        "grading": grading,
        "baseline_verifier": baseline,
        "final_verifier": verifier,
        "changes": changes,
        "usage": agent.usage,
        "tools": agent.tools,
        "runtime": {
            "exit_code": agent.exit_code,
            "stdout": str(stdout_path),
            "stderr": str(stderr_path),
        },
        "workspace": str(workspace) if keep_workspace or not grading["passed"] else None,
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
    if not keep_workspace and grading["passed"]:
        shutil.rmtree(workspace, ignore_errors=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", action="append", choices=(*HARNESSES, "all"), default=[])
    parser.add_argument("--task", action="append", default=[])
    parser.add_argument("--tasks-dir", type=Path, default=base.DEFAULT_TASKS_DIR)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--reasoning", default="medium")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--workspace-root", type=Path, default=Path.home() / ".hermes" / "evals" / "workspaces")
    parser.add_argument("--keep-workspace", action="store_true")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")

    harnesses = list(HARNESSES) if not args.harness or "all" in args.harness else args.harness
    tasks = base.load_tasks(args.tasks_dir, args.task)
    args.workspace_root.mkdir(parents=True, exist_ok=True)
    config_root = args.workspace_root / ".harness-config"
    config_root.mkdir(parents=True, exist_ok=True)
    raw_root = args.results.parent / "raw"
    results = []
    for task_index, task in enumerate(tasks):
        for repeat_index in range(args.repeat):
            offset = (task_index + repeat_index) % len(harnesses)
            run_order = harnesses[offset:] + harnesses[:offset]
            for harness in run_order:
                result = evaluate_once(
                    harness,
                    task,
                    model=args.model,
                    reasoning=args.reasoning,
                    workspace_parent=args.workspace_root,
                    config_root=config_root,
                    results_path=args.results,
                    raw_root=raw_root,
                    timeout=args.timeout,
                    keep_workspace=args.keep_workspace,
                )
                results.append(result)
                usage = result["usage"]
                state = "PASS" if result["outcome"]["passed"] else "FAIL"
                input_tokens = usage.get("input_tokens", usage.get("input", 0))
                output_tokens = usage.get("output_tokens", usage.get("output", 0))
                print(
                    f"{state} {harness} {task['id']} wall={result['outcome']['wall_ms']}ms "
                    f"tokens={input_tokens}/{output_tokens}",
                    flush=True,
                )
    failed = sum(1 for result in results if not result["outcome"]["passed"])
    print(json.dumps({"runs": len(results), "passed": len(results) - failed, "failed": failed,
                      "results": str(args.results)}, ensure_ascii=False))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
