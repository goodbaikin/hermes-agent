#!/usr/bin/env python3
"""Exercise real workspace routing against connected Hermes nodes.

The probe only creates disposable ``.hermes-runtime-probe`` directories under
configured workspace roots. It never touches project files.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.workspace_context import reset_workspace, set_workspace
from agent.workspace_manager import get_workspace_manager
from agent.workspace_router import route_tool_call, should_route_to_node
from tools.node_invoke import node_list


class ProbeFailure(RuntimeError):
    pass


def _json_result(value: str | None, operation: str) -> dict[str, Any]:
    if value is None:
        raise ProbeFailure(f"{operation}: call unexpectedly stayed local")
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ProbeFailure(f"{operation}: invalid JSON result: {value[:300]}") from exc
    if isinstance(parsed, dict) and parsed.get("error"):
        raise ProbeFailure(f"{operation}: {parsed['error']}")
    return parsed if isinstance(parsed, dict) else {"value": parsed}


def _connected_nodes() -> dict[str, dict[str, Any]]:
    payload = json.loads(node_list())
    if not payload.get("ok"):
        raise ProbeFailure(f"node list failed: {payload.get('error')}")
    return {str(node["nodeId"]): node for node in payload.get("nodes", [])}


def _is_windows(node: dict[str, Any]) -> bool:
    return str(node.get("platform") or "").lower().startswith("win")


def _terminal_probe_command(token: str, windows: bool) -> str:
    if windows:
        return f"Write-Output '{token}'; Write-Output $PWD.Path"
    return f"printf '%s\\n' '{token}'; pwd"


def _mkdir_command(relative_dir: str, windows: bool) -> str:
    if windows:
        return f"New-Item -ItemType Directory -Force -Path '{relative_dir}' | Out-Null"
    return f"mkdir -p '{relative_dir}'"


def _cleanup_command(relative_dir: str, windows: bool) -> str:
    if windows:
        return f"Remove-Item -Recurse -Force -ErrorAction SilentlyContinue '{relative_dir}'"
    return f"rm -rf '{relative_dir}'"


def _normalize_path(value: str) -> str:
    return value.strip().replace("\\", "/").rstrip("/").lower()


def _workspace_probe(
    workspace: str,
    node: dict[str, Any],
    run_id: str,
    iterations: int,
    barrier: threading.Barrier,
) -> dict[str, Any]:
    manager = get_workspace_manager()
    definition = manager.get_workspace(workspace)
    if definition is None:
        raise ProbeFailure(f"workspace {workspace!r} is not configured")
    expected_node = str(definition.node_id)
    windows = _is_windows(node)
    token = f"HERMES_{workspace.upper()}_{run_id}"
    relative_dir = f".hermes-runtime-probe/{run_id}"
    relative_file = f"{relative_dir}/{workspace}.txt"
    context_token = set_workspace(workspace)
    started = time.monotonic()
    try:
        barrier.wait(timeout=15)
        routed_nodes = []
        terminal_spans = []
        for _ in range(iterations):
            routed = should_route_to_node("terminal")
            routed_nodes.append(routed)
            if routed != expected_node:
                raise ProbeFailure(
                    f"{workspace}: expected {expected_node}, resolved {routed}"
                )
            before = time.monotonic()
            terminal = _json_result(
                route_tool_call(
                    "terminal",
                    {
                        "command": _terminal_probe_command(token, windows),
                        "timeout": 30,
                    },
                ),
                f"{workspace} terminal",
            )
            terminal_spans.append(round((time.monotonic() - before) * 1000))
            output = str(terminal.get("output") or "")
            if token not in output:
                raise ProbeFailure(f"{workspace}: terminal token missing: {output!r}")
            expected_root = str(definition.path_prefixes[0])
            normalized_output = _normalize_path(output)
            normalized_root = _normalize_path(os.path.expanduser(expected_root))
            if normalized_root not in normalized_output:
                raise ProbeFailure(
                    f"{workspace}: cwd mismatch, expected {expected_root!r}, got {output!r}"
                )

        _json_result(
            route_tool_call(
                "terminal",
                {"command": _mkdir_command(relative_dir, windows), "timeout": 30},
            ),
            f"{workspace} mkdir",
        )
        original = f"token={token}\nunicode=日本語-äöü-🚀\nstate=before\n"
        _json_result(
            route_tool_call("write_file", {"path": relative_file, "content": original}),
            f"{workspace} write",
        )
        read_back = route_tool_call(
            "read_file", {"path": relative_file, "offset": 1, "limit": 20}
        )
        if read_back is None or token not in read_back or "日本語-äöü-🚀" not in read_back:
            raise ProbeFailure(f"{workspace}: UTF-8 read-back mismatch: {read_back!r}")

        _json_result(
            route_tool_call(
                "patch",
                {
                    "mode": "replace",
                    "path": relative_file,
                    "old_string": "state=before",
                    "new_string": "state=after",
                },
            ),
            f"{workspace} patch",
        )
        patched = route_tool_call(
            "read_file", {"path": relative_file, "offset": 1, "limit": 20}
        )
        if patched is None or "state=after" not in patched or "state=before" in patched:
            raise ProbeFailure(f"{workspace}: patch read-back mismatch: {patched!r}")

        search = _json_result(
            route_tool_call(
                "search_files",
                {
                    "pattern": token,
                    "path": relative_dir,
                    "target": "content",
                    "limit": 20,
                },
            ),
            f"{workspace} search",
        )
        if int(search.get("total_count") or 0) < 1:
            raise ProbeFailure(f"{workspace}: search did not find probe token")

        execute = _json_result(
            route_tool_call(
                "execute_code",
                {
                    "code": (
                        "import os, sys\n"
                        f"print({token!r})\n"
                        "print(os.getcwd())\n"
                        "print(sys.platform)\n"
                    ),
                    "timeout": 30,
                },
            ),
            f"{workspace} execute_code",
        )
        if token not in str(execute.get("output") or ""):
            raise ProbeFailure(f"{workspace}: execute_code token missing: {execute!r}")

        return {
            "workspace": workspace,
            "node_id": expected_node,
            "platform": node.get("platform"),
            "iterations": iterations,
            "routed_nodes": sorted(set(routed_nodes)),
            "terminal_ms": terminal_spans,
            "file_utf8": True,
            "patch": True,
            "search": True,
            "execute_code": True,
            "elapsed_ms": round((time.monotonic() - started) * 1000),
        }
    finally:
        try:
            route_tool_call(
                "terminal",
                {"command": _cleanup_command(relative_dir, windows), "timeout": 30},
            )
        except Exception:
            pass
        reset_workspace(context_token)


def _default_isolation_probe(iterations: int, barrier: threading.Barrier) -> dict[str, Any]:
    context_token = set_workspace("default")
    try:
        barrier.wait(timeout=15)
        resolved = [should_route_to_node("terminal") for _ in range(iterations * 20)]
        if any(node is not None for node in resolved):
            raise ProbeFailure(f"default workspace leaked to remote node: {resolved}")
        return {
            "workspace": "default",
            "node_id": "local",
            "iterations": iterations * 20,
            "remote_routes": 0,
        }
    finally:
        reset_workspace(context_token)


def run(iterations: int) -> dict[str, Any]:
    manager = get_workspace_manager()
    nodes = _connected_nodes()
    targets = []
    for workspace in ("dev", "webui"):
        definition = manager.get_workspace(workspace)
        if definition is None:
            raise ProbeFailure(f"required workspace {workspace!r} is missing")
        node_id = str(definition.node_id)
        node = nodes.get(node_id)
        if node is None:
            raise ProbeFailure(f"required node {node_id!r} is not connected")
        targets.append((workspace, node))

    run_id = uuid.uuid4().hex[:10]
    barrier = threading.Barrier(len(targets) + 1)
    results = []
    with ThreadPoolExecutor(max_workers=len(targets) + 1) as pool:
        futures = [
            pool.submit(_workspace_probe, workspace, node, run_id, iterations, barrier)
            for workspace, node in targets
        ]
        futures.append(pool.submit(_default_isolation_probe, iterations, barrier))
        for future in as_completed(futures):
            results.append(future.result())

    return {
        "ok": True,
        "run_id": run_id,
        "workspace_mode": "replace",
        "connected_nodes": sorted(nodes),
        "results": sorted(results, key=lambda item: item["workspace"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be at least 1")
    try:
        result = run(args.iterations)
    except Exception as exc:
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print("PASS" if result.get("ok") else "FAIL", json.dumps(result, ensure_ascii=False))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
