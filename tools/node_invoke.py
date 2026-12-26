"""
Node Invoke Tool — HTTP API wrapper for remote node execution.

Calls the API Server's /v1/nodes endpoints to invoke commands on remote nodes.
This avoids the process-isolation issue where Agent and Gateway run in separate processes.
"""

import json
import secrets
import subprocess
import threading
import urllib.request
from typing import Any, Dict, Optional

from agent.secret_scope import get_secret_str
from terminal_backends.local import build_subprocess_env

API_BASE = "http://127.0.0.1:8642"


def api_key() -> str:
    """The API Server bearer token, from the served profile's ``API_SERVER_KEY`` secret."""
    return get_secret_str("API_SERVER_KEY")


def _api_request(path: str, method: str = "GET", body: Optional[dict[str, Any]] = None, *, timeout: float = 30) -> dict[str, Any]:
    """Make an HTTP request to the API Server."""
    url = f"{API_BASE}{path}"
    headers = {
        "Authorization": f"Bearer {api_key()}",
        "Content-Type": "application/json",
    }
    
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
    else:
        req = urllib.request.Request(url, headers=headers, method=method)
    
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return {"ok": False, "error": {"code": "HTTP_ERROR", "message": str(e), "status": e.code}}
    except Exception as e:
        return {"ok": False, "error": {"code": "REQUEST_FAILED", "message": str(e)}}


def node_list() -> str:
    """List all connected remote nodes."""
    result = _api_request("/v1/nodes")
    return json.dumps(result, ensure_ascii=False, default=str)


def node_describe(node_id: str) -> str:
    """Describe a specific node by ID."""
    result = _api_request("/v1/nodes")
    nodes = result.get("nodes", [])
    node = next((n for n in nodes if n.get("nodeId") == node_id), None)
    if not node:
        return json.dumps({"ok": False, "error": {"code": "NOT_FOUND", "message": f"Node '{node_id}' not connected"}}, ensure_ascii=False)
    return json.dumps({"ok": True, "node": node}, ensure_ascii=False, default=str)


def node_invoke(node_id: str, command: str, params: Optional[dict[str, Any]] = None, timeout_ms: int = 30000) -> str:
    """Invoke a command on a remote node."""
    try:
        timeout_ms = int(float(timeout_ms))
    except (TypeError, ValueError):
        timeout_ms = 30000
    if timeout_ms <= 0:
        timeout_ms = 30000
    
    # ローカルノードの場合は直接実行
    if node_id == "local":
        return _execute_local(command, params or {})
    
    body = {
        "command": command,
        "params": params or {},
        "timeoutMs": timeout_ms,
    }
    # Wait for the control-plane deadline plus HTTP response delivery time.
    result = _api_request(
        f"/v1/nodes/{node_id}/invoke", method="POST", body=body,
        timeout=timeout_ms / 1000 + 5,
    )
    return json.dumps(result, ensure_ascii=False, default=str)


# The model-visible generic RPC must not be able to manufacture foreground consent.
# Receipts cross only this API process's loopback HTTP boundary and are single use.
_foreground_receipts = {}
_foreground_lock = threading.Lock()


def invoke_approved_foreground_input(node_id, params):
    receipt = secrets.token_urlsafe(32)
    with _foreground_lock:
        _foreground_receipts[receipt] = (node_id, params.copy())
    try:
        return node_invoke(node_id, "computer.cua", {**params, "foreground_receipt": receipt}, timeout_ms=150000)
    finally:
        with _foreground_lock:
            _foreground_receipts.pop(receipt, None)


def consume_foreground_receipt(node_id, params):
    receipt = params.pop("foreground_receipt", None)
    if not isinstance(receipt, str):
        return False
    with _foreground_lock:
        return _foreground_receipts.pop(receipt, None) == (node_id, params)


def _execute_local(command: str, params: dict[str, Any]) -> str:
    """ローカルで直接ツール実行"""
    if command == "terminal.exec":
        # handle_function_call has no terminal.exec and would apply workspace routing.
        try:
            # terminal.exec carries a shell command line by design, as the remote node runs it.
            proc = subprocess.run(  # noqa: S602
                params.get("cmd", ""), shell=True, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False,
                cwd=params.get("cwd") or None, env=build_subprocess_env(),
                timeout=int(params.get("timeoutMs") or 300000) / 1000,
            )
        except subprocess.TimeoutExpired:
            return json.dumps({"ok": False, "error": {"code": "TIMEOUT", "message": "local command timed out"}})
        return json.dumps({"ok": True, "payload": {
            "stdout": proc.stdout, "stderr": proc.stderr, "exitCode": proc.returncode,
        }}, ensure_ascii=False)
    try:
        from tools.calls import handle_function_call
        result = handle_function_call(command, params)
        return json.dumps({"ok": True, "payload": result}, ensure_ascii=False, default=str)
    except Exception as e:
        return json.dumps({"ok": False, "error": {"code": "LOCAL_EXEC_FAILED", "message": str(e)}}, ensure_ascii=False)


# Tool registration
try:
    from tools.registry import registry
    
    registry.register(
        name="node_list",
        toolset="node",
        schema={
            "name": "node_list",
            "description": "List all connected remote nodes",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
        handler=lambda args, **kw: node_list(),
    )
    registry.register(
        name="node_describe",
        toolset="node",
        schema={
            "name": "node_describe",
            "description": "Describe a specific remote node",
            "parameters": {
                "type": "object",
                "properties": {
                    "node_id": {"type": "string", "description": "Node ID to describe"},
                },
                "required": ["node_id"],
            },
        },
        handler=lambda args, **kw: node_describe(
            node_id=args.get("node_id", ""),
        ),
    )
    registry.register(
        name="node_invoke",
        toolset="node",
        schema={
            "name": "node_invoke",
            "description": "Invoke a command on a remote node",
            "parameters": {
                "type": "object",
                "properties": {
                    "node_id": {"type": "string", "description": "Node ID to invoke"},
                    "command": {"type": "string", "description": "Command to execute"},
                    "params": {"type": "object", "description": "Command parameters"},
                    "timeout_ms": {"type": "integer", "description": "Timeout in milliseconds", "default": 30000},
                },
                "required": ["node_id", "command"],
            },
        },
        handler=lambda args, **kw: node_invoke(
            node_id=args.get("node_id", ""),
            command=args.get("command", ""),
            params=args.get("params"),
            timeout_ms=args.get("timeout_ms", 30000),
        ),
    )
except ImportError:
    pass
