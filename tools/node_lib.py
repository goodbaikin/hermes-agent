"""
Node Library — High-level wrappers for remote/local node operations.

Provides read/write/patch/exec/list functions that work with both remote nodes
(via node_invoke HTTP API) and local node (direct execution).
"""

import base64
import json
from typing import Any, Optional

from tools.node_invoke import node_invoke


def _parse_result(result_str: str) -> dict[str, Any]:
    """Parse node_invoke JSON result and check for errors."""
    result = json.loads(result_str)
    if not result.get("ok"):
        error = result.get("error", {})
        raise RuntimeError(f"Node operation failed: {error.get('message', 'Unknown error')}")
    
    # payload may be double-encoded JSON string
    payload = result.get("payload")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
            result["payload"] = payload
        except json.JSONDecodeError:
            pass  # keep as string if not valid JSON
    
    return result


def node_read(node_id: str, path: str, offset: int = 1, limit: int | None = None) -> str:
    """Read a file from a node (text). Supports pagination via offset/limit."""
    # Expand ~ to home directory
    if path.startswith("~"):
        import os
        path = os.path.expanduser(path)
    elif not path.startswith("/") and not path.startswith("C:"):
        # Resolve relative path using workspace config
        if node_id == "local":
            import os
            path = os.path.abspath(path)
        else:
            from agent.workspace_manager import get_node_workdir
            workdir = get_node_workdir(node_id)
            if workdir:
                # Ensure trailing slash for concatenation
                prefix = workdir if workdir.endswith("/") else workdir + "/"
                path = prefix + path
            else:
                # Fallback for remote Windows nodes
                if node_id.startswith("dev-win") or node_id.startswith("win-"):
                    path = f"C:/Users/goodb/workspace/{path}"
                else:
                    path = f"/home/node/workspace/{path}"
    
    params = {"path": path, "encoding": "utf-8"}
    if offset is not None:
        params["offset"] = offset
    if limit is not None:
        params["limit"] = limit
    
    result_str = node_invoke(node_id, "file.read", params)
    result = _parse_result(result_str)
    
    payload = result["payload"]
    if payload.get("binary") or payload.get("encoding") == "base64":
        raw = base64.b64decode(payload["content"])
        return raw.decode("utf-8-sig")  # BOM auto-remove
    return payload.get("content", "")


def node_write(node_id: str, path: str, content: str) -> dict[str, Any]:
    """Write a file to a node (text)."""
    # Expand ~ to home directory
    if path.startswith("~"):
        import os
        path = os.path.expanduser(path)
    elif not path.startswith("/") and not path.startswith("C:"):
        # Resolve relative path using workspace config
        if node_id == "local":
            import os
            path = os.path.abspath(path)
        else:
            from agent.workspace_manager import get_node_workdir
            workdir = get_node_workdir(node_id)
            if workdir:
                prefix = workdir if workdir.endswith("/") else workdir + "/"
                path = prefix + path
            else:
                if node_id.startswith("dev-win") or node_id.startswith("win-"):
                    path = f"C:/Users/goodb/workspace/{path}"
                else:
                    path = f"/home/node/workspace/{path}"
    
    content_b64 = base64.b64encode(content.encode("utf-8")).decode()
    result_str = node_invoke(node_id, "file.write", {
        "path": path,
        "content": content_b64,
    })
    return _parse_result(result_str)


def node_patch(node_id: str, path: str, changes: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply content-based patches to a file on a node."""
    text = node_read(node_id, path)
    
    for change in changes:
        old = change["old"]
        new = change["new"]
        
        if isinstance(old, list):
            old = "\n".join(old)
        if isinstance(new, list):
            new = "\n".join(new)
        
        if old not in text:
            raise ValueError(f"Patch target not found: {old[:100]}...")
        
        text = text.replace(old, new, 1)
    
    return node_write(node_id, path, text)


def node_patch_v4a(node_id: str, patch: str, base_dir: str | None = None) -> dict[str, Any]:
    """Apply a V4A patch payload to files on a node."""
    params: dict[str, Any] = {"patch": patch}
    if base_dir:
        params["base_dir"] = base_dir
    result_str = node_invoke(node_id, "file.patch", params)
    return _parse_result(result_str)


def node_lsp_lint(node_id: str, path: str, content: str, workspace_root: str | None = None) -> list[dict[str, Any]]:
    """Run LSP diagnostics on a file after write/patch.

    Returns a list of diagnostic dicts, or empty list if LSP is unavailable.
    """
    # Map file extension to LSP language identifier
    import os
    ext = os.path.splitext(path)[1].lower()
    lang_map = {
        '.cs': 'csharp',
        '.py': 'python',
        '.ts': 'typescript',
        '.js': 'javascript',
        '.rs': 'rust',
        '.go': 'go',
    }
    lang = lang_map.get(ext)
    if not lang:
        return []

    if workspace_root is None:
        # Derive workspace root from file path (parent directory)
        workspace_root = str(os.path.dirname(path) or ".")

    try:
        result_str = node_invoke(node_id, "lsp", {
            "action": "lint_after_write",
            "language": lang,
            "file_path": path,
            "workspace_root": workspace_root,
            "content": content,
            "delta": True,
        }, timeout_ms=60000)
        result = json.loads(result_str)
        if not result.get("ok"):
            return []
        payload = result.get("payload", {})
        if isinstance(payload, dict):
            return payload.get("diagnostics", [])
        return []
    except Exception:
        return []


def _timeout_seconds_to_ms(timeout: float | str | None) -> int:
    """Return a sane node invocation timeout in milliseconds.

    The public ``node_exec`` tool exposes timeout in seconds, while the node
    control plane uses timeoutMs. Keeping this conversion in one place avoids
    the nasty seconds-becomes-milliseconds failure mode.
    """
    try:
        seconds = float(timeout if timeout is not None else 300)
    except (TypeError, ValueError):
        seconds = 300.0
    if seconds <= 0:
        seconds = 300.0
    return int(seconds * 1000)


def node_exec(node_id: str, cmd: str, timeout: int = 300, cwd: Optional[str] = None) -> dict[str, Any]:
    """Execute a command on a node."""
    timeout_ms = _timeout_seconds_to_ms(timeout)
    params = {
        "cmd": cmd,
        "timeoutMs": timeout_ms,
    }
    if cwd:
        params["cwd"] = cwd
    
    # Let the node command run for timeoutMs, plus a small transport grace
    # window for result serialization and WebSocket/API round-trips.
    result_str = node_invoke(
        node_id,
        "terminal.exec",
        params,
        timeout_ms=max(timeout_ms + 5000, 30000),
    )
    result = _parse_result(result_str)
    
    # Normalize payload: terminal.exec returns stdout/stderr/exitCode
    payload = result.get("payload", {})
    if "stdout" in payload:
        result["payload"] = {
            "output": payload.get("stdout", ""),
            "stderr": payload.get("stderr", ""),
            "exit_code": payload.get("exitCode", 0),
        }
    
    return result


def node_background(
    node_id: str,
    action: str,
    *,
    cmd: str = "",
    cwd: Optional[str] = None,
    process_id: str = "",
    stdout_offset: int = 0,
    stderr_offset: int = 0,
) -> dict[str, Any]:
    """Start, inspect, or stop a node-managed terminal process."""
    params: dict[str, Any] = {"action": action}
    if cmd:
        params["cmd"] = cmd
    if cwd:
        params["cwd"] = cwd
    if process_id:
        params["processId"] = process_id
    if stdout_offset:
        params["stdoutOffset"] = stdout_offset
    if stderr_offset:
        params["stderrOffset"] = stderr_offset
    result = _parse_result(node_invoke(node_id, "terminal.background", params))
    return result.get("payload", {})


def node_list_dir(node_id: str, path: str) -> list[dict[str, Any]]:
    """List directory contents on a node."""
    result_str = node_invoke(node_id, "file.list", {"path": path})
    result = _parse_result(result_str)
    return result["payload"].get("entries", [])


def node_search(node_id: str, pattern: str, path: str = ".", file_glob: str | None = None, 
                target: str = "content", limit: int = 50) -> list[dict[str, Any]]:
    """Search files on a node using native node commands (search.content/search.files)."""
    
    # Resolve relative path to absolute for local node
    if not path.startswith("/") and not path.startswith("~") and not path.startswith("C:"):
        if node_id == "local":
            import os
            path = os.path.abspath(path)
        else:
            from agent.workspace_manager import get_node_workdir
            workdir = get_node_workdir(node_id)
            if workdir:
                prefix = workdir if workdir.endswith("/") else workdir + "/"
                path = prefix + path
    
    if target == "files":
        result_str = node_invoke(node_id, "search.files", {
            "pattern": file_glob or pattern,
            "path": path,
            "limit": limit,
        })
    else:
        result_str = node_invoke(node_id, "search.content", {
            "pattern": pattern,
            "path": path,
            "file_glob": file_glob,
            "limit": limit,
        })
    
    result = _parse_result(result_str)
    payload = result["payload"]
    
    if target == "files":
        return [
            {
                "file": m.get("path", ""),
                "line": 0,
                "content": "",
            }
            for m in payload.get("matches", [])
        ]
    else:
        return [
            {
                "file": m.get("path", ""),
                "line": m.get("line", 0),
                "content": m.get("content", ""),
            }
            for m in payload.get("matches", [])
        ]


def node_find_files(node_id: str, pattern: str, path: str = ".", limit: int = 50) -> list[str]:
    """Find files by name pattern on a node using native search.files command."""
    
    # Resolve relative path to absolute for local node
    if not path.startswith("/") and not path.startswith("~") and not path.startswith("C:"):
        if node_id == "local":
            import os
            path = os.path.abspath(path)
        else:
            from agent.workspace_manager import get_node_workdir
            workdir = get_node_workdir(node_id)
            if workdir:
                prefix = workdir if workdir.endswith("/") else workdir + "/"
                path = prefix + path

    result_str = node_invoke(node_id, "search.files", {
        "pattern": pattern,
        "path": path,
        "limit": limit,
    })
    
    result = _parse_result(result_str)
    payload = result["payload"]
    
    return [m.get("path", "") for m in payload.get("matches", [])]


# ---------------------------------------------------------------------------
# Computer Use wrappers
# ---------------------------------------------------------------------------

def node_screenshot(node_id: str, region: list | None = None, redact_regions: list | None = None) -> dict:
    """Take a screenshot on a remote node. Returns dict with screenshot_b64."""
    params = {"action": "screenshot"}
    if region:
        params["region"] = region
    if redact_regions:
        params["redact_regions"] = redact_regions
    result_str = node_invoke(node_id, "computer.use", params)
    result = _parse_result(result_str)
    return result.get("payload", {})

def node_click(node_id: str, x: int, y: int, button: str = "left") -> dict:
    """Click at coordinates on a remote node."""
    action_map = {
        "left": "left_click",
        "right": "right_click",
        "middle": "middle_click",
    }
    result_str = node_invoke(node_id, "computer.use", {
        "action": action_map.get(button, "left_click"),
        "x": x, "y": y,
    })
    result = _parse_result(result_str)
    return result.get("payload", {})

def node_double_click(node_id: str, x: int, y: int) -> dict:
    """Double-click at coordinates on a remote node."""
    result_str = node_invoke(node_id, "computer.use", {
        "action": "double_click", "x": x, "y": y,
    })
    result = _parse_result(result_str)
    return result.get("payload", {})

def node_mouse_move(node_id: str, x: int, y: int) -> dict:
    """Move mouse to coordinates on a remote node."""
    result_str = node_invoke(node_id, "computer.use", {
        "action": "mouse_move", "x": x, "y": y,
    })
    result = _parse_result(result_str)
    return result.get("payload", {})

def node_drag(node_id: str, x1: int, y1: int, x2: int, y2: int) -> dict:
    """Drag from (x1,y1) to (x2,y2) on a remote node."""
    result_str = node_invoke(node_id, "computer.use", {
        "action": "mouse_drag",
        "x": x1, "y": y1, "x2": x2, "y2": y2,
    })
    result = _parse_result(result_str)
    return result.get("payload", {})

def node_type(node_id: str, text: str) -> dict:
    """Type text on a remote node."""
    result_str = node_invoke(node_id, "computer.use", {
        "action": "type", "text": text,
    })
    result = _parse_result(result_str)
    return result.get("payload", {})

def node_key(node_id: str, keys: str) -> dict:
    """Send key combination on a remote node (e.g. 'Win+R', 'Ctrl+C')."""
    result_str = node_invoke(node_id, "computer.use", {
        "action": "key", "keys": keys,
    })
    result = _parse_result(result_str)
    return result.get("payload", {})

def node_scroll(node_id: str, direction: str = "down", amount: int = 3) -> dict:
    """Scroll on a remote node."""
    result_str = node_invoke(node_id, "computer.use", {
        "action": "scroll", "direction": direction, "amount": amount,
    })
    result = _parse_result(result_str)
    return result.get("payload", {})

def node_cursor_position(node_id: str) -> dict:
    """Get cursor position on a remote node."""
    result_str = node_invoke(node_id, "computer.use", {"action": "cursor_position"})
    result = _parse_result(result_str)
    return result.get("payload", {})

def node_screen_size(node_id: str) -> dict:
    """Get screen size on a remote node."""
    result_str = node_invoke(node_id, "computer.use", {"action": "screen_size"})
    result = _parse_result(result_str)
    return result.get("payload", {})

def node_get_active_window(node_id: str) -> dict:
    """Get active window on a remote node."""
    result_str = node_invoke(node_id, "computer.use", {"action": "get_active_window"})
    result = _parse_result(result_str)
    return result.get("payload", {})


def node_browser_debug_status(node_id: str, port: int = 9222, public_host: Optional[str] = None) -> dict[str, Any]:
    """Inspect a node's Chromium-family remote debugging endpoint."""
    params: dict[str, Any] = {"port": port}
    if public_host:
        params["public_host"] = public_host
    result_str = node_invoke(node_id, "browser.debug_status", params)
    result = _parse_result(result_str)
    return result.get("payload", {})


def node_browser_debug_launch(
    node_id: str,
    browser: str = "auto",
    port: int = 9222,
    user_data_dir: Optional[str] = None,
    profile_directory: Optional[str] = None,
    public_host: Optional[str] = None,
    extra_args: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Launch a Chromium-family browser on a node with CDP enabled."""
    params: dict[str, Any] = {
        "browser": browser,
        "port": port,
        "extra_args": extra_args or [],
    }
    if user_data_dir:
        params["user_data_dir"] = user_data_dir
    if profile_directory:
        params["profile_directory"] = profile_directory
    if public_host:
        params["public_host"] = public_host
    result_str = node_invoke(node_id, "browser.debug_launch", params, timeout_ms=30000)
    result = _parse_result(result_str)
    return result.get("payload", {})


def _as_tool_result(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


# Tool registration
try:
    from tools.registry import registry

    def _register(**spec):
        """Serialize dict/list results; the registry accepts only JSON strings."""
        handler = spec["handler"]
        spec["handler"] = lambda args, **kw: _as_tool_result(handler(args, **kw))
        registry.register(**spec)

    _register(
        name="node_read",
        toolset="node",
        schema={
            "name": "node_read",
            "description": "Read a file from a local or remote node",
            "parameters": {
                "type": "object",
                "properties": {
                    "node_id": {"type": "string", "description": "Node ID ('local' for this machine)"},
                    "path": {"type": "string", "description": "File path to read"},
                    "offset": {"type": "integer", "description": "Line number to start from (1-based)", "default": 1},
                    "limit": {"type": "integer", "description": "Maximum lines to return", "default": 500},
                },
                "required": ["node_id", "path"],
            },
        },
        handler=lambda args, **kw: node_read(
            node_id=args.get("node_id", ""),
            path=args.get("path", ""),
            offset=args.get("offset", 1),
            limit=args.get("limit"),
        ),
    )
    _register(
        name="node_write",
        toolset="node",
        schema={
            "name": "node_write",
            "description": "Write a file to a local or remote node",
            "parameters": {
                "type": "object",
                "properties": {
                    "node_id": {"type": "string", "description": "Node ID ('local' for this machine)"},
                    "path": {"type": "string", "description": "File path to write"},
                    "content": {"type": "string", "description": "Text content to write"},
                },
                "required": ["node_id", "path", "content"],
            },
        },
        handler=lambda args, **kw: node_write(
            node_id=args.get("node_id", ""),
            path=args.get("path", ""),
            content=args.get("content", ""),
        ),
    )
    _register(
        name="node_patch",
        toolset="node",
        schema={
            "name": "node_patch",
            "description": "Apply content-based patches to a file on a node",
            "parameters": {
                "type": "object",
                "properties": {
                    "node_id": {"type": "string", "description": "Node ID ('local' for this machine)"},
                    "path": {"type": "string", "description": "File path to patch"},
                    "changes": {
                        "type": "array",
                        "description": "List of {old, new} changes",
                        "items": {
                            "type": "object",
                            "properties": {
                                "old": {"type": "string", "description": "Text to replace"},
                                "new": {"type": "string", "description": "Replacement text"},
                            },
                            "required": ["old", "new"],
                        },
                    },
                },
                "required": ["node_id", "path", "changes"],
            },
        },
        handler=lambda args, **kw: node_patch(
            node_id=args.get("node_id", ""),
            path=args.get("path", ""),
            changes=args.get("changes", []),
        ),
    )
    _register(
        name="node_exec",
        toolset="node",
        schema={
            "name": "node_exec",
            "description": "Execute a command on a local or remote node",
            "parameters": {
                "type": "object",
                "properties": {
                    "node_id": {"type": "string", "description": "Node ID ('local' for this machine)"},
                    "cmd": {"type": "string", "description": "Command to execute"},
                    "timeout": {"type": "integer", "description": "Timeout in seconds", "default": 300},
                },
                "required": ["node_id", "cmd"],
            },
        },
        handler=lambda args, **kw: node_exec(
            node_id=args.get("node_id", ""),
            cmd=args.get("cmd", ""),
            timeout=args.get("timeout", 300),
        ),
    )
    _register(
        name="node_list_dir",
        toolset="node",
        schema={
            "name": "node_list_dir",
            "description": "List directory contents on a local or remote node",
            "parameters": {
                "type": "object",
                "properties": {
                    "node_id": {"type": "string", "description": "Node ID ('local' for this machine)"},
                    "path": {"type": "string", "description": "Directory path to list"},
                },
                "required": ["node_id", "path"],
            },
        },
        handler=lambda args, **kw: node_list_dir(
            node_id=args.get("node_id", ""),
            path=args.get("path", ""),
        ),
    )
    _register(
        name="node_search",
        toolset="node",
        schema={
            "name": "node_search",
            "description": "Search file contents on a node (OS-agnostic: uses ripgrep on Linux, PowerShell on Windows)",
            "parameters": {
                "type": "object",
                "properties": {
                    "node_id": {"type": "string", "description": "Node ID ('local' for this machine)"},
                    "pattern": {"type": "string", "description": "Search pattern (regex supported on Linux)"},
                    "path": {"type": "string", "description": "Directory to search in", "default": "."},
                    "file_glob": {"type": "string", "description": "File pattern filter (e.g. '*.py')"},
                    "target": {"type": "string", "enum": ["content", "files"], "description": "Search target", "default": "content"},
                    "limit": {"type": "integer", "description": "Max results", "default": 50},
                },
                "required": ["node_id", "pattern"],
            },
        },
        handler=lambda args, **kw: node_search(
            node_id=args.get("node_id", ""),
            pattern=args.get("pattern", ""),
            path=args.get("path", "."),
            file_glob=args.get("file_glob"),
            target=args.get("target", "content"),
            limit=args.get("limit", 50),
        ),
    )
    _register(
        name="node_find_files",
        toolset="node",
        schema={
            "name": "node_find_files",
            "description": "Find files by name pattern on a node (OS-agnostic)",
            "parameters": {
                "type": "object",
                "properties": {
                    "node_id": {"type": "string", "description": "Node ID ('local' for this machine)"},
                    "pattern": {"type": "string", "description": "File name pattern (e.g. '*.py')"},
                    "path": {"type": "string", "description": "Directory to search in", "default": "."},
                    "limit": {"type": "integer", "description": "Max results", "default": 50},
                },
                "required": ["node_id", "pattern"],
            },
        },
        handler=lambda args, **kw: node_find_files(
            node_id=args.get("node_id", ""),
            pattern=args.get("pattern", ""),
            path=args.get("path", "."),
            limit=args.get("limit", 50),
        ),
    )
    _register(
        name="node_browser_debug_status",
        toolset="node",
        schema={
            "name": "node_browser_debug_status",
            "description": "Inspect a node's Chromium-family remote debugging endpoint and get the CDP URL to use with /browser connect",
            "parameters": {
                "type": "object",
                "properties": {
                    "node_id": {"type": "string", "description": "Node ID ('local' for this machine)"},
                    "port": {"type": "integer", "description": "Remote debugging port", "default": 9222},
                    "public_host": {"type": "string", "description": "Optional externally reachable host/IP to rewrite the websocket URL"},
                },
                "required": ["node_id"],
            },
        },
        handler=lambda args, **kw: node_browser_debug_status(
            node_id=args.get("node_id", ""),
            port=args.get("port", 9222),
            public_host=args.get("public_host"),
        ),
    )
    _register(
        name="node_browser_debug_launch",
        toolset="node",
        schema={
            "name": "node_browser_debug_launch",
            "description": "Launch a Chromium-family browser on a node with remote debugging enabled for later /browser connect use",
            "parameters": {
                "type": "object",
                "properties": {
                    "node_id": {"type": "string", "description": "Node ID ('local' for this machine)"},
                    "browser": {"type": "string", "description": "Browser to launch: auto, chrome, edge, brave, chromium", "default": "auto"},
                    "port": {"type": "integer", "description": "Remote debugging port", "default": 9222},
                    "user_data_dir": {"type": "string", "description": "Optional Chromium user-data-dir. Use this if you need an isolated debug profile."},
                    "profile_directory": {"type": "string", "description": "Optional profile directory name inside the user data dir, e.g. Default or Profile 1"},
                    "public_host": {"type": "string", "description": "Optional externally reachable host/IP to rewrite the websocket URL"},
                    "extra_args": {
                        "type": "array",
                        "description": "Extra Chromium command-line arguments",
                        "items": {"type": "string"},
                    },
                },
                "required": ["node_id"],
            },
        },
        handler=lambda args, **kw: node_browser_debug_launch(
            node_id=args.get("node_id", ""),
            browser=args.get("browser", "auto"),
            port=args.get("port", 9222),
            user_data_dir=args.get("user_data_dir"),
            profile_directory=args.get("profile_directory"),
            public_host=args.get("public_host"),
            extra_args=args.get("extra_args"),
        ),
    )
except ImportError:
    pass
