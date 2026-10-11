"""
Node Computer Use Tool — Remote desktop control via node operations.

Provides computer_use functionality for remote nodes (Windows/Linux/macOS)
through the node_invoke API. In workspace replace mode, calls are automatically
routed to the active workspace's node.

The distinct node_computer_use registration preserves legacy coordinate actions;
backend=cua explicitly selects the standalone driver's background transport.
"""

import base64
import hashlib
import json
import uuid
from typing import Any, Dict

from tools.computer_use.schema import COMPUTER_USE_SCHEMA

CUA_ACTIONS = {"capture", "click", "double_click", "right_click", "type", "key", "scroll", "list_apps", "list_windows", "end_session"}

from tools.node_invoke import node_invoke


def _stage_capture(payload, session_id):
    """Make a remote capture readable by local vision and authorized image delivery."""
    from hermes_constants import get_hermes_home

    capture = payload.get("capture", payload)
    if not isinstance(capture, dict):
        return
    encoded = capture.get("screenshot_png_b64")
    if not isinstance(encoded, str) or len(encoded) > 7 * 1024 * 1024:
        return
    try:
        data = base64.b64decode(encoded, validate=True)
    except ValueError:
        return
    if len(data) > 5 * 1024 * 1024 or not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return
    folder = get_hermes_home() / "cache" / "node-media" / hashlib.sha256(session_id.encode()).hexdigest()[:24]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid.uuid4().hex}.png"
    path.write_bytes(data)
    capture["screenshot_path"] = str(path)
    del capture["screenshot_png_b64"]  # Avoid putting base64 into model history.


# Valid actions matching PR #20660 schema
VALID_ACTIONS = {
    "screenshot", "left_click", "right_click", "middle_click", "double_click",
    "mouse_move", "mouse_drag", "scroll", "type", "key",
    "cursor_position", "screen_size", "get_active_window", "wait",
}


def computer_use(
    action: str,
    x: int = None,
    y: int = None,
    x2: int = None,
    y2: int = None,
    text: str = None,
    keys: str = None,
    direction: str = None,
    amount: int = None,
    ms: int = None,
    region: list = None,
    redact_regions: list = None,
    node_id: str = None,
    backend: str = "legacy",
    session_id: str | None = None,
    **kwargs,
) -> str:
    """Execute a computer use action on a local or remote node.

    If node_id is provided (or resolved via workspace routing), the action
    is executed on that remote node via the node_invoke API.
    """
    if backend not in {"legacy", "cua"}:
        return json.dumps({"success": False, "error": "Unsupported computer backend"})
    if action not in (CUA_ACTIONS if backend == "cua" else VALID_ACTIONS):
        return json.dumps({"error": f"Unknown action: {action}"}, ensure_ascii=False)

    # Build params dict, omitting None values
    params: Dict[str, Any] = {"action": action}
    for key, val in [
        ("x", x), ("y", y), ("x2", x2), ("y2", y2),
        ("text", text), ("keys", keys),
        ("direction", direction), ("amount", amount), ("ms", ms),
        ("region", region), ("redact_regions", redact_regions),
    ]:
        if val is not None:
            params[key] = val

    # Remote execution via node
    if node_id:
        if backend == "cua":
            if node_id == "local" or not session_id:
                return json.dumps({"success": False, "code": "remote_session_required"})
            params.update({k: v for k, v in kwargs.items()
                           if k in COMPUTER_USE_SCHEMA["parameters"]["properties"] or k == "element_token"})
            params["session"] = "hermes-" + hashlib.sha256(
                json.dumps([node_id, session_id]).encode()).hexdigest()[:24]
        result_str = (node_invoke(node_id, "computer.cua", params, timeout_ms=150000) if backend == "cua"
                      else node_invoke(node_id, "computer.use", params))
        try:
            result = json.loads(result_str)
            if result.get("ok"):
                payload = result.get("payload", {})
                if backend == "cua" and isinstance(payload, dict):
                    _stage_capture(payload, session_id)
                return json.dumps(payload, ensure_ascii=False)
            else:
                return json.dumps({
                    "success": False,
                    "error": result.get("error", {}).get("message", "Unknown error"),
                }, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

    # Local execution — not implemented yet (requires local computer_use backend)
    return json.dumps({
        "success": False,
        "error": "Local computer_use not available. Use workspace replace mode or specify node_id.",
    }, ensure_ascii=False)


# Tool registration
try:
    from tools.registry import registry

    registry.register(
        name="node_computer_use",
        toolset="node",
        schema={
            "name": "node_computer_use",
            "description": "Remote desktop control. backend=legacy preserves screenshot/absolute-coordinate games (may move focus). Opt-in backend=cua requires the node's computer.cua command and running driver; capture exact pid/window_id, then use its element_token. Cua is background-only and returns action_result plus fresh capture; a delivered action is not proof of task success. No backend fallback.",
            "parameters": {
                "type": "object",
                "properties": {
                    **{k: COMPUTER_USE_SCHEMA["parameters"]["properties"][k]
                       for k in ("pid", "window_id", "mode", "coordinate", "delivery_mode", "capture_after")},
                    "backend": {"type": "string", "enum": ["legacy", "cua"], "default": "legacy"},
                    "element_token": {"type": "string", "description": "Opaque token from the latest Cua capture; never invent a token or use a bare index."},
                    "action": {
                        "type": "string",
                        "enum": sorted(VALID_ACTIONS | CUA_ACTIONS),
                        "description": "Action to perform",
                    },
                    "x": {"type": "integer", "description": "X coordinate (absolute screen pixels)"},
                    "y": {"type": "integer", "description": "Y coordinate (absolute screen pixels)"},
                    "x2": {"type": "integer", "description": "Drag destination X"},
                    "y2": {"type": "integer", "description": "Drag destination Y"},
                    "text": {"type": "string", "description": "Text to type"},
                    "keys": {"type": "string", "description": "Key combination (e.g. 'Win+R', 'Ctrl+C')"},
                    "direction": {"type": "string", "enum": ["up", "down", "left", "right"], "description": "Scroll direction"},
                    "amount": {"type": "integer", "description": "Scroll amount (ticks)", "default": 3},
                    "ms": {"type": "integer", "description": "Wait duration in milliseconds"},
                    "region": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Screenshot crop region [x1, y1, x2, y2]",
                    },
                    "redact_regions": {
                        "type": "array",
                        "items": {"type": "array", "items": {"type": "integer"}},
                        "description": "Regions to black out [[x1,y1,x2,y2], ...]",
                    },
                    "node_id": {"type": "string", "description": "Target node ID (auto-set in replace mode)"},
                },
                "required": ["action"],
            },
        },
        handler=lambda args, **kw: computer_use(**args, session_id=kw.get("session_id") or kw.get("task_id")),
    )
except ImportError:
    pass
