"""
Node Computer Use Tool — Remote desktop control via node operations.

Provides computer_use functionality for remote nodes (Windows/Linux/macOS)
through the node_invoke API. In workspace replace mode, the active workspace's
node is the default unless node_computer_use names a remote node explicitly.

The distinct node_computer_use registration preserves legacy coordinate actions;
backend=cua explicitly selects the standalone Cua transport.
"""

import base64
import hashlib
import json
import re
import uuid
from typing import Any

from tools.computer_use.schema import COMPUTER_USE_SCHEMA
from tools.node_invoke import invoke_approved_foreground_input, node_invoke
from tools.registry import registry

CUA_INPUT_ACTIONS = {"click", "double_click", "right_click", "type", "key", "scroll"}
CUA_FOREGROUND_ACTIONS = CUA_INPUT_ACTIONS | {"bring_to_front"}
CUA_ACTIONS = CUA_FOREGROUND_ACTIONS | {"capture", "list_apps", "list_windows", "end_session"}
USAGE_ACTIONS = {"acquire", "release"}

def _approve_foreground_input(node_id, pid, window_id, action, keys=None):
    from approval.gate import _approved, _run_approval_gate
    from approval.context import _get_approval_mode

    # Honor the explicit profile setting, not YOLO, heuristics, or unattended approval.
    if _get_approval_mode() == "off":
        return _approved()
    operation = f"key {json.dumps(keys[:80])}" if action == "key" and isinstance(keys, str) else action
    description = ("Bring a remote window to the foreground and leave it there" if action == "bring_to_front"
                   else "Run one foreground input on a remote node")
    return _run_approval_gate(
        pattern_key=f"node-cua:foreground:{action}", description=description,
        display_target=f"{node_id}: {operation} (PID {pid}, window {window_id})",
        autoapprove_log_prefix="Remote foreground input", require_human=True, once_only=True,
        no_human_block_message="This action requires a live human approval channel.",
    )


def _stage_capture(payload, session_id):
    """Make a remote capture readable by local vision and authorized image delivery."""
    from hermes_constants import get_hermes_home

    capture = payload.get("capture", payload)
    if not isinstance(capture, dict):
        return
    encoded = capture.pop("screenshot_png_b64", None)
    if encoded is None:
        return
    if not isinstance(encoded, str) or len(encoded) > 7 * 1024 * 1024:
        capture["screenshot_error"] = "Screenshot omitted: invalid encoding or image exceeds size limit"
        return
    try:
        data = base64.b64decode(encoded, validate=True)
    except ValueError:
        capture["screenshot_error"] = "Screenshot omitted: invalid base64 encoding"
        return
    if len(data) > 5 * 1024 * 1024 or not data.startswith(b"\x89PNG\r\n\x1a\n"):
        capture["screenshot_error"] = "Screenshot omitted: invalid PNG or image exceeds size limit"
        return
    folder = get_hermes_home() / "cache" / "node-media" / hashlib.sha256(session_id.encode()).hexdigest()[:24]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid.uuid4().hex}.png"
    path.write_bytes(data)
    capture["screenshot_path"] = str(path)



# Valid actions matching PR #20660 schema
VALID_ACTIONS = {
    "screenshot", "left_click", "right_click", "middle_click", "double_click",
    "mouse_move", "mouse_drag", "scroll", "type", "key",
    "cursor_position", "screen_size", "get_active_window", "wait",
}


def computer_use(
    action: str,
    x: int | None = None,
    y: int | None = None,
    x2: int | None = None,
    y2: int | None = None,
    text: str | None = None,
    keys: str | None = None,
    direction: str | None = None,
    amount: int | None = None,
    ms: int | None = None,
    region: list | None = None,
    redact_regions: list | None = None,
    node_id: str | None = None,
    backend: str = "legacy",
    wait_timeout_seconds: float = 86400,
    session_id: str | None = None,
    **kwargs,
) -> str:
    """Execute a computer use action on a local or remote node.

    If node_id is provided (or resolved via workspace routing), the action
    is executed on that remote node via the node_invoke API.
    """
    if node_id is not None and (
        not isinstance(node_id, str) or node_id == "local" or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", node_id)
    ):
        return json.dumps({"success": False, "code": "invalid_desktop_node", "error": "Specify an exact remote node ID"})
    if backend not in {"legacy", "cua"}:
        return json.dumps({"success": False, "error": "Unsupported computer backend"})
    from tools.node_desktop_usage import current_usage
    usage = current_usage()
    if action in USAGE_ACTIONS:
        if not node_id or node_id == "local" or usage is None:
            return json.dumps({"success": False, "code": "desktop_usage_scope_required"})
        result = (usage.acquire(node_id, wait_timeout_seconds) if action == "acquire"
                  else usage.release(node_id))
        return json.dumps(result, ensure_ascii=False)
    if action not in (CUA_ACTIONS if backend == "cua" else VALID_ACTIONS):
        return json.dumps({"error": f"Unknown action: {action}"}, ensure_ascii=False)

    if action == "bring_to_front" and kwargs.get("delivery_mode") not in (None, "foreground"):
        return json.dumps({"success": False, "code": "foreground_required",
                           "error": "bring_to_front requires foreground delivery"})
    if kwargs.get("delivery_mode") is None and backend == "cua" and action in CUA_FOREGROUND_ACTIONS:
        kwargs["delivery_mode"] = "foreground"
    foreground = kwargs.get("delivery_mode") == "foreground"
    usage_session = None
    if foreground:
        pid, window_id = kwargs.get("pid"), kwargs.get("window_id")
        if (backend != "cua" or action not in CUA_FOREGROUND_ACTIONS
                or not node_id or node_id == "local" or not session_id
                or any(type(v) is not int or v <= 0 for v in (pid, window_id))
                or kwargs.get("bring_to_front") or kwargs.get("raise_window")):
            return json.dumps({"success": False, "code": "foreground_target_required",
                               "error": "Foreground actions require Cua and an exact remote pid/window_id"})
        if usage is None:
            return json.dumps({"success": False, "code": "desktop_usage_required"})
        failure = usage.before_action(node_id, require_owner=True)
        if failure is not None:
            return json.dumps(failure, ensure_ascii=False)
        usage_session = usage.session
        approval = _approve_foreground_input(node_id, pid, window_id, action, keys)
        if not approval.get("approved"):
            return json.dumps({"success": False, "code": "foreground_approval_required",
                               "error": approval.get("message")}, ensure_ascii=False)

    # Build params dict, omitting None values
    params: dict[str, Any] = {"action": action}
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
        if usage is not None and action != "end_session":
            failure = usage.before_action(node_id, require_owner=True) if foreground else usage.before_action(node_id)
            if failure is not None:
                return json.dumps(failure, ensure_ascii=False)
        if backend == "cua":
            if node_id == "local" or not session_id:
                return json.dumps({"success": False, "code": "remote_session_required"})
            params.update({k: v for k, v in kwargs.items()
                           if k in COMPUTER_USE_SCHEMA["parameters"]["properties"] or k == "element_token"})
            params["session"] = "hermes-" + hashlib.sha256(
                json.dumps([node_id, session_id]).encode()).hexdigest()[:24]
        if foreground:
            result_str = invoke_approved_foreground_input(node_id, {**params, "usage_session": usage_session})
        elif backend == "cua":
            result_str = node_invoke(node_id, "computer.cua", params, timeout_ms=150000)
        else:
            result_str = node_invoke(node_id, "computer.use", params)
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


# Built-in discovery only recognizes module-level registrations.
registry.register(
    name="node_computer_use",
    toolset="node",
    schema={
        "name": "node_computer_use",
        "description": "Remote desktop control. Acquire waits internally and renews desktop ownership for the turn; release ends it. Acquire before launching a game or sending foreground input. No model polling is needed. Cua input defaults to foreground and may change focus; each action requires user approval unless the profile disables approvals. Use delivery_mode=background explicitly to opt out. Capture the exact pid/window_id before input. Delivery is not proof of task success. No backend fallback.",
        "parameters": {
            "type": "object",
            "properties": {
                **{k: COMPUTER_USE_SCHEMA["parameters"]["properties"][k]
                   for k in ("pid", "window_id", "coordinate", "capture_after")},
                "mode": {"type": "string", "enum": ["som", "vision", "ax"],
                         "description": "Capture and post-input readback: som = image and tree (default); "
                                        "vision = image only, no accessibility tree; ax = tree only."},
                "delivery_mode": {"type": "string", "enum": ["background", "foreground"],
                                  "description": "Cua input defaults to foreground; use background explicitly to opt out."},
                "backend": {"type": "string", "enum": ["legacy", "cua"], "default": "legacy"},
                "element_token": {"type": "string", "description": "Opaque token from the latest Cua capture; never invent a token or use a bare index."},
                "action": {
                    "type": "string",
                    "enum": sorted(VALID_ACTIONS | CUA_ACTIONS | USAGE_ACTIONS),
                    "description": "Action to perform. After acquire and capture, Cua bring_to_front leaves that "
                                   "exact Windows target in front without input. Read its requested_target and "
                                   "foreground_target to confirm focus; no extra command is needed.",
                },
                "wait_timeout_seconds": {"type": "number", "minimum": 0, "maximum": 604800, "default": 86400,
                                         "description": "Maximum internal acquire wait; no model calls while waiting. Seconds, at most seven days."},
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
                "node_id": {"type": "string", "description": "Exact remote desktop node ID. Overrides the workspace for this call only; omit to use the active workspace's node in replace mode."},
            },
            "required": ["action"],
        },
    },
    handler=lambda args, **kw: computer_use(**args, session_id=kw.get("session_id") or kw.get("task_id")),
)
