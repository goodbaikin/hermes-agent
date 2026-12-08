import asyncio
import json
import sys
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from node_client.cua_handler import CuaHandler
from tools import node_computer_use as adapter
from tools.registry import registry


@pytest.fixture
def node(monkeypatch):
    from node_client import hermes_node_client as client
    monkeypatch.setattr(client, "COMMANDS", set(client.COMMANDS))
    monkeypatch.setattr(client, "HANDLERS", dict(client.HANDLERS))
    monkeypatch.setattr(client, "NODE_METADATA", dict(client.NODE_METADATA))
    return client


def test_opt_in_parser_and_registration(node):
    args = node.build_arg_parser().parse_args([])
    assert not args.allow_cua
    args = node.build_arg_parser().parse_args(["--allow-cua", "--cua-driver", "missing.exe"])
    node.configure_runtime_features(False, args.allow_cua, args.cua_driver)
    assert "computer.cua" in node.COMMANDS and "computer.use" not in node.COMMANDS
    assert node.HANDLERS["computer.cua"].command == "missing.exe"
    node.configure_runtime_features(False)
    assert "computer.cua" not in node.COMMANDS
    import tools.computer_use_tool  # Real discovery order no longer overwrites either entry.
    assert registry.get_entry("computer_use").toolset == "computer_use"
    assert registry.get_entry("node_computer_use").toolset == "node"
    from tools.toolsets import resolve_toolset
    assert "node_computer_use" in resolve_toolset("node")


def test_fresh_api_tool_discovery_exposes_remote_desktop_only_on_opt_in(tmp_path):
    probe = '''
from hermes_cli.tools_config import _get_platform_tools
from tools.schemas import get_tool_definitions

for config, expected in (({}, False), ({"platform_toolsets": {"api_server": ["hermes-api-server", "node"]}}, True)):
    tools = get_tool_definitions(
        enabled_toolsets=sorted(_get_platform_tools(config, "api_server")),
        quiet_mode=True, skip_tool_search_assembly=True,
    )
    assert ("node_computer_use" in {item["function"]["name"] for item in tools}) == expected
'''
    subprocess.run(
        [sys.executable, "-c", probe], cwd=Path(__file__).resolve().parents[2],
        env={**os.environ, "HERMES_HOME": str(tmp_path)}, check=True, timeout=30,
    )


@pytest.mark.parametrize("params", [
    {"action": "capture"}, {"action": "capture", "pid": True, "window_id": 2},
    {"action": "capture", "pid": 1, "window_id": 2, "delivery_mode": "foreground"},
    {"action": "capture", "pid": 1, "window_id": 2, "x": 9},
])
def test_guard_before_driver(params):
    result = asyncio.run(CuaHandler("/missing/driver")({**params, "session": "run"}))
    assert not result["success"]
    assert "absent" not in result["error"]


@pytest.mark.parametrize("output", ["not json", "name: list_apps\n\ninput_schema:\n{}"])
def test_describe_parser_refuses_incompatible_contract(output):
    class Driver(CuaHandler):
        async def _run(self, *args):
            return 0, output, ""
    result = asyncio.run(Driver()({"action": "list_apps", "session": "run"}))
    assert result["success"] is False and result["code"] == "cua_unavailable"


def test_standalone_script_entrypoint(tmp_path):
    import node_client
    source = Path(node_client.__file__).parent
    for name in ("hermes_node_client.py", "cua_handler.py", "node_activity.py"):
        shutil.copyfile(source / name, tmp_path / name)
    proc = subprocess.run([sys.executable, "-c",
        "import hermes_node_client as n; n.configure_runtime_features(False, True); "
        "assert 'computer.cua' in n.COMMANDS; "
        "assert n.build_arg_parser().parse_args(['--allow-cua']).allow_cua"],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": ""}, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("tree_field", ["tree_format", "include_accessibility_tree", None])
@pytest.mark.parametrize("mode,include_screenshot", [("som", True), ("ax", False), ("vision", True)])
def test_capture_uses_advertised_tree_contract(tree_field, mode, include_screenshot):
    called = []

    class Driver(CuaHandler):
        async def _run(self, *args):
            assert args == ("describe", "get_window_state")
            fields = {"pid": {}, "window_id": {}, "session": {}, "include_screenshot": {}}
            if tree_field:
                fields[tree_field] = {"enum": ["elements", "none"]} if tree_field == "tree_format" else {}
            return 0, "name: get_window_state\n\ninput_schema:\n" + json.dumps({"properties": fields}), ""

        async def _call(self, tool, args):
            called.append(tool)
            assert tool == "get_window_state"
            expected_tree = ("none" if mode == "vision" else "elements") if tree_field == "tree_format" else mode != "vision"
            assert args["include_screenshot"] is include_screenshot
            assert args[tree_field] == expected_tree
            assert ("tree_format" in args) != ("include_accessibility_tree" in args)
            return {"success": True, "screenshot_png_b64": "image", "elements": [{"element_token": "s00000001:0"}]}

    driver = Driver()
    result = asyncio.run(driver({"action": "capture", "session": "run", "pid": 1, "window_id": 2, "mode": mode}))
    assert result["success"] is bool(tree_field)
    if not tree_field:
        assert not called
        assert ("image-only capture" if mode == "vision" else "structured element capture") in result["error"]
    elif mode == "vision":
        assert result["screenshot_png_b64"] == "image" and not result.get("elements")
        assert driver.snapshots["run", 1, 2] == (set(), True)


@pytest.mark.platforms("windows")
def test_missing_windows_driver_refuses_without_fallback():
    result = asyncio.run(CuaHandler(r"C:\missing\cua-driver.exe")({
        "action": "list_apps", "session": "run"}))
    assert result["code"] == "cua_unavailable" and "absent" in result["error"]


@pytest.mark.platforms("linux")
def test_registry_node_dispatch_and_cli_fixture(tmp_path, monkeypatch, node):
    log = tmp_path / "calls.jsonl"
    binary = tmp_path / "driver"
    binary.write_text(f"#!{sys.executable}\n" + r'''
import json, sys
from pathlib import Path
log = Path(sys.argv[0]).with_name("calls.jsonl")
verb, tool = sys.argv[1:3]
if verb == "describe":
    fields = ["session", "pid", "window_id", "tree_format", "include_screenshot",
              "target", "delivery_mode", "element_token", "x", "y", "text", "keys", "direction", "amount"]
    print("name: " + tool + "\n\ninput_schema:\n" + json.dumps({"properties": {
        k: {"enum": ["background", "foreground"]} for k in fields}}))
else:
    args = json.loads(sys.argv[3])
    with log.open("a") as f: f.write(json.dumps([tool, args]) + "\n")
    if tool == "get_window_state":
        n = len(log.read_text().splitlines())
        print(json.dumps({"snapshot_id": str(n), "screenshot_png_b64": "aW1hZ2U=",
            "elements": [{"element_token": f"s{n}:1", "element_index": 1, "label": "Save"}]}))
    elif args.get("text") == "refuse":
        print(json.dumps({"code": "background_unavailable", "escalation": {"recommended": "foreground"}}))
        sys.exit(1)
    else:
        print(json.dumps({"effect": "unverifiable", "verified": False, "evidence": [], "route": "accessibility"}))
''', encoding="utf-8")
    binary.chmod(0o700)
    node.configure_runtime_features(False, True, str(binary))

    class Socket:
        async def send(self, value):
            self.result = json.loads(value)["payload"]

    def invoke(node_id, command, params, timeout_ms):
        assert timeout_ms == 150000
        socket = Socket()
        asyncio.run(node.handle_invoke(socket, {"id": "req", "command": command,
                                                "paramsJSON": json.dumps(params)}))
        return json.dumps(socket.result)

    monkeypatch.setattr(adapter, "node_invoke", invoke)
    base = {"node_id": "main", "backend": "cua", "pid": 42, "window_id": 99}

    def call(action, session="a", **params):
        if action in {"click", "type"}:
            params.setdefault("delivery_mode", "background")
        return json.loads(registry.dispatch("node_computer_use", {**base, "action": action, **params}, task_id=session))

    first = call("capture")
    token = first["elements"][0]["element_token"]
    for params in ({"window_id": 98}, {"node_id": "other"}):
        assert not call("click", element_token=token, **params)["success"]
    assert not call("click", session="b", element_token=token)["success"]
    result = call("click", element_token=token)
    assert result["action_result"]["effect"] == "unverifiable"
    assert result["action_result"]["verified"] is False
    assert result["capture"]["elements"]
    assert not call("click", element_token=token)["success"]  # Post-capture invalidates prior handles.
    token = result["capture"]["elements"][0]["element_token"]
    refused = call("type", element_token=token, text="refuse")
    assert refused["code"] == "background_unavailable" and "capture" not in refused
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert [c[0] for c in calls] == ["get_window_state", "click", "get_window_state", "type_text"]
    click = calls[1][1]
    assert click["target"] == {"kind": "window", "pid": 42, "window_id": 99}
    assert click["delivery_mode"] == "background" and click["element_token"] == first["elements"][0]["element_token"]
    assert len({c[1]["session"] for c in calls}) == 1
    missing = asyncio.run(CuaHandler(str(tmp_path / "absent"))({"action": "list_apps", "session": "run"}))
    assert "absent" in missing["error"]


def test_legacy_and_workspace_target_guard(monkeypatch):
    calls = []
    def invoke(node_id, command, params):
        calls.append((node_id, command, params))
        return json.dumps({"ok": True, "payload": {"success": True}})
    monkeypatch.setattr(adapter, "node_invoke", invoke)
    from agent import workspace_router as router
    monkeypatch.setattr(router, "should_route_to_node", lambda name: "main")
    for action in sorted(adapter.VALID_ACTIONS):
        assert json.loads(router.route_tool_call("computer_use", {"action": action, "x": 5, "y": 6}))["success"]
    assert all(c[0:2] == ("main", "computer.use") and c[2]["x"] == 5 for c in calls)
    mismatch = router.route_tool_call("computer_use", {"action": "screenshot", "node_id": "other"})
    assert mismatch is not None
    assert json.loads(mismatch)["code"] == "node_target_mismatch"
    assert len(calls) == len(adapter.VALID_ACTIONS)
    assert json.loads(registry.dispatch("node_computer_use", {"action": "capture", "backend": "cua", "node_id": "main"}))["code"] == "remote_session_required"


def test_explicit_remote_desktop_target_overrides_replace_workspace(tmp_path, monkeypatch):
    from agent.workspace_router import should_route_to_node
    from tools.calls import handle_function_call

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "workspace_mode: replace\nactive_workspace: dev\nworkspaces:\n  dev:\n    node_id: dev-win01\n",
        encoding="utf-8",
    )
    calls = []

    def invoke(node_id, command, params, *, timeout_ms):
        calls.append((node_id, command, params["session"]))
        reply = {"ok": True, "payload": {"success": True}} if node_id != "offline" else {
            "ok": False, "error": {"message": "Node offline not connected"},
        }
        return json.dumps(reply)

    monkeypatch.setattr(adapter, "node_invoke", invoke)
    request = {"action": "list_windows", "backend": "cua"}
    for selection in ({"node_id": "main"}, {}, {"node_id": "dev-win01"}):
        result = handle_function_call("node_computer_use", {**request, **selection}, task_id="desktop")
        assert json.loads(result)["success"]
    assert [(node, command) for node, command, _ in calls] == [
        ("main", "computer.cua"), ("dev-win01", "computer.cua"), ("dev-win01", "computer.cua"),
    ]
    assert calls[0][2] != calls[1][2] == calls[2][2]
    assert should_route_to_node("terminal") == "dev-win01"
    result = handle_function_call("node_computer_use", {**request, "node_id": "offline"}, task_id="desktop")
    assert json.loads(result)["error"] == "Node offline not connected"
    for invalid in ("local", "main/../../dev-win01", " main ", ""):
        result = handle_function_call("node_computer_use", {**request, "node_id": invalid}, task_id="desktop")
        assert json.loads(result)["code"] == "invalid_desktop_node"
    assert [node for node, _, _ in calls[3:]] == ["offline"]


def test_remote_capture_is_local_image_without_base64_history(tmp_path, monkeypatch):
    import base64
    from PIL import Image
    from api_server.media import render_assistant_media

    path = tmp_path / "remote.png"
    Image.new("RGB", (2, 2), "red").save(path)
    encoded = base64.b64encode(path.read_bytes()).decode()
    monkeypatch.setattr(adapter, "node_invoke", lambda *a, **kw:
                        json.dumps({"ok": True, "payload": {"success": True,
                        "capture": {"screenshot_png_b64": encoded, "elements": []}}}))
    raw = registry.dispatch("node_computer_use", {
        "action": "capture", "backend": "cua", "node_id": "main"}, task_id="session")
    assert isinstance(raw, str)
    payload = json.loads(raw)
    capture = payload["capture"]
    assert "screenshot_png_b64" not in capture
    local = Path(capture["screenshot_path"])
    assert local.read_bytes() == path.read_bytes()
    history = [{"role": "tool", "session_id": "session", "content": json.dumps(payload)}]
    displayed = render_assistant_media(f"MEDIA:{local}", role="assistant", session_id="session", history=history)
    assert displayed == f"![image](data:image/png;base64,{encoded})"
