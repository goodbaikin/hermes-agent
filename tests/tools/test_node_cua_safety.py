"""Remote capture results must be bounded; unsupported input must not be delivered."""
import asyncio
import base64
import json
from pathlib import Path

import pytest

from node_client.cua_handler import CuaHandler
from tools import node_computer_use as adapter
from tools.registry import registry


PNG = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aXioAAAAASUVORK5CYII=')


@pytest.mark.parametrize('nested', [False, True])
@pytest.mark.parametrize('kind', ['valid', 'encoded_limit', 'decoded_limit', 'invalid', 'not_png', 'wrong_type'])
def test_capture_does_not_put_image_data_in_tool_history(monkeypatch, kind, nested):
    encoded = {'valid': base64.b64encode(PNG).decode(), 'invalid': 'invalid-base64!',
               'not_png': base64.b64encode(b'not an image').decode(), 'wrong_type': 42}.get(kind)
    if kind == 'encoded_limit':
        encoded = 'A' * (7 * 1024 * 1024 + 1)
    if kind == 'decoded_limit':
        encoded = base64.b64encode(b'\x89PNG\r\n\x1a\n' + b'x' * (5 * 1024 * 1024)).decode()
    capture = {'success': True, 'screenshot_png_b64': encoded, 'elements': []}
    payload = {'success': True, 'action_result': {'success': True}, 'capture': capture} if nested else capture
    monkeypatch.setattr(adapter, 'node_invoke', lambda *a, **kw: json.dumps({'ok': True, 'payload': payload}))
    output = registry.dispatch('node_computer_use', {'action': 'capture', 'node_id': 'main', 'backend': 'cua',
                                                   'pid': 1, 'window_id': 2}, task_id='capture-test')
    result = json.loads(output)
    image = result.get('capture', result)
    assert result['success'] and 'screenshot_png_b64' not in image
    assert len(output) < 4096
    if kind == 'valid':
        assert Path(image['screenshot_path']).read_bytes() == PNG
    else:
        assert image['screenshot_error'] and 'screenshot_path' not in image
    if nested:
        assert result['action_result']['success']


def test_coordinate_scroll_is_not_silently_delivered():
    class Driver(CuaHandler):
        def __init__(self):
            super().__init__()
            self.calls = []
        async def _check(self, tool, required):
            return {'tree_format': {}}
        async def _call(self, tool, args):
            self.calls.append((tool, args))
            return {'success': True, 'screenshot_png_b64': 'image', 'elements': [{'element_token': 'snapshot:1'}]}
    async def run():
        driver = Driver()
        target = {'session': 'test', 'pid': 1, 'window_id': 2}
        assert (await driver({'action': 'capture', **target}))['success']
        for point in ([10, 20], [80, 90]):
            result = await driver({'action': 'scroll', 'direction': 'down', 'coordinate': point, **target})
            assert not result['success'] and 'Coordinate scrolling' in result['error']
        assert [tool for tool, args in driver.calls] == ['get_window_state']
        assert (await driver({'action': 'scroll', 'direction': 'down', 'element_token': 'snapshot:1', **target}))['success']
        assert driver.calls[1][0] == 'scroll' and driver.calls[1][1]['element_token'] == 'snapshot:1'
    asyncio.run(run())


@pytest.mark.parametrize("decision,owner_after,expected", [
    (False, True, "foreground_approval_required"),
    (True, False, "desktop_usage_lost"),
    (True, True, None),
])
@pytest.mark.parametrize("delivery", [{}, {"delivery_mode": "foreground"}])
def test_foreground_key_requires_approval_and_current_lease(monkeypatch, decision, owner_after, expected, delivery):
    from types import SimpleNamespace
    from tools import node_desktop_usage

    checks, dispatched = [], []

    def before_action(node, *, require_owner=False):
        assert node == "dev-win01" and require_owner
        checks.append(node)
        if len(checks) > 1 and not owner_after:
            return {"success": False, "code": "desktop_usage_lost"}

    monkeypatch.setattr(node_desktop_usage, "current_usage", lambda: SimpleNamespace(
        session="turn-owner", before_action=before_action))
    monkeypatch.setattr(adapter, "_approve_foreground_key", lambda *a: {"approved": decision})
    monkeypatch.setattr(adapter, "invoke_approved_foreground_key", lambda node, params: (
        dispatched.append((node, params)) or json.dumps({"ok": True, "payload": {"success": True}})))
    params = {"action": "key", "keys": "Enter", "backend": "cua", "node_id": "dev-win01",
              "pid": 12, "window_id": 34, **delivery}
    raw = registry.dispatch("node_computer_use", params, task_id="a")
    assert isinstance(raw, str)
    result = json.loads(raw)
    assert result.get("code") == expected
    assert len(dispatched) == (expected is None)
    if dispatched:
        assert dispatched[0][1]["usage_session"] == "turn-owner"
    raw = registry.dispatch("node_computer_use", {**params, "keys": "Ctrl+Enter",
                                                   "delivery_mode": "foreground"}, task_id="a")
    assert isinstance(raw, str) and json.loads(raw)["code"] == "foreground_enter_only"


@pytest.mark.parametrize("keys,mode", [("Escape", {}), ("Enter", {"delivery_mode": "background"})])
def test_remote_background_input_remains_available(monkeypatch, keys, mode):
    calls = []
    monkeypatch.setattr(adapter, "node_invoke", lambda node, command, params, **kw: (
        calls.append((command, params)) or json.dumps({"ok": True, "payload": {"success": True}})))
    args = {"action": "key", "keys": keys, "backend": "cua", "node_id": "dev-win01",
            "pid": 12, "window_id": 34, **mode}
    raw = registry.dispatch("node_computer_use", args, task_id="a")
    assert isinstance(raw, str) and json.loads(raw)["success"]
    assert len(calls) == 1 and calls[0][0] == "computer.cua"
    assert calls[0][1].get("delivery_mode", "background") == "background"


def test_foreground_approval_never_uses_automatic_consent(monkeypatch):
    from tools import approval

    monkeypatch.setattr(approval, "_yolo_active", lambda: True)
    monkeypatch.setattr(approval, "_presence", lambda cb: (None, False, False, False))
    assert not adapter._approve_foreground_key("dev-win01", 1, 2)["approved"]
    monkeypatch.setattr(approval, "_presence", lambda cb: (None, True, False, False))
    monkeypatch.setattr(approval, "_present_with_selected_transport", lambda **kw: (None, None))
    def prompt(*args, **kwargs):
        assert not kwargs["allow_permanent"] and not kwargs["allow_session"]
        return "once"
    monkeypatch.setattr(approval, "prompt_dangerous_approval", prompt)
    assert adapter._approve_foreground_key("dev-win01", 1, 2)["approved"]


def test_foreground_approval_uses_standalone_run_notifier(monkeypatch):
    from api_server.handlers.runs import _approval_event_choices
    from tools import approval

    monkeypatch.setattr(approval, "_presence", lambda cb: (None, False, False, False))
    monkeypatch.setattr(approval, "_get_session_platform", lambda: "api_server")
    monkeypatch.setattr(approval, "_gateway_notify_cb", lambda session: lambda card: None)
    monkeypatch.setattr(approval, "_present_with_selected_transport", lambda **kw: (None, None))

    def decide(session, notifier, card, **kw):
        assert _approval_event_choices(smart_denied=False, allow_permanent=card["allow_permanent"],
                                       allow_session=card["allow_session"]) == ["once", "deny"]
        return {"choice": "once", "reason": None, "resolved": True}

    monkeypatch.setattr(approval, "_await_gateway_decision", decide)
    assert adapter._approve_foreground_key("dev-win01", 1, 2)["approved"]


def test_foreground_http_rejects_raw_and_replayed_invokes(monkeypatch):
    from aiohttp.test_utils import make_mocked_request
    from api_server.handlers import nodes
    from tools import node_invoke as transport

    calls = []

    async def invoke(**params):
        calls.append(params)
        return {"ok": True}

    monkeypatch.setattr(nodes.NODE_REGISTRY, "invoke", invoke)

    def request(path, method, body, timeout):
        async def send_request():
            req = make_mocked_request("POST", path, match_info={"node_id": "dev-win01"})
            async def read():
                return json.loads(json.dumps(body))
            monkeypatch.setattr(req, "json", read)
            response = await nodes.handle_node_invoke(req, check_auth=lambda _: None)
            assert isinstance(response.body, bytes)
            return json.loads(response.body)

        def send():
            return asyncio.run(send_request())
        result = send()
        if "foreground_receipt" in body["params"]:
            assert send()["error"]["code"] == "foreground_approval_required"
        return result

    monkeypatch.setattr(transport, "_api_request", request)
    params = {"action": "key", "keys": "Enter", "delivery_mode": "foreground", "usage_session": "owner"}
    raw = transport.node_invoke("dev-win01", "computer.cua", params)
    assert json.loads(raw)["error"]["code"] == "foreground_approval_required"
    assert json.loads(transport.invoke_approved_foreground_key("dev-win01", params))["ok"]
    assert len(calls) == 1 and calls[0]["params"] == params


def test_node_foreground_checks_target_capture_and_owner_before_native_input(monkeypatch):
    from node_client import cua_handler

    calls, owner = [], "other-turn"

    async def usage_status(_):
        return {"state": "HermesUses", "hermes_session": owner}

    def press(pid, window):
        calls.append((pid, window))
        return {"success": True, "effect": "unverifiable", "os_key_down_observed": True}

    monkeypatch.setattr(cua_handler, "_press_windows_enter", press)

    class Driver(CuaHandler):
        async def _check(self, tool, required):
            assert tool == "get_window_state"  # No driver hotkey/focus as fallback.
            return {"tree_format": {}}

        async def _call(self, tool, args):
            assert tool == "get_window_state"
            return {"success": True, "elements": []}

    async def run():
        nonlocal owner
        driver = Driver(usage_status=usage_status)
        target = {"session": "driver-session", "pid": 1, "window_id": 2}
        enter = {**target, "action": "key", "keys": "Enter", "delivery_mode": "foreground",
                 "usage_session": "this-turn"}
        assert not (await driver(enter))["success"]
        assert (await driver({**target, "action": "capture"}))["success"]
        assert (await driver(enter))["code"] == "desktop_usage_required"
        assert not calls
        owner = "this-turn"
        result = await driver(enter)
        assert result["capture"]["success"] and result["action_result"]["effect"] == "unverifiable"
        assert calls == [(1, 2)]

    asyncio.run(run())
