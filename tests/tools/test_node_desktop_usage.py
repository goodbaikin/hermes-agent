"""Desktop ownership waits run inside one tool, never as model polling turns."""
import contextvars
import json
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from node_client.node_activity import NodeActivity
from tools import node_computer_use as adapter
from tools import node_desktop_usage as usage
from tools.registry import registry


class Node:
    def __init__(self):
        self.idle = 0
        self.busy = threading.Event()
        self.renewed = threading.Event()
        self.ended = threading.Event()
        self.calls = []
        self.activity = NodeActivity(SimpleNamespace(snapshot=lambda: (self.idle, None)),
                                     display_probe=lambda: ([], None))

    def rpc(self, node, command, params, timeout_ms):
        assert node == "main" and command == "node.usage" and timeout_ms == 12000
        self.calls.append(params["action"])
        result = self.activity.usage(params["action"], params["session"])
        if not result["success"]:
            self.busy.set()
        if params["action"] == "renew":
            self.renewed.set()
        if params["action"] == "end":
            self.ended.set()
        return json.dumps({"ok": True, "payload": result})


def agent():
    return SimpleNamespace(_interrupt_requested=False, _touch_activity=Mock())


def test_registry_acquire_waits_then_claims_and_scope_releases(monkeypatch):
    node = Node()
    monkeypatch.setattr(usage, "node_invoke", node.rpc)
    result = []
    host = agent()
    host.tool_progress_callback = Mock()
    with usage.desktop_usage_scope(host) as scope:
        ctx = contextvars.copy_context()
        worker = threading.Thread(target=lambda: result.append(ctx.run(registry.dispatch,
            "node_computer_use", {"action": "acquire", "node_id": "main", "wait_timeout_seconds": 60})))
        worker.start()
        assert node.busy.wait(5)
        assert not result
        node.idle = 1000
        worker.join(10)
        assert not worker.is_alive()
        assert json.loads(result[0])["state"] == "HermesUses"
        assert node.activity.session == scope.session
        host._touch_activity.assert_called()
        assert [c.kwargs["phase"] for c in host.tool_progress_callback.call_args_list] == ["waiting_for_node", "running"]
    assert node.ended.is_set() and node.activity.session is None
    assert usage.current_usage() is None


@pytest.mark.parametrize("kind", ["timeout", "interrupt", "unknown", "transport"])
def test_wait_stops_without_gui_or_replay(monkeypatch, kind):
    node, host = Node(), agent()
    rpc = node.rpc
    if kind == "interrupt":
        host._interrupt_requested = True
    elif kind == "unknown":
        rpc = lambda *a, **k: json.dumps({"ok": True, "payload": {"success": False, "state": None}})
    elif kind == "transport":
        rpc = Mock(return_value=json.dumps({"ok": False, "error": {"message": "lost response"}}))
    scope = usage.DesktopUsage(host, rpc=rpc)
    try:
        result = scope.acquire("main", 0)
        assert not result["success"] and not scope.nodes
        if kind == "transport":
            assert [c.args[2]["action"] for c in rpc.call_args_list] == ["begin", "end"]
        if kind == "interrupt":
            assert not node.calls
    finally:
        scope.close()


def test_stop_while_waiting_is_cancellable():
    node, host = Node(), agent()
    scope = usage.DesktopUsage(host, rpc=node.rpc)
    results = []
    worker = threading.Thread(target=lambda: results.append(scope.acquire("main", 60)))
    worker.start()
    assert node.busy.wait(5)
    host._interrupt_requested = True
    worker.join(5)
    assert not worker.is_alive()
    assert results[0]["code"] == "desktop_wait_interrupted"
    scope.close()


def test_stop_racing_success_releases_late_claim():
    node, host = Node(), agent()
    node.idle = 1000
    def rpc(*args, **kwargs):
        result = node.rpc(*args, **kwargs)
        if args[2]["action"] == "begin":
            host._interrupt_requested = True
        return result
    scope = usage.DesktopUsage(host, rpc=rpc)
    assert not scope.acquire("main", 0)["success"]
    assert node.activity.session is None
    scope.close()


def test_automatic_renewal_and_interrupt_cleanup(monkeypatch):
    node, host = Node(), agent()
    node.idle = 1000
    monkeypatch.setattr(usage, "node_invoke", node.rpc)
    with usage.desktop_usage_scope(host) as scope:
        scope.renew_interval = 0.01
        assert scope.acquire("main", 0)["success"]
        assert node.renewed.wait(5)
        host._interrupt_requested = True
        assert node.ended.wait(5)
        scope.thread.join(5)
        assert not scope.thread.is_alive()
        assert node.activity.session is None


def test_human_return_prevents_further_gui_actions(monkeypatch):
    node = Node()
    node.idle = 1000
    monkeypatch.setattr(usage, "node_invoke", node.rpc)
    gui = Mock(return_value=json.dumps({"ok": True, "payload": {"success": True}}))
    monkeypatch.setattr(adapter, "node_invoke", gui)
    with usage.desktop_usage_scope(agent()):
        assert json.loads(registry.dispatch("node_computer_use", {"action": "acquire", "node_id": "main"}))["success"]
        node.idle = 0
        result = json.loads(registry.dispatch("node_computer_use", {"action": "screenshot", "node_id": "main"}))
        assert result["code"] == "desktop_usage_lost"
        node.idle = 1000
        assert json.loads(adapter.computer_use("screenshot", node_id="main"))["code"] == "desktop_usage_lost"
        gui.assert_not_called()


def test_overlay_interrupt_does_not_wait_or_send_followup_input(monkeypatch):
    node = Node()
    node.idle = 1000
    overlay = Mock(visible_for=Mock(return_value=True))
    node.activity = NodeActivity(SimpleNamespace(snapshot=lambda: (node.idle, None)),
                                 display_probe=lambda: ([], None), takeover_overlay=overlay)
    monkeypatch.setattr(usage, "node_invoke", node.rpc)
    gui = Mock()
    monkeypatch.setattr(adapter, "node_invoke", gui)
    with usage.desktop_usage_scope(agent()) as scope:
        assert scope.acquire("main", 0)["success"]
        overlay.show.call_args.args[0].set()
        result = json.loads(adapter.computer_use("key", keys="Home", node_id="main"))
        assert result["code"] == "desktop_usage_lost" and result["reason"] == "human_takeover"
        gui.assert_not_called()
        retry = scope.acquire("main", 3600)
        assert retry["code"] == "desktop_usage_interrupted"
        assert node.calls.count("begin") == 2


@pytest.mark.platforms("windows")
def test_native_overlay_shows_without_activating_and_hides_on_release():
    import ctypes as ct
    from ctypes import wintypes as w

    from node_client.node_takeover_overlay import WindowsTakeoverOverlay
    from tests.waiting import wait_until

    assert sys.platform == "win32"
    u = ct.WinDLL("user32", use_last_error=True)
    u.GetForegroundWindow.restype = w.HWND
    foreground = u.GetForegroundWindow()
    if not foreground:
        pytest.skip("interactive Windows desktop required")
    u.FindWindowW.argtypes = (w.LPCWSTR, w.LPCWSTR)
    u.FindWindowW.restype = w.HWND
    u.IsWindowVisible.argtypes = (w.HWND,)
    u.IsWindowVisible.restype = w.BOOL
    ticket = threading.Event()
    overlay = WindowsTakeoverOverlay()
    try:
        overlay.show(ticket)
        wait_until(lambda: overlay.visible_for(ticket), timeout=3)
        button = u.FindWindowW(None, "Hermes 中断")
        assert button and u.IsWindowVisible(button)
        assert u.GetForegroundWindow() == foreground
        overlay.show(None)
        wait_until(lambda: not u.IsWindowVisible(button), timeout=3)
        assert not overlay.visible_for(ticket)
    finally:
        overlay.close()


def test_release_and_exception_cleanup(monkeypatch):
    node = Node()
    node.idle = 1000
    monkeypatch.setattr(usage, "node_invoke", node.rpc)
    with pytest.raises(RuntimeError), usage.desktop_usage_scope(agent()):
        assert json.loads(adapter.computer_use("acquire", node_id="main"))["success"]
        assert json.loads(adapter.computer_use("release", node_id="main"))["success"]
        assert node.activity.session is None
        assert json.loads(adapter.computer_use("acquire", node_id="main"))["success"]
        raise RuntimeError("verification failed")
    assert node.activity.session is None
    assert usage.current_usage() is None


@pytest.mark.parametrize("timeout", [-1, float("inf"), float("nan"), True, 604801])
def test_invalid_timeout_never_invokes_node(timeout):
    rpc = Mock()
    scope = usage.DesktopUsage(agent(), rpc=rpc)
    assert scope.acquire("main", timeout)["code"] == "invalid_wait_timeout"
    rpc.assert_not_called()


def test_scope_required_and_isolated():
    assert json.loads(adapter.computer_use("acquire", node_id="main"))["code"] == "desktop_usage_scope_required"
    with usage.desktop_usage_scope(agent()) as first:
        with usage.desktop_usage_scope(agent()) as second:
            assert usage.current_usage() is second and first.session != second.session
        assert usage.current_usage() is first
    assert usage.current_usage() is None


def test_late_acquire_after_deadline_is_released(monkeypatch):
    node = Node()
    node.idle = 1000
    scope = usage.DesktopUsage(agent(), rpc=node.rpc)
    ticks = iter([0, 2])
    monkeypatch.setattr(usage.time, "monotonic", lambda: next(ticks))
    assert scope.acquire("main", 1)["code"] == "desktop_wait_timeout"
    assert node.activity.session is None
    scope.close()


@pytest.mark.parametrize("fail", [False, True])
def test_real_agent_turn_closes_usage_scope(monkeypatch, tmp_path, fail):
    monkeypatch.setattr("pm.environments.activate_dependencies", lambda root: None)
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    from run_agent import AIAgent
    node = Node()
    node.idle = 1000
    monkeypatch.setattr(usage, "node_invoke", node.rpc)
    def run(*args, **kwargs):
        scope = usage.current_usage()
        assert scope is not None and scope.acquire("main", 0)["success"]
        if fail:
            raise RuntimeError("failed test")
        return {"final_response": "ok"}
    monkeypatch.setattr("agent.conversation_loop.run_conversation", run)
    host = AIAgent.__new__(AIAgent)
    if fail:
        with pytest.raises(RuntimeError):
            host.run_conversation("test")
    else:
        assert host.run_conversation("test")["final_response"] == "ok"
    assert node.activity.session is None and usage.current_usage() is None


def test_desktop_acquire_owns_its_deadline(monkeypatch):
    from agent import tool_executor as executor
    monkeypatch.setattr(executor, "_resolve_sequential_tool_timeout", lambda: 0)
    monkeypatch.setattr(executor, "_run_agent_tool_execution_middleware", lambda *a, **kw: "inline")
    monkeypatch.setattr(executor, "_poll_sequential_future", lambda *a, **kw: pytest.fail("generic deadline used"))
    result = executor._run_sequential_tool_execution_middleware(agent(), function_name="node_computer_use",
        function_args={"action": "acquire"}, effective_task_id="task", tool_call_id="call", execute=lambda: None)
    assert result == "inline"
