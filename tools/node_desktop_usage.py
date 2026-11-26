"""Turn-scoped desktop acquisition: native waits/renewals, no model polling."""
import contextvars
import json
import math
import threading
import time
import uuid
from contextlib import contextmanager

from tools.node_invoke import node_invoke

_SCOPE = contextvars.ContextVar("node_desktop_usage", default=None)


class DesktopUsage:
    def __init__(self, agent, *, rpc=None, renew_interval=60):
        self.agent, self.rpc = agent, rpc or node_invoke
        self.session = "hermes-" + uuid.uuid4().hex
        self.nodes, self.lost = set(), {}
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = None
        self.renew_interval = renew_interval

    def _call(self, node, action):
        try:
            result = json.loads(self.rpc(node, "node.usage", {
                "action": action, "session": self.session}, timeout_ms=12000))
            if result.get("ok") and isinstance(result.get("payload"), dict):
                return result["payload"]
            return {"success": False, "code": "desktop_usage_unavailable", "error": result.get("error")}
        except Exception as exc:
            return {"success": False, "code": "desktop_usage_unavailable", "error": str(exc)}

    def _progress(self, node, phase):
        callback = getattr(self.agent, "tool_progress_callback", None)
        if callback is not None:
            try:
                callback("tool.progress", "node_computer_use",
                         f"Waiting for {node}" if phase == "waiting_for_node" else f"Desktop wait ended: {node}",
                         {"action": "acquire", "node_id": node}, phase=phase)
            except Exception:
                pass  # UI delivery cannot change desktop ownership.

    def _cancelled(self):
        return self.stop.is_set() or bool(getattr(self.agent, "_interrupt_requested", False))

    def acquire(self, node, timeout):
        try:
            return self._acquire(node, timeout)
        finally:
            self._progress(node, "running")

    def _acquire(self, node, timeout):
        from tools.interrupt import is_interrupted
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or not 0 <= timeout <= 604800:
            return {"success": False, "code": "invalid_wait_timeout"}
        deadline = time.monotonic() + timeout
        notified = False
        while not self._cancelled() and not is_interrupted():
            result = self._call(node, "begin")
            if result.get("success") and result.get("state") == "HermesUses":
                if timeout > 0 and time.monotonic() > deadline:
                    self._call(node, "end")
                    return {"success": False, "code": "desktop_wait_timeout"}
                if self._cancelled() or is_interrupted():
                    self._call(node, "end")
                    break
                with self.lock:
                    closed = self.stop.is_set()
                    if not closed:
                        self.nodes.add(node)
                        self.lost.pop(node, None)
                        if self.thread is None:
                            from agent.memory_provider import spawn_context_thread
                            self.thread = spawn_context_thread(self._renew_loop, name="node-desktop-renew", daemon=True)
                            self.thread.start()
                if closed:
                    self._call(node, "end")
                    break
                return result
            if result.get("code") == "desktop_usage_interrupted":
                return result  # An explicit local handoff is not a busy desktop to wait out.
            if result.get("code") == "desktop_usage_unavailable":
                self._call(node, "end")  # Unknown acquire outcome; never execute GUI input.
                return result
            if result.get("state") is None:
                return {**result, "success": False, "code": "desktop_state_unknown"}
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return {**result, "success": False, "code": "desktop_wait_timeout"}
            if not notified:
                self._progress(node, "waiting_for_node")
                notified = True
            self.agent._touch_activity("waiting for desktop availability")
            wake = time.monotonic() + min(remaining, 5)
            while time.monotonic() < wake and not self._cancelled() and not is_interrupted():
                self.stop.wait(min(1, max(0, wake - time.monotonic())))
        return {"success": False, "code": "desktop_wait_interrupted"}

    def before_action(self, node, *, require_owner=False):
        with self.lock:
            if node in self.lost:
                return self.lost[node]
            owned = node in self.nodes
        if not owned:
            return {"success": False, "code": "desktop_usage_required"} if require_owner else None
        if self._cancelled():
            return {"success": False, "code": "desktop_wait_interrupted"}
        result = self._call(node, "renew")
        if result.get("success") and result.get("state") == "HermesUses":
            return None
        failure = {**result, "success": False, "code": "desktop_usage_lost"}
        with self.lock:
            self.nodes.discard(node)
            self.lost[node] = failure
        self._call(node, "end")
        return failure

    def _renew_once(self):
        with self.lock:
            nodes = list(self.nodes)
        for node in nodes:
            self.before_action(node)

    def _renew_loop(self):
        while not self.stop.wait(self.renew_interval):
            if self._cancelled():
                self.close()
                return
            self._renew_once()

    def release(self, node):
        with self.lock:
            self.nodes.discard(node)
            self.lost.pop(node, None)
        return self._call(node, "end")

    def close(self):
        self.stop.set()
        with self.lock:
            nodes = list(self.nodes)
            self.nodes.clear()
        for node in nodes:
            self._call(node, "end")


@contextmanager
def desktop_usage_scope(agent):
    scope = DesktopUsage(agent)
    token = _SCOPE.set(scope)
    try:
        yield scope
    finally:
        scope.close()
        _SCOPE.reset(token)


def current_usage():
    return _SCOPE.get()
