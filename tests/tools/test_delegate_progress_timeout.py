"""Child wait invariants with virtual time, through the production await path."""
from concurrent.futures import TimeoutError
from types import SimpleNamespace

import pytest

from tools import async_delegation as ad, delegate_tool as dt
from tools import delegate_tool_child_run as cr
from tools import daemon_pool


class _Future:
    def __init__(self, clock, finish_at, error=None):
        self.clock, self.finish_at, self.error = clock, finish_at, error
        self.callbacks = []
        self.value = {"final_response": "done", "completed": True, "api_calls": 1}

    def done(self):
        return self.clock[0] >= self.finish_at

    def result(self, timeout=None):
        if not self.done():
            self.clock[0] = min(self.finish_at, self.clock[0] + (timeout or 10000))
        if not self.done():
            raise TimeoutError()
        for cb in self.callbacks:
            cb(self)
        self.callbacks.clear()
        if self.error:
            raise self.error
        return self.value

    def add_done_callback(self, cb):
        self.callbacks.append(cb)


def _run(monkeypatch, *, activity, finish_at=10000, cap=600, error=None, stop_at=None):
    clock, closed = [0.0], []
    future = _Future(clock, finish_at, error)

    class Child:
        @property
        def _interrupt_requested(self):
            return stop_at is not None and clock[0] >= stop_at

        def get_activity_summary(self):
            return activity(clock[0])

        def hard_interrupt(self, *_args):
            pass

        def close(self):
            closed.append(clock[0])

    child = Child()
    pool = SimpleNamespace(submit=lambda *_a: future, shutdown=lambda **_k: None)
    monkeypatch.setattr(daemon_pool, "DaemonThreadPoolExecutor", lambda **_k: pool)
    monkeypatch.setattr(cr.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(cr, "_get_child_timeout", lambda: cap)
    monkeypatch.setattr(cr, "_get_subagent_approval_callback", lambda: None)
    monkeypatch.setattr(cr._ChildRun, "finish_failed", lambda *_a, **_k: None)
    run = cr._ChildRun(child, None, 0, "test", None, None, child_start=0)
    return run.await_child(), future, closed, clock


@pytest.mark.parametrize("mode", ["reasoning", "tool", "silent_tool", "stop_unwinds"])
def test_useful_work_outlives_old_wall_cap(monkeypatch, mode):
    # Reasoning/tool heartbeats are the same liveness signal the real agents emit.
    tool = "terminal" if "tool" in mode else None
    def activity(now):
        return {"api_call_count": 1, "current_tool": tool,
                "last_activity_ts": 1 if mode == "silent_tool" else now}

    kwargs = {"stop_at": 650} if mode == "stop_unwinds" else {}
    if mode == "stop_unwinds":
        monkeypatch.setattr(ad, "_STALL_GRACE_SECONDS", 120)
    (result, failure, deferred), future, closed, clock = _run(
        monkeypatch, activity=activity, finish_at=700, **kwargs)
    assert result == future.value
    assert failure is None and not deferred
    assert clock[0] == 700 and not closed


@pytest.mark.parametrize("mode,cap,expected_time,status", [
    ("idle", 600, 600, "timeout"),
    ("idle", None, 450, "timeout"),
    ("tool", 600, 1200, "timeout"),
    ("unreadable", 600, 600, "timeout"),
    ("stopped", 600, 220, "interrupted"),
    ("child_error", 600, 5, "error"),
])
def test_stalls_and_stops_remain_bounded_without_unsafe_close(
        monkeypatch, mode, cap, expected_time, status):
    monkeypatch.setattr(ad, "_STALL_GRACE_SECONDS", 120)
    def activity(_now):
        if mode == "unreadable":
            raise RuntimeError("cannot sample child")
        return {"api_call_count": 1, "current_tool": "terminal" if mode == "tool" else None,
                "last_activity_ts": 1}

    kwargs: dict = {"stop_at": 100} if mode == "stopped" else {}
    if mode == "child_error":
        kwargs.update(finish_at=5, error=TimeoutError("tool-layer timeout"))
    (result, failure, deferred), future, closed, clock = _run(
        monkeypatch, activity=activity, cap=cap, **kwargs)
    assert result is None and failure is not None
    assert failure["status"] == status
    assert failure["exit_reason"] == status and clock[0] == expected_time
    assert deferred == (status != "error") and not closed
    if status == "timeout":
        assert failure["timeout_seconds"] == expected_time
        assert "without activity" in failure["error"]
    else:
        assert failure["timeout_seconds"] is None
    if deferred:
        future.result(timeout=10000)
        assert closed == [future.finish_at]
