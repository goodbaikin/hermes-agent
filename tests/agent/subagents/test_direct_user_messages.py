"""What the user told a child directly reaches the parent as a recorded fact, not as the child's words."""
from types import SimpleNamespace

from agent.subagents import registry
from agent.subagents.child_run import _build_result_entry, _SchemaOutcome


def test_the_result_names_what_the_user_told_the_child():
    child = SimpleNamespace(steer=lambda text: True, _delegate_user_messages=None)
    registry._register_subagent({"subagent_id": "sa-0-x", "agent": child})
    try:
        assert registry.steer_subagent("sa-0-x", "from the parent")
        assert registry.steer_subagent("sa-0-x", "use tabs", from_user=True)
    finally:
        registry._unregister_subagent("sa-0-x")
    entry = _build_result_entry(child, {"final_response": "done", "completed": True}, 0, 1.0, _SchemaOutcome(None, None, [], 0))
    assert entry["summary"] == "done" and entry["user_messages"]["texts"] == ["use tabs"] and "stopped_by" not in entry


def test_the_result_says_that_the_user_stopped_the_child():
    child = SimpleNamespace(interrupt=lambda *a, **kw: True)
    registry._register_subagent({"subagent_id": "sa-0-y", "agent": child})
    try:
        registry.interrupt_subagent("sa-0-y", by_user=True)
    finally:
        registry._unregister_subagent("sa-0-y")
    entry = _build_result_entry(child, {"interrupted": True}, 0, 1.0, _SchemaOutcome(None, None, [], 0))
    assert entry["status"] == "interrupted" and "user" in entry["stopped_by"]
