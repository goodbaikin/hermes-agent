import json

import pytest

from agent import node_project_hints
from agent.subdirectory_hints import SubdirectoryHintTracker
from tools import node_lib

ROOT = "C:/work/App"


@pytest.fixture
def node(monkeypatch):
    calls = []
    files = {f"{ROOT}/AGENTS.md": "Build with dotnet.", f"{ROOT}/src/web/AGENTS.md": "Web rules."}

    def execute(_node, command, timeout):
        calls.append(command)
        found = {} if "D:/loose" in command else {
            "root": ROOT, "branch": "main", "changed": 2, "docs": ["AGENTS.md", "CLAUDE.md", "src/web/AGENTS.md"]}
        return {"payload": {"output": json.dumps(found)}}

    monkeypatch.setattr(node_lib, "node_exec", execute)
    monkeypatch.setattr(node_lib, "node_read", lambda _node, path: files[path])
    monkeypatch.setattr(node_project_hints, "should_route_to_node", lambda _tool: "dev")
    monkeypatch.setattr(node_project_hints, "_get_workspace_workdir", lambda: f"{ROOT}/")
    return calls


def test_a_repository_is_looked_up_once_and_each_file_is_read_where_it_applies(node, tmp_path):
    tracker = SubdirectoryHintTracker(str(tmp_path))
    first = tracker.check_tool_call("read_file", {"path": "src\\Program.cs"})
    assert "[Project on dev: C:/work/App, main, 2 uncommitted" in first
    assert "Build with dotnet." in first and "Web rules." not in first
    assert tracker.check_tool_call("terminal", {"command": "dotnet build"}) is None
    assert "Web rules." in tracker.check_tool_call("patch", {"patch": "*** Begin Patch\n*** Update File: src/web/a.ts\n"})
    assert tracker.check_tool_call("terminal", {"command": "type c:\\WORK\\app\\src\\web\\a.ts"}) is None
    assert len(node) == 1


def test_folders_outside_a_repository_and_failures_are_not_retried(node, tmp_path, monkeypatch):
    tracker = SubdirectoryHintTracker(str(tmp_path))
    for _ in range(2):
        assert tracker.check_tool_call("read_file", {"path": "D:/loose/a.txt"}) is None
    assert len(node) == 1
    failing = SubdirectoryHintTracker(str(tmp_path))
    monkeypatch.setattr(node_lib, "node_exec", lambda *_a, **_k: node.append("x") or (_ for _ in ()).throw(RuntimeError("offline")))
    for _ in range(2):
        assert failing.check_tool_call("read_file", {"path": "a.cs"}) is None
    assert len(node) == 2


def test_local_tools_never_ask_the_node(node, tmp_path, monkeypatch):
    monkeypatch.setattr(node_project_hints, "should_route_to_node", lambda _tool: None)
    SubdirectoryHintTracker(str(tmp_path)).check_tool_call("read_file", {"path": f"{ROOT}/a.cs"})
    assert node == []


def test_a_hint_still_in_the_conversation_is_not_repeated(tmp_path):
    (tmp_path / "api").mkdir()
    (tmp_path / "api" / "AGENTS.md").write_text("API rules.", encoding="utf-8")
    call = ("read_file", {"path": str(tmp_path / "api" / "a.py")})
    hint = SubdirectoryHintTracker(str(tmp_path)).check_tool_call(*call)
    history = [{"role": "tool", "content": "result" + hint}]
    assert SubdirectoryHintTracker(str(tmp_path)).check_tool_call(*call, history) is None
    assert SubdirectoryHintTracker(str(tmp_path)).check_tool_call(*call, [{"role": "user", "content": "summary"}]) == hint
