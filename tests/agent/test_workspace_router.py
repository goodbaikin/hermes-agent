import json
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from agent import workspace_router
from agent.workspace import Workspace
from agent.workspace_manager import WorkspaceManager
from hermes_constants import reset_hermes_home_override, set_hermes_home_override


def test_route_tool_call_patch_v4a_uses_node_file_patch():
    params = {
        "mode": "patch",
        "patch": "*** Begin Patch\n*** Add File: foo.txt\n+hello\n*** End Patch",
    }

    with patch("agent.workspace_router.should_route_to_node", return_value="node-1"), patch(
        "tools.node_lib.node_patch_v4a", return_value={"payload": {"success": True}}
    ) as mock_node_patch_v4a:
        result_json = workspace_router.route_tool_call("patch", params)

    assert result_json is not None
    payload = json.loads(result_json)
    assert payload == {"success": True}
    mock_node_patch_v4a.assert_called_once_with("node-1", params["patch"], base_dir=None)


def test_route_tool_call_patch_v4a_forwards_workspace_base_dir():
    params = {
        "mode": "patch",
        "patch": "*** Begin Patch\n*** Add File: foo.txt\n+hello\n*** End Patch",
    }

    with patch("agent.workspace_router.should_route_to_node", return_value="node-1"), patch(
        "agent.workspace_router._get_workspace_workdir", return_value="/tmp/workspace"
    ), patch(
        "tools.node_lib.node_patch_v4a", return_value={"payload": {"success": True}}
    ) as mock_node_patch_v4a:
        workspace_router.route_tool_call("patch", params)

    mock_node_patch_v4a.assert_called_once_with(
        "node-1",
        params["patch"],
        base_dir="/tmp/workspace",
    )


def test_route_tool_call_patch_v4a_missing_payload_returns_error():
    with patch("agent.workspace_router.should_route_to_node", return_value="node-1"):
        result_json = workspace_router.route_tool_call("patch", {
            "mode": "patch",
        })

    assert result_json is not None
    payload = json.loads(result_json)
    assert payload == {"error": "Patch content must be a string"}


def test_route_tool_call_patch_unsupported_mode_returns_error():
    with patch("agent.workspace_router.should_route_to_node", return_value="node-1"):
        result_json = workspace_router.route_tool_call("patch", {
            "mode": "other",
            "patch": "*** Begin Patch\n*** End Patch",
        })

    assert result_json is not None
    result = json.loads(result_json)
    assert "error" in result
    assert result["error"] == "Unsupported patch mode: other"


def test_route_tool_call_patch_v4a_node_patch_not_supported_returns_advice():
    with patch("agent.workspace_router.should_route_to_node", return_value="node-legacy"), patch(
        "tools.node_lib.node_patch_v4a", side_effect=RuntimeError("Node operation failed: unknown action file.patch")
    ):
        result_json = workspace_router.route_tool_call("patch", {
            "mode": "patch",
            "patch": "*** Begin Patch\n*** Add File: foo.txt\n+hello\n*** End Patch",
        })

    payload = json.loads(result_json)
    assert payload == {
        "error": (
            "Remote V4A patch failed on this node. "
            "If this is an older node, fallback to replace mode "
            "or run the same patch locally."
        )
    }


def test_workspace_manager_cold_start_is_atomic(monkeypatch):
    """A second first-use thread must not observe a half-loaded singleton."""
    previous = WorkspaceManager._instance
    previous_instances = WorkspaceManager._instances
    WorkspaceManager._instance = None
    WorkspaceManager._instances = {}
    load_started = threading.Event()
    allow_load = threading.Event()

    def slow_load(manager):
        load_started.set()
        assert allow_load.wait(timeout=5)
        manager._workspaces["default"] = Workspace(
            name="default",
            node_id="local",
            path_prefixes=["/tmp/"],
        )

    monkeypatch.setattr(WorkspaceManager, "_load_from_config", slow_load)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(WorkspaceManager)
            assert load_started.wait(timeout=5)
            second = pool.submit(WorkspaceManager)

            # Before the fix, ``_initialized`` was already True here and the
            # second constructor returned the empty manager immediately.
            assert not second.done()
            allow_load.set()
            first_manager = first.result(timeout=5)
            second_manager = second.result(timeout=5)

        assert first_manager is second_manager
        default_workspace = second_manager.get_workspace("default")
        assert default_workspace is not None
        assert default_workspace.node_id == "local"
    finally:
        allow_load.set()
        WorkspaceManager._instance = previous
        WorkspaceManager._instances = previous_instances


def test_workspace_managers_are_isolated_by_profile_home(tmp_path):
    homes = {
        "profile-a": (tmp_path / "profile-a", "node-a"),
        "profile-b": (tmp_path / "profile-b", "node-b"),
    }
    for home, node_id in homes.values():
        home.mkdir()
        (home / "config.yaml").write_text(
            "active_workspace: dev\n"
            "workspace_mode: replace\n"
            "workspaces:\n"
            "  dev:\n"
            f"    node_id: {node_id}\n"
            "    path_prefixes: ['C:/workspace/']\n",
            encoding="utf-8",
        )

    previous = WorkspaceManager._instance
    previous_instances = WorkspaceManager._instances
    WorkspaceManager._instance = None
    WorkspaceManager._instances = {}

    def resolve(home):
        token = set_hermes_home_override(home)
        try:
            manager = WorkspaceManager()
            workspace = manager.get_workspace("dev")
            assert workspace is not None
            return manager, workspace.node_id
        finally:
            reset_hermes_home_override(token)

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(resolve, [value[0] for value in homes.values()]))

        assert [node_id for _, node_id in results] == ["node-a", "node-b"]
        assert results[0][0] is not results[1][0]
    finally:
        WorkspaceManager._instance = previous
        WorkspaceManager._instances = previous_instances


def test_terminal_route_tracks_profile_workspace_config_replacement(tmp_path):
    from tools.terminal_tool import _plan_execution

    config = tmp_path / "config.yaml"
    config.write_text("workspace_mode: replace\nactive_workspace: default\n", encoding="utf-8")
    token = set_hermes_home_override(tmp_path)
    try:
        def plan():
            return _plan_execution(
                "hostname", task_id="workspace-reload", timeout=5,
                background=False, _host_local=False,
            )

        assert plan().node_id is None
        replacement = tmp_path / "config.new"
        replacement.write_text(
            "workspace_mode: replace\nactive_workspace: dev\nworkspaces:\n"
            "  dev:\n    node_id: dev-win01\n"
            "    path_prefixes: ['C:/workspace/project']\n",
            encoding="utf-8",
        )
        replacement.replace(config)
        updated = plan()
        assert (updated.env_type, updated.node_id, updated.cwd) == (
            "node", "dev-win01", "C:/workspace/project",
        )
    finally:
        reset_hermes_home_override(token)


def test_foreground_terminal_uses_profile_node_through_normal_dispatch(tmp_path, monkeypatch):
    from tools.calls import handle_function_call
    from tools import node_lib, terminal_tool

    profiles = [
        ("csharp-eng", "dev-win01", "C:/workspace/csharp/"),
        ("webui-lite-eng", "lxc-207", "/opt/hermes-webui-lite/"),
    ]
    for name, node_id, workdir in profiles:
        home = tmp_path / name
        home.mkdir()
        (home / "config.yaml").write_text(
            "active_workspace: dev\n"
            "workspace_mode: replace\n"
            "workspaces:\n"
            "  dev:\n"
            f"    node_id: {node_id}\n"
            f"    path_prefixes: [{workdir!r}]\n",
            encoding="utf-8",
        )

    calls = []
    guards = []
    evidence_cwds = []
    middleware_calls = []

    def fake_exec(node_id, command, timeout=300, cwd=None):
        calls.append((node_id, command, timeout, cwd))
        return {
            "payload": {
                "output": f"{node_id}-ok",
                "stderr": "",
                "exit_code": 0,
            }
        }

    def fake_guard(command, env_type, **_kwargs):
        guards.append((command, env_type))
        return {"approved": True}

    def fake_evidence(**kwargs):
        evidence_cwds.append(kwargs["cwd"])
        return {
            "status": "passed",
            "kind": "test",
            "scope": "workspace",
            "canonical_command": kwargs["command"],
        }

    def passthrough_middleware(tool_name, args, dispatch, **_kwargs):
        middleware_calls.append(tool_name)
        return dispatch(args)

    config = {
        "env_type": "local",
        "timeout": 180,
        "cwd": "/tmp",
        "host_cwd": None,
        "modal_mode": "auto",
        "docker_image": "",
        "singularity_image": "",
        "modal_image": "",
        "daytona_image": "",
    }
    monkeypatch.setattr(node_lib, "node_exec", fake_exec)
    monkeypatch.setattr(terminal_tool, "_get_env_config", lambda: config)
    monkeypatch.setattr(terminal_tool, "_start_cleanup_thread", lambda: None)
    monkeypatch.setattr(terminal_tool, "_check_all_guards", fake_guard)
    monkeypatch.setattr(terminal_tool, "_active_environments", {})
    monkeypatch.setattr(terminal_tool, "_last_activity", {})
    monkeypatch.setattr(
        workspace_router,
        "_with_remote_terminal_env_prelude",
        lambda _node_id, command: command,
    )
    monkeypatch.setattr(
        "agent.verification_evidence.record_terminal_result",
        fake_evidence,
    )
    monkeypatch.setattr(
        "hermes_cli.middleware.run_tool_execution_middleware",
        passthrough_middleware,
    )

    previous = WorkspaceManager._instance
    previous_instances = WorkspaceManager._instances
    WorkspaceManager._instance = None
    WorkspaceManager._instances = {}
    try:
        results = []
        for name, _node_id, _workdir in profiles:
            token = set_hermes_home_override(tmp_path / name)
            try:
                results.append(json.loads(handle_function_call(
                    "terminal",
                    {"command": "run-tests", "timeout": 45},
                    task_id=f"session-{name}",
                    session_id=f"session-{name}",
                )))
            finally:
                reset_hermes_home_override(token)
    finally:
        WorkspaceManager._instance = previous
        WorkspaceManager._instances = previous_instances

    assert calls == [
        ("dev-win01", "run-tests", 45, "C:/workspace/csharp/"),
        ("lxc-207", "run-tests", 45, "/opt/hermes-webui-lite/"),
    ]
    assert guards == [("run-tests", "node"), ("run-tests", "node")]
    assert evidence_cwds == [
        "C:/workspace/csharp/",
        "/opt/hermes-webui-lite/",
    ]
    assert middleware_calls == ["terminal", "terminal"]
    assert [result["output"] for result in results] == [
        "dev-win01-ok",
        "lxc-207-ok",
    ]
    assert all(result["verification_evidence"]["status"] == "passed" for result in results)


def test_remote_terminal_supports_background_but_rejects_pty(monkeypatch):
    from tools import terminal_tool
    from terminal_backends.process_registry import process_registry

    spawned = []

    class FakeEnvironment:
        cwd = "C:/workspace/project/"
        env = {}

    class FakeSession:
        id = "proc_remote"
        pid = 4321
        watcher_platform = ""

    def fake_spawn(**kwargs):
        spawned.append(kwargs)
        return FakeSession()

    monkeypatch.setattr(
        "agent.workspace_router.should_route_to_node",
        lambda _tool_name: "dev-win01",
    )
    monkeypatch.setattr(
        "agent.workspace_router._get_workspace_workdir",
        lambda: "C:/workspace/project/",
    )
    monkeypatch.setattr(
        terminal_tool,
        "_get_env_config",
        lambda: {
            "env_type": "local",
            "timeout": 180,
            "cwd": "/tmp",
            "host_cwd": None,
            "modal_mode": "auto",
            "docker_image": "",
            "singularity_image": "",
            "modal_image": "",
            "daytona_image": "",
        },
    )
    monkeypatch.setattr(terminal_tool, "_start_cleanup_thread", lambda: None)
    monkeypatch.setattr(terminal_tool, "_check_all_guards", lambda *_args, **_kwargs: {"approved": True})
    monkeypatch.setattr(terminal_tool, "_active_environments", {})
    monkeypatch.setattr(terminal_tool, "_last_activity", {})
    monkeypatch.setattr(
        "terminal_backends.node.NodeEnvironment",
        lambda **_kwargs: FakeEnvironment(),
    )
    monkeypatch.setattr(process_registry, "spawn_via_node", fake_spawn)

    background = json.loads(terminal_tool.terminal_tool("run", background=True))
    pty = json.loads(terminal_tool.terminal_tool("run", pty=True))

    assert background["session_id"] == "proc_remote"
    assert background["pid"] == 4321
    assert spawned[0]["command"] == "run"
    assert spawned[0]["cwd"] == "C:/workspace/project/"
    assert pty["status"] == "error"
    assert "PTY" in pty["error"]


def test_node_environment_advances_background_output_offsets(monkeypatch):
    from tools import node_lib
    from terminal_backends.node import NodeEnvironment

    calls = []
    replies = iter([
        {"processId": "remote-1", "pid": 4321, "running": True},
        {
            "processId": "remote-1", "running": True, "stdout": "one",
            "stdoutOffset": 3, "stderrOffset": 0, "outputPending": False,
        },
        {
            "processId": "remote-1", "running": False, "exitCode": 0,
            "stdout": "two", "stdoutOffset": 6, "stderrOffset": 0,
            "outputPending": False,
        },
    ])

    def fake_background(node_id, action, **kwargs):
        calls.append((node_id, action, kwargs))
        return next(replies)

    monkeypatch.setattr(node_lib, "node_background", fake_background)
    env = NodeEnvironment(node_id="dev-win01", cwd="C:/workspace", timeout=30)

    env.start_background("proc-1", "build")
    assert env.poll_background("proc-1")["stdout"] == "one"
    assert env.poll_background("proc-1")["stdout"] == "two"

    assert calls[1][2]["stdout_offset"] == 0
    assert calls[2][2]["stdout_offset"] == 3
    assert "proc-1" not in env._background_ids


def test_node_background_poll_outlives_a_dropped_connection(monkeypatch):
    from terminal_backends import node
    from tools import node_lib

    replies = iter([
        {"processId": "remote-1"},
        RuntimeError("Node operation failed: Node main not connected"),
        {"running": True, "stdout": "one"},
        RuntimeError("Node operation failed: Background process not found: remote-1"),
        RuntimeError("Node operation failed: Node main not connected"),
    ])

    def fake_background(*_args, **_kwargs):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(node_lib, "node_background", fake_background)
    env = node.NodeEnvironment(node_id="main", cwd="", timeout=30)
    env.start_background("proc-1", "build")

    assert env.poll_background("proc-1") == {"running": True}
    assert env.poll_background("proc-1")["stdout"] == "one"
    with pytest.raises(RuntimeError, match="process not found"):
        env.poll_background("proc-1")
    monkeypatch.setattr(node, "POLL_RETRY_SECONDS", -1)
    with pytest.raises(RuntimeError, match="not connected"):
        env.poll_background("proc-1")


def test_common_backend_tools_bypass_legacy_workspace_router(monkeypatch):
    from tools import calls as tool_calls
    from tools.registry import registry

    dispatched = []
    monkeypatch.setattr(
        workspace_router,
        "route_tool_call",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("legacy workspace router was called")
        ),
    )
    monkeypatch.setattr(
        registry,
        "dispatch",
        lambda name, args, **_kwargs: dispatched.append((name, args)) or "{}",
    )

    calls = {
        "terminal": {"command": "run"},
        "read_file": {"path": "a.txt"},
        "write_file": {"path": "a.txt", "content": "x"},
        "patch": {
            "mode": "replace",
            "path": "a.txt",
            "old_string": "x",
            "new_string": "y",
        },
        "search_files": {"pattern": "x"},
    }
    for name, args in calls.items():
        assert tool_calls.handle_function_call(name, args, task_id="session") == "{}"

    assert [name for name, _args in dispatched] == list(calls)


def test_routing_follows_a_config_change_without_parsing_the_file_per_call(tmp_path, monkeypatch):
    import hermes_yaml
    from agent import workspace_router
    config = tmp_path / "config.yaml"
    config.write_text("workspace_mode: replace\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    parses = []
    real = hermes_yaml._load
    monkeypatch.setattr(hermes_yaml, "_load", lambda *a, **k: parses.append(1) or real(*a, **k))

    assert {workspace_router._get_workspace_mode() for _ in range(50)} == {"replace"}
    assert len(parses) < 10

    config.write_text("workspace_mode: extend\n# changed\n", encoding="utf-8")
    assert workspace_router._get_workspace_mode() == "extend"
