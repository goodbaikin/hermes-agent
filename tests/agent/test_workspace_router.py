import json
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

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
