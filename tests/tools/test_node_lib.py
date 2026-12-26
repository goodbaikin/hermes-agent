import base64
import json
from unittest.mock import patch

import pytest

from tools import node_lib


def test_node_patch_v4a_invokes_node_file_patch_command():
    patch_text = "*** Begin Patch\n*** End Patch"
    response = {"ok": True, "payload": {"success": True, "files_modified": []}}

    with patch("tools.node_lib.node_invoke") as mock_invoke:
        mock_invoke.return_value = json.dumps(response)
        result = node_lib.node_patch_v4a("node-1", patch_text)

    mock_invoke.assert_called_once_with("node-1", "file.patch", {"patch": patch_text})
    assert result["payload"] == response["payload"]


def test_node_patch_v4a_includes_base_dir_when_passed():
    patch_text = "*** Begin Patch\n*** End Patch"
    response = {"ok": True, "payload": {"success": True}}
    with patch("tools.node_lib.node_invoke") as mock_invoke:
        mock_invoke.return_value = json.dumps(response)
        node_lib.node_patch_v4a("node-1", patch_text, base_dir="/tmp/workspace")

    mock_invoke.assert_called_once_with(
        "node-1",
        "file.patch",
        {"patch": patch_text, "base_dir": "/tmp/workspace"},
    )


def test_node_exec_converts_public_seconds_timeout_to_node_milliseconds():
    response = {
        "ok": True,
        "payload": {"stdout": "done", "stderr": "", "exitCode": 0},
    }

    with patch("tools.node_lib.node_invoke") as mock_invoke:
        mock_invoke.return_value = json.dumps(response)
        result = node_lib.node_exec("node-1", "sleep 1", timeout=30)

    mock_invoke.assert_called_once_with(
        "node-1",
        "terminal.exec",
        {"cmd": "sleep 1", "timeoutMs": 30000},
        timeout_ms=35000,
    )
    assert result["payload"]["output"] == "done"


def test_node_exec_default_timeout_is_five_minutes():
    response = {
        "ok": True,
        "payload": {"stdout": "done", "stderr": "", "exitCode": 0},
    }

    with patch("tools.node_lib.node_invoke") as mock_invoke:
        mock_invoke.return_value = json.dumps(response)
        result = node_lib.node_exec("node-1", "long-running-command")

    mock_invoke.assert_called_once_with(
        "node-1",
        "terminal.exec",
        {"cmd": "long-running-command", "timeoutMs": 300000},
        timeout_ms=305000,
    )
    assert result["payload"]["output"] == "done"


def test_node_exec_local_runs_on_this_host_with_stdin_and_cwd(tmp_path, monkeypatch):
    monkeypatch.setattr("terminal_backends.local._resolve_hermes_bin_dir", lambda: None)
    with patch("tools.calls.handle_function_call") as routed:
        result = node_lib.node_exec("local", "pwd; cat <<'EOF'\nあ\nEOF\nexit 3", cwd=str(tmp_path))

    routed.assert_not_called()
    assert result["payload"] == {"output": f"{tmp_path}\nあ\n", "stderr": "", "exit_code": 3}


@pytest.mark.parametrize(("ending", "expected"), [("lf", b"a\nB\nc\n"), ("crlf", b"a\r\nB\r\nc\r\n")])
def test_node_patch_keeps_the_line_endings_of_the_file(ending, expected):
    written = {}

    def invoke(_node, command, params, **_kwargs):
        if command == "file.read":
            return json.dumps({"ok": True, "payload": {"content": "a\nb\nc\n", "lineEnding": ending}})
        written[params["path"]] = base64.b64decode(params["content"])
        return json.dumps({"ok": True, "payload": {}})

    with patch("tools.node_lib.node_invoke", side_effect=invoke):
        node_lib.node_patch("main", "D:/work/a.txt", [{"old": "a\r\nb", "new": "a\r\nB"}])
    assert written == {"D:/work/a.txt": expected}


_ERROR = {"severity": 1, "code": "CS0029", "message": "no conversion", "range": {"start": {"line": 4, "character": 2}}}


@pytest.mark.parametrize(("response", "expected"), [
    ({"ok": True, "payload": {"diagnostics": []}}, None),
    ({"ok": True, "payload": {"diagnostics": [{**_ERROR, "severity": 2}]}}, None),
    ({"ok": True, "payload": {"diagnostics": [_ERROR]}}, "ERROR [5:3] no conversion [CS0029]"),
    ({"ok": True, "payload": {"error": "gopls is not installed"}}, "did not run, so errors in this edit are unknown: gopls"),
    ({"ok": False, "error": {"message": "node offline"}}, "did not run, so errors in this edit are unknown: Node operation failed: node offline"),
])
def test_node_lsp_lint_tells_a_clean_edit_from_an_unchecked_one(response, expected):
    with patch("tools.node_lib.node_invoke", return_value=json.dumps(response)) as invoke:
        result = node_lib.node_lsp_lint("dev-win01", "C:/work/a.cs", "new", "old")
    assert invoke.call_args.args[2]["baseline"] == "old"
    assert result is None if expected is None else expected in result


def test_node_lsp_lint_skips_files_no_server_covers():
    with patch("tools.node_lib.node_invoke") as invoke:
        assert node_lib.node_lsp_lint("dev-win01", "C:/work/a.txt", "x") is None
    invoke.assert_not_called()


def test_node_exec_background_is_tracked_without_the_local_cwd_or_secrets(monkeypatch):
    from terminal_backends.process_registry import process_registry
    from tools import terminal_tool
    from tools.registry import registry

    calls = []

    def fake_background(node_id, action, **kwargs):
        calls.append((node_id, action, kwargs))
        return {"processId": "remote-1", "pid": 42, "running": True}

    monkeypatch.setattr(node_lib, "node_background", fake_background)
    monkeypatch.setattr("agent.workspace_router._get_remote_passthrough_env", lambda: {"TOKEN": "secret"})
    monkeypatch.setattr(process_registry, "_track_started", lambda *_args: None)
    terminal_tool.record_session_cwd("chat-1", "/home/me/project")
    try:
        result = json.loads(registry.dispatch(
            "node_exec", {"node_id": "main", "cmd": "build", "background": True}, task_id="chat-1"))
    finally:
        terminal_tool.clear_session_cwd("chat-1")

    assert result["session_id"].startswith("proc_")
    assert result["pid"] == 42
    assert calls == [("main", "start", {"cmd": "build", "cwd": ""})]


def test_node_exec_background_refuses_the_local_node():
    with pytest.raises(ValueError, match="remote nodes"):
        node_lib.node_exec_background("local", "build")
