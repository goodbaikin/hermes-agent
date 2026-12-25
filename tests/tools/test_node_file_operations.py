import json
from pathlib import PureWindowsPath

from tools import node_file_operations
from tools.builtin.files import tool as file_tools
from tools.node_file_operations import NodeFileOperations


def test_node_file_backend_read_write_patch_search(monkeypatch):
    files = {"C:\\work\\sample.txt": "one\ntwo\nthree\n"}

    def fake_invoke(_node_id, command, params, **_kwargs):
        if command == "file.read":
            path = params["path"]
            if path not in files:
                payload = {"error": f"File not found: {path}"}
            else:
                text = files[path].replace("\r\n", "\n")
                lines = text.split("\n")
                offset = params.get("offset", 1)
                limit = params.get("limit")
                selected = lines[offset - 1:] if limit is None else lines[offset - 1:offset - 1 + limit]
                payload = {
                    "content": "\n".join(selected),
                    "total_lines": len(lines),
                    "fileSize": len(files[path].encode()),
                    "lineEnding": "crlf" if "\r\n" in files[path] else "lf",
                }
        elif command == "search.content":
            payload = {
                "matches": [
                    {"path": path, "line": number, "content": line}
                    for path, content in files.items()
                    for number, line in enumerate(content.splitlines(), 1)
                    if params["pattern"] in line
                ],
                "total": 1,
                "truncated": False,
            }
        else:
            raise AssertionError(command)
        return json.dumps({"ok": True, "payload": payload})

    def fake_write(_node_id, path, content):
        files[path] = content
        return {
            "payload": {
                "path": path,
                "bytesWritten": len(content.encode()),
                "dirsCreated": False,
            }
        }

    monkeypatch.setattr(node_file_operations, "node_invoke", fake_invoke)
    monkeypatch.setattr(node_file_operations.node_lib, "node_write", fake_write)
    checked = []
    monkeypatch.setattr(node_file_operations.node_lib, "node_lsp_lint", lambda *a: checked.append(a[1:]))

    ops = NodeFileOperations("dev-win01", "C:\\work")
    read = ops.read_file("C:\\work\\sample.txt", offset=2, limit=1)
    assert read.content == "2|two"
    assert read.truncated is True

    written = ops.write_file("C:\\work\\new.json", '{"ok": true}\n')
    assert written.error is None
    assert files["C:\\work\\new.json"] == '{"ok": true}\n'

    rejected = ops.write_file("C:\\work\\new.json", '{"ok":')
    assert rejected.error and "NOT created or modified" in rejected.error
    assert files["C:\\work\\new.json"] == '{"ok": true}\n'

    patched = ops.patch_replace("C:\\work\\sample.txt", "two", "TWO")
    assert patched.success is True
    assert files["C:\\work\\sample.txt"] == "one\nTWO\nthree\n"
    assert checked == [
        ("C:\\work\\new.json", '{"ok": true}\n', None),
        ("C:\\work\\sample.txt", "one\nTWO\nthree\n", "one\ntwo\nthree\n"),
    ]

    searched = ops.search("TWO", path="C:\\work", order="discovery")
    assert searched.matches[0].path == "C:\\work\\sample.txt"
    assert searched.matches[0].line_number == 2


def test_remote_file_path_and_backend_follow_active_workspace(monkeypatch):
    monkeypatch.setattr(
        "agent.workspace_router.should_route_to_node",
        lambda _tool_name: "dev-win01",
    )
    monkeypatch.setattr(
        "agent.workspace_router._get_workspace_workdir",
        lambda: "C:/workspace/project/",
    )
    monkeypatch.setattr(file_tools, "_file_ops_cache", {})

    resolved = file_tools._resolve_path_for_task("src/app.cs", "session-a")
    assert resolved == PureWindowsPath("C:/workspace/project/src/app.cs")

    ops = file_tools._get_file_ops("session-a")
    assert isinstance(ops, NodeFileOperations)
    assert ops.node_id == "dev-win01"
    assert ops.cwd == "C:/workspace/project/"


def test_v4a_patch_checks_each_edited_file_against_its_old_text(monkeypatch):
    files = {"C:\\work\\a.cs": "old", "C:\\work\\b.cs": "new file"}

    def fake_patch(_node_id, _patch, base_dir):
        files["C:\\work\\a.cs"] = "edited"
        return {"payload": {"success": True, "files_modified": ["a.cs", "x.cs -> y.cs"], "files_created": ["b.cs"]}}

    monkeypatch.setattr(node_file_operations, "node_invoke", lambda _node, _command, params: json.dumps(
        {"ok": True, "payload": {"content": files[params["path"]]}}))
    monkeypatch.setattr(node_file_operations.node_lib, "node_patch_v4a", fake_patch)
    monkeypatch.setattr(node_file_operations.node_lib, "node_lsp_lint",
                        lambda _node, path, content, baseline: f"{path}: {baseline} -> {content}")

    result = NodeFileOperations("dev-win01", "C:\\work").patch_v4a(
        "*** Begin Patch\n*** Update File: a.cs\n@@\n-old\n+edited\n*** Add File: b.cs\n+new file\n*** End Patch")
    assert result.lsp_diagnostics == "C:\\work\\a.cs: old -> edited\n\nC:\\work\\b.cs: None -> new file"
