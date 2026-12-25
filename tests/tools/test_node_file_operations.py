import ast
import base64
import inspect
import json
from pathlib import PureWindowsPath

from tools import node_file_operations, node_lib
from tools.builtin.files import tool as file_tools
from tools.builtin.files.operations import ShellFileOperations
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
        else:
            raise AssertionError(command)
        return json.dumps({"ok": True, "payload": payload})

    def fake_write(_node_id, path, content, _encoding):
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


def test_search_pages_what_the_node_found(monkeypatch):
    sent = []

    def invoke(_node, command, params, **_kwargs):
        sent.append((command, params))
        rows = [{"path": "C:\\work\\a.cs", "line": n, "content": f"x{n}"} for n in range(1, 6)]
        return json.dumps({"ok": True, "payload": {
            "matches": rows[:params["limit"]], "total": 5, "counts": {"C:\\work\\a.cs": 5}, "truncated": False}})

    monkeypatch.setattr(node_file_operations, "node_invoke", invoke)
    ops = NodeFileOperations("dev-win01", "C:\\work")
    first = ops.search("x", limit=2, context=1, file_glob="*.cs")
    assert ([m.line_number for m in first.matches], first.total_count, first.truncated) == ([1, 2], 5, True)
    assert sent[0][1] == {"pattern": "x", "path": "C:\\work", "limit": 3, "file_glob": "*.cs", "context": 1}
    last = ops.search("x", limit=2, offset=3)
    assert ([m.line_number for m in last.matches], last.truncated) == ([4, 5], False)
    assert ops.search("x", output_mode="count").counts == {"C:\\work\\a.cs": 5}
    assert ops.search("x", output_mode="files_only").files == ["C:\\work\\a.cs"]


def test_a_rewrite_keeps_the_encoding_of_the_file(monkeypatch):
    written = []
    monkeypatch.setattr(node_file_operations, "node_invoke", lambda *_a, **_k: json.dumps(
        {"ok": True, "payload": {"content": "\u8a2d\u5b9a", "encoding": "cp932", "lineEnding": "crlf"}}))
    monkeypatch.setattr(node_lib, "node_invoke", lambda _n, _c, params, **_k: written.append(
        base64.b64decode(params["content"])) or json.dumps({"ok": True, "payload": {}}))
    ops = NodeFileOperations("dev-win01", "C:\\work")
    assert ops.write_file("a.bat", "\u8a2d\u5b9a\n").error is None
    assert written == ["\u8a2d\u5b9a\r\n".encode("cp932")]
    assert "cp932" in ops.write_file("a.bat", "\U0001f600").error and len(written) == 1


def test_the_node_backend_has_every_operation_the_file_tools_call():
    """An operation added to the shell backend upstream otherwise fails only on nodes, at run time."""
    called = {node.attr for node in ast.walk(ast.parse(inspect.getsource(file_tools)))
              if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "file_ops"
              and callable(getattr(ShellFileOperations, node.attr, None))}
    assert {"read_file", "write_file", "read_tail"} <= called
    for name in called:
        shell, node = (inspect.signature(getattr(cls, name)).parameters for cls in (ShellFileOperations, NodeFileOperations))
        assert list(shell) == list(node), name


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

    monkeypatch.setattr(node_file_operations, "node_invoke", lambda _node, _command, params, **_kwargs: json.dumps(
        {"ok": True, "payload": {"content": files[params["path"]]}}))
    monkeypatch.setattr(node_file_operations.node_lib, "node_patch_v4a", fake_patch)
    monkeypatch.setattr(node_file_operations.node_lib, "node_lsp_lint",
                        lambda _node, path, content, baseline: f"{path}: {baseline} -> {content}")

    result = NodeFileOperations("dev-win01", "C:\\work").patch_v4a(
        "*** Begin Patch\n*** Update File: a.cs\n@@\n-old\n+edited\n*** Add File: b.cs\n+new file\n*** End Patch")
    assert result.lsp_diagnostics == "C:\\work\\a.cs: old -> edited\n\nC:\\work\\b.cs: None -> new file"
