"""A search hides credential files, and its deny check does not grow with the number of hits."""
import json

from agent import file_safety
from tools.builtin.files import tool as file_tool


def _tree(root, files):
    root.mkdir(parents=True, exist_ok=True)
    for i in range(files):
        (root / f"f{i}.txt").write_text("needle\n")


def test_search_omits_credential_stores_and_env_files(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    _tree(home / "notes", 3)
    (home / "mcp-tokens").mkdir()
    for name in ("auth.json", "mcp-tokens/server.json", "notes/.env"):
        (home / name).write_text("needle hunter2\n")
    monkeypatch.setattr(file_safety, "_hermes_home_path", lambda: home)
    monkeypatch.setattr(file_safety, "_hermes_root_path", lambda: home)

    raw = file_tool.search_tool(pattern="needle", path=str(home), task_id="deny")

    assert json.loads(raw)["_omitted"].startswith("2 result(s)")  # .env is hidden: rg never lists it
    assert "hunter2" not in raw and "f2.txt" in raw


def test_deny_locations_are_resolved_once_per_check_not_once_per_hit(tmp_path, monkeypatch):
    calls = []
    real = file_safety.read_deny_locations
    for module in (file_safety, file_tool):
        monkeypatch.setattr(module, "read_deny_locations", lambda: calls.append(1) or real())
    seen = []
    for files in (2, 40):
        _tree(tmp_path / str(files), files)
        calls.clear()
        file_tool.search_tool(pattern="needle", path=str(tmp_path / str(files)), task_id=f"n{files}")
        seen.append(len(calls))
    assert seen[0] == seen[1] > 0
