from __future__ import annotations

import json
from types import SimpleNamespace

from agent.verification_evidence import mark_workspace_edited, record_terminal_result
from agent.work_receipt import build_work_receipt, persist_work_receipt


def _project(tmp_path):
    (tmp_path / "package.json").write_text(
        json.dumps({"scripts": {"test": "vitest"}}), encoding="utf-8"
    )
    source = tmp_path / "src" / "app.ts"
    source.parent.mkdir()
    source.write_text("export const value = 1;\n", encoding="utf-8")
    return source


def _enable_receipts(monkeypatch):
    monkeypatch.setattr("agent.work_receipt.work_receipts_enabled", lambda config=None: True)
    monkeypatch.setattr("agent.verification_stop.verify_on_stop_enabled", lambda config=None: False)


def test_receipt_reports_fresh_targeted_verification_and_persists(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    _enable_receipts(monkeypatch)
    source = _project(tmp_path)
    mark_workspace_edited(session_id="s1", cwd=tmp_path, paths=[str(source)])
    record_terminal_result(
        command="npm test -- src/app.ts",
        cwd=tmp_path,
        session_id="s1",
        exit_code=0,
        output="1 passed",
    )

    stored = {}
    db = SimpleNamespace(set_meta=lambda key, value: stored.__setitem__(key, value))
    agent = SimpleNamespace(
        session_id="s1",
        _session_db=db,
        _turn_file_mutation_paths={str(source)},
        _turn_failed_file_mutations={},
    )
    receipt = build_work_receipt(
        agent, turn_id="turn-1", completed=True, failed=False, interrupted=False
    )

    assert receipt["turn_completed"] is True
    assert receipt["verification"]["status"] == "passed"
    assert receipt["verification"]["evidence"]["scope"] == "targeted"
    assert persist_work_receipt(agent, receipt) is True
    assert json.loads(stored["work_receipt:s1"]) == receipt


def test_receipt_marks_old_evidence_stale_and_ignores_prose_only_edits(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    _enable_receipts(monkeypatch)
    source = _project(tmp_path)
    record_terminal_result(
        command="npm test", cwd=tmp_path, session_id="s1", exit_code=0, output="green"
    )
    mark_workspace_edited(session_id="s1", cwd=tmp_path, paths=[str(source)])
    agent = SimpleNamespace(
        session_id="s1",
        _turn_file_mutation_paths={str(source)},
        _turn_failed_file_mutations={str(source): {"tool": "patch", "error_preview": "conflict"}},
    )

    receipt = build_work_receipt(
        agent, turn_id="turn-2", completed=False, failed=True, interrupted=False
    )
    assert receipt["verification"]["status"] == "stale"
    assert receipt["failed_mutations"][str(source)]["tool"] == "patch"

    agent._turn_file_mutation_paths = {str(tmp_path / "README.md")}
    prose_receipt = build_work_receipt(
        agent, turn_id="turn-3", completed=True, failed=False, interrupted=False
    )
    assert prose_receipt["verification"] == {"status": "not_applicable", "evidence": None}
