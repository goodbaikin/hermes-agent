import importlib.util
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "evaluate_agent_tasks.py"
SPEC = importlib.util.spec_from_file_location("evaluate_agent_tasks", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_builtin_task_fails_before_fix_and_passes_after_minimal_fix(tmp_path):
    tasks_dir = Path(__file__).resolve().parents[2] / "evals" / "agent_tasks"
    task = MODULE.load_tasks(tasks_dir, ["python-normalize-tags"])[0]
    workspace = MODULE.prepare_repo(task, tmp_path)

    baseline = MODULE.run_verifier(task, workspace)
    assert baseline["passed"] is False

    (workspace / "tag_utils.py").write_text(
        "def normalize_tags(tags):\n"
        "    result = []\n"
        "    seen = set()\n"
        "    for tag in tags:\n"
        "        normalized = tag.strip().lower()\n"
        "        if normalized and normalized not in seen:\n"
        "            seen.add(normalized)\n"
        "            result.append(normalized)\n"
        "    return result\n",
        encoding="utf-8",
    )

    final = MODULE.run_verifier(task, workspace)
    changes = MODULE.git_changes(workspace)
    grading = MODULE.grade(task, baseline, final, changes)

    assert final["passed"] is True
    assert changes["paths"] == ["tag_utils.py"]
    assert grading["passed"] is True


def test_grading_rejects_changes_outside_allowed_paths():
    task = {
        "grading": {
            "allowed_changed_paths": ["src/*.py"],
            "max_changed_lines": 10,
        }
    }
    result = MODULE.grade(
        task,
        {"passed": False},
        {"passed": True},
        {
            "paths": ["src/fix.py", "test_fix.py"],
            "lines_changed": 4,
        },
    )

    assert result["passed"] is False
    assert result["disallowed_paths"] == ["test_fix.py"]


def test_detect_anomalies_flags_routing_and_overuse():
    findings = MODULE.detect_anomalies(
        {
            "diagnostics": {
                "expected_workspace": "default",
                "expected_node_id": "local",
                "max_wall_ms": 1000,
                "max_api_calls": 3,
                "max_tool_calls": 4,
                "max_tool_errors": 0,
            }
        },
        MODULE.Variant(model=None, provider=None, reasoning="high", profile="default"),
        outcome={"wall_ms": 2000, "agent_completed": True, "agent_interrupted": False},
        grading={"verifier_passed": True, "disallowed_paths": []},
        execution={
            "profile": "default",
            "workspace": "dev",
            "node_id": "dev-win01",
            "node_connected": True,
        },
        usage={"api_calls": 5, "tool_calls": 7},
        tools={"errors": 1},
        compression={"observed_count": 1},
    )

    assert {finding["code"] for finding in findings} == {
        "workspace_mismatch",
        "node_mismatch",
        "slow_run",
        "excessive_api_calls",
        "excessive_tool_calls",
        "tool_errors",
        "unexpected_compression",
    }

