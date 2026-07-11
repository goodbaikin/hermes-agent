import importlib.util
import sys
from pathlib import Path

import yaml


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "diagnose_profiles.py"
SPEC = importlib.util.spec_from_file_location("diagnose_profiles", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def _write_config(path, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config), encoding="utf-8")


def test_diagnose_profiles_reports_routing_context_and_config_drift(tmp_path):
    _write_config(
        tmp_path / "config.yaml",
        {
            "_config_version": 23,
            "model": {"default": "main-model", "provider": "provider"},
            "agent": {"reasoning_effort": "high"},
            "workspace_mode": "replace",
            "workspaces": {"default": {"node_id": "local", "path_prefixes": ["~/"]}},
        },
    )
    (tmp_path / "SOUL.md").write_text("launch soul", encoding="utf-8")

    profile = tmp_path / "profiles" / "coder"
    _write_config(
        profile / "config.yaml",
        {
            "_config_version": 22,
            "model": {"default": "coder-model", "provider": "provider"},
            "agent": {"reasoning_effort": "medium"},
            "workspace_mode": "replace",
            "active_workspace": "dev",
            "workspaces": {"dev": {"node_id": "dev-win01", "path_prefixes": []}},
        },
    )
    (profile / "SOUL.md").write_text("profile soul", encoding="utf-8")
    (profile / "MEMORY.md").write_text("root memory", encoding="utf-8")
    (profile / "memories").mkdir()
    (profile / "memories" / "MEMORY.md").write_text("nested memory", encoding="utf-8")

    report = MODULE.diagnose(tmp_path, shared_api_server=True)
    coder = next(item for item in report["profiles"] if item["name"] == "coder")
    codes = {finding["code"] for finding in coder["findings"]}

    assert coder["model"] == {
        "name": "coder-model",
        "provider": "provider",
        "reasoning": "medium",
    }
    assert coder["workspace"]["node_id"] == "dev-win01"
    assert "workspace_path_missing" in codes
    assert "config_version_drift" in codes
    assert "multiple_memory_files" in codes
    assert "shared_api_context_scope" in codes
    assert report["summary"]["critical"] == 1


def test_standalone_profile_mode_suppresses_shared_api_context_warning(tmp_path):
    config = {
        "_config_version": 1,
        "workspaces": {"default": {"node_id": "local"}},
    }
    _write_config(tmp_path / "config.yaml", config)
    profile = tmp_path / "profiles" / "coder"
    _write_config(profile / "config.yaml", config)
    (profile / "SOUL.md").write_text("profile soul", encoding="utf-8")

    report = MODULE.diagnose(tmp_path, shared_api_server=False)
    coder = next(item for item in report["profiles"] if item["name"] == "coder")

    assert "shared_api_context_scope" not in {
        finding["code"] for finding in coder["findings"]
    }
