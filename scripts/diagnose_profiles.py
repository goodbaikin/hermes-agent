#!/usr/bin/env python3
"""Diagnose Hermes profile configuration, context footprint, and routing.

This is a static, read-only diagnostic. It never starts an agent or calls a
model. Token counts cover profile-owned context files, not the entire generated
system prompt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from agent.model_metadata import estimate_tokens_rough


_CONTEXT_FILES = (
    "SOUL.md",
    "MEMORY.md",
    "USER.md",
    "AGENTS.md",
    "CLAUDE.md",
    "memories/MEMORY.md",
    "memories/USER.md",
)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    value = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return value if isinstance(value, dict) else {}


def _file_info(root: Path, relative: str) -> dict[str, Any] | None:
    path = root / relative
    if not path.is_file():
        return None
    content = path.read_text(encoding="utf-8", errors="replace")
    return {
        "path": str(path),
        "relative_path": relative,
        "chars": len(content),
        "estimated_tokens": estimate_tokens_rough(content),
        "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
    }


def _skill_names(root: Path) -> list[str]:
    skills_dir = root / "skills"
    if not skills_dir.exists():
        return []
    return sorted(
        str(path.parent.relative_to(skills_dir))
        for path in skills_dir.rglob("SKILL.md")
        if path.is_file()
    )


def _workspace(config: dict[str, Any]) -> dict[str, Any]:
    name = str(config.get("active_workspace") or config.get("workspace") or "default")
    workspaces = config.get("workspaces") or {}
    definition = workspaces.get(name) if isinstance(workspaces, dict) else None
    if not isinstance(definition, dict):
        definition = {}
    prefixes = definition.get("path_prefixes") or []
    return {
        "name": name,
        "mode": str(config.get("workspace_mode") or "extend"),
        "defined": bool(definition) or name == "default",
        "node_id": str(definition.get("node_id") or "local"),
        "path_prefixes": [str(value) for value in prefixes],
        "tools": [str(value) for value in definition.get("tools") or []],
    }


def _model(config: dict[str, Any]) -> dict[str, Any]:
    model = config.get("model") or {}
    agent = config.get("agent") or {}
    return {
        "name": str(model.get("default") or ""),
        "provider": str(model.get("provider") or ""),
        "reasoning": str(agent.get("reasoning_effort") or "default"),
    }


def _enabled_plugins(config: dict[str, Any]) -> list[str]:
    plugins = config.get("plugins") or {}
    values = plugins.get("enabled") if isinstance(plugins, dict) else []
    return sorted(str(value) for value in values or [])


def diagnose_profile(
    name: str,
    root: Path,
    config: dict[str, Any],
    *,
    launch_context: dict[str, dict[str, Any]],
    launch_config_version: Any,
    shared_api_server: bool,
) -> dict[str, Any]:
    context_files = [
        info
        for relative in _CONTEXT_FILES
        if (info := _file_info(root, relative)) is not None
    ]
    by_relative = {info["relative_path"]: info for info in context_files}
    workspace = _workspace(config)
    model = _model(config)
    findings: list[dict[str, str]] = []

    def add(code: str, severity: str, message: str) -> None:
        findings.append({"code": code, "severity": severity, "message": message})

    if not workspace["defined"]:
        add(
            "workspace_missing",
            "critical",
            f"active workspace {workspace['name']} has no definition",
        )
    if workspace["name"] != "default" and not workspace["path_prefixes"]:
        add("workspace_path_missing", "critical", "remote workspace has no path_prefixes")
    if workspace["name"] != "default" and workspace["node_id"] == "local":
        add("workspace_node_local", "warning", "non-default workspace resolves to local")

    config_version = config.get("_config_version")
    if launch_config_version is not None and config_version != launch_config_version:
        add(
            "config_version_drift",
            "warning",
            f"profile config version {config_version!r} differs from launch version {launch_config_version!r}",
        )

    for relative, info in by_relative.items():
        launch_info = launch_context.get(relative)
        if name != "default" and launch_info and info["sha256"] == launch_info["sha256"]:
            add("duplicate_context_file", "info", f"{relative} duplicates the launch profile")

    root_memory = by_relative.get("MEMORY.md")
    nested_memory = by_relative.get("memories/MEMORY.md")
    if root_memory and nested_memory:
        severity = "warning" if root_memory["sha256"] != nested_memory["sha256"] else "info"
        add(
            "multiple_memory_files",
            severity,
            "both MEMORY.md and memories/MEMORY.md exist; verify which store is authoritative",
        )

    profile_specific_context = [
        relative
        for relative, info in by_relative.items()
        if relative not in launch_context or info["sha256"] != launch_context[relative]["sha256"]
    ]
    if shared_api_server and name != "default" and profile_specific_context:
        add(
            "shared_api_context_scope",
            "warning",
            "shared API sessions pass profile metadata for Workspace routing, but SOUL/MEMORY loaders read the launch HERMES_HOME; profile-owned context may not be active",
        )

    platform_toolsets = config.get("platform_toolsets") or {}
    api_tools = platform_toolsets.get("api_server") if isinstance(platform_toolsets, dict) else []
    skill_names = _skill_names(root)
    return {
        "name": name,
        "root": str(root),
        "config_version": config_version,
        "model": model,
        "workspace": workspace,
        "context": {
            "files": context_files,
            "file_count": len(context_files),
            "chars": sum(info["chars"] for info in context_files),
            "estimated_tokens": sum(info["estimated_tokens"] for info in context_files),
            "profile_specific_files": profile_specific_context,
            "note": "Profile-owned context only; generated system guidance and tool schemas are excluded.",
        },
        "skills": {
            "count": len(skill_names),
            "names": skill_names,
        },
        "plugins": _enabled_plugins(config),
        "api_server_toolsets": [str(value) for value in api_tools or []],
        "findings": findings,
    }


def diagnose(hermes_home: Path, *, shared_api_server: bool = True) -> dict[str, Any]:
    launch_config = _load_yaml(hermes_home / "config.yaml")
    launch_context = {
        relative: info
        for relative in _CONTEXT_FILES
        if (info := _file_info(hermes_home, relative)) is not None
    }
    roots = [("default", hermes_home)]
    profiles_dir = hermes_home / "profiles"
    if profiles_dir.exists():
        roots.extend(
            (path.name, path)
            for path in sorted(profiles_dir.iterdir())
            if path.is_dir() and (path / "config.yaml").exists()
        )
    profiles = [
        diagnose_profile(
            name,
            root,
            _load_yaml(root / "config.yaml"),
            launch_context=launch_context,
            launch_config_version=launch_config.get("_config_version"),
            shared_api_server=shared_api_server,
        )
        for name, root in roots
    ]
    return {
        "schema_version": 1,
        "hermes_home": str(hermes_home),
        "shared_api_server": shared_api_server,
        "profiles": profiles,
        "summary": {
            "profile_count": len(profiles),
            "critical": sum(
                1 for profile in profiles for finding in profile["findings"] if finding["severity"] == "critical"
            ),
            "warnings": sum(
                1 for profile in profiles for finding in profile["findings"] if finding["severity"] == "warning"
            ),
        },
    }


def _print_table(report: dict[str, Any]) -> None:
    print("PROFILE             MODEL              REASON  WORKSPACE  NODE        CTX TOKENS  FINDINGS")
    print("-" * 104)
    for profile in report["profiles"]:
        model = profile["model"]
        workspace = profile["workspace"]
        findings = profile["findings"]
        severe = sum(1 for finding in findings if finding["severity"] in {"critical", "warning"})
        print(
            f"{profile['name']:<19} {model['name'][:18]:<18} {model['reasoning'][:7]:<7} "
            f"{workspace['name'][:9]:<9} {workspace['node_id'][:11]:<11} "
            f"{profile['context']['estimated_tokens']:>10}  {severe}"
        )
    print(json.dumps(report["summary"], ensure_ascii=False))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hermes-home", type=Path, default=Path.home() / ".hermes")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--standalone-profiles",
        action="store_true",
        help="Do not warn about launch-HERMES_HOME context in a shared API Server",
    )
    args = parser.parse_args()
    report = diagnose(args.hermes_home, shared_api_server=not args.standalone_profiles)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_table(report)
    return 1 if report["summary"]["critical"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
