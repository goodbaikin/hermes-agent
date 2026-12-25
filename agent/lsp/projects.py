"""Per-project language-server settings: ``lsp.projects`` in config.yaml.

The settings are what the server itself defines (what an editor keeps in its workspace settings), so
nothing has to be committed to the project. Paths may name a directory on a remote node.
"""
from __future__ import annotations

import json
import ntpath
import os
from typing import Any, Optional


def _normal(path: str) -> str:
    """Comparable form: Windows paths case-folded with one separator, others absolute."""
    if ntpath.splitdrive(path)[0]:
        return ntpath.normcase(ntpath.normpath(path)).replace("\\", "/")
    return os.path.abspath(os.path.expanduser(path))


def project_settings(projects: Any, path: str) -> Optional[tuple[str, dict[str, Any]]]:
    """``(root, settings)`` of the innermost configured project holding ``path``, or None.
    ``${workspaceFolder}`` in a value becomes the root, as in an editor."""
    target = _normal(path)
    holding = [root for root in (projects if isinstance(projects, dict) else {})
               if f"{target}/".startswith(f"{_normal(str(root))}/")]
    if not holding:
        return None
    configured = max(holding, key=lambda root: len(_normal(str(root))))
    settings = projects[configured]
    root = os.path.expanduser(str(configured)).replace("\\", "/").rstrip("/")
    if not isinstance(settings, dict):
        return root, {}
    return root, json.loads(json.dumps(settings).replace("${workspaceFolder}", root))


def configured_projects() -> Any:
    from hermes_cli.config import load_config_readonly  # health: allow PLC0415 -- config import is heavy and agent.lsp loads with every file tool

    return (load_config_readonly().get("lsp") or {}).get("projects")
