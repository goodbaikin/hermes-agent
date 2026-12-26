"""
Workspace Context — Per-session workspace routing via contextvars.

Provides thread-safe and async-safe workspace context propagation
without global state mutation.
"""

import contextvars
from pathlib import Path
from typing import Optional

_workspace_ctx: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "workspace", default=None
)


def set_workspace(workspace: Optional[str]):
    """Set the current workspace context. Returns a token for reset."""
    return _workspace_ctx.set(workspace)


def get_workspace() -> Optional[str]:
    """Get the current workspace from context, or None."""
    return _workspace_ctx.get()


def reset_workspace(token):
    """Reset the workspace context using the token from set_workspace."""
    _workspace_ctx.reset(token)


def read_workspace_config(path: Path) -> Optional[dict]:
    """The config at *path* (None when absent); a worker with a frozen config never opens the file."""
    from agent.safe_worker_policy import worker_config_snapshot
    from hermes_cli.config_backend import config_exists, read_config_doc

    if (snapshot := worker_config_snapshot()) is not None:
        return snapshot
    return (read_config_doc(path) or {}) if config_exists(path) else None


def workspace_replace_hint(profile: Optional[str]) -> str:
    """Describe a configured remote replacement workspace, if any."""
    try:
        from hermes_cli.profiles import get_profile_dir
        from hermes_constants import get_hermes_home

        config_path = (
            Path(get_profile_dir(profile)) / "config.yaml"
            if profile else Path(get_hermes_home()) / "config.yaml"
        )
        config = read_workspace_config(config_path) or {}
        if config.get("workspace_mode", "extend") != "replace":
            return ""
        workspace_name = config.get("active_workspace", "default")
        workspace = (config.get("workspaces", {}) or {}).get(workspace_name)
        if not isinstance(workspace, dict):
            return ""
        node_id = workspace.get("node_id", "local")
        if workspace_name == "default" or node_id == "local":
            return ""
        path_prefixes = workspace.get("path_prefixes", []) or []
        platform_name = workspace.get("platform", "")
        if platform_name:
            os_hint = str(platform_name).capitalize()
        elif node_id.startswith(("dev-win", "win-")) or any(
            str(path).startswith(("C:/", "C:\\")) for path in path_prefixes
        ):
            os_hint = "Windows"
        else:
            os_hint = "Linux"
        lines = [
            f"Workspace execution context: {workspace_name} -> {node_id} ({os_hint})",
            f"Default working directory: {path_prefixes[0] if path_prefixes else '(unknown)'}",
        ]
        if workspace.get("description"):
            lines.append(f"Description: {workspace['description']}")
        lines.append(
            "ALL file and terminal operations are executed on this "
            f"remote node ({node_id}), NOT on the local machine. Use absolute paths or paths "
            "relative to the default working directory above."
        )
        return "\n".join(lines)
    except Exception:
        return ""
