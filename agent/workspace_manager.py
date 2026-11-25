"""
Workspace Manager — Manages active workspace and resolves nodes for tool execution.

Loaded from config.yaml workspaces section. Provides process-level workspace
switching via CLI flag or slash command.
"""

import threading
from pathlib import Path
from typing import Optional

from agent.workspace import Workspace


class WorkspaceManager:
    """One workspace manager per context-local Hermes home."""

    _instance = None  # Backward-compatible reference to the most recent instance.
    _instances: dict[str, "WorkspaceManager"] = {}
    _lock = threading.Lock()
    _config_version: tuple[int, int, int, int] | None

    @staticmethod
    def _home_key() -> str:
        try:
            from hermes_constants import get_hermes_home

            return str(get_hermes_home().expanduser().resolve())
        except Exception:
            return "__default__"

    def __new__(cls):
        home_key = cls._home_key()
        with cls._lock:
            try:
                stat = (Path(home_key) / "config.yaml").stat()
                version = (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)
            except OSError:
                version = None
            instance = cls._instances.get(home_key)
            # Config writes are atomic replacements. Publish a new snapshot so
            # in-flight callers never see a partially reloaded workspace map.
            if instance is None or instance._config_version != version:
                instance = super().__new__(cls)
                instance._config_version = version
                instance._initialized = False
                cls._instances[home_key] = instance
            cls._instance = instance
            return instance

    def __init__(self):
        if getattr(self, "_initialized", False):
            return
        # ``__new__`` only serializes allocation. Two threads can still enter
        # ``__init__`` on the same fresh singleton. Do not publish
        # ``_initialized`` until the workspace map is fully loaded; otherwise
        # the losing thread can observe an empty manager and silently keep a
        # remote tool call local during cold-start concurrency.
        with self._lock:
            if getattr(self, "_initialized", False):
                return
            self._workspaces: dict[str, Workspace] = {}
            self._active: str = "default"
            self._load_from_config()
            self._initialized = True

    def _load_from_config(self):
        """Load workspaces from config.yaml."""
        try:
            from hermes_constants import get_hermes_home
            import hermes_yaml as yaml
            import os

            config_path = os.path.join(get_hermes_home(), "config.yaml")
            if os.path.exists(config_path):
                with open(config_path, "r", encoding="utf-8") as f:
                    config = yaml.safe_load(f) or {}

                workspaces = config.get("workspaces", {})
                for name, data in workspaces.items():
                    self._workspaces[name] = Workspace.from_dict(name, data)

                # Ensure default exists
                if "default" not in self._workspaces:
                    self._workspaces["default"] = Workspace(
                        name="default",
                        node_id="local",
                        path_prefixes=["~/", "/tmp/"],
                        description="ローカルマシン",
                    )
                
                # Set active workspace from config or default to "default"
                self._active = config.get("active_workspace", "default")
                if self._active not in self._workspaces:
                    self._active = "default"
        except Exception:
            # Fallback if config loading fails
            self._workspaces["default"] = Workspace(
                name="default",
                node_id="local",
                path_prefixes=["~/", "/tmp/"],
                description="ローカルマシン",
            )
            self._active = "default"

    def set_active(self, name: str) -> bool:
        """Switch to the named workspace. Returns True if successful."""
        if name in self._workspaces:
            self._active = name
            return True
        return False

    def get_active(self) -> Workspace:
        """Get the currently active workspace."""
        return self._workspaces.get(self._active, self._workspaces.get("default"))

    def resolve_node(self, tool_name: str, params: Optional[dict] = None) -> str:
        """
        Resolve which node should execute the given tool call.
        Always returns the active workspace's node_id.
        """
        workspace = self.get_active()
        return workspace.node_id

    def list_workspaces(self) -> list[str]:
        """List all available workspace names."""
        return list(self._workspaces.keys())

    def get_workspace(self, name: str) -> Optional[Workspace]:
        """Get a workspace by name."""
        return self._workspaces.get(name)

    @property
    def active_name(self) -> str:
        return self._active


# Global accessor
def get_workspace_manager() -> WorkspaceManager:
    return WorkspaceManager()


def get_active_workspace() -> Workspace:
    return get_workspace_manager().get_active()


def resolve_node(tool_name: str, params: Optional[dict] = None) -> str:
    """Convenience function: resolve node for a tool call."""
    return get_workspace_manager().resolve_node(tool_name, params)


def get_workspace_for_node(node_id: str) -> Optional[Workspace]:
    """Find a workspace by its node_id. Returns the first match or None."""
    try:
        wm = get_workspace_manager()
        for name in wm.list_workspaces():
            ws = wm.get_workspace(name)
            if ws and ws.node_id == node_id:
                return ws
    except Exception:
        pass
    return None


def get_node_workdir(node_id: str) -> Optional[str]:
    """Get the default working directory for a node from its workspace config."""
    ws = get_workspace_for_node(node_id)
    if ws and ws.path_prefixes:
        return ws.path_prefixes[0]
    return None


def get_profile_default_workspace() -> Optional[str]:
    """Read active_workspace from the current profile's config.yaml.

    Returns the workspace name configured for this profile, or None if
    not set (caller should fall back to 'default').
    """
    try:
        from hermes_constants import get_hermes_home
        import hermes_yaml as yaml
        import os

        config_path = os.path.join(get_hermes_home(), "config.yaml")
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f) or {}
            return config.get("active_workspace")
    except Exception:
        pass
    return None


def save_active_workspace(workspace_name: str) -> bool:
    """Persist active_workspace to the current profile's config.yaml.

    Updates the config file so the workspace sticks across restarts.
    Returns True on success.
    """
    try:
        from hermes_constants import get_hermes_home
        from hermes_cli.config import atomic_config_write

        atomic_config_write(get_hermes_home() / "config.yaml", {"active_workspace": workspace_name})
        return True
    except Exception:
        return False
