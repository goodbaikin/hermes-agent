"""Hermes node-client execution backend."""

import ntpath
import time
from typing import NamedTuple, Optional

from agent import workspace_router
from tools import node_lib

# A lost response does not prove that remote execution stopped.
LOST_RESPONSE_NOTE = ("The command may still be running; it was not automatically retried. "
                      "Check the remote process before submitting it again.")
POLL_RETRY_SECONDS = 600  # an unreachable node's background process counts as lost after this long
PTY_UNSUPPORTED = "Remote node terminal does not support agent-managed PTY execution. Run the command in foreground."


class NodeRoute(NamedTuple):
    node_id: str
    workdir: str

    @property
    def is_windows(self) -> bool:
        """Its commands run in PowerShell."""
        return bool(ntpath.splitdrive(self.workdir)[0])


def terminal_node_route() -> Optional[NodeRoute]:
    """The node the active workspace routes ``terminal`` to, with its working directory."""
    node_id = workspace_router.should_route_to_node("terminal")
    return NodeRoute(node_id, workspace_router._get_workspace_workdir() or "") if node_id else None


class NodeEnvironment:
    """Execute commands through one registered Hermes node."""

    def __init__(self, *, node_id: str, cwd: str, timeout: int, pass_env: bool = True):
        self.node_id = node_id
        self.cwd = cwd
        self.timeout = timeout
        self.pass_env = pass_env  # prefix background commands with the profile's passthrough variables
        self.env = {}
        self._background_ids = {}

    def execute(
        self,
        command: str,
        *,
        cwd: str = "",
        timeout: int | None = None,
        **_kwargs,
    ) -> dict:
        if cwd:
            self.cwd = cwd
        result = node_lib.node_exec(
            self.node_id,
            workspace_router._with_remote_terminal_env_prelude(self.node_id, command),
            timeout=timeout or self.timeout,
            cwd=self.cwd,
        )
        payload = result.get("payload", {})
        output = payload.get("output", "")
        stderr = payload.get("stderr", "")
        if stderr:
            output += ("" if not output or output.endswith("\n") else "\n") + stderr
        return {
            "output": output,
            "returncode": payload.get("exit_code", 0),
        }

    def start_background(self, session_id: str, command: str, *, cwd: str = "") -> dict:
        result = node_lib.node_background(
            self.node_id,
            "start",
            cmd=workspace_router._with_remote_terminal_env_prelude(self.node_id, command) if self.pass_env else command,
            cwd=cwd or self.cwd,
        )
        self._background_ids[session_id] = {
            "process_id": result["processId"],
            "stdout_offset": 0,
            "stderr_offset": 0,
            "last_reply": time.monotonic(),
        }
        return result

    def poll_background(self, session_id: str) -> dict:
        state = self._background_ids[session_id]
        try:
            result = node_lib.node_background(
                self.node_id,
                "status",
                process_id=state["process_id"],
                stdout_offset=state["stdout_offset"],
                stderr_offset=state["stderr_offset"],
            )
        except Exception as exc:
            # The node keeps the process and its output across a dropped connection. "process not found" means
            # the client itself restarted and no longer knows it.
            if "process not found" in str(exc) or time.monotonic() - state["last_reply"] > POLL_RETRY_SECONDS:
                raise
            return {"running": True}
        state["last_reply"] = time.monotonic()
        state["stdout_offset"] = result.get("stdoutOffset", state["stdout_offset"])
        state["stderr_offset"] = result.get("stderrOffset", state["stderr_offset"])
        if not result.get("running", False) and not result.get("outputPending", False):
            self._background_ids.pop(session_id, None)
        return result

    def kill_background(self, session_id: str) -> dict:
        state = self._background_ids[session_id]
        action = "kill"
        while True:
            result = node_lib.node_background(
                self.node_id,
                action,
                process_id=state["process_id"],
                stdout_offset=state["stdout_offset"],
                stderr_offset=state["stderr_offset"],
            )
            state["stdout_offset"] = result.get("stdoutOffset", state["stdout_offset"])
            state["stderr_offset"] = result.get("stderrOffset", state["stderr_offset"])
            if not result.get("outputPending", False):
                self._background_ids.pop(session_id, None)
                return result
            action = "status"

    def cleanup(self) -> None:
        """The node connection is owned by the API server, not this adapter."""
