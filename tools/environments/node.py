"""Hermes node-client foreground execution backend."""

from tools import node_lib


class NodeEnvironment:
    """Execute foreground commands through one registered Hermes node."""

    def __init__(self, *, node_id: str, cwd: str, timeout: int):
        self.node_id = node_id
        self.cwd = cwd
        self.timeout = timeout
        self.env = {}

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
            command,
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

    def cleanup(self) -> None:
        """The node connection is owned by the API server, not this adapter."""
