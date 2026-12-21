"""Stable, frontend-safe serialization of persisted goal state."""

from __future__ import annotations

import time


def _wait_barrier(state, *, now: float) -> dict | None:
    reason = state.waiting_reason or ""
    if state.waiting_until and now < state.waiting_until:
        return {"type": "until", "until_at": state.waiting_until, "reason": reason}
    if state.waiting_on_session is not None:
        return {"type": "session", "target": state.waiting_on_session, "reason": reason}
    if state.waiting_on_pid is not None:
        return {"type": "pid", "target": state.waiting_on_pid, "reason": reason}
    return None


def goal_state_snapshot(state, *, now: float | None = None) -> dict | None:
    """Return only stable fields intended for user-interface clients."""
    if state is None or state.status == "cleared":
        return None
    snapshot = {
        "title": state.goal,
        "status": state.status,
        "turns_used": state.turns_used,
        "max_turns": state.max_turns,
        "contract": state.contract.to_dict(),
        "subgoals": state.display_subgoals(),
        "gates": [
            {
                "command": gate.command,
                "timeout_seconds": gate.timeout_seconds,
                "max_retries": gate.max_retries,
                "attempts": gate.attempts,
                "last_exit_code": gate.last_exit_code,
            }
            for gate in state.gates
        ],
    }
    if state.created_at:
        snapshot["created_at"] = state.created_at
    if state.last_turn_at:
        snapshot["updated_at"] = state.last_turn_at
    if state.paused_reason:
        snapshot["paused_reason"] = state.paused_reason
    if state.last_verdict:
        # Desktop's snapshot parser rejects an unknown verdict (and with it the whole update), so an
        # older Desktop would drop every goal row on ``needs_user``. It is a kind of block on the wire;
        # the waiting-on-you state rides in ``paused_reason``, which every Desktop already reads.
        snapshot["last_verdict"] = "blocked" if state.last_verdict in {"needs_user", "needs_external"} else state.last_verdict
    if state.last_reason:
        snapshot["last_reason"] = state.last_reason
    if barrier := _wait_barrier(state, now=time.time() if now is None else now):
        snapshot["wait_barrier"] = barrier
    return snapshot


__all__ = ["goal_state_snapshot"]
