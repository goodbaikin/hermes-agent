"""Passive, machine-readable evidence for one completed agent turn.

The receipt summarizes state Hermes already observed. It never runs a check,
changes the prompt, or asks a model to judge completion.
"""

from __future__ import annotations

import json
from typing import Any

from utils import is_truthy_value

_MAX_CHANGED_PATHS = 200
_MAX_FAILED_MUTATIONS = 20
_MAX_ERROR_PREVIEW_CHARS = 500


def work_receipts_enabled(config: dict[str, Any] | None = None) -> bool:
    """Whether passive receipts and their verification ledger are enabled."""
    if config is None:
        try:
            from hermes_cli.config import load_config_readonly

            config = load_config_readonly()
        except Exception:
            config = {}
    agent_config = config.get("agent") if isinstance(config, dict) else None
    value = agent_config.get("work_receipts", False) if isinstance(agent_config, dict) else False
    return is_truthy_value(value, default=False)


def _failed_mutations(agent: Any) -> dict[str, dict[str, str]]:
    raw = getattr(agent, "_turn_failed_file_mutations", None)
    if not isinstance(raw, dict):
        return {}
    result: dict[str, dict[str, str]] = {}
    for path, details in list(raw.items())[:_MAX_FAILED_MUTATIONS]:
        info = details if isinstance(details, dict) else {}
        result[str(path)] = {
            "tool": str(info.get("tool") or ""),
            "error_preview": str(info.get("error_preview") or "")[:_MAX_ERROR_PREVIEW_CHARS],
        }
    return result


def build_work_receipt(
    agent: Any,
    *,
    turn_id: str,
    completed: bool,
    failed: bool,
    interrupted: bool,
) -> dict[str, Any]:
    """Build a bounded receipt from the current turn's observed state."""
    changed_paths = sorted(
        {str(path) for path in (getattr(agent, "_turn_file_mutation_paths", None) or set()) if path}
    )[:_MAX_CHANGED_PATHS]
    failed_mutations = _failed_mutations(agent)

    from agent.verification_stop import verification_status_for_paths

    verification = verification_status_for_paths(
        session_id=getattr(agent, "session_id", None),
        changed_paths=changed_paths,
    )
    return {
        "version": 1,
        "session_id": str(getattr(agent, "session_id", None) or ""),
        "turn_id": str(turn_id or ""),
        "turn_completed": bool(completed),
        "failed": bool(failed),
        "interrupted": bool(interrupted),
        "changed_paths": changed_paths,
        "failed_mutations": failed_mutations,
        "verification": verification,
    }


def persist_work_receipt(agent: Any, receipt: dict[str, Any]) -> bool:
    """Persist the latest receipt in the session DB when one is attached."""
    session_id = str(receipt.get("session_id") or "")
    session_db = getattr(agent, "_session_db", None)
    if not session_id or session_db is None:
        return False
    session_db.set_meta(
        f"work_receipt:{session_id}",
        json.dumps(receipt, ensure_ascii=False, separators=(",", ":")),
    )
    return True


__all__ = [
    "build_work_receipt",
    "persist_work_receipt",
    "work_receipts_enabled",
]
