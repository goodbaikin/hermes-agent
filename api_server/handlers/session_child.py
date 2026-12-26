"""A delegated child as a chat of its own: who it is, talking to it while it runs, and picking it up afterwards."""
from __future__ import annotations

import asyncio
import logging
import os
from types import SimpleNamespace
from typing import Any, Optional

from aiohttp import web

from api_server.handlers.sessions import _resolve_live_session_id

logger = logging.getLogger(__name__)


def is_child(session: Optional[dict[str, Any]]) -> bool:
    return bool(session) and session.get("source") == "subagent" and bool(session.get("parent_session_id"))


def running_child_id(session_id: str) -> Optional[str]:
    """The subagent id of the live delegated run that writes *session_id*."""
    from agent.subagents.registry import list_active_subagents
    return next((r["subagent_id"] for r in list_active_subagents() if r.get("child_session_id") == session_id), None)


def child_info(db: Any, session: dict[str, Any]) -> dict[str, Any]:
    from agent.subagents.progress import task_of_message
    from session_rules.turns import flatten_message_text
    first = next((m for m in db.get_messages(session["id"], limit=1) if m.get("role") == "user"), {})
    parent_id = _resolve_live_session_id(db, session["parent_session_id"])
    return {"goal": task_of_message(flatten_message_text(first.get("content"))).strip()[:500],
            "running": running_child_id(session["id"]) is not None,
            "parent_session_id": parent_id, "parent_title": (db.get_session(parent_id) or {}).get("title")}


async def control_running_child(request: web.Request, session_id: str) -> Optional[web.Response]:
    """``/run/steer`` and ``/run/stop`` for a child its parent is running; None when it is not running."""
    from agent.subagents.registry import interrupt_subagent, steer_subagent
    subagent_id = running_child_id(session_id)
    if subagent_id is None:
        return None
    if request.path.endswith("/run/stop"):
        return web.json_response({"session_id": session_id, "status": "stopped", "stopped": interrupt_subagent(subagent_id, by_user=True)})
    try:
        text = (await request.json())["text"]
    except (ValueError, KeyError, TypeError):
        text = None
    if not isinstance(text, str) or not text.strip():
        return web.json_response({"error": "Missing or invalid 'text' field"}, status=400)
    # No ticket: text the child ends without reading reaches the parent as ``missed_steer``.
    if not steer_subagent(subagent_id, text.strip(), from_user=True):
        return web.json_response({"error": "not_running"}, status=409)
    return web.json_response({"child": True})


def _workspace(db: Any, session: dict[str, Any], parent: dict[str, Any]) -> Optional[str]:
    """Where the child worked (its own worktree is given back), else the directory on its row (its parent's at the
    time of the spawn), else its parent's now."""
    from agent.subagents.resumable import last_workspace
    from agent.subagents.sessions import SUBAGENT_ID_KEY
    from agent.subagents.worktree import WorktreeUnavailable
    from hermes_cli.worktree_archive import ArchiveError
    subagent_id = (session.get("model_config") or {}).get(SUBAGENT_ID_KEY)
    try:
        kept = last_workspace(SimpleNamespace(_session_db=db.persistence), subagent_id) if subagent_id else None
    except (WorktreeUnavailable, ArchiveError) as exc:  # e.g. its branch was merged and deleted: still answerable
        logger.info("Subagent %s continues outside its worktree: %s", subagent_id, exc)
        kept = None
    if kept:
        return kept["cwd"]
    return next((cwd for cwd in (session.get("cwd"), parent.get("cwd")) if cwd and os.path.isdir(cwd)), None)


async def adopt_child(db: Any, session: dict[str, Any]) -> tuple[dict[str, Any], Optional[web.Response]]:
    """Make a finished child answerable as an ordinary chat: ``(session, None)``, or a refusal.

    A delegated run keeps its provider, profile and directory in the parent's process, not on its row; without
    them the next turn would run on the default model somewhere else."""
    if not is_child(session):
        return session, None
    if running_child_id(session["id"]):
        return session, web.json_response({"error": "This subagent is still running; steer it instead"}, status=409)
    parent = db.get_session(session["parent_session_id"]) or {}
    cwd = await asyncio.to_thread(_workspace, db, session, parent)
    profile = parent.get("profile") or parent.get("profile_name") or session.get("profile")
    db.adopt_child_session(session["id"], cwd=cwd, profile=profile)
    return {**session, "cwd": cwd, "profile": profile}, None
