"""Read-only, bounded subagent metadata for session chat viewers. Transcripts are read as the child's own chat."""
import time

from aiohttp import web
from agent.redact import redact_sensitive_text

_EVENT_NAMES = {
    "subagent.start": "subagent.spawned",
    "subagent.tool": "subagent.progress",
    "subagent.progress": "subagent.progress",
    "subagent.thinking": "subagent.progress",
    "subagent.complete": "subagent.completed",
}


def _metadata(record):
    # Redact BEFORE truncating, so a shortened credential cannot evade detection.
    payload = {}
    for key in ("subagent_id", "parent_id", "goal", "status", "last_tool", "model", "child_session_id"):
        value = record.get(key)
        if isinstance(value, str):
            payload[key] = redact_sensitive_text(value, force=True, redact_url_credentials=True)[:500]
    for key in ("tool_count", "elapsed_seconds", "started_at"):
        value = record.get(key)
        if isinstance(value, (int, float)):
            payload[key] = max(0, value)
    return payload


def record_subagent_event(adapter, session_id, event_type, tool_name=None, **fields):
    """Called on the event loop; exclude previews, arguments, results and transcripts."""
    event = _EVENT_NAMES.get(event_type)
    if event is None or not fields.get("subagent_id"):
        return None
    cache = getattr(adapter, "_subagent_snapshots", None)
    if cache is None:
        cache = adapter._subagent_snapshots = {}
    rows = cache.setdefault(session_id, {})
    sid = fields["subagent_id"]
    record = {**rows.get(sid, {}), **_metadata(fields)}
    if event_type == "subagent.start":
        record.update(status="running", started_at=time.time())
    elif event_type == "subagent.complete":
        record["status"] = fields.get("status") or "completed"
        record["elapsed_seconds"] = fields.get("duration_seconds", 0)
    if tool_name:
        record.update(_metadata({"last_tool": tool_name}))
    rows[sid] = record
    while len(rows) > 100:
        rows.pop(next(iter(rows)))
    while len(cache) > 100:
        cache.pop(next(iter(cache)))
    return event, _metadata(record)


def _stored_children(db, session_ids):
    """Finished runs outlive the process that watched them; how one ended is not on its row, only that it did."""
    from agent.subagents.progress import task_of_message
    return {child["subagent_id"] or child["id"]: _metadata({
        "subagent_id": child["subagent_id"] or child["id"], "goal": task_of_message(child["task"] or "").strip(),
        "status": "ended", "model": child["model"], "child_session_id": child["id"],
        "tool_count": child["tool_call_count"], "started_at": child["started_at"],
        "elapsed_seconds": (child["ended_at"] or child["started_at"]) - child["started_at"],
    }) for child in db.list_children(session_ids, 50)}


async def handle_get_session_subagents(request, *, adapter):
    auth_error = adapter._check_auth(request)
    if auth_error is not None:
        return auth_error
    db = adapter._ensure_session_db()
    if db is None:
        return web.json_response({"error": "Session DB unavailable"}, status=503)
    from api_server.handlers.sessions import _lineage_ids, _resolve_live_session_id
    requested_id = request.match_info["session_id"]
    session_id = _resolve_live_session_id(db, requested_id)
    if db.get_session(session_id) is None:
        return web.json_response({"error": "Session not found"}, status=404)
    # Reuse the live registry; no extra agents, DB writes or transcript reads.
    from agent.subagents.registry import list_active_subagents
    cache = getattr(adapter, "_subagent_snapshots", {})
    lineage = _lineage_ids(db, session_id)
    rows = _stored_children(db, lineage)
    for ancestor in lineage:
        for sid, record in cache.get(ancestor, {}).items():
            rows[sid] = {**rows.get(sid, {}), **record}
    for record in list_active_subagents():
        owner = record.get("owner_agent_session_id")
        if owner and _resolve_live_session_id(db, owner) == session_id:
            sid = record["subagent_id"]
            rows[sid] = _metadata({**rows.get(sid, {}), **record,
                                   "child_session_id": record.get("child_session_id")})
    now = time.time()
    payload = []
    for record in rows.values():
        record = dict(record)
        if record.get("status") == "running" and record.get("started_at"):
            record["elapsed_seconds"] = round(max(0, now - record["started_at"]), 1)
        payload.append(_metadata(record))
    return web.json_response({"session_id": session_id, "subagents": payload}, headers={"Cache-Control": "no-store"})
