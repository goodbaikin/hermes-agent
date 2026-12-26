"""File edits of a chat, grouped by the answer they led to (GET /api/sessions/{id}/edits).

Built from the stored edit-tool calls, so it covers committed work and files on a node. Files changed by a
shell command or a script are not in it: their calls do not say what changed.
"""
from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Iterable, Iterator, Optional

from aiohttp import web

from api_server.handlers.sessions import _db_for_session, _messages_for_lineage
from session_rules.turns import flatten_message_text

EDIT_TOOLS = frozenset({"patch", "write_file", "node_patch", "node_write"})
MAX_DIFF_CHARS = 200_000
_FILE_HEADER = re.compile(r"^--- (?P<old>.*)\n\+\+\+ (?P<new>.*)\n", re.MULTILINE)
_V4A_FILE = re.compile(r"^\*\*\* (?:Update|Add|Delete) File: (?P<path>.+)$", re.MULTILINE)


def _json(text: Any) -> Any:
    if not isinstance(text, str):
        return text
    try:
        # Project hints may follow a tool's JSON result.
        return json.JSONDecoder().raw_decode(text.lstrip())[0]
    except ValueError:
        return None


def _prefixed(sign: str, text: Any) -> str:
    return "".join(f"{sign}{line}\n" for line in str(text or "").splitlines())


def _split_unified(diff: str) -> Iterator[tuple[str, str]]:
    heads = list(_FILE_HEADER.finditer(diff))
    for head, following in zip(heads, [*heads[1:], None]):
        name = head["old"] if head["new"].strip() == "/dev/null" else head["new"]
        yield re.sub(r"^[ab]/", "", name.strip()), diff[head.end():following.start() if following else None]


def _split_v4a(patch: str) -> Iterator[tuple[str, str]]:
    heads = list(_V4A_FILE.finditer(patch))
    for head, following in zip(heads, [*heads[1:], None]):
        body = patch[head.end():following.start() if following else None]
        yield head["path"].strip(), "".join(
            f"{line}\n" for line in body.splitlines() if line and not line.startswith("***"))


def _call_edits(name: str, args: dict[str, Any], result: Any) -> Iterator[tuple[str, str]]:
    """``(path, diff)`` of one successful call. Without the tool's own diff (a node edit, or a result that was
    shortened later) the call's arguments give the changed text, without line numbers."""
    diff = result.get("diff") if isinstance(result, dict) else None
    path = str(args.get("path") or "")
    if isinstance(diff, str) and diff.strip():
        yield from _split_unified(diff)
    elif name in {"write_file", "node_write"}:
        content = str(args.get("content") or "")
        yield path, f"@@ -0,0 +1,{len(content.splitlines())} @@\n{_prefixed('+', content)}"
    elif name == "node_patch":
        changes = args.get("changes")
        for change in changes if isinstance(changes, list) else []:
            if isinstance(change, dict):
                yield path, f"@@\n{_prefixed('-', change.get('old'))}{_prefixed('+', change.get('new'))}"
    elif isinstance(args.get("patch"), str):
        yield from _split_v4a(args["patch"])
    else:
        yield path, f"@@\n{_prefixed('-', args.get('old_string'))}{_prefixed('+', args.get('new_string'))}"


def _add_call(files: dict[tuple[str, str], str], name: str, raw_args: Any, content: Any) -> None:
    args, result = _json(raw_args), _json(flatten_message_text(content))
    if not isinstance(args, dict):
        return
    if isinstance(result, dict) and (result.get("error") or result.get("success") is False or result.get("ok") is False):
        return
    node = str(args.get("node_id") or "")
    for path, diff in _call_edits(name, args, result):
        if path:
            files[node, path] = files.get((node, path), "") + diff


def edits_by_answer(rows: Iterable[dict[str, Any]]) -> dict[int, dict[tuple[str, str], str]]:
    """``{answer row id: {(node, path): diff}}``. The answer is the last assistant text before the next user row;
    edits of a stretch without one (a message sent mid-run split it) go to the following answer."""
    grouped: dict[int, dict[tuple[str, str], str]] = {}
    calls: dict[str, tuple[str, Any]] = {}
    files: dict[tuple[str, str], str] = {}
    answer: Optional[int] = None
    end: dict[str, Any] = {"role": "user"}
    for row in [*rows, end]:
        role = row.get("role")
        if role == "user":
            if answer is not None and files:
                grouped[answer], files = files, {}
            answer = None
        elif role == "assistant":
            if flatten_message_text(row.get("content")).strip():
                answer = row["id"]
            for call in row.get("tool_calls") or []:
                function = call.get("function") or {}
                if function.get("name") in EDIT_TOOLS:
                    calls[call.get("id")] = (function["name"], function.get("arguments"))
        elif role == "tool" and row.get("tool_call_id") in calls:
            _add_call(files, *calls.pop(row["tool_call_id"]), row.get("content"))
    return grouped


def _file_payload(node: str, path: str, diff: str, *, with_diff: bool) -> dict[str, Any]:
    lines = diff.splitlines()
    payload: dict[str, Any] = {
        "path": path, "node": node or None,
        "added": sum(line.startswith("+") for line in lines),
        "removed": sum(line.startswith("-") for line in lines)}
    if with_diff:
        payload["diff"] = diff[:MAX_DIFF_CHARS]
        payload["truncated"] = len(diff) > MAX_DIFF_CHARS
    return payload


async def handle_session_edits(request: web.Request, *, check_auth, ensure_session_db) -> web.Response:
    """Counts per answer; with ``?message_id=<answer row id>`` that answer's files with their diffs."""
    auth_error = check_auth(request)
    if auth_error:
        return auth_error
    raw_id = request.query.get("message_id")
    if raw_id is not None and not raw_id.isdecimal():
        return web.json_response({"error": "Invalid message_id"}, status=400)
    db, session_id = _db_for_session(ensure_session_db(), request.match_info["session_id"])
    if db.get_session(session_id) is None:
        return web.json_response({"error": "Session not found"}, status=404)

    def read() -> dict[int, dict[tuple[str, str], str]]:
        return edits_by_answer(_messages_for_lineage(db, session_id)[0])

    grouped = await asyncio.to_thread(read)
    wanted = grouped if raw_id is None else {int(raw_id): grouped.get(int(raw_id), {})}
    return web.json_response({"answers": [
        {"message_id": message_id,
         "files": [_file_payload(node, path, diff, with_diff=raw_id is not None)
                   for (node, path), diff in files.items()]}
        for message_id, files in wanted.items()]})
