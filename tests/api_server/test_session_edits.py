"""The edits endpoint groups what the edit tools changed under the answer that followed."""
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from api_server.handlers.session_edits import handle_session_edits
from api_server.session_store import ApiSessionDB

DIFF = "--- a//srv/app.py\n+++ b//srv/app.py\n@@ -3,2 +3,2 @@\n keep\n-old\n+new\n"


@pytest.fixture
def db(tmp_path):
    store = ApiSessionDB(tmp_path / "state.db")
    store.create_session("chat", source="webui")
    yield store
    store.close()


def call(db, number, name, args, result):
    db.append_message("chat", "assistant", "", tool_calls=[
        {"id": f"c{number}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}])
    db.append_message("chat", "tool", result if isinstance(result, str) else json.dumps(result),
                      tool_call_id=f"c{number}", tool_name=name)


async def get(db, **params):
    app = web.Application()
    app.router.add_get("/api/sessions/{session_id}/edits", lambda request: handle_session_edits(
        request, check_auth=lambda r: None, ensure_session_db=lambda: db))
    async with TestClient(TestServer(app)) as client:
        response = await client.get("/api/sessions/chat/edits", params=params)
        return response.status, await response.json()


@pytest.mark.asyncio
async def test_edits_are_grouped_by_answer_and_failed_calls_are_left_out(db):
    db.append_message("chat", "user", "fix it")
    call(db, 1, "patch", {"path": "/srv/app.py"}, {"success": True, "diff": DIFF})
    call(db, 2, "patch", {"path": "/srv/bad.py", "old_string": "a", "new_string": "b"}, {"success": False, "error": "no match"})
    db.append_message("chat", "user", "also the docs")  # sent mid-run: no answer yet, so the edit moves on
    call(db, 3, "write_file", {"path": "/srv/README.md", "content": "a\nb\n"}, json.dumps({"bytes_written": 4}) + "\n\n[Subdirectory context]")
    call(db, 4, "node_patch", {"node_id": "main", "path": "C:\\x.ps1", "changes": [{"old": "1", "new": "2"}]},
         {"ok": True, "payload": {}, "error": None})
    first = db.append_message("chat", "assistant", "done")
    db.append_message("chat", "user", "thanks")
    db.append_message("chat", "assistant", "np")

    status, body = await get(db)
    assert status == 200
    assert body == {"answers": [{"message_id": first, "files": [
        {"path": "/srv/app.py", "node": None, "added": 1, "removed": 1},
        {"path": "/srv/README.md", "node": None, "added": 2, "removed": 0},
        {"path": "C:\\x.ps1", "node": "main", "added": 1, "removed": 1}]}]}

    _, detail = await get(db, message_id=str(first))
    files = detail["answers"][0]["files"]
    assert files[0]["diff"] == "@@ -3,2 +3,2 @@\n keep\n-old\n+new\n" and files[0]["truncated"] is False
    assert files[1]["diff"] == "@@ -0,0 +1,2 @@\n+a\n+b\n"


@pytest.mark.asyncio
async def test_a_result_shortened_later_falls_back_to_the_call(db):
    db.append_message("chat", "user", "go")
    call(db, 1, "patch", {"path": "/a", "old_string": "x", "new_string": "y"}, "[patch] full result: ~/.hermes/cache/pruned/x.json")
    call(db, 2, "patch", {"patch": "*** Begin Patch\n*** Update File: /b\n@@ def f\n-1\n+2\n*** End Patch"}, "[patch] shortened")
    answer = db.append_message("chat", "assistant", "ok")
    _, body = await get(db, message_id=str(answer))
    assert [(f["path"], f["diff"]) for f in body["answers"][0]["files"]] == [
        ("/a", "@@\n-x\n+y\n"), ("/b", "@@ def f\n-1\n+2\n")]


@pytest.mark.asyncio
async def test_unknown_answer_is_empty_and_bad_id_is_refused(db):
    assert (await get(db, message_id="999"))[1] == {"answers": [{"message_id": 999, "files": []}]}
    assert (await get(db, message_id="x"))[0] == 400
