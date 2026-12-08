"""Named profiles' cron jobs write to their own state.db; the API lists and opens them."""

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from api_server.handlers import sessions
from api_server.session_store import ApiSessionDB as SessionDB


@pytest.mark.asyncio
async def test_named_profile_cron_session_is_listed_and_readable(tmp_path, monkeypatch):
    monkeypatch.setattr(sessions, "_PROFILE_DBS", {})
    db = SessionDB(tmp_path / "state.db")
    db.create_session("chat", "webui")
    (tmp_path / "profiles" / "work").mkdir(parents=True)
    profile_db = SessionDB(tmp_path / "profiles" / "work" / "state.db")
    profile_db.create_session("report", "cron", profile_name="work")
    profile_db.append_message("report", role="assistant", content="done")

    def wrap(handler):
        async def endpoint(request):
            return await handler(request, check_auth=lambda _: None, ensure_session_db=lambda: db)
        return endpoint

    app = web.Application()
    app.router.add_get("/api/sessions", wrap(sessions.handle_list_sessions))
    app.router.add_get("/api/sessions/{session_id}", wrap(sessions.handle_get_session))
    app.router.add_get("/api/sessions/{session_id}/messages", wrap(sessions.handle_get_session_messages))
    try:
        async with TestClient(TestServer(app)) as client:
            listed = await (await client.get("/api/sessions")).json()
            detail = await (await client.get("/api/sessions/report")).json()
            messages = await (await client.get("/api/sessions/report/messages")).json()

        assert {s["id"] for s in listed["items"]} == {"chat", "report"}
        assert detail["session"]["profile"] == "work"
        assert [m["content"] for m in messages["items"]] == ["done"]
        assert db.get_session("report") is None
    finally:
        for opened in sessions._PROFILE_DBS.values():
            opened.close()
        profile_db.close()
        db.close()
