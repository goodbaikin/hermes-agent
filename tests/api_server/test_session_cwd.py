import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from api_server.handlers.sessions import handle_create_session
from api_server.session_store import ApiSessionDB as SessionDB


@pytest.mark.asyncio
async def test_create_session_persists_working_directory(tmp_path):
    db = SessionDB(tmp_path / "state.db")
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    async def endpoint(request):
        return await handle_create_session(
            request,
            check_auth=lambda _: None,
            ensure_session_db=lambda: db,
        )

    app = web.Application()
    app.router.add_post("/api/sessions", endpoint)
    try:
        async with TestClient(TestServer(app)) as client:
            response = await client.post(
                "/api/sessions",
                json={"id": "cwd-session", "cwd": str(workspace)},
            )
            assert response.status == 200
            payload = await response.json()
            assert isinstance(payload, dict)

        assert payload["session"]["cwd"] == str(workspace)
        assert db.get_session("cwd-session")["cwd"] == str(workspace)
    finally:
        db.close()


@pytest.mark.asyncio
async def test_rewind_fork_keeps_profile_and_working_directory(tmp_path):
    from api_server.handlers.sessions import handle_fork_session

    db = SessionDB(tmp_path / "state.db")
    db.create_session("source", "webui", profile_name="work-eng", cwd="/srv/work",
                      model_config={"model": "m", "provider": "x"})
    db.persistence.sessions.update_tool_pin("source", ["terminal", "read_file"])
    from persistence.conversation.sessions import TitleSource
    db.persistence.sessions.set_auto_title("source", "Rewind bug", source=TitleSource.LLM)
    db.append_message("source", role="user", content="hi")
    answer_id = db.append_message("source", role="assistant", content="hello")

    async def endpoint(request):
        return await handle_fork_session(
            request,
            check_auth=lambda _: None,
            ensure_session_db=lambda: db,
        )

    app = web.Application()
    app.router.add_post("/api/sessions/{session_id}/fork", endpoint)
    try:
        async with TestClient(TestServer(app)) as client:
            response = await client.post(
                "/api/sessions/source/fork", json={"message_id": answer_id}
            )
            assert response.status == 200
            payload = await response.json()

        fork = db.get_session(payload["session"]["id"])
        assert fork["profile_name"] == "work-eng"
        assert fork["cwd"] == "/srv/work"
        assert payload["session"]["profile"] == "work-eng"
        assert fork["title"] == "Rewind bug #2"
        assert db.get_session_title_source(fork["id"]) == "llm"
        # Same model route and tools[] pin: the fork's first turn reuses the source's prompt-cache prefix.
        assert db.persistence.sessions.get(fork["id"]).model_config["provider"] == "x"
        assert db.persistence.sessions.get(fork["id"]).tool_pin == ["terminal", "read_file"]
    finally:
        db.close()


@pytest.mark.asyncio
async def test_rewind_drops_later_turns_in_place(tmp_path):
    from api_server.handlers.sessions import handle_rewind_session

    db = SessionDB(tmp_path / "state.db")
    db.create_session("live", "webui")
    ids = [db.append_message("live", role=r, content=c)
           for r, c in (("user", "q1"), ("assistant", "a1"), ("user", "q2"), ("assistant", "a2"))]
    running = set()

    async def endpoint(request):
        return await handle_rewind_session(
            request, check_auth=lambda _: None, ensure_session_db=lambda: db,
            is_session_running=lambda sid: sid in running)

    app = web.Application()
    app.router.add_post("/api/sessions/{session_id}/rewind", endpoint)
    try:
        async with TestClient(TestServer(app)) as client:
            post = lambda mid: client.post("/api/sessions/live/rewind", json={"message_id": mid})
            assert (await post(999999)).status == 400
            running.add("live")
            assert (await post(ids[1])).status == 409
            running.clear()
            response = await post(ids[1])
            assert response.status == 200
            assert (await response.json())["rewound_count"] == 2
        assert [m["content"] for m in db.get_messages("live")] == ["q1", "a1"]
        assert db.get_session("live")["end_reason"] is None
    finally:
        db.close()
