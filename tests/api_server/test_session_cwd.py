import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from api_server.handlers.sessions import handle_create_session
from hermes_state import SessionDB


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
async def test_rewind_fork_keeps_profile_and_working_directory(tmp_path, monkeypatch):
    from api_server.handlers.sessions import handle_fork_session

    # Message dedupe imports agent bootstrap; keep it off the real home.
    monkeypatch.setattr("pm.environments.activate_dependencies", lambda root: None)

    db = SessionDB(tmp_path / "state.db")
    db.create_session("source", "webui", profile_name="work-eng", cwd="/srv/work")
    db.set_auto_title("source", "Rewind bug", source="llm")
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
    finally:
        db.close()
