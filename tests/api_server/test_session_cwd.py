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
