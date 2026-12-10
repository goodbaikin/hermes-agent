import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from api_server.handlers.sessions import handle_search_sessions
from api_server.session_store import ApiSessionDB as SessionDB


@pytest.mark.asyncio
async def test_session_search_covers_the_whole_lineage_only(tmp_path):
    db = SessionDB(tmp_path / "state.db")
    db.create_session("root", "webui")
    old = db.append_message("root", role="assistant", content="古い回答: 設定ファイルの場所")
    db.end_session("root", "compression")
    db.create_session("tip", "webui", parent_session_id="root")
    new = db.append_message("tip", role="user", content="設定ファイルをもう一度")
    db.append_message("tip", role="tool", content="設定ファイル tool output")
    db.create_session("other", "webui")
    db.append_message("other", role="user", content="別チャットの設定ファイル")

    async def endpoint(request):
        return await handle_search_sessions(request, check_auth=lambda _: None, ensure_session_db=lambda: db)

    app = web.Application()
    app.router.add_get("/api/sessions/search", endpoint)
    try:
        async with TestClient(TestServer(app)) as client:
            response = await client.get("/api/sessions/search", params={"q": "設定ファイル", "session_id": "tip"})
            assert response.status == 200
            results = (await response.json())["results"]
        assert [(r["id"], r["session_id"]) for r in results] == [(new, "tip"), (old, "root")]
    finally:
        db.close()
