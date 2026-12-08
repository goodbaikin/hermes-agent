"""Session chat binds credentials through agent creation and provider worker threads."""
import asyncio
import contextvars
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from agent.secret_scope import current_secret_scope, get_secret
from api_server.handlers import session_chat
from api_server.handlers.sessions import _normalize_session_record
from hermes_constants import get_hermes_home
from api_server.session_store import ApiSessionDB as SessionDB


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_chat_uses_session_profile_credentials(stream, tmp_path, monkeypatch):
    # This tests request routing, not installation bootstrap outside the isolated home.
    monkeypatch.setattr("pm.environments.activate_dependencies", lambda root: None)
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "launch-token")
    work = home / "profiles" / "work"
    work.mkdir(parents=True)
    (work / ".env").write_text("CLAUDE_CODE_OAUTH_TOKEN=work-token\n")
    (work / "config.yaml").write_text("{}\n")
    monkeypatch.setattr("agent.title_generator.auto_title_session", lambda **kw: None)
    db = SessionDB(tmp_path / "state.db")
    db.ensure_session("scoped", source="web", profile_name="work")
    seen = []

    def check_scope():
        assert get_hermes_home() == work
        assert current_secret_scope() is not None
        assert get_secret("CLAUDE_CODE_OAUTH_TOKEN") == "work-token"
        seen.append(True)

    def create_agent(**kwargs):
        check_scope()

        def run(*args, **kw):
            # The provider request worker inherits the turn's complete scope.
            with ThreadPoolExecutor(max_workers=1) as executor:
                executor.submit(contextvars.copy_context().run, check_scope).result(timeout=10)
            return {"completed": True, "final_response": "ok", "messages": []}

        return SimpleNamespace(run_conversation=run, session_id="scoped")

    async def endpoint(request):
        options = dict(check_auth=lambda _: None, get_session_db=lambda: db,
                       normalize_session_record=_normalize_session_record,
                       build_user_content=lambda message, attachments: (message, message),
                       create_agent=create_agent)
        if stream:
            return await session_chat.handle_session_chat_stream(
                request, **options, cors_headers_for_origin=lambda _: {})
        return await session_chat.handle_session_chat(request, **options)

    app = web.Application()
    app.router.add_post("/api/sessions/{session_id}/chat", endpoint)
    try:
        async with TestClient(TestServer(app)) as client:
            response = await client.post("/api/sessions/scoped/chat", json={"message": "test"})
            assert response.status == 200
            text = await asyncio.wait_for(response.text(), 10)
            if stream:
                assert "event: run.completed" in text
            else:
                assert '"final_response": "ok"' in text
        assert len(seen) == 2
        assert get_hermes_home() == home
        assert current_secret_scope() is None
    finally:
        db.close()
