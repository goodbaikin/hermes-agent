"""Compression-continuation routing tests for API session chat."""

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from api_server.handlers.session_chat import handle_session_chat


class _LineageDB:
    def __init__(self):
        self.history_requests = []
        self.ensure_requests = []

    def resolve_session_id(self, session_id):
        return session_id

    def get_compression_tip(self, session_id):
        return "tip-session" if session_id == "root-session" else session_id

    def get_session(self, session_id):
        if session_id == "tip-session":
            return {
                "id": "tip-session",
                "title": "continued",
                "profile": "webui-lite-eng",
                "model": "test-model",
            }
        if session_id == "root-session":
            return {
                "id": "root-session",
                "title": "old root",
                "profile": "default",
                "model": "old-model",
            }
        return None

    def ensure_session(self, session_id, source):
        self.ensure_requests.append((session_id, source))

    def get_messages_as_conversation(self, session_id, include_ancestors=False):
        self.history_requests.append((session_id, include_ancestors))
        return [{"role": "user", "content": "tip history"}]


@pytest.mark.asyncio
async def test_chat_to_compressed_root_runs_on_current_tip():
    db = _LineageDB()
    created = []

    class _Agent:
        session_id = "tip-session"
        session_prompt_tokens = 10
        session_completion_tokens = 2
        session_total_tokens = 12
        _session_db = None

        def run_conversation(self, user_content, conversation_history, persist_user_message):
            assert user_content == "next turn"
            assert persist_user_message == "next turn"
            assert conversation_history == [{"role": "user", "content": "tip history"}]
            return {
                "final_response": "ok",
                "completed": True,
                "messages": [],
            }

    def create_agent(**kwargs):
        created.append(kwargs)
        return _Agent()

    async def endpoint(request):
        return await handle_session_chat(
            request,
            check_auth=lambda _: None,
            get_session_db=lambda: db,
            normalize_session_record=lambda item: item,
            build_user_content=lambda message, attachments: (message, message),
            create_agent=create_agent,
        )

    app = web.Application()
    app.router.add_post("/api/sessions/{session_id}/chat", endpoint)
    async with TestClient(TestServer(app)) as client:
        response = await client.post(
            "/api/sessions/root-session/chat",
            json={"message": "next turn"},
        )
        assert response.status == 200
        payload = await response.json()

    assert db.ensure_requests == []
    assert db.history_requests == [("tip-session", False)]
    assert created == [{
        "ephemeral_system_prompt": None,
        "session_id": "tip-session",
        "profile": "webui-lite-eng",
    }]
    assert payload["session_id"] == "tip-session"
    assert payload["continued_from"] == "root-session"
    assert payload["completed"] is True
