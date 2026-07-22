"""API Server session inspector regression tests."""

import json
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from api_server.handlers.inspector import (
    build_session_inspector,
    handle_get_session_inspector,
)


SESSION = {
    "id": "sess-inspect",
    "title": "Inspector test",
    "source": "api_server",
    "profile": "csharp-eng",
    "model": "gpt-5.6-sol",
    "model_config": {
        "model": "gpt-5.6-sol",
        "provider": "openai-codex",
        "api_mode": "codex_responses",
        "base_url": "https://user:super-secret@example.test/backend-api/codex?token=hidden",
        "reasoning_config": {"enabled": True, "effort": "high"},
        "service_tier": "priority",
    },
    "input_tokens": 1200,
    "output_tokens": 300,
    "cache_read_tokens": 800,
    "cache_write_tokens": 50,
    "reasoning_tokens": 75,
    "api_call_count": 4,
    "tool_call_count": 1,
    "current_prompt_tokens": 42000,
    "estimated_cost_usd": 0.25,
    "started_at": 100.0,
    "last_active": 103.0,
}

MESSAGES = [
    {"id": 1, "role": "user", "content": "inspect this", "timestamp": 100.0},
    {
        "id": 2,
        "role": "assistant",
        "content": "",
        "timestamp": 101.0,
        "tool_calls": [{
            "id": "call-1",
            "type": "function",
            "function": {"name": "terminal", "arguments": '{"password":"tool-secret"}'},
        }],
    },
    {
        "id": 3,
        "role": "tool",
        "tool_call_id": "call-1",
        "tool_name": "terminal",
        "content": "completed with private-result-secret",
        "timestamp": 102.25,
    },
    {"id": 4, "role": "assistant", "content": "done", "timestamp": 103.0},
]


def _agent():
    return SimpleNamespace(
        model="gpt-5.6-sol",
        provider="openai-codex",
        api_mode="codex_responses",
        base_url="https://user:super-secret@example.test/backend-api/codex?token=hidden",
        reasoning_config={"enabled": True, "effort": "high"},
        profile="csharp-eng",
        _workspace="dev",
        session_input_tokens=1200,
        session_output_tokens=300,
        session_cache_read_tokens=800,
        session_cache_write_tokens=50,
        session_reasoning_tokens=75,
        session_api_calls=4,
        context_compressor=SimpleNamespace(context_length=372000, last_prompt_tokens=42000),
    )


def test_inspector_reports_runtime_usage_without_private_tool_payloads(monkeypatch):
    monkeypatch.setattr(
        "api_server.handlers.inspector._execution_context",
        lambda *_: {
            "profile": "csharp-eng",
            "workspace": "dev",
            "workspace_mode": "replace",
            "node_id": "dev-win01",
            "node_connected": True,
            "node_platform": "win32",
            "remote_routing": True,
            "workdir": "C:/workspace",
            "description": "Windows dev",
        },
    )

    payload = build_session_inspector(
        SESSION,
        MESSAGES,
        agent=_agent(),
        context_breakdown={
            "available": True,
            "categories": [{"id": "conversation", "label": "Conversation", "tokens": 1000}],
            "context_used": 42000,
            "context_max": 372000,
            "context_percent": 11,
        },
        lineage_ids=["sess-root", "sess-inspect"],
    )

    assert payload["runtime"]["model"] == "gpt-5.6-sol"
    assert payload["runtime"]["reasoning"]["effort"] == "high"
    assert payload["runtime"]["endpoint"] == "https://example.test/backend-api/codex"
    assert payload["execution"]["node_id"] == "dev-win01"
    assert payload["usage"]["context_used"] == 42000
    assert payload["usage"]["context_max"] == 372000
    assert payload["latest_turn"]["tool_calls"] == [{
        "call_id": "call-1",
        "name": "terminal",
        "status": "complete",
        "started_at": 101.0,
        "completed_at": 102.25,
        "recorded_span_ms": 1250,
    }]
    assert payload["compression"]["continuations"] == 1

    serialized = json.dumps(payload)
    assert "super-secret" not in serialized
    assert "tool-secret" not in serialized
    assert "private-result-secret" not in serialized


class _FakeDB:
    def resolve_session_id(self, session_id):
        return session_id

    def get_session(self, session_id):
        return dict(SESSION) if session_id == SESSION["id"] else None

    def get_messages(self, session_id, order="asc"):
        assert session_id == SESSION["id"]
        assert order == "asc"
        return list(MESSAGES)

    def get_messages_as_conversation(self, session_id, include_ancestors=False):
        assert include_ancestors is False
        return list(MESSAGES)

    def _session_lineage_root_to_tip(self, session_id):
        return [session_id]


@pytest.mark.asyncio
async def test_session_inspector_endpoint_uses_live_agent(monkeypatch):
    monkeypatch.setattr(
        "api_server.handlers.inspector._execution_context",
        lambda *_: {
            "profile": "csharp-eng",
            "workspace": "dev",
            "workspace_mode": "replace",
            "node_id": "dev-win01",
            "node_connected": True,
            "node_platform": "win32",
            "remote_routing": True,
            "workdir": "C:/workspace",
            "description": "Windows dev",
        },
    )
    monkeypatch.setattr(
        "agent.context_breakdown.compute_session_context_breakdown",
        lambda *_: {
            "categories": [{"id": "skills", "label": "Skills", "tokens": 200}],
            "context_used": 42000,
            "context_max": 372000,
            "context_percent": 11,
            "estimated_total": 41000,
            "model": "gpt-5.6-sol",
        },
    )

    db = _FakeDB()
    app = web.Application()

    async def endpoint(request):
        return await handle_get_session_inspector(
            request,
            check_auth=lambda _: None,
            ensure_session_db=lambda: db,
            get_agent=lambda _: _agent(),
            is_session_running=lambda _: True,
        )

    app.router.add_get("/api/sessions/{session_id}/inspector", endpoint)
    async with TestClient(TestServer(app)) as client:
        response = await client.get(f"/api/sessions/{SESSION['id']}/inspector")
        assert response.status == 200
        payload = await response.json()

    assert payload["session"]["is_running"] is True
    assert payload["context"]["available"] is True
    assert payload["context"]["categories"][0]["id"] == "skills"
    assert payload["latest_turn"]["tool_calls"][0]["status"] == "complete"


@pytest.mark.asyncio
async def test_session_inspector_endpoint_returns_404_without_creating_session():
    db = _FakeDB()
    app = web.Application()

    async def endpoint(request):
        return await handle_get_session_inspector(
            request,
            check_auth=lambda _: None,
            ensure_session_db=lambda: db,
        )

    app.router.add_get("/api/sessions/{session_id}/inspector", endpoint)
    async with TestClient(TestServer(app)) as client:
        response = await client.get("/api/sessions/missing/inspector")
        assert response.status == 404
