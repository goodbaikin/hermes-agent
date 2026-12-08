"""Exercise session SSE and read-only monitor with a real session DB and registry."""
import json
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from api_server.server import StandaloneAPIServer
from api_server.handlers.subagents import record_subagent_event
from api_server.session_store import ApiSessionDB as SessionDB
from agent.subagents.registry import _register_subagent, _unregister_subagent


@pytest.mark.asyncio
async def test_monitor_snapshot_is_owned_redacted_bounded_and_authenticated(tmp_path):
    db = SessionDB(tmp_path / "state.db")
    db.ensure_session("parent", source="web")
    db.ensure_session("other", source="web")
    adapter = StandaloneAPIServer()
    adapter._ensure_session_db = lambda: db
    adapter._check_auth = lambda r: None if r.headers.get("Authorization") == "Bearer test" else web.json_response({}, status=401)
    secret = "sk-" + "a" * 48
    _register_subagent({"subagent_id": "visible", "owner_agent_session_id": "parent", "goal": f"use {secret}",
                        "status": "running", "last_tool": "terminal", "tool_count": 2, "started_at": 1})
    _register_subagent({"subagent_id": "hidden", "owner_agent_session_id": "other", "goal": "private"})
    try:
        for i in range(105):
            record_subagent_event(adapter, "parent", "subagent.complete", subagent_id=f"done-{i}", status="completed",
                                  goal=f"use {secret}", summary="private-summary", output_tail="private-output", duration_seconds=9)
        assert len(adapter._subagent_snapshots["parent"]) == 100
        assert record_subagent_event(adapter, "parent", "subagent.text", subagent_id="text", preview="private") is None
        app = web.Application()
        app.router.add_get("/api/sessions/{session_id}/subagents", adapter._handle_get_session_subagents)
        async with TestClient(TestServer(app)) as client:
            assert (await client.get("/api/sessions/parent/subagents")).status == 401
            headers = {"Authorization": "Bearer test"}
            response = await client.get("/api/sessions/parent/subagents", headers=headers)
            assert response.status == 200 and response.headers["Cache-Control"] == "no-store"
            payload = await response.json()
            rows = {r["subagent_id"]: r for r in payload["subagents"]}
            assert "hidden" not in rows and "visible" in rows and "done-0" not in rows
            assert rows["visible"]["last_tool"] == "terminal"
            assert rows["done-104"]["elapsed_seconds"] == 9
            assert secret not in json.dumps(payload)
            assert "private-summary" not in json.dumps(payload) and "private-output" not in json.dumps(payload)
            assert (await client.get("/api/sessions/missing/subagents", headers=headers)).status == 404
        for i in range(105):
            record_subagent_event(adapter, f"parent-{i}", "subagent.start", subagent_id="one")
        assert len(adapter._subagent_snapshots) == 100
    finally:
        _unregister_subagent("visible")
        _unregister_subagent("hidden")
        db.close()


@pytest.mark.asyncio
async def test_session_stream_relays_metadata_and_snapshot_retains_completion(tmp_path, monkeypatch):
    db = SessionDB(tmp_path / "state.db")
    db.ensure_session("parent", source="web")
    db.set_session_title("parent", "Test")
    adapter = StandaloneAPIServer()
    adapter._get_session_db = adapter._ensure_session_db = lambda: db
    adapter._check_auth = lambda _: None
    adapter._normalize_session_record = lambda r: r
    adapter._build_user_content = lambda message, _: (message, message)
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda **_: None)
    secret = "sk-" + "b" * 48

    def create_agent(**kwargs):
        progress = kwargs["tool_progress_callback"]
        def run(*args, **kw):
            metadata = {"subagent_id": "child", "parent_id": "root", "goal": f"inspect {secret}", "child_session_id": "child-session"}
            progress("subagent.start", None, "private-preview", {"key": secret}, **metadata)
            progress("subagent.tool", "terminal", "private-preview", {"key": secret}, tool_count=2, **metadata)
            progress("subagent.text", None, "private-text", None, **metadata)
            progress("subagent.complete", None, "private-summary", None, status="completed", duration_seconds=12, **metadata)
            return {"messages": [], "final_response": "done", "completed": True}
        return SimpleNamespace(run_conversation=run, session_id="parent", session_input_tokens=0, session_output_tokens=0)

    adapter._create_agent = create_agent
    app = web.Application()
    app.router.add_post("/api/sessions/{session_id}/chat/stream", adapter._handle_session_chat_stream)
    app.router.add_get("/api/sessions/{session_id}/subagents", adapter._handle_get_session_subagents)
    try:
        async with TestClient(TestServer(app)) as client:
            response = await client.post("/api/sessions/parent/chat/stream", json={"message": "test"})
            assert response.status == 200
            stream = await response.text()
            events = []
            for frame in stream.split("\n\n"):
                if frame.startswith("event: subagent."):
                    name, data = frame.split("\n", 1)
                    events.append((name[7:], json.loads(data[6:])))
            assert [event for event, _ in events] == ["subagent.spawned", "subagent.progress", "subagent.completed"]
            assert events[1][1]["last_tool"] == "terminal" and events[1][1]["tool_count"] == 2
            assert events[2][1]["child_session_id"] == "child-session"
            assert secret not in json.dumps(events) and "private" not in json.dumps(events)
            payload = await (await client.get("/api/sessions/parent/subagents")).json()
            assert payload["subagents"][0]["status"] == "completed"
            assert payload["subagents"][0]["elapsed_seconds"] == 12
    finally:
        db.close()
