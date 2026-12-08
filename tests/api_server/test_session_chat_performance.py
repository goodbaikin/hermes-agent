"""Session chat must not spend executor workers on SSE delivery or loop-blocking replay."""
import asyncio
import json
import threading
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from api_server.handlers import session_chat
from api_server.session_store import ApiSessionDB as SessionDB


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["chat", "stream", "failure"])
async def test_replay_and_stream_delivery_use_one_worker(mode, tmp_path, monkeypatch):
    db = SessionDB(tmp_path / "state.db")
    db.ensure_session("perf", source="web")
    db.append_message("perf", "user", "previous")
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    executor_calls = []
    original_executor = loop.run_in_executor
    original_history = db.get_messages_as_conversation
    expected_history = original_history("perf", include_ancestors=False)
    history_threads = []
    histories = []

    def executor(*args):
        executor_calls.append(args)
        return original_executor(*args)

    def history(*args, **kwargs):
        history_threads.append(threading.get_ident())
        assert kwargs == {"include_ancestors": False}
        return original_history(*args, **kwargs)

    monkeypatch.setattr(loop, "run_in_executor", executor)
    monkeypatch.setattr(db, "get_messages_as_conversation", history)
    # Exercise the real title persistence contract, not a **kwargs stub that
    # hides obsolete arguments forwarded by the HTTP handler.
    monkeypatch.setattr("agent.title_generator.generate_title", lambda *a, **kw: "Generated session title")

    def create_agent(**kwargs):
        def run(content, conversation_history, **kw):
            timing = kw["persist_user_display_metadata"]["performance_turn"]
            assert timing["accepted_at"] <= timing["queued_at"] <= timing["worker_started_at"]
            histories.append(conversation_history)
            if mode != "chat":
                for index in range(64):
                    kwargs["stream_delta_callback"](str(index))
                kwargs["tool_complete_callback"]("call-1", "terminal", {}, "ok")
                if mode == "failure":
                    raise RuntimeError("test failure")
            return {"completed": True, "final_response": "ok", "messages": []}
        return SimpleNamespace(run_conversation=run, session_id="perf")

    async def endpoint(request):
        kwargs = dict(check_auth=lambda _: None, get_session_db=lambda: db,
                      normalize_session_record=lambda item: item,
                      build_user_content=lambda message, attachments: (message, message),
                      create_agent=create_agent)
        if mode == "chat":
            return await session_chat.handle_session_chat(request, **kwargs)
        return await session_chat.handle_session_chat_stream(
            request, **kwargs, cors_headers_for_origin=lambda _: {})

    app = web.Application()
    app.router.add_post("/api/sessions/{session_id}/chat", endpoint)
    try:
        async with TestClient(TestServer(app)) as client:
            response = await client.post("/api/sessions/perf/chat", json={"message": "next"})
            assert response.status == 200
            text = await asyncio.wait_for(response.text(), 10)
        assert history_threads and all(t != loop_thread for t in history_threads)
        assert histories == [expected_history]
        assert len(executor_calls) == 1
        if mode == "stream":
            assert db.get_session_title("perf") == "Generated session title"
            assert db.get_session_title_source("perf") == "llm"
        if mode == "chat":
            assert json.loads(text)["final_response"] == "ok"
        else:
            events = []
            for frame in text.split("\n\n"):
                if frame.startswith("event: "):
                    name, data = frame.split("\ndata: ", 1)
                    events.append((name[7:], json.loads(data)))
            assert [p["delta"] for e, p in events if e == "assistant.delta"] == [str(i) for i in range(64)]
            assert sum(e == "tool.completed" for e, _ in events) == 1
            assert events[-2][0] == ("run.failed" if mode == "failure" else "run.completed")
            assert events[-1][0] == "done"
    finally:
        db.close()


@pytest.mark.asyncio
async def test_idle_stream_keepalive_does_not_consume_worker(tmp_path, monkeypatch):
    db = SessionDB(tmp_path / "state.db")
    db.ensure_session("idle", source="web")
    release = threading.Event()
    monkeypatch.setattr(session_chat, "CHAT_COMPLETIONS_SSE_KEEPALIVE_SECONDS", 0.01)
    monkeypatch.setattr("agent.title_generator.auto_title_session", lambda **kw: None)

    def create_agent(**kwargs):
        def run(*args, **kw):
            assert release.wait(10)
            return {"completed": True, "final_response": "ok", "messages": []}
        return SimpleNamespace(run_conversation=run, session_id="idle")

    async def endpoint(request):
        return await session_chat.handle_session_chat_stream(
            request, check_auth=lambda _: None, get_session_db=lambda: db,
            normalize_session_record=lambda item: item,
            build_user_content=lambda message, attachments: (message, message),
            create_agent=create_agent, cors_headers_for_origin=lambda _: {})

    app = web.Application()
    app.router.add_post("/api/sessions/{session_id}/chat/stream", endpoint)
    try:
        async with TestClient(TestServer(app)) as client:
            response = await client.post("/api/sessions/idle/chat/stream", json={"message": "next"})
            while True:
                line = await asyncio.wait_for(response.content.readline(), 10)
                if line == b": keepalive\n":
                    break
            release.set()
            assert "event: done" in await asyncio.wait_for(response.text(), 10)
    finally:
        release.set()
        db.close()
