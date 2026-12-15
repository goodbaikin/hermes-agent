"""Exercise standalone session SSE goal continuation without a live model."""
import asyncio
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from api_server.handlers import session_chat
from api_server.handlers.session_goal_runner import stop_session_goal_run
from api_server.server import StandaloneAPIServer
from gateway.config import PlatformConfig
from hermes_cli.goals import manager as goals
from hermes_constants import get_hermes_home
from api_server.session_store import ApiSessionDB as acquire


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    # Message dedupe imports agent bootstrap; this test already has its runtime.
    monkeypatch.setattr("pm.environments.activate_dependencies", lambda root: None)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    # GoalManager's cache accepts only registry-owned, live DB handles.
    db = acquire(tmp_path / "state.db")
    db.ensure_session("root", source="web")
    monkeypatch.setitem(goals._DB_CACHE, str(get_hermes_home()), db.persistence)
    monkeypatch.setattr("agent.title_generator.auto_title_session", lambda **kw: None)
    server = StandaloneAPIServer(PlatformConfig(enabled=True, extra={}))
    server._session_db = db
    server._check_auth = lambda request: None
    calls, created = [], []
    state = SimpleNamespace(rotate=False, result={}, hold=None, entered=threading.Event())

    def factory(**kwargs):
        agent = SimpleNamespace(session_id=kwargs["session_id"], _interrupt_requested=False)

        def interrupt(reason):
            agent._interrupt_requested = True
            if state.hold:
                state.hold.set()

        def run(content, conversation_history, **kw):
            state.entered.set()
            if state.hold:
                assert state.hold.wait(10)
            calls.append((agent.session_id, content, conversation_history, kw))
            if state.rotate and len(calls) == 1:
                db.create_session("child", source="web", parent_session_id="root")
                db.end_session("root", end_reason="compression")
                goals.migrate_goal_to_session("root", "child")
                agent.session_id = "child"
            db.append_message(agent.session_id, "user", kw["persist_user_message"])
            final = state.result.get("final_response", "progress")
            db.append_message(agent.session_id, "assistant", final)
            kwargs["stream_delta_callback"](final)
            if state.result.get("exception"):
                raise RuntimeError("model failed")
            return {"completed": True, "final_response": "progress", "messages": [],
                    "interrupted": agent._interrupt_requested, **state.result}

        agent.run_conversation = run
        agent.interrupt = interrupt
        created.append(agent)
        return agent

    server._create_agent = factory
    app = web.Application()
    app.router.add_post("/api/sessions/{session_id}/chat/stream", server._handle_session_chat_stream)
    app.router.add_put("/api/sessions/{session_id}/goal", server._handle_put_session_goal)
    app.router.add_post("/api/sessions/{session_id}/goal/action", server._handle_session_goal_action)
    yield server, db, app, state, calls, created
    server._response_store.close()
    db.close()


def events(text):
    return [(frame.split("\n", 1)[0][7:], json.loads(frame.split("\ndata: ", 1)[1]))
            for frame in text.split("\n\n") if frame.startswith("event: ")]


async def read_event(response, name):
    while True:
        line = await asyncio.wait_for(response.content.readline(), 10)
        assert line
        if line == f"event: {name}\n".encode():
            data = await response.content.readline()
            return json.loads(data[6:])


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario,turns,status", [
    ("done", 2, "done"), ("budget", 2, "paused"), ("blocked", 1, "paused"),
    ("wait", 2, "done"), ("failed", 1, "paused"), ("partial", 1, "paused"),
    ("interrupted", 1, "paused"), ("normal", 1, None), ("rotation", 2, "done"),
    ("exception", 1, "paused"), ("wait-budget", 1, "paused"),
])
async def test_goal_loop_contracts_and_terminal_lifecycle(runtime, monkeypatch, scenario, turns, status):
    server, _db, app, state, calls, created = runtime
    judged = []

    def judge(goal, response, **kwargs):
        judged.append(kwargs)
        verdict = "continue" if len(judged) == 1 else "done"
        if scenario == "budget":
            verdict = "continue"
        if scenario == "blocked":
            verdict = "blocked"
        if scenario in {"wait", "wait-budget"} and len(judged) == 1:
            return "wait", "backoff", False, {"seconds": 1}, False
        return verdict, "test evidence", False, None, False

    monkeypatch.setattr(goals, "judge_goal", judge)
    state.rotate = scenario == "rotation"
    if scenario in {"failed", "partial", "interrupted", "exception"}:
        state.result[scenario] = True
    async with TestClient(TestServer(app)) as client:
        if scenario != "normal":
            response = await client.put("/api/sessions/root/goal", json={
                "title": "Deliver work", "contract": {"verification": "Concrete test evidence"}})
            assert response.status == 200
            manager = goals.GoalManager("root")
            assert manager.state is not None
            manager.state.max_turns = 1 if scenario == "wait-budget" else 2
            manager._save()
            # Resume uses the existing control API; execution begins on the first SSE.
            manager.pause()
            response = await client.post("/api/sessions/root/goal/action", json={"action": "resume"})
            assert (await response.json())["goal"]["status"] == "active"
        response = await client.post("/api/sessions/root/chat/stream", json={"message": "first step"})
        assert response.status == 200
        frames = events(await asyncio.wait_for(response.text(), 10))
        assert len(calls) == turns and len(created) == 1
        assert sum(e == "run.started" for e, _ in frames) == 1
        assert sum(e in {"run.completed", "run.failed"} for e, _ in frames) == 1
        assert frames[-1][0] == "done"
        assert sum(e == "assistant.completed" for e, _ in frames) == turns
        assert len({p["message_id"] for e, p in frames if e == "assistant.completed"}) == turns
        assert not server._active_session_tasks and not server._active_session_agents
        live_id = "child" if state.rotate else "root"
        goal = goals.load_goal(live_id)
        assert (goal.status if goal else None) == status
        if scenario in {"failed", "partial", "interrupted", "normal", "exception"}:
            assert not judged
        else:
            assert goal.turns_used == turns
            assert all(j["contract"].verification == "Concrete test evidence" for j in judged)
        if turns == 2:
            assert "Concrete test evidence" in calls[1][1]
            assert calls[1][3]["persist_user_message"] == calls[1][1]
            assert calls[1][2][-1]["role"] == "assistant"
        if state.rotate:
            assert calls[1][0] == "child" and calls[1][3]["task_id"] == "child"
            assert goals.load_goal("root").status == "cleared"
            assert any(e == "session.created" and p.get("parent_session_id") == "root" for e, p in frames)


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["turn", "judge", "wait"])
async def test_duplicate_guard_and_interrupt_in_every_phase(runtime, monkeypatch, phase):
    server, _db, app, state, calls, _created = runtime
    manager = goals.GoalManager("root")
    manager.set("bounded work")
    entered = threading.Event()
    release = threading.Event()
    if phase == "turn":
        state.hold = release

    def judge(*args, **kwargs):
        entered.set()
        if phase == "judge":
            assert release.wait(10)
        if phase == "wait":
            return "wait", "waiting", False, {"seconds": 600}, False
        return "continue", "work remains", False, None, False

    monkeypatch.setattr(goals, "judge_goal", judge)
    try:
        async with TestClient(TestServer(app)) as client:
            response = await client.post("/api/sessions/root/chat/stream", json={"message": "go"})
            if phase == "wait":
                await read_event(response, "session.control.updated")
            else:
                event = state.entered if phase == "turn" else entered
                assert await asyncio.to_thread(event.wait, 10)
            duplicate = await client.post("/api/sessions/root/chat/stream", json={"message": "duplicate"})
            assert duplicate.status == 409
            assert server._is_session_running("root")
            await server._stop_active_session("root", reason="user interrupt", wait_timeout=0.01)
            release.set()
            frames = events(await asyncio.wait_for(response.text(), 10))
            assert frames[-1][0] == "done"
            assert len(calls) == 1
            assert goals.load_goal("root").status == "paused"
            assert not server._is_session_running("root")
            # A manually submitted turn is still supported after pause.
            following = await client.post("/api/sessions/root/chat/stream", json={"message": "manual continue"})
            assert following.status == 200
            assert "event: done" in await asyncio.wait_for(following.text(), 10)
            assert len(calls) == 2
    finally:
        release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["pause", "clear"])
@pytest.mark.parametrize("phase", ["turn", "judge", "wait"])
async def test_goal_controls_during_running_turn_judge_and_wait(runtime, monkeypatch, action, phase):
    _, _, app, state, calls, created = runtime
    goals.GoalManager("root").set("bounded controlled work")
    entered, release = threading.Event(), threading.Event()
    if phase == "turn":
        state.hold = release
    def judge(*args, **kwargs):
        entered.set()
        if phase == "judge":
            assert release.wait(10)
        return ("wait", "waiting", False, {"seconds": 600}, False) if phase == "wait" else (
            "continue", "more work", False, None, False)
    monkeypatch.setattr(goals, "judge_goal", judge)
    try:
        async with TestClient(TestServer(app)) as client:
            response = await client.post("/api/sessions/root/chat/stream", json={"message": "go", "background": True})
            if phase == "wait":
                await read_event(response, "session.control.updated")
            else:
                assert await asyncio.to_thread((state.entered if phase == "turn" else entered).wait, 10)
            control = await client.post("/api/sessions/root/goal/action", json={"action": action})
            assert control.status == 200
            assert not created[0]._interrupt_requested  # Pause/Clear do not kill the current turn.
            release.set()
            assert "event: done" in await asyncio.wait_for(response.text(), 10)
            assert len(calls) == 1
            goal = goals.load_goal("root")
            assert goal.status == ("cleared" if action == "clear" else "paused")
    finally:
        release.set()


@pytest.mark.asyncio
async def test_upstream_disconnect_pauses_and_keeps_lease_until_worker_exits(runtime, monkeypatch):
    server, _db, app, state, calls, created = runtime
    goals.GoalManager("root").set("work")
    state.hold = threading.Event()
    monkeypatch.setattr(session_chat, "CHAT_COMPLETIONS_SSE_KEEPALIVE_SECONDS", 0.01)
    monkeypatch.setattr(goals, "judge_goal", lambda *a, **kw: pytest.fail("interrupted turn judged"))
    async with TestClient(TestServer(app)) as client:
        response = await client.post("/api/sessions/root/chat/stream", json={"message": "go"})
        assert await asyncio.to_thread(state.entered.wait, 10)
        response.close()
        async with asyncio.timeout(10):
            while server._is_session_running("root"):
                await asyncio.sleep(0.01)
        assert goals.load_goal("root").status == "paused"
        assert len(calls) == 1 and created[0]._interrupt_requested


def test_lease_covers_child_created_before_turn_returns(runtime):
    from api_server.handlers.session_goal_runner import claim_session_run

    _, db, _, _, _, _ = runtime
    run = claim_session_run(db, "root")
    try:
        db.create_session("child", source="web", parent_session_id="root")
        assert claim_session_run(db, "child") is None
        assert stop_session_goal_run(db, "child")
        assert run.stop.is_set()
        run.rotate("child")
        assert claim_session_run(db, "root") is None
    finally:
        run.release()
    following = claim_session_run(db, "child")
    assert following is not None
    following.release()


@pytest.mark.asyncio
async def test_image_delivery_spans_goal_turns_and_reload(runtime, monkeypatch, tmp_path):
    from PIL import Image

    server, db, app, state, calls, _ = runtime
    path = tmp_path / "capture.png"
    Image.new("RGB", (2, 2), "blue").save(path)
    db.append_message("root", "tool", json.dumps({"screenshot_path": str(path)}), tool_name="computer_use")
    state.result["final_response"] = f"Result\nMEDIA:{path}"
    goals.GoalManager("root").set("Show both captures")
    monkeypatch.setattr(goals, "judge_goal", lambda *a, **kw:
                        ("continue" if len(calls) == 1 else "done", "evidence", False, None, False))
    app.router.add_get("/api/sessions/{session_id}/messages", server._handle_get_session_messages)
    async with TestClient(TestServer(app)) as client:
        response = await client.post("/api/sessions/root/chat/stream", json={"message": "start"})
        assert response.status == 200
        completed = [p for event, p in events(await response.text()) if event == "assistant.completed"]
        assert len(completed) == 2
        assert all("![image](data:image/png;base64," in p["content"] for p in completed)
        response = await client.get("/api/sessions/root/messages")
        rows = (await response.json())["items"]
        assert all("data:image/png;base64," in m["content"] for m in rows if m["role"] == "assistant")
    assert all("MEDIA:" in m["content"] and "base64," not in m["content"]
               for m in db.get_messages("root") if m["role"] == "assistant")
