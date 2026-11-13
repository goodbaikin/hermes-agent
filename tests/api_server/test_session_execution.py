"""Detached session executions use real upstream sockets, the goal loop and DB."""
import asyncio
import json
import threading

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from api_server.handlers import session_execution as execution
from hermes_cli import goals
from tests.api_server.test_session_goal_stream import runtime, read_event


def routes(server, app):
    app.router.add_get("/api/sessions/{session_id}/run", server._handle_session_execution)
    app.router.add_get("/api/sessions/{session_id}/run/events", server._handle_session_execution)
    app.router.add_post("/api/sessions/{session_id}/run/stop", server._handle_session_execution)


@pytest.mark.asyncio
async def test_request_correlation_and_old_stop_do_not_target_new_run(runtime):
    server, _, app, state, calls, agents = runtime
    routes(server, app)
    async with TestClient(TestServer(app)) as client:
        bad = await client.post("/api/sessions/root/chat/stream", json={"message": "bad", "background": True, "request_id": " bad "})
        assert bad.status == 400 and not calls
        first = await client.post("/api/sessions/root/chat/stream", json={"message": "first", "background": True, "request_id": "request-one"})
        await first.text()
        old = (await (await client.get("/api/sessions/root/run", params={"request_id": "request-one"})).json())["run_id"]
        state.entered.clear(); state.hold = threading.Event()
        second = await client.post("/api/sessions/root/chat/stream", json={"message": "second", "background": True, "request_id": "request-two"})
        await read_event(second, "run.started")
        assert await asyncio.to_thread(state.entered.wait, 10)
        assert (await client.get("/api/sessions/root/run", params={"request_id": "not-started"})).status == 404
        stopped_old = await client.post("/api/sessions/root/run/stop", params={"run_id": old})
        assert (await stopped_old.json())["status"] == "completed"
        assert server._is_session_running("root") and not agents[-1]._interrupt_requested
        state.hold.set()
        await second.text()


def frames(text):
    result = []
    for frame in text.split("\n\n"):
        lines = frame.splitlines()
        if lines and lines[0].startswith("id: "):
            result.append((int(lines[0][4:]), lines[1][7:], json.loads(lines[2][6:])))
    return result


@pytest.mark.asyncio
@pytest.mark.parametrize("rotate", [False, True])
async def test_disconnect_no_viewers_completion_and_replay_race(runtime, monkeypatch, rotate):
    server, _db, app, state, calls, created = runtime
    routes(server, app)
    closed, original = asyncio.Event(), execution.SessionExecution.subscribe
    async def watch(self, *args, **kwargs):
        try:
            return await original(self, *args, **kwargs)
        finally:
            closed.set()
    monkeypatch.setattr(execution.SessionExecution, "subscribe", watch)
    monkeypatch.setattr(execution, "KEEPALIVE_SECONDS", 0.01)
    state.hold, state.rotate = threading.Event(), rotate
    goals.GoalManager("root").set("finish detached work")
    monkeypatch.setattr(goals, "judge_goal", lambda *a, **kw:
                        ("continue" if len(calls) == 1 else "done", "evidence", False, None, False))
    async with TestClient(TestServer(app)) as client:
        response = await client.post("/api/sessions/root/chat/stream", json={"message": "go", "background": True})
        started = await read_event(response, "run.started")
        assert await asyncio.to_thread(state.entered.wait, 10)
        run = server._session_executions[started["run_id"]]
        while (line := await asyncio.wait_for(response.content.readline(), 10)) != b": keepalive\n":
            assert line
        assert await response.content.readline() == b"\n"
        assert run.last_event_id == 3  # Comments are unnumbered.
        response.close()  # Close the real upstream TCP subscriber, not an in-process iterator.
        await asyncio.wait_for(closed.wait(), 10)  # Server has observed the socket failure.
        run = server._session_executions[started["run_id"]]
        assert not run.task.done()
        duplicate = await client.post("/api/sessions/root/chat/stream", json={"message": "again", "background": True})
        assert duplicate.status == 409 and not created[0]._interrupt_requested
        assert goals.load_goal("root").status == "active"
        assert server._is_session_running("root")
        state.hold.set()
        await asyncio.wait_for(asyncio.shield(run.task), 10)  # Completion with zero viewers.
        assert len(calls) == 2 and len(created) == 1
        assert not server._active_session_tasks and not server._active_session_agents
        for session_id in ("root", "child") if rotate else ("root",):
            status = await client.get(f"/api/sessions/{session_id}/run")
            assert (await status.json())["status"] == "completed"
            replay = await client.get(f"/api/sessions/{session_id}/run/events", params={"run_id": run.run_id, "after": 0})
            events = frames(await replay.text())
            assert [i for i, _, _ in events] == list(range(1, run.last_event_id + 1))
            assert all(p["run_id"] == run.run_id for _, _, p in events)
            assert events[-1][1] == "done"
        assert goals.load_goal("child" if rotate else "root").status == "done"
        # Reattach across the replay/tail boundary to the next API-owned run.
        state.entered.clear(); state.hold.clear()
        response = await client.post("/api/sessions/root/chat/stream", json={"message": "next", "background": True})
        started = await read_event(response, "run.started")
        assert await asyncio.to_thread(state.entered.wait, 10)
        response.close()
        run = server._session_executions[started["run_id"]]
        cursor = run.last_event_id
        a, b = await asyncio.gather(*[client.get("/api/sessions/root/run/events", params={"run_id": run.run_id, "after": cursor}) for _ in range(2)])
        state.hold.set()
        left, right = await asyncio.gather(a.text(), b.text())
        assert frames(left) == frames(right)
        assert [i for i, _, _ in frames(left)] == list(range(cursor + 1, run.last_event_id + 1))


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["tool", "judge", "wait"])
async def test_explicit_stop_detached_in_every_phase(runtime, monkeypatch, phase):
    server, _db, app, state, calls, _created = runtime
    routes(server, app)
    goals.GoalManager("root").set("work")
    entered, release = threading.Event(), threading.Event()
    if phase == "tool":
        state.hold = release
        factory = server._create_agent
        def with_tool(**kwargs):
            agent = factory(**kwargs)
            original = agent.run_conversation
            def run(*args, **kw):
                kwargs["tool_start_callback"]("call-1", "terminal", {"command": "test"})
                kwargs["tool_progress_callback"]("tool.progress", "node_computer_use", "Waiting for main",
                                                  {"node_id": "main"}, phase="waiting_for_node")
                return original(*args, **kw)
            agent.run_conversation = run
            return agent
        server._create_agent = with_tool
    def judge(*a, **kw):
        entered.set()
        if phase == "judge":
            assert release.wait(10)
        return ("wait", "waiting", False, {"seconds": 600}, False) if phase == "wait" else ("continue", "more", False, None, False)
    monkeypatch.setattr(goals, "judge_goal", judge)
    try:
        async with TestClient(TestServer(app)) as client:
            response = await client.post("/api/sessions/root/chat/stream", json={"message": "go", "background": True})
            if phase == "wait":
                await read_event(response, "session.control.updated")
            else:
                assert await asyncio.to_thread((state.entered if phase == "tool" else entered).wait, 10)
            if phase == "tool":
                await read_event(response, "tool.progress")
                status = await client.get("/api/sessions/root/run")
                assert (await status.json())["status"] == "waiting_for_node"
            response.close()
            stopped = await client.post("/api/sessions/root/run/stop")
            assert stopped.status == 200
            release.set()
            run = next(iter(server._session_executions.values()))
            await asyncio.wait_for(asyncio.shield(run.task), 10)
            assert run.status == "stopped" and len(calls) == 1
            assert goals.load_goal("root").status == "paused"
            assert not server._active_session_tasks and not server._active_session_agents
    finally:
        release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [False, True])
async def test_auth_scope_invalid_payload_and_expired_replay(runtime, monkeypatch, failed):
    server, db, app, state, _calls, _created = runtime
    state.result["exception"] = failed
    routes(server, app)
    monkeypatch.setattr(execution, "MAX_EVENTS", 3)
    async with TestClient(TestServer(app)) as client:
        for body in ([], {"background": True}, {"message": "go", "background": "true"}):
            bad = await client.post("/api/sessions/missing/chat/stream", json=body)
            assert bad.status == 400 and not server._session_executions
            assert db.get_session("missing") is None
        assert (await client.get("/api/sessions/root/run")).status == 404
        response = await client.post("/api/sessions/root/chat/stream", json={"message": "go", "background": True})
        await response.text()
        run = next(iter(server._session_executions.values()))
        await asyncio.wait_for(asyncio.shield(run.task), 10)
        assert run.status == ("failed" if failed else "completed")
        assert not server._active_session_tasks and not server._active_session_agents
        url = "/api/sessions/root/run/events"
        expired = await client.get(url, params={"run_id": run.run_id, "after": 0})
        assert expired.status == 409
        assert await expired.json() == {"error": "replay_expired", "earliest_event_id": run.earliest_event_id}
        replay = await client.get(url, params={"run_id": run.run_id, "after": run.earliest_event_id - 1})
        assert len(frames(await replay.text())) == 3
        for after in ("bad", "-1", str(run.last_event_id + 1)):
            assert (await client.get(url, params={"run_id": run.run_id, "after": after})).status == 400
        db.ensure_session("other", source="web")
        assert (await client.get("/api/sessions/other/run/events", params={"run_id": run.run_id})).status == 404
        db._write_sql("UPDATE sessions SET profile = ? WHERE id = ?", ("different", "root"))
        assert (await client.get("/api/sessions/root/run")).status == 404
        server._check_auth = lambda req: web.json_response({"error": "unauthorized"}, status=401)
        server._get_session_db = lambda: pytest.fail("DB read before authorization")
        server._stop_active_session = lambda *a, **kw: pytest.fail("mutation before authorization")
        for method, path in (("get", "/run"), ("get", "/run/events"), ("post", "/run/stop")):
            assert (await getattr(client, method)("/api/sessions/root" + path)).status == 401


@pytest.mark.asyncio
async def test_terminal_retention_is_bounded(runtime, monkeypatch):
    server, _db, app, _state, _calls, _created = runtime
    routes(server, app)
    monkeypatch.setattr(execution, "MAX_TERMINAL_RUNS", 1)
    async with TestClient(TestServer(app)) as client:
        for _ in range(2):
            response = await client.post("/api/sessions/root/chat/stream", json={"message": "go", "background": True})
            await response.text()
        assert len(server._session_executions) == 1
        monkeypatch.setattr(execution, "TERMINAL_TTL", 0)
        response = await client.post("/api/sessions/root/chat/stream", json={"message": "go", "background": True})
        await response.text()
        assert not server._session_executions
