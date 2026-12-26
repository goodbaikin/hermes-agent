"""A delegated child opened as a chat: its own history, reachable while it runs, answerable when it is done."""
import json
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from agent.subagents import registry
from agent.subagents.worktree import WorktreeUnavailable
from api_server.handlers.session_child import adopt_child
from api_server.handlers.sessions import handle_get_session, handle_get_session_messages
from tests.api_server import test_session_goal_stream

runtime = test_session_goal_stream.runtime


@pytest.fixture
def family(runtime):
    server, db, app, _state, calls, _created = runtime
    db.set_session_profile("root", "infra")
    db.set_session_title("root", "Parent chat")
    db.append_message("root", "user", "parent words")
    db.create_session("kid", source="subagent", parent_session_id="root", model="m-1",
                      model_config={"_delegate_from": "root", "_subagent_id": "sa-0-1"})
    db._update_row("UPDATE sessions SET billing_provider = 'prov' WHERE id = ?", ("kid",))
    db.append_message("kid", "user", "CONTEXT:\nbrief\n\nTASK:\nfix the tests")
    db.append_message("kid", "assistant", "fixed")
    db.end_session("kid", end_reason="agent_close")
    kwargs = {"check_auth": lambda r: None, "ensure_session_db": lambda: db}
    app.router.add_get("/api/sessions/{session_id}", lambda r: handle_get_session(r, **kwargs))
    app.router.add_get("/api/sessions/{session_id}/messages", lambda r: handle_get_session_messages(r, **kwargs))
    app.router.add_get("/api/sessions/{session_id}/subagents", server._handle_get_session_subagents)
    for action in ("steer", "stop"):
        app.router.add_post("/api/sessions/{session_id}/run/" + action, server._handle_session_execution)
    return db, app, calls


@pytest.fixture
def live_kid():
    said, stopped = [], []
    agent = SimpleNamespace(session_id="kid", steer=lambda text: said.append(text) or True,
                            interrupt=lambda *a, **kw: stopped.append(a))
    registry._register_subagent({"subagent_id": "sa-0-1", "goal": "fix the tests", "status": "running", "agent": agent,
                                 "owner_agent_session_id": "root"})
    yield SimpleNamespace(agent=agent, said=said, stopped=stopped)
    registry._unregister_subagent("sa-0-1")


async def get(client, path):
    response = await client.get("/api/sessions/" + path)
    assert response.status == 200
    return await response.json()


@pytest.mark.asyncio
async def test_a_finished_child_is_listed_and_shows_only_its_own_history(family):
    _db, app, _calls = family
    async with TestClient(TestServer(app)) as client:
        rows = (await get(client, "root/subagents"))["subagents"]
        assert [(r["goal"], r["status"], r["child_session_id"]) for r in rows] == [("fix the tests", "ended", "kid")]
        body = await get(client, "kid/messages?include_lineage=true")
        assert body["lineage"] == ["kid"] and "parent words" not in json.dumps(body)
        assert (await get(client, "kid"))["session"]["subagent"] == {
            "goal": "fix the tests", "running": False, "parent_session_id": "root", "parent_title": "Parent chat"}
        assert "subagent" not in (await get(client, "root"))["session"]


@pytest.mark.asyncio
async def test_a_running_child_takes_messages_and_stop_but_no_second_turn(family, live_kid):
    _db, app, calls = family
    async with TestClient(TestServer(app)) as client:
        assert (await get(client, "kid"))["session"]["subagent"]["running"] is True
        rows = (await get(client, "root/subagents"))["subagents"]
        assert [(r["subagent_id"], r["status"], r["child_session_id"]) for r in rows] == [("sa-0-1", "running", "kid")]
        assert (await client.post("/api/sessions/kid/chat/stream", json={"message": "hi"})).status == 409
        assert (await client.post("/api/sessions/kid/run/steer", json={"text": " "})).status == 400
        assert (await client.post("/api/sessions/kid/run/steer", json={"text": " use tabs "})).status == 200
        assert live_kid.said == ["use tabs"] and live_kid.agent._delegate_user_messages == ["use tabs"]
        assert (await client.post("/api/sessions/kid/run/stop")).status == 200
        assert live_kid.stopped and not calls


@pytest.mark.asyncio
async def test_a_finished_child_continues_on_its_model_and_its_parents_profile(family, tmp_path, monkeypatch):
    db, _app, _calls = family
    db.persistence.sessions.update_cwd("root", str(tmp_path))
    session, refusal = await adopt_child(db, {**db.get_session("kid"), "model_config": {"_subagent_id": "sa-0-1"}})
    row = db.get_session("kid")
    config = row["model_config"] if isinstance(row["model_config"], dict) else json.loads(row["model_config"])
    assert refusal is None and session["cwd"] == row["cwd"] == str(tmp_path) and row["profile"] == "infra"
    assert config["provider"] == "prov" and config["_delegate_from"] == "root" and row["ended_at"] is None
    kept = tmp_path / "tree"
    kept.mkdir()
    monkeypatch.setattr("agent.subagents.resumable.last_workspace", lambda parent, sid: {"cwd": str(kept)})
    again, _ = await adopt_child(db, {**db.get_session("kid"), "model_config": config})
    assert again["cwd"] == str(kept), "its own checkout wins over the directory it was spawned from"

    def gone(parent, sid):
        raise WorktreeUnavailable("its branch moved")

    monkeypatch.setattr("agent.subagents.resumable.last_workspace", gone)
    session, refusal = await adopt_child(db, {**db.get_session("kid"), "model_config": config, "cwd": "/gone"})
    assert refusal is None and session["cwd"] == str(tmp_path)
    plain = {"id": "root", "source": "web"}
    assert await adopt_child(db, plain) == (plain, None)
