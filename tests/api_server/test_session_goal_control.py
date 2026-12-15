"""Behavior tests for authenticated API session goal controls."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from api_server.server import StandaloneAPIServer
from gateway.config import PlatformConfig
from hermes_cli.goals import manager as goals
from api_server.session_store import ApiSessionDB as SessionDB

_AUTH = {"Authorization": "Bearer test-secret"}


class _SessionDirectory:
    """Default-profile directory DB pointing at a compressed profile session."""

    def __init__(self):
        self.meta = {
            "work_receipt:live-session": json.dumps(
                {"version": 1, "session_id": "live-session", "verification": {"status": "passed"}}
            ),
            "work_receipt:root-session": json.dumps(
                {"version": 1, "session_id": "wrong-session"}
            ),
        }

    def resolve_session_id(self, session_id: str) -> str:
        return "root-session" if session_id == "root" else session_id

    def get_compression_tip(self, session_id: str) -> str:
        return "live-session" if session_id == "root-session" else session_id

    def get_session(self, session_id: str):
        if session_id != "live-session":
            return None
        return {"id": session_id, "profile": "work"}

    def get_meta(self, key: str):
        return self.meta.get(key)


class _RunningTask:
    def done(self) -> bool:
        return False


@pytest.fixture
def goal_control_runtime(tmp_path, monkeypatch):
    default_home = tmp_path / ".hermes"
    profile_home = default_home / "profiles" / "work"
    profile_home.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(default_home))

    goals._DB_CACHE.clear()
    profile_db = SessionDB(profile_home / "state.db")
    goals._DB_CACHE[str(profile_home)] = profile_db.persistence

    adapter = StandaloneAPIServer(
        PlatformConfig(enabled=True, extra={"key": "test-secret"})
    )
    adapter._session_db = _SessionDirectory()

    app = web.Application()
    app.router.add_get(
        "/api/sessions/{session_id}/control",
        adapter._handle_get_session_control,
    )
    app.router.add_put(
        "/api/sessions/{session_id}/goal",
        adapter._handle_put_session_goal,
    )
    app.router.add_post(
        "/api/sessions/{session_id}/goal/action",
        adapter._handle_session_goal_action,
    )

    yield adapter, app, profile_db, default_home

    adapter._response_store.close()
    goals._DB_CACHE.pop(str(profile_home), None)
    profile_db.close()
    goals._DB_CACHE.clear()


@pytest.mark.asyncio
async def test_goal_controls_auth_resolve_live_id_and_use_profile_state(goal_control_runtime, monkeypatch):
    adapter, app, profile_db, default_home = goal_control_runtime
    contract = {
        "outcome": "The Web UI can manage the standing goal",
        "verification": "Focused API tests pass",
        "constraints": "Do not add automatic continuation",
        "boundaries": "API Server goal endpoints only",
        "stop_when": "Ask if persistence is unavailable",
    }

    async with TestClient(TestServer(app)) as client:
        unauthenticated = await client.get("/api/sessions/root/control")
        assert unauthenticated.status == 401

        response = await client.put(
            "/api/sessions/root/goal",
            headers=_AUTH,
            json={"title": "Expose session goal controls", "contract": contract},
        )
        assert response.status == 200
        created = await response.json()
        assert created["session_id"] == "live-session"
        assert created["goal"]["title"] == "Expose session goal controls"
        assert created["goal"]["contract"] == contract
        assert created["goal"]["gates"] == []
        assert "Focused API tests pass" in created["continuation_prompt"]
        assert created["work_receipt"]["session_id"] == "live-session"

        read = await client.get("/api/sessions/root/control", headers=_AUTH)
        assert read.status == 200
        assert await read.json() == created

        paused = await client.post(
            "/api/sessions/root/goal/action",
            headers=_AUTH,
            json={"action": "pause"},
        )
        paused_payload = await paused.json()
        assert paused.status == 200
        assert paused_payload["goal"]["status"] == "paused"
        assert paused_payload["continuation_prompt"] is None

        resumed = await client.post(
            "/api/sessions/root/goal/action",
            headers=_AUTH,
            json={"action": "resume"},
        )
        resumed_payload = await resumed.json()
        assert resumed.status == 200
        assert resumed_payload["goal"]["status"] == "active"
        assert resumed_payload["continuation_prompt"]

        def evaluate(self, final_response, **_kwargs):
            self.state.turns_used += 1
            self.state.last_verdict = "continue"
            self.state.last_reason = final_response
            goals.save_goal(self.session_id, self.state)
            return {"should_continue": True, "message": "Keep working"}

        monkeypatch.setattr(goals.GoalManager, "evaluate_after_turn", evaluate)
        from api_server.handlers.session_control import evaluate_session_goal_after_turn

        evaluated = evaluate_session_goal_after_turn(
            adapter._session_db,
            "live-session",
            {"completed": True, "final_response": "more work remains"},
        )
        assert evaluated is not None
        assert evaluated["goal"]["turns_used"] == 1
        assert evaluated["goal"]["last_verdict"] == "continue"
        assert evaluated["decision"] == {"message": "Keep working", "should_continue": True}

        cleared = await client.post(
            "/api/sessions/root/goal/action",
            headers=_AUTH,
            json={"action": "clear"},
        )
        cleared_payload = await cleared.json()
        assert cleared.status == 200
        assert cleared_payload["goal"] is None
        assert cleared_payload["continuation_prompt"] is None

    assert profile_db.get_meta("goal:live-session") is not None
    default_db = SessionDB(default_home / "state.db")
    try:
        assert default_db.get_meta("goal:live-session") is None
    finally:
        default_db.close()


@pytest.mark.asyncio
async def test_goal_mutations_reject_running_sessions_and_gate_inputs(goal_control_runtime):
    adapter, app, profile_db, _ = goal_control_runtime

    async with TestClient(TestServer(app)) as client:
        initial = await client.put(
            "/api/sessions/root/goal",
            headers=_AUTH,
            json={"title": "Keep the original goal", "contract": {}},
        )
        assert initial.status == 200

        adapter._active_session_tasks["live-session"] = _RunningTask()
        replacement = await client.put(
            "/api/sessions/root/goal",
            headers=_AUTH,
            json={"title": "Replace while running", "contract": {}},
        )
        action = await client.post(
            "/api/sessions/root/goal/action",
            headers=_AUTH,
            json={"action": "pause"},
        )
        assert replacement.status == 409
        assert action.status == 200
        assert (await action.json())["goal"]["status"] == "paused"
        resumed = await client.post("/api/sessions/root/goal/action", headers=_AUTH, json={"action": "resume"})
        assert resumed.status == 409

        adapter._active_session_tasks.clear()
        gate_input = await client.put(
            "/api/sessions/root/goal",
            headers=_AUTH,
            json={
                "title": "Try to install a gate",
                "contract": {},
                "gates": [{"command": "rm -rf /"}],
            },
        )
        gate_action = await client.post(
            "/api/sessions/root/goal/action",
            headers=_AUTH,
            json={"action": "goal.gate"},
        )
        assert gate_input.status == 400
        assert gate_action.status == 400

    persisted = goals.GoalState.from_json(profile_db.get_meta("goal:live-session"))
    assert persisted.goal == "Keep the original goal"
    assert persisted.status == "paused"
    assert persisted.gates == []


@pytest.mark.asyncio
async def test_goal_budget_uses_profile_default_and_validates_overrides(goal_control_runtime):
    _, app, _, default_home = goal_control_runtime
    (default_home / "profiles/work/config.yaml").write_text("goals:\n  max_turns: 37\n", encoding="utf-8")
    async with TestClient(TestServer(app)) as client:
        response = await client.put("/api/sessions/root/goal", headers=_AUTH, json={"title": "profile budget"})
        assert (await response.json())["goal"]["max_turns"] == 37
        response = await client.put("/api/sessions/root/goal", headers=_AUTH,
                                    json={"title": "explicit budget", "max_turns": 5})
        assert (await response.json())["goal"]["max_turns"] == 5
        for invalid in [True, 0, -1, 1.5, "5", 100001]:
            response = await client.put("/api/sessions/root/goal", headers=_AUTH,
                                        json={"title": "invalid", "max_turns": invalid})
            assert response.status == 400
        response = await client.get("/api/sessions/root/control", headers=_AUTH)
        assert (await response.json())["goal"]["max_turns"] == 5
