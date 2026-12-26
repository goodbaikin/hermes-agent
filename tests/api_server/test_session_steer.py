"""A message sent while a run works reaches the model once: at the next break, as the next turn, or back to the client."""
import asyncio
import threading

import pytest
from aiohttp.test_utils import TestClient, TestServer

from agent.interrupt_control import InterruptControlMixin
from hermes_cli.goals import manager as goals
from tests.api_server.test_session_execution import frames, routes
from tests.api_server import test_session_goal_stream
from tests.waiting import async_wait_until


class Agent(InterruptControlMixin):
    """The real steer buffer around a scripted turn."""

    def __init__(self, fake):
        self._fake = fake
        self.session_id = fake.session_id
        self._pending_steer = self._pending_redirect = None
        self._pending_steer_lock, self._pending_redirect_lock = threading.Lock(), threading.RLock()
        self._execution_thread_id = None
        self._interrupt_requested = False

    def __getattr__(self, name):
        return getattr(self.__dict__["_fake"], name)


runtime = test_session_goal_stream.runtime


@pytest.fixture
def steer_runtime(request):
    server, _db, app, state, calls, _created = request.getfixturevalue("runtime")
    routes(server, app)
    app.router.add_post("/api/sessions/{session_id}/run/steer", server._handle_session_execution)
    build = server._create_agent
    agents = []

    def factory(**kwargs):
        agent = Agent(build(**kwargs))
        agent.callbacks = kwargs
        agents.append(agent)
        return agent

    server._create_agent = factory
    state.hold = threading.Event()
    yield server, app, state, calls, agents
    state.hold.set()


async def start(client, state):
    response = await client.post("/api/sessions/root/chat/stream", json={"message": "go", "background": True})
    assert await asyncio.to_thread(state.entered.wait, 10)
    return response


async def steer(client, text):
    return await client.post("/api/sessions/root/run/steer", json={"text": text})


def steer_events(text):
    return [(name[len("steer."):], data["text"]) for _, name, data in frames(text) if name.startswith("steer.")]


@pytest.mark.asyncio
async def test_message_read_at_a_break_is_reported_and_starts_no_further_turn(steer_runtime):
    _server, app, state, calls, agents = steer_runtime
    async with TestClient(TestServer(app)) as client:
        response = await start(client, state)
        assert (await steer(client, " use tabs ")).status == 200
        assert agents[0]._drain_pending_steer() == "use tabs"  # the loop puts it after the tool results
        agents[0].callbacks["reasoning_callback"]("hm")
        state.hold.set()
        assert steer_events(await response.text()) == [("accepted", "use tabs"), ("delivered", "use tabs")]
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_unread_message_becomes_the_next_turn_of_the_same_run(steer_runtime):
    server, app, state, calls, _agents = steer_runtime
    async with TestClient(TestServer(app)) as client:
        response = await start(client, state)
        for text in ("one", "two"):
            assert (await steer(client, text)).status == 200
        state.hold.set()
        body = await response.text()
        names = [name for _, name, _ in frames(body)]
        assert [call[1] for call in calls] == ["go", "one\ntwo"]
        assert names.count("run.started") == names.count("run.completed") == 1 and "goal.continuing" not in names
        assert [kind for kind, _ in steer_events(body)] == ["accepted", "accepted", "delivered", "delivered"]
        late = await steer(client, "late")
        assert late.status == 409 and (await late.json())["error"] == "not_running"
    assert not server._active_session_tasks


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["stop", "failed", "exception"])
async def test_a_run_that_ends_early_hands_the_unread_message_back(steer_runtime, ending):
    _server, app, state, calls, _agents = steer_runtime
    if ending != "stop":
        state.result[ending] = True
    async with TestClient(TestServer(app)) as client:
        response = await start(client, state)
        assert (await steer(client, "keep me")).status == 200
        if ending == "stop":
            assert (await client.post("/api/sessions/root/run/stop")).status == 200
        state.hold.set()
        assert steer_events(await response.text()) == [("accepted", "keep me"), ("returned", "keep me")]
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_message_is_answered_while_a_goal_is_parked_waiting(steer_runtime, monkeypatch):
    _server, app, state, calls, _agents = steer_runtime
    parked = threading.Event()

    def judge(*args, **kwargs):
        parked.set()
        return ("wait", "later", False, {"seconds": 600}, False) if len(calls) == 1 else ("done", "ok", False, None, False)

    monkeypatch.setattr(goals, "judge_goal", judge)
    goals.GoalManager("root").set("work")
    async with TestClient(TestServer(app)) as client:
        response = await start(client, state)
        state.hold.set()
        assert await asyncio.to_thread(parked.wait, 10)
        assert (await steer(client, "now")).status == 200
        await async_wait_until(lambda: len(calls) == 2)
        assert goals.load_goal("root").status == "active"  # and the goal keeps waiting
        assert (await client.post("/api/sessions/root/run/stop")).status == 200
        await asyncio.wait_for(response.text(), 10)
    assert [call[1] for call in calls] == ["go", "now"]


@pytest.mark.asyncio
async def test_bad_input_and_idle_session_are_refused(steer_runtime):
    _server, app, state, _calls, _agents = steer_runtime
    async with TestClient(TestServer(app)) as client:
        assert (await steer(client, "nobody runs")).status == 404
        response = await start(client, state)
        for body in ({}, {"text": "  "}, {"text": 1}, []):
            assert (await client.post("/api/sessions/root/run/steer", json=body)).status == 400
        state.hold.set()
        await response.text()


def test_a_running_command_is_asked_to_step_aside_but_a_model_request_is_not_cancelled():
    from types import SimpleNamespace

    from api_server.handlers.session_steer import SteerInbox

    agent = Agent(SimpleNamespace(session_id="s"))
    agent._model_request_active = threading.Event()
    agent._model_request_active.set()
    inbox = SteerInbox(lambda *event: None)
    inbox.attach(agent)
    inbox.add("while thinking")
    assert not agent._interrupt_requested and agent._pending_steer == "while thinking"

    yielded = []
    agent._executing_tools = True
    agent._tool_worker_threads, agent._tool_worker_threads_lock = {7}, threading.Lock()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("agent.interrupt_control._request_yield", yielded.append)
        inbox.add("while a command runs")
    assert yielded == [7] and not agent._interrupt_requested
