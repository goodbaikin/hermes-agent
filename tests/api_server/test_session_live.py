"""The live panel of a Web UI chat: a question that blocks the agent, its task list and its background jobs."""
import json
from functools import partial
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer

from api_server.handlers import session_live
from api_server.handlers.sessions import _messages_for_lineage
from tests.api_server import test_session_goal_stream
from tests.api_server.test_session_execution import routes
from tests.api_server.test_session_goal_stream import events
from tests.waiting import async_wait_until
from tools.clarify_tool import clarify_tool
from tools.schemas import get_tool_definitions
from tools.todo_tool import TodoStore

runtime = test_session_goal_stream.runtime
QUESTIONS = [{"question": "Which one?", "choices": ["blue", "green"]},
             {"question": "Which parts?", "choices": ["a", "b"], "multi_select": True}]


@pytest.fixture
def chat(runtime):
    """A Web UI session whose agent asks QUESTIONS once."""
    server, db, app, _state, calls, _created = runtime
    db.ensure_session("web", source="webui")
    routes(server, app)
    app.router.add_post("/api/sessions/{session_id}/run/steer", server._handle_session_execution)
    app["questions"] = server._session_questions
    handler = partial(session_live.handle_session_live, server=server)
    app.router.add_get("/api/sessions/{session_id}/live", handler)
    app.router.add_post("/api/sessions/{session_id}/question", handler)
    app.router.add_post("/api/sessions/{session_id}/jobs/{job_id}/stop", handler)
    create, results, built = server._create_agent, [], []

    def factory(**kwargs):
        built.append(kwargs)
        agent = create(**kwargs)
        run = agent.run_conversation

        def ask_first(*args, **kw):
            if kwargs.get("clarify_callback") and not results:
                results.append(json.loads(clarify_tool(QUESTIONS, kwargs["clarify_callback"])))
            return run(*args, **kw)

        agent.run_conversation = ask_first
        agent.steer = lambda text, ticket: None
        agent.withdraw_steer = lambda ticket: True
        agent.steer_evidence = lambda ticket: False
        return agent

    server._create_agent = factory
    return SimpleNamespace(server=server, db=db, app=app, calls=calls, results=results, built=built)


async def opened(client, session="web"):
    """Start a turn and wait for its question."""
    response = await client.post(f"/api/sessions/{session}/chat/stream", json={"message": "go", "background": True})
    await async_wait_until(lambda: client.app["questions"]._open)
    return response, (await (await client.get(f"/api/sessions/{session}/live")).json())["question"]


@pytest.mark.asyncio
async def test_answers_reach_the_agent_and_every_client_sees_the_question(chat):
    async with TestClient(TestServer(chat.app)) as client:
        response, question = await opened(client)
        assert [q["choices"] for q in question["questions"]] == [["blue", "green"], ["a", "b"]]
        url, right = "/api/sessions/web/question", {"q0": "green", "q1": ["a", "typed"]}
        for answers, status in [({"q9": "x"}, 400), ({"q0": ["blue"]}, 400), ("green", 400)]:
            assert (await client.post(url, json={"question_id": question["question_id"], "answers": answers})).status == status
        assert (await client.post(url, json={"question_id": "ask_old", "answers": right})).status == 409
        assert (await client.post(url, json=["bad"])).status == 409
        assert (await client.post(url, json={"question_id": question["question_id"], "answers": right})).status == 200
        stream = dict(events("\n\n".join(frame.split("\n", 1)[1] for frame in (await response.text()).split("\n\n") if "\n" in frame)))
        assert (await client.post(url, json={"question_id": question["question_id"], "answers": right})).status == 409
        assert (await (await client.get("/api/sessions/web/live")).json())["question"] is None
    assert [r["user_response"] for r in chat.results[0]["responses"]] == ["green", ["a", "typed"]]
    assert chat.results[0]["outcome"] == "submitted"
    assert stream["question.asked"]["question_id"] == question["question_id"]
    assert stream["question.closed"]["answers"] == right


@pytest.mark.asyncio
async def test_a_message_sent_past_the_card_ends_the_wait(chat):
    async with TestClient(TestServer(chat.app)) as client:
        await opened(client)
        assert (await client.post("/api/sessions/web/run/steer", json={"text": "neither"})).status == 200
        await async_wait_until(lambda: chat.results)
    assert chat.results[0]["outcome"] == "cancelled" and "wrote a message" in chat.results[0]["notice"]


@pytest.mark.asyncio
async def test_unanswered_question_lets_the_run_go_on(chat, monkeypatch):
    monkeypatch.setattr(session_live, "ANSWER_SECONDS", 0.2)
    async with TestClient(TestServer(chat.app)) as client:
        await (await client.post("/api/sessions/web/chat/stream", json={"message": "go", "background": True})).text()
    assert chat.results[0]["outcome"] == "timed_out" and "did not answer" in chat.results[0]["notice"]
    assert len(chat.calls) == 1


@pytest.mark.asyncio
async def test_other_clients_get_no_questions(chat):
    async with TestClient(TestServer(chat.app)) as client:
        await (await client.post("/api/sessions/root/chat/stream", json={"message": "go"})).text()
    assert "clarify_callback" not in chat.built[0]


@pytest.mark.asyncio
async def test_task_list_comes_from_the_agent_or_the_history(chat):
    items = [{"id": "1", "content": "build", "status": "in_progress"}]
    async with TestClient(TestServer(chat.app)) as client:
        async def todos():
            return (await (await client.get("/api/sessions/web/live")).json())["todos"]

        assert await todos() == []
        chat.db.append_message("web", "tool", json.dumps({"todos": items}) + "\n\n[hint]", tool_name="todo_list")
        chat.db.append_message("web", "tool", '{"error": "bad item"}', tool_name="todo_list")
        assert await todos() == items
        store = TodoStore()
        store.write([{**items[0], "status": "completed"}])
        chat.server._session_agent_cache["web"] = SimpleNamespace(_todo_store=store)
        assert (await todos())[0]["status"] == "completed"
        assert (await client.get("/api/sessions/none/live")).status == 404


@pytest.mark.asyncio
async def test_jobs_are_the_sessions_own_and_stopping_one_still_tells_the_agent(chat, monkeypatch):
    processes = {name: SimpleNamespace(id=name, started_at=5.0, output_buffer="\x1b[32mline\x1b[0m")
                 for name in ("mine", "other", "ended")}
    rows = [{"session_id": "mine", "owner_task_id": "web", "status": "running", "command": "make"},
            {"session_id": "other", "owner_task_id": "root", "status": "running", "command": "make"},
            {"session_id": "ended", "owner_task_id": "web", "status": "exited", "command": "make"}]
    killed = []
    monkeypatch.setattr(session_live, "process_registry", SimpleNamespace(
        list_sessions=lambda: rows, get=processes.get, kill_process=lambda job, **kw: killed.append((job, kw))))
    async with TestClient(TestServer(chat.app)) as client:
        live = await (await client.get("/api/sessions/web/live")).json()
        assert live["jobs"] == [{"id": "mine", "command": "make", "started_at": 5.0, "output": "line"}]
        assert (await client.post("/api/sessions/web/jobs/other/stop")).status == 404
        assert (await client.post("/api/sessions/web/jobs/mine/stop")).status == 200
    assert [(job, kw["consume_output"]) for job, kw in killed] == [("mine", False)]
    assert processes["mine"].termination_source == "the user"


def test_the_web_toolset_shows_the_task_list_to_the_model_at_once():
    def names(toolsets):
        return {tool["function"]["name"] for tool in get_tool_definitions(toolsets, quiet_mode=True)}

    assert "todo_list" not in names(["hermes-api-server"]) and "clarify" not in names(["hermes-api-server"])
    assert {"todo_list", "clarify"} <= names(["hermes-api-server", "webui"])


def test_stored_order_wins_over_swapped_time_stamps(chat):
    for text, at in [("answer me", 10.0), ("typed reply", 20.002), ("done", 20.001)]:
        chat.db.append_message("web", "user", text, timestamp=at)
    messages, _ids = _messages_for_lineage(chat.db, "web")
    assert [m["content"] for m in messages] == ["answer me", "typed reply", "done"]
