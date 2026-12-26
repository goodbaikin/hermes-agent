"""A background process that ends starts the next turn of the web session that launched it."""
import asyncio
import threading
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer

from api_server.handlers import session_wake
from gateway.session_context import process_wake_supported
from terminal_backends.process_registry import process_registry
from tests.api_server import test_session_goal_stream
from tests.api_server.test_session_execution import routes
from tests.waiting import async_wait_until
from tools import terminal_tool_background

runtime = test_session_goal_stream.runtime


@pytest.fixture
def wake(runtime):
    """The chat runtime behind a real socket, with a way to finish one of its background processes."""
    server, db, app, state, calls, _created = runtime
    routes(server, app)
    app.router.add_get("/api/session-wakes", lambda request: session_wake.handle_list_session_wakes(request, server=server))
    queue = process_registry.completion_queue
    while not queue.empty():
        queue.get_nowait()

    def finish(owner="root", sid="proc_1", exit_code=0):
        queue.put({"type": "completion", "session_id": sid, "session_key": owner, "owner_task_id": owner,
                   "task_id": owner, "command": "make", "exit_code": exit_code, "output": "built", "started_at": 1.0})

    yield SimpleNamespace(server=server, db=db, app=app, state=state, calls=calls, finish=finish, queue=queue)
    while not queue.empty():
        queue.get_nowait()
    process_registry._completion_consumed.discard("proc_1")


class Client(TestClient):
    """Points the waker's request to its own server at the test socket."""

    def __init__(self, wake):
        super().__init__(TestServer(wake.app))
        self.wake = wake

    async def __aenter__(self):
        await super().__aenter__()
        self.wake.server._host, self.wake.server._port = "127.0.0.1", self.server.port
        return self

    async def say(self, text):
        return await self.post("/api/sessions/root/chat/stream", json={"message": text, "background": True})

    async def deliver(self):
        """One look at the queue, with every turn it started finished."""
        await self.wake.server._session_waker.deliver()
        await asyncio.gather(*(run.task for run in list(self.wake.server._session_executions.values())))


@pytest.mark.asyncio
async def test_completion_starts_a_turn_that_clients_can_find(wake):
    async with Client(wake) as client:
        wake.finish(exit_code=2)
        await client.deliver()
        listed = (await (await client.get("/api/session-wakes")).json())["runs"]
    [(session_id, content, _history, kwargs)] = wake.calls
    assert session_id == "root" and "proc_1" in content and "exit code 2" in content and "built" in content
    assert kwargs["persist_user_display_kind"] == "process_complete"
    assert kwargs["persist_user_display_metadata"]["display_text"] == "Background Process Failed (exit 2): make"
    assert [(run["session_id"], run["notice"]) for run in listed] == [("root", "Background Process Failed (exit 2): make")]
    assert wake.queue.empty()


@pytest.mark.asyncio
async def test_a_job_the_user_stopped_is_not_reported_as_a_crash(wake):
    async with Client(wake) as client:
        wake.finish(exit_code=-9)
        wake.queue.queue[0]["termination_source"] = session_wake.STOPPED_BY_USER
        await client.deliver()
    assert "terminated by the user" in wake.calls[0][1]
    assert wake.calls[0][3]["persist_user_display_metadata"]["display_text"] == "Background Process Terminated: make"


@pytest.mark.asyncio
async def test_a_client_that_knows_every_run_waits_for_the_next(wake):
    async with Client(wake) as client:
        waiting = asyncio.ensure_future(client.get("/api/session-wakes", params={"known": ""}))
        started = wake.server._session_waker.started
        await async_wait_until(lambda: started._waiters)
        wake.finish()
        await client.deliver()
        [run] = (await (await asyncio.wait_for(waiting, 10)).json())["runs"]
        again = await client.get("/api/session-wakes", params={"known": "run_other"})
        assert [item["run_id"] for item in (await again.json())["runs"]] == [run["run_id"]]


@pytest.mark.asyncio
async def test_a_user_turn_is_not_listed_or_marked(wake):
    async with Client(wake) as client:
        await (await client.say("hi")).text()
        assert (await (await client.get("/api/session-wakes")).json())["runs"] == []
    assert wake.calls[0][3]["persist_user_display_kind"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("read_it", [False, True])
async def test_notice_waits_for_the_running_turn_and_is_dropped_if_that_read_it(wake, read_it):
    wake.state.hold = threading.Event()
    async with Client(wake) as client:
        response = await client.say("go")
        assert await asyncio.to_thread(wake.state.entered.wait, 10)
        wake.finish()
        await wake.server._session_waker.deliver()
        assert not wake.calls and not wake.queue.empty()
        if read_it:
            process_registry._completion_consumed.add("proc_1")
        wake.state.hold.set()
        await response.text()
        await client.deliver()
    assert len(wake.calls) == (1 if read_it else 2) and wake.queue.empty()


@pytest.mark.asyncio
async def test_a_stopped_session_stays_quiet_until_the_user_writes(wake):
    wake.state.hold = threading.Event()
    async with Client(wake) as client:
        response = await client.say("go")
        assert await asyncio.to_thread(wake.state.entered.wait, 10)
        assert (await client.post("/api/sessions/root/run/stop")).status == 200
        await response.text()
        wake.finish()
        await client.deliver()
        assert len(wake.calls) == 1
        await (await client.say("go on")).text()
        await client.deliver()
    assert "proc_1" in wake.calls[2][1]


@pytest.mark.asyncio
async def test_turns_in_a_row_are_capped_until_the_user_writes(wake, monkeypatch):
    monkeypatch.setattr(session_wake, "MAX_WAKES", 2)
    async with Client(wake) as client:
        for number in range(3):
            wake.finish(sid=f"proc_cap{number}")
            await client.deliver()
        assert len(wake.calls) == 2
        assert [session_wake.LAST_WAKE_NOTE in call[1] for call in wake.calls] == [False, True]
        await (await client.say("continue")).text()
        await client.deliver()
    assert "proc_cap2" in wake.calls[3][1]


@pytest.mark.asyncio
async def test_notice_follows_a_chat_that_compression_moved(wake):
    wake.state.rotate = True
    async with Client(wake) as client:
        await (await client.say("go")).text()  # moves "root" to "child"
        wake.finish(owner="root")
        await client.deliver()
    assert [call[0] for call in wake.calls] == ["root", "child"]


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", ["gone", "sa-0-child"])
async def test_notice_without_a_session_is_dropped(wake, owner):
    async with Client(wake) as client:
        wake.finish(owner=owner)
        await client.deliver()
    assert not wake.calls and wake.queue.empty()


@pytest.mark.asyncio
async def test_notifications_off_starts_no_turn(wake, monkeypatch):
    monkeypatch.setattr(session_wake, "_notifications_on", lambda: False)
    async with Client(wake) as client:
        wake.finish()
        await client.deliver()
    assert not wake.calls and wake.queue.empty()


@pytest.mark.asyncio
async def test_refused_turn_keeps_the_notice(wake, monkeypatch):
    async def busy(*_args):
        return False

    monkeypatch.setattr(wake.server._session_waker, "_start_turn", busy)
    wake.finish()
    await wake.server._session_waker.deliver()
    assert wake.queue.get_nowait()["session_id"] == "proc_1"


@pytest.mark.asyncio
async def test_only_streamed_chats_promise_the_notice(wake):
    """The spawn keeps notify_on_complete, which stateless requests lose."""
    seen = []
    create = wake.server._create_agent

    def factory(**kwargs):
        agent = create(**kwargs)
        run = agent.run_conversation

        def spy(*args, **kw):
            result = {}
            process = SimpleNamespace(id="proc_1", watcher_platform="")
            kept = terminal_tool_background._apply_async_support(process, result, True, None)
            seen.append((process_wake_supported(), kept, "notify_unsupported" in result, process.watcher_platform))
            return run(*args, **kw)

        agent.run_conversation = spy
        return agent

    wake.server._create_agent = factory
    async with Client(wake) as client:
        await (await client.say("go")).text()
        await async_wait_until(lambda: seen)
    assert seen == [(True, (True, None), False, "")]
    assert not process_wake_supported()
