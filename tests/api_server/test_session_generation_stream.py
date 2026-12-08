"""Exercise provider argument fragments through the actual session SSE route/factory."""
import asyncio
import json
import threading
from pathlib import Path
from types import MethodType, SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from api_server.server import StandaloneAPIServer
from api_server.session_store import ApiSessionDB as SessionDB


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["codex_responses", "chat_completions"])
async def test_session_sse_streams_generation_before_execution(wire, tmp_path, monkeypatch):
    monkeypatch.setattr("pm.environments.activate_dependencies", lambda _: None)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    from agent.codex_runtime import run_codex_stream
    from agent.tool_executor import _ToolCallRef, _begin_tool_execution
    from gateway.run import GatewayRunner
    from run_agent import AIAgent

    db = SessionDB(tmp_path / "state.db")
    db.ensure_session("stream-session", source="web")
    db.set_session_title("stream-session", "Existing title")
    server = StandaloneAPIServer()
    monkeypatch.setattr(server, "_ensure_session_db", lambda: db)
    monkeypatch.setattr(server, "_get_session_db", lambda: db)
    monkeypatch.setattr(server, "_check_auth", lambda request: None)
    monkeypatch.setattr("gateway.run._resolve_runtime_agent_kwargs", lambda: {
        "model": "test-model", "provider": "openai-codex" if wire == "codex_responses" else "openai",
        "api_mode": wire, "api_key": "test", "base_url": "https://example.invalid/v1",
    })
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda: {})
    monkeypatch.setattr("gateway.run._current_max_iterations", lambda: 2)
    monkeypatch.setattr("hermes_cli.tools_config._get_platform_tools", lambda *args: [])
    monkeypatch.setattr(GatewayRunner, "_load_reasoning_config", lambda: {})
    monkeypatch.setattr(GatewayRunner, "_load_fallback_model", lambda: None)
    monkeypatch.setattr("agent.title_generator.auto_title_session", lambda **kwargs: None)
    agents, gates = [], []
    fragments = ['{"path":"demo.txt",', '"content":"hello"}']

    def construct(**kwargs):
        agent = AIAgent(**kwargs, skip_context_files=True, skip_memory=True)
        agents.append(agent)
        agent._checkpoint_mgr.enabled = False
        monkeypatch.setattr(agent, "_enqueue_stream_hook", lambda *a, **k: None)

        def run(self, *args, **kwargs):
            gate = threading.Event()
            gates.append(gate)
            calls = [("call-patch", "functions.patch"), ("call-write", "write_file")]

            def events():
                if wire == "codex_responses":
                    yield {"type": "response.reasoning_summary_text.delta", "delta": "Planning"}
                    for index, (call_id, name) in enumerate(calls):
                        item = {"type": "function_call", "id": f"item-{index}", "call_id": call_id, "name": name}
                        yield {"type": "response.output_item.added", "item": item}
                        for part in fragments:
                            yield {"type": "response.function_call_arguments.delta", "item_id": item["id"], "delta": part}
                            if index == 0 and part == fragments[0]:
                                assert gate.wait(10), "SSE generation event was not delivered live"
                        yield {"type": "response.output_item.done", "item": {**item, "arguments": "".join(fragments)}}
                    yield {"type": "response.completed", "response": {"status": "completed"}}
                else:
                    def chunk(**fields):
                        return NS(choices=[NS(delta=NS(**fields), finish_reason=None)], model="test-model", usage=None)
                    yield chunk(reasoning_content="Planning")
                    for index, (call_id, name) in enumerate(calls):
                        # Arguments may precede metadata; preserve the original fragments.
                        yield chunk(tool_calls=[NS(index=index, function=NS(arguments=fragments[0]))])
                        yield chunk(tool_calls=[NS(index=index, id=call_id, function=NS(name=name))])
                        if index == 0:
                            assert gate.wait(10), "SSE generation event was not delivered live"
                        yield chunk(tool_calls=[NS(index=index, function=NS(arguments=fragments[1]))])
                    yield NS(choices=[NS(delta=NS(), finish_reason="tool_calls")], model="test-model", usage=None)

            provider = MagicMock()
            if wire == "codex_responses":
                provider.responses.create.return_value = events()
                response = run_codex_stream(self, {"model": "test-model"}, client=provider)
                assembled = [(tc["call_id"], tc["name"], json.loads(tc["arguments"])) for tc in response.output]
            else:
                provider.chat.completions.create.return_value = events()
                monkeypatch.setattr(self, "_create_request_openai_client", lambda **kw: provider)
                monkeypatch.setattr(self, "_close_request_openai_client", lambda *a, **k: None)
                response = self._interruptible_streaming_api_call({"model": "test-model"})
                assembled = [(tc.id, tc.function.name, json.loads(tc.function.arguments))
                             for tc in response.choices[0].message.tool_calls]
            for call_id, name, arguments in assembled:
                _begin_tool_execution(self, _ToolCallRef(name, arguments, "stream-session", call_id, []), None)
                self.tool_complete_callback(call_id, name, arguments, "display-only test")
            return {"completed": True, "final_response": "done", "messages": []}

        agent.run_conversation = MethodType(run, agent)
        return agent

    monkeypatch.setattr("run_agent.AIAgent", construct)
    app = web.Application()
    app.router.add_post("/api/sessions/{session_id}/chat/stream", server._handle_session_chat_stream)
    try:
        async with TestClient(TestServer(app)) as client:
            for _ in range(2):  # Cache hit must replace request-local sinks, not rebuild the agent.
                response = await client.post("/api/sessions/stream-session/chat/stream", json={"message": "edit"})
                assert response.status == 200
                received, event = [], None
                while True:
                    line = (await asyncio.wait_for(response.content.readline(), 15)).decode().strip()
                    if not line and response.content.at_eof():
                        break
                    if line.startswith("event: "):
                        event = line[7:]
                    elif line.startswith("data: "):
                        payload = json.loads(line[6:])
                        received.append((event, payload))
                        if event == "tool.arguments.delta" and payload["delta"] == fragments[0]:
                            assert not any(e == "tool.started" for e, _ in received)
                            gates[-1].set()
                assert [p["delta"] for e, p in received if e == "reasoning.delta"] == ["Planning"]
                starts = [(i, p) for i, (e, p) in enumerate(received) if e == "tool.started"]
                assert len(starts) == 2
                for start_index, start in starts:
                    deltas = [(i, p) for i, (e, p) in enumerate(received)
                              if e == "tool.arguments.delta" and p["tool_call_id"] == start["tool_call_id"]]
                    assert [p["delta"] for _, p in deltas] == fragments
                    assert all(i < start_index for i, _ in deltas)
                    assert json.loads("".join(p["delta"] for _, p in deltas)) == start["args"]
                    assert all(p["tool_name"] == start["tool_name"] for _, p in deltas)
                assert any(e == "run.completed" for e, _ in received)
        assert len(agents) == 1
        cached = server._create_agent(session_id="stream-session")
        assert cached is agents[0]
        assert cached.reasoning_callback is cached.tool_progress_callback is cached.tool_start_callback is None
    finally:
        for gate in gates:
            gate.set()
        db.close()


def test_argument_progress_filters_tools_and_fences_superseded_writers():
    from agent.chat_completion_helpers import _ToolCallAccumulator
    from agent.stream_delivery import StreamDeliveryMixin

    agent = StreamDeliveryMixin()
    observed = []
    agent.tool_progress_callback = lambda event, name, preview, args, **kw: observed.append((name, kw))
    accumulator = _ToolCallAccumulator(agent._fire_tool_arguments_delta)
    for name in ["terminal", "functions.patch", "write_file"]:
        accumulator.feed(NS(index=0, id=name, function=NS(name=name, arguments="{")))
    assert [name for name, _ in observed] == ["functions.patch", "write_file"]
    token = agent._claim_stream_writer()
    thread = threading.Thread(target=agent._claim_stream_writer)
    thread.start()
    thread.join()
    assert not agent._stream_writer_is_current(token)
    agent._fire_tool_arguments_delta("stale", "patch", "late")
    assert len(observed) == 2
