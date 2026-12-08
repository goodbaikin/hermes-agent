"""Content-free metrics survive the real agent/SessionDB/HTTP inspector path."""
import json
import time
from typing import Any
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from agent.turn_usage import begin_request_metrics, performance_usage
from agent.model_metadata import estimate_messages_tokens_rough
from api_server.handlers.inspector import build_session_inspector, handle_get_session_inspector
from api_server.session_store import ApiSessionDB as SessionDB
from run_agent import AIAgent


@pytest.mark.parametrize("raw,mode,expected", [
    (None, "", {"input_tokens": None, "output_tokens": None, "cache_read_tokens": None,
                 "cache_write_tokens": None, "reasoning_tokens": None}),
    ({"prompt_tokens": 100, "completion_tokens": 0, "prompt_tokens_details": {"cached_tokens": 40}},
     "chat_completions", {"input_tokens": 60, "output_tokens": 0, "cache_read_tokens": 40,
                          "cache_write_tokens": None, "reasoning_tokens": None}),
    ({"input_tokens": 100, "output_tokens": 20, "input_tokens_details": {"cached_tokens": 40},
      "output_tokens_details": {"reasoning_tokens": 10}}, "codex_responses",
     {"input_tokens": 60, "output_tokens": 20, "cache_read_tokens": 40,
      "cache_write_tokens": None, "reasoning_tokens": 10}),
    ({"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 40,
      "cache_creation_input_tokens": 0}, "anthropic_messages",
     {"input_tokens": 100, "output_tokens": 20, "cache_read_tokens": 40,
      "cache_write_tokens": 0, "reasoning_tokens": None}),
])
def test_unknown_usage_is_not_zero(raw, mode, expected):
    assert performance_usage(raw, api_mode=mode) == expected


@pytest.mark.asyncio
async def test_real_turn_persistence_and_local_http_inspector(tmp_path, monkeypatch):
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *a, **k: None)
    monkeypatch.setattr("hermes_cli.lifecycle.has_hook", lambda _: False)
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", lambda *a, **k: [])
    monkeypatch.setattr("agent.turn_usage.estimate_usage_cost", lambda *a, **k:
                        NS(amount_usd=None, status="unknown", source="none"))
    with patch("agent.process_bootstrap.OpenAI"), patch("tools.schemas.get_tool_definitions", return_value=[]):
        agent = AIAgent(model="test/model", provider="openai", api_key="test-key",
                        base_url="http://localhost:1/v1", quiet_mode=True,
                        skip_memory=True, skip_context_files=True, session_id="metrics")
    agent.client = MagicMock()
    agent._cached_system_prompt = "A stable test prompt"
    agent.compression_enabled = False
    agent.save_trajectories = False
    agent.context_compressor._last_compression_telemetry = {
        "attempt_id": "compression-1", "total_duration_ms": 250, "private": "private-value"}
    db = SessionDB(db_path=tmp_path / "state.db")
    db.create_session(session_id="metrics", source="api_server", model="test/model")
    from api_server.session_store import attach_session_db
    attach_session_db(agent, db)
    agent._session_db_created = True
    # Run the real streaming helper with a local SDK-shaped iterator, not a paid provider.
    def chunk(text=None, reason=None, usage=None):
        return NS(choices=[NS(index=0, delta=NS(content=text, tool_calls=None,
                                               reasoning_content=None, reasoning=None), finish_reason=reason)],
                  model="test/model", usage=usage)
    client = MagicMock()
    client.chat.completions.create.return_value = iter([
        chunk("private-answer"), chunk(reason="stop", usage=NS(prompt_tokens=100, completion_tokens=20))])
    agent._has_stream_consumers = lambda: True
    with patch.object(agent, "_create_request_openai_client", return_value=client), \
         patch.object(agent, "_close_request_openai_client"):
        result = agent.run_conversation("private-user", task_id="task-1")
    assert result["completed"] is True
    rows = db.get_messages("metrics")
    metrics = rows[-1]["display_metadata"]["performance_requests"][0]
    assert metrics["task_id"] == "task-1"
    assert metrics["duration_ms"] >= metrics["first_model_progress_ms"] >= 0
    assert metrics["last_observed_compression_attempt_id"] == "compression-1"
    assert metrics["last_observed_compression_timings"]["total_duration_ms"] == 250
    assert "private-value" not in json.dumps(metrics)
    replay = db.get_messages_as_conversation("metrics")
    assert replay[-1]["display_metadata"]["performance_requests"] == [metrics]
    # The real request builder strips durable metadata before provider transport.
    from agent.turn_context import build_api_messages
    wire, _ = build_api_messages(agent, replay, current_turn_user_idx=-1,
                                 ext_prefetch_cache=None, plugin_user_context=None, moa_config=None,
                                 active_system_prompt=agent._cached_system_prompt)
    assert all("display_metadata" not in row for row in wire)
    with_meta = {"role": "assistant", "content": "same", "display_metadata": rows[-1]["display_metadata"]}
    assert estimate_messages_tokens_rough([with_meta]) == estimate_messages_tokens_rough([
        {"role": "assistant", "content": "same"}])
    db.close()
    # Reopen from disk, so the route cannot accidentally pass using live agent state.
    db = SessionDB(db_path=tmp_path / "state.db")
    app = web.Application()
    async def endpoint(request):
        return await handle_get_session_inspector(request, check_auth=lambda _: None,
                                                  ensure_session_db=lambda: db)
    app.router.add_get("/api/sessions/{session_id}/inspector", endpoint)
    try:
        async with TestClient(TestServer(app)) as client:
            response = await client.get("/api/sessions/metrics/inspector")
            assert response.status == 200
            payload = await response.json()
            assert (await client.get("/api/sessions/missing/inspector")).status == 404
        perf = payload["performance"]
        assert perf["observed_attempt_count"] == 1
        assert perf["known_token_totals"]["output_tokens"] == 20
        assert perf["known_token_totals"]["reasoning_tokens"] is None
        assert perf["accepted_at"] is None  # no HTTP admission on direct AIAgent invocation
        assert perf["started_at"] <= perf["ended_at"]
        assert "private-answer" not in json.dumps(perf)
        assert "private-user" not in json.dumps(perf)
    finally:
        db.close()


def test_retry_linkage_and_overlap_union_are_not_summed():
    from agent.api_request_hooks import ApiRequestHooksMixin
    agent = NS(provider="openai", api_mode="chat_completions", context_compressor=None)
    begin_request_metrics(agent, task_id="task", turn_id="turn", request_id="r", retry_count=0, started_at=time.time())
    # No plugin consumer is needed for error recording, and the error text is never retained.
    with patch("hermes_cli.lifecycle.has_hook", return_value=False):
        ApiRequestHooksMixin._invoke_api_request_error_hook(agent, task_id="task", turn_id="turn",
            api_request_id="r", api_call_count=1, api_start_time=agent._performance_request["started_at"],
            api_kwargs={"api_key": "private-key"}, error_type="TimeoutError", error_message="private-error")
    begin_request_metrics(agent, task_id="task", turn_id="turn", request_id="r", retry_count=1, started_at=time.time())
    rows: list[dict] = [{"role": "user", "timestamp": 1},
            {"role": "assistant", "timestamp": 2, "tool_calls": [{"id": "a"}, {"id": "b"}]},
            {"role": "tool", "timestamp": 5, "tool_call_id": "a"},
            {"role": "tool", "timestamp": 6, "tool_call_id": "b"}]
    # A persisted copy plus its live counterpart must not double-count attempts.
    rows[-1]["display_metadata"] = {"performance_requests": list(agent._performance_pending)}
    rows[0]["display_metadata"] = {"performance_turn": {
        "accepted_at": 1, "queued_at": 1.25, "worker_started_at": 1.5, "started_at": 1.75}}
    rows[-2]["display_metadata"] = {"performance_tool": {"started_at": 2, "ended_at": 4}}
    rows[-1]["display_metadata"]["performance_tool"] = {"started_at": 3, "ended_at": 5}
    agent._performance_pending[0]["payload"] = "private-secret"
    agent._performance_pending[0]["usage"]["output_tokens"] = "private-token"
    perf = build_session_inspector({"id": "test"}, rows, agent=agent)["performance"]
    assert perf["observed_attempt_count"] == 2
    assert perf["observed_error_count"] == 1
    assert perf["requests"][1]["retry_count"] == 1
    assert perf["requests"][1]["first_model_progress_ms"] is None
    assert perf["tool_recorded_union_ms"] == 4000  # not 3000 + 4000
    assert perf["tool_execution_union_ms"] == 3000  # not 2000 + 2000
    assert perf["queue_wait_ms"] == 250
    assert "private-" not in json.dumps(perf)
    begin_request_metrics(agent, task_id="next", turn_id="next", request_id="r2", retry_count=0, started_at=time.time())
    assert len(agent._performance_pending) == 1
    assert agent._performance_first_progress_at is None


@pytest.mark.parametrize("outcome", ["ok", "error", "blocked"])
def test_authorized_tool_timer_and_durable_copy(tmp_path, monkeypatch, outcome):
    from agent import tool_executor as te
    from tests.agent.test_tool_activity_heartbeat import _make_agent
    agent: Any = _make_agent(monkeypatch)
    agent._performance_tools = {}
    agent._tool_guardrails = MagicMock(before_call=lambda *a: NS(allows_execution=True))
    monkeypatch.setattr(te, "_pre_tool_block", lambda *a: ("blocked", {}) if outcome == "blocked" else (None, a[1].args))
    source = tmp_path / "source.txt"
    source.write_text("private-file")
    def read(args):
        if outcome == "error": raise RuntimeError("private-error")
        return source.read_text()
    kwargs: dict[str, Any] = dict(function_name="read_file", function_args={"path": str(source)},
                  effective_task_id="task", tool_call_id="call", execute=read)
    before = time.time()
    if outcome == "error":
        with pytest.raises(RuntimeError): te._run_agent_tool_execution_middleware(agent, **kwargs)
    else:
        te._run_agent_tool_execution_middleware(agent, **kwargs)
    after = time.time()
    if outcome == "blocked":
        assert not agent._performance_tools
        return
    timing = agent._performance_tools["call"]
    assert before <= timing["started_at"] <= timing["ended_at"] <= after
    monkeypatch.setattr(te, "get_active_env", lambda _: None)
    monkeypatch.setattr(te, "maybe_persist_tool_result", lambda **kw: kw["content"])
    rows = []
    te._commit_tool_result(agent, rows, te._ToolCallRef("read_file", {}, "task", "call", []),
                           "ok", budget=te.DEFAULT_BUDGET, tool_duration=0, is_error=False,
                           blocked=False, effect_disposition=None)
    metadata = rows[-1]["display_metadata"]["performance_tool"]
    assert metadata == timing and metadata is not timing
    timing["ended_at"] = None
    assert metadata["ended_at"] is not None and "private" not in json.dumps(metadata)


def test_uninstrumented_new_turn_does_not_reuse_old_usage():
    rows = [{"role": "user"}, {"role": "assistant", "display_metadata": {
        "performance_requests": [{"turn_id": "old", "usage": {"output_tokens": 99}}]}},
        {"role": "user"}]
    perf = build_session_inspector({"id": "test"}, rows)["performance"]
    assert perf["observed_attempt_count"] == 0
    assert perf["known_token_totals"]["output_tokens"] is None
