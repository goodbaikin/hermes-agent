"""Real OpenAI SDK HTTP capture: prefix replay is opt-in and fails closed."""
import copy
import json
from types import SimpleNamespace

import httpx
import pytest
import hermes_yaml as yaml
from openai import OpenAI

from agent.context_compressor import ContextCompressor, pin_summary_route
from agent.compaction_prefix_replay import summary_prefix_replay
from agent.conversation_compression import _run_summary_dispatch
from agent.turn_request_assembly import assemble_api_request
from run_agent import AIAgent


@pytest.fixture(params=["gpt-4.1", "gpt-5"])
def replay(tmp_path, monkeypatch, request):
    from hermes_constants import get_hermes_home
    config = get_hermes_home() / "config.yaml"
    config.write_text(yaml.safe_dump({"compression": {"preserve_cache_prefix": True}}))
    agent = AIAgent(model=request.param, provider="openai", api_key="local-test-key",
                    base_url="https://api.openai.com/v1", api_mode="chat_completions",
                    enabled_toolsets=[], skip_memory=True, skip_context_files=True, quiet_mode=True)
    agent._current_turn_timestamp = 1_700_000_000.0
    compressor = agent.context_compressor
    assert type(compressor) is ContextCompressor
    compressor.context_length = 100000
    agent._cached_system_prompt = "  Pinned system instruction.  "
    agent.tools = [{"type": "function", "function": {"name": "lookup", "description": "Lookup",
                    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]
    messages = [{"role": "user", "content": "  Inspect /tmp/anchor.py  "},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function",
                 "function": {"name": "lookup", "arguments": '{ "q": "anchor" }'}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "found /tmp/anchor.py"},
                {"role": "assistant", "content": "  Inspected the anchor.  "}]
    captured = []
    state = {"finish": "stop", "content": "## Goal\nContinue work."}

    def handler(request):
        body = json.loads(request.content)
        captured.append(body)
        assert request.url.path == "/v1/chat/completions"
        choice = {"index": 0, "finish_reason": state["finish"]}
        response = {"id": "capture", "object": "chat.completion", "created": 1, "model": body["model"]}
        if body.get("stream"):
            choice["delta"] = {"role": "assistant", "content": state["content"]}
            response.update(object="chat.completion.chunk", choices=[choice])
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  text=f"data: {json.dumps(response)}\n\ndata: [DONE]\n\n")
        choice["message"] = {"role": "assistant", "content": state["content"]}
        return httpx.Response(200, json={**response, "choices": [choice]})

    agent.client = OpenAI(api_key="local-test-key", max_retries=0,
                          http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    fallback = SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
                               message=SimpleNamespace(content="Serialized fallback.", tool_calls=None))])
    calls = []
    monkeypatch.setattr("agent.context_compressor.call_llm", lambda **kw: calls.append(kw) or fallback)
    yield agent, compressor, messages, captured, calls, state, config
    agent.client.close()


def test_real_wire_prefix_and_retained_anchors(replay):
    agent, c, messages, captured, calls, _state, _config = replay
    original = copy.deepcopy(messages)
    main = assemble_api_request(agent, messages=messages, current_turn_user_idx=-1, _ext_prefetch_cache=None,
                               _plugin_user_context=None, moa_config=None, active_system_prompt=agent._cached_system_prompt,
                               original_user_message=None, pending_moa_prepared_request=None, request_logger=None)
    agent.client.chat.completions.create(**agent._build_api_kwargs(main.api_messages, tools_for_api=main.tools_for_api))
    summary = _run_summary_dispatch(agent, messages, lambda msgs: c._generate_summary(msgs), {},
                                   commit_fence=None, attempt_generation=0, hard_cancel_event=None)
    assert len(captured) == 2 and not calls
    assert captured[1]["messages"][:-1] == captured[0]["messages"]
    assert captured[1]["tools"] == captured[0]["tools"]
    assert captured[1]["prompt_cache_key"] == captured[0]["prompt_cache_key"]
    assert captured[1]["model"] == agent.model and captured[1]["tool_choice"] == "none"
    assert "structured checkpoint" in captured[1]["messages"][-1]["content"]
    assert captured[1]["stream"] is True
    assert "/tmp/anchor.py" in summary and "Inspect /tmp/anchor.py" in summary
    assert messages == original


def test_full_compress_keeps_head_tail_and_summary_anchors(replay):
    agent, c, messages, captured, calls, _state, _config = replay
    messages.extend({"role": "user" if i % 2 == 0 else "assistant", "content": f"anchor {i}: " + "work " * 80}
                    for i in range(16))
    original = copy.deepcopy(messages)
    c.protect_first_n, c.protect_last_n, c.tail_token_budget = 4, 2, 300
    main = assemble_api_request(agent, messages=messages, current_turn_user_idx=-1, _ext_prefetch_cache=None,
                               _plugin_user_context=None, moa_config=None, active_system_prompt=agent._cached_system_prompt,
                               original_user_message=None, pending_moa_prepared_request=None, request_logger=None)
    agent.client.chat.completions.create(**agent._build_api_kwargs(main.api_messages, tools_for_api=main.tools_for_api))
    result = _run_summary_dispatch(agent, messages, lambda msgs: c.compress(msgs, force=True), {},
                                  commit_fence=None, attempt_generation=0, hard_cancel_event=None)
    assert len(captured) == 2 and not calls
    assert captured[1]["messages"][:-1] == captured[0]["messages"][:len(captured[1]["messages"]) - 1]
    assert captured[1]["tools"] == captured[0]["tools"]
    assert result[:4] == original[:4] and result[-1]["content"] == original[-1]["content"]
    assert len(result) < len(original) and "anchor 4" in str(result)
    assert c.compression_count == 1 and messages == original


@pytest.mark.parametrize("case", ["default", "codex", "relay", "secret", "args", "system", "schema",
                                  "image", "reasoning", "think", "media", "orphan", "unbalanced", "budget",
                                  "changed", "sidecar", "truncated", "empty", "error", "pinned", "cancel", "window", "model", "prefill"])
def test_safe_serialized_fallback(replay, case, monkeypatch):
    agent, c, messages, captured, calls, state, config = replay
    selected = messages
    secret = "password=secret-compaction-value"
    if case == "default": config.write_text("compression: {}\n")
    if case == "codex": agent.api_mode = "codex_responses"
    if case == "relay": agent.base_url = "https://relay.example/v1"
    if case == "secret": messages[0]["content"] = secret
    if case == "args": messages[1]["tool_calls"][0]["function"]["arguments"] = json.dumps({"password": "secret-compaction-value"})
    if case == "system": agent._cached_system_prompt = secret
    if case == "schema": agent.tools[0]["function"]["description"] = secret
    if case == "image": messages[0]["content"] = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]
    if case == "reasoning": messages[1]["reasoning"] = "private scratch"
    if case == "think": messages[-1]["content"] = "<think>private</think>answer"
    if case == "media": messages[-1]["content"] = "MEDIA:/tmp/private.png"
    if case == "orphan": messages[2]["tool_call_id"] = "missing"
    if case == "unbalanced": messages.pop(2)
    if case == "budget": c._SUMMARY_INPUT_MAX_CHARS = 10
    if case == "window": c.context_length = 1
    if case == "model": c.model = "different-model"
    if case == "prefill": agent.prefill_messages = [{"role": "assistant", "content": "prefill"}]
    if case == "changed": selected = [messages[0], {**messages[-1], "content": "pruned original"}]
    if case == "sidecar": messages[0]["api_content"] = "wire-only private data"
    if case == "truncated": state["finish"] = "length"
    if case == "empty": state["content"] = ""
    if case == "error": monkeypatch.setattr(agent.client.chat.completions, "create", lambda **kw: (_ for _ in ()).throw(RuntimeError("failed")))
    if case == "cancel": c._compression_cancelled_check = lambda: True
    original = copy.deepcopy(messages)
    with pin_summary_route({"provider": "openai", "model": "fallback"} if case == "pinned" else None):
        with summary_prefix_replay(agent, messages):
            if case == "cancel":
                from agent.auxiliary_client import AuxiliaryExplicitCancellation
                with pytest.raises(AuxiliaryExplicitCancellation): c._generate_summary(selected)
                assert not captured and not calls
                return
            summary = c._generate_summary(selected)
    assert summary is not None and "Serialized fallback." in summary
    assert len(calls) == 1 and len(calls[0]["messages"]) >= 2
    assert messages == original
    if case not in {"truncated", "empty"}: assert not captured
    if case in {"secret", "args"}: assert "secret-compaction-value" not in json.dumps(calls[0]["messages"])
