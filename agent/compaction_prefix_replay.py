"""Opt-in exact-prefix summary replay; unsupported or unsafe inputs fail closed."""

import contextlib
import contextvars
import copy
import json
import logging
from typing import Any

logger = logging.getLogger(__name__)
# Attempt-local owner/snapshot: never store replay state on the shared compressor.
_SUMMARY_REPLAY: contextvars.ContextVar[Any] = contextvars.ContextVar("hermes_summary_replay", default=None)


@contextlib.contextmanager
def summary_prefix_replay(agent: Any, messages: list):
    from hermes_cli.config import load_config_readonly
    try:
        enabled = load_config_readonly().get("compression", {}).get("preserve_cache_prefix") is True
    except Exception:
        enabled = False
    token = _SUMMARY_REPLAY.set((agent, copy.deepcopy(messages)) if enabled else None)
    try:
        yield
    finally:
        _SUMMARY_REPLAY.reset(token)


def prefix_summary_response(compressor, turns, instruction):
    """Replay only a verified, safe original prefix; all other cases use serialized aux input."""
    from agent.context_compressor import (
        ContextCompressor, _SUMMARY_ROUTE_PIN, _MEDIA_DIRECTIVE_RE, _redact_compaction_text,
    )
    from agent.auxiliary_client import aux_interrupt_protection
    owner = _SUMMARY_REPLAY.get()
    _SUMMARY_REPLAY.set(None)  # Single use, including failed attempts and recursive retries.
    if owner is None or _SUMMARY_ROUTE_PIN.get() is not None:
        return None
    agent, original = owner
    from agent.transports.chat_completions import ChatCompletionsTransport
    from utils import base_url_hostname
    if (agent.provider != "openai" or agent.api_mode != "chat_completions"
            or base_url_hostname(agent.base_url) != "api.openai.com"
            or type(agent._get_transport()) is not ChatCompletionsTransport
            or agent.model != compressor.model or agent.provider != compressor.provider):
        return None
    if (not agent._cached_system_prompt or agent.ephemeral_system_prompt or agent.prefill_messages
            or type(agent.context_compressor) is not ContextCompressor):
        return None
    start = next((i for i in range(len(original)) if original[i:i + len(turns)] == turns), None)
    if start is None or not turns:
        return None  # Pruning/handoff extraction changed the selected source.
    end = start + len(turns)
    if original[end - 1].get("role") == "user" and end < len(original):
        end += 1  # Replay the original balancing bridge, never synthesize an assistant row.
        while end < len(original) and original[end].get("role") == "tool":
            end += 1
    prefix = original[:end]
    from agent.agent_runtime_helpers import strip_think_blocks
    pending = set()
    previous_role = None
    for msg in prefix:
        role, text = msg.get("role"), msg.get("content")
        if (role not in {"user", "assistant", "tool"} or not isinstance(text, (str, type(None)))
                or any(msg.get(k) for k in ("reasoning", "reasoning_content", "reasoning_details",
                                            "codex_reasoning_items", "codex_message_items", "anthropic_content_blocks",
                                            "bedrock_content_blocks", "thinking"))
                or (role != "tool" and not (text or "").strip() and not msg.get("tool_calls"))
                or (msg.get("api_content") and msg["api_content"] != text)
                or _MEDIA_DIRECTIVE_RE.search(text or "")
                or (role == "assistant" and strip_think_blocks(None, text or "") != (text or ""))):
            return None
        if role == "tool":
            call_id = msg.get("tool_call_id")
            if call_id not in pending:
                return None
            pending.remove(call_id)
        else:
            if pending or previous_role == role:
                return None
            calls = msg.get("tool_calls") or []
            ids = [tc.get("id") for tc in calls]
            if any(not i for i in ids) or len(set(ids)) != len(ids):
                return None
            pending.update(ids)
        previous_role = role
    if pending or previous_role not in {"assistant", "tool"}:
        return None
    # Reject rather than redact replay bytes. Include system/tools and every argument.
    def safe(value):
        if isinstance(value, str):
            return _redact_compaction_text(value) == value
        if isinstance(value, dict):
            return all(safe(k) and safe(v) for k, v in value.items())
        return all(map(safe, value)) if isinstance(value, list) else True
    replay = [agent._cached_system_prompt, agent.tools, prefix]
    if not safe(replay) or len(json.dumps(replay, ensure_ascii=False)) > compressor._SUMMARY_INPUT_MAX_CHARS:
        return None
    from agent.turn_request_assembly import assemble_api_request
    from agent.auxiliary_client import _create_with_progress_once, _validate_llm_response
    from agent.model_metadata import estimate_request_tokens_rough
    request_agent = copy.copy(agent)  # One-shot output/reasoning overrides stay on the live owner.
    request_agent._transport_cache = {agent.api_mode: copy.copy(agent._get_transport())}
    assembled = assemble_api_request(
        request_agent, messages=prefix, current_turn_user_idx=-1, _ext_prefetch_cache=None,
        _plugin_user_context=None, moa_config=None, active_system_prompt=agent._cached_system_prompt,
        original_user_message=None, pending_moa_prepared_request=None, request_logger=logger,
    )
    kwargs = request_agent._build_api_kwargs(assembled.api_messages, tools_for_api=assembled.tools_for_api)
    kwargs["messages"].append({"role": "user", "content": instruction})
    kwargs["tool_choice"] = "none"  # Schemas remain pinned, but summarization cannot execute tools.
    reserve = kwargs.get("max_completion_tokens") or kwargs.get("max_tokens") or compressor.max_summary_tokens
    if (kwargs["model"] != agent.model
            or estimate_request_tokens_rough(kwargs["messages"], tools=kwargs.get("tools")) + reserve >= compressor.context_length):
        return None
    with aux_interrupt_protection():
        return _validate_llm_response(_create_with_progress_once(agent.client, kwargs, "compression"),
                                      "compression", provider=agent.provider, base_url=agent.base_url)
