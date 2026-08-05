import os
from types import SimpleNamespace
from unittest.mock import patch

from agent.codex_runtime import run_codex_backend_compaction
from agent.conversation_compression import compress_context
from agent.transports.codex import ResponsesApiTransport


class _RuntimeAgent:
    def __init__(self):
        self.transport = ResponsesApiTransport()
        self.transport._last_issuer_kind = "openai_codex"
        self.sent = None

    def _get_transport(self):
        return self.transport

    def _build_api_kwargs(self, messages):
        return {
            "model": "gpt-test",
            "instructions": "system",
            "input": [
                {"role": message["role"], "content": message["content"]}
                for message in messages
                if message["role"] != "system"
            ],
            "store": False,
        }

    def _run_codex_stream(self, api_kwargs, interrupt_check=None):
        assert interrupt_check is not None
        self.sent = api_kwargs
        return SimpleNamespace(
            status="completed",
            output=[
                SimpleNamespace(
                    type="compaction",
                    encrypted_content="sealed-history",
                )
            ],
        )


def _make_agent():
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
    agent.api_mode = "codex_responses"
    agent.provider = "openai-codex"
    agent.base_url = "https://chatgpt.com/backend-api/codex"
    agent._base_url_lower = agent.base_url.lower()
    agent._base_url_hostname = "chatgpt.com"
    agent._cached_system_prompt = "system"
    agent.compression_in_place = True
    agent._compression_feasibility_checked = True
    return agent


def test_codex_backend_compaction_sends_trigger_and_returns_sealed_item():
    agent = _RuntimeAgent()

    item = run_codex_backend_compaction(
        agent,
        [{"role": "user", "content": "keep going"}],
        "system",
    )

    assert agent.sent["input"][-1] == {"type": "compaction_trigger"}
    assert item == {
        "type": "compaction",
        "encrypted_content": "sealed-history",
        "_issuer_kind": "openai_codex",
    }


def test_compress_context_uses_native_codex_item(monkeypatch):
    agent = _make_agent()
    generic_calls = []
    agent.context_compressor.compress = lambda *args, **kwargs: generic_calls.append(1)
    monkeypatch.setattr(
        "agent.codex_runtime.run_codex_backend_compaction",
        lambda *_args, **_kwargs: {
            "type": "compaction",
            "encrypted_content": "sealed-history",
            "_issuer_kind": "openai_codex",
        },
    )
    messages = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"}
        for i in range(8)
    ]

    compressed, _ = compress_context(
        agent,
        messages,
        "system",
        approx_tokens=100_000,
    )

    assert generic_calls == []
    assert compressed[-1]["codex_reasoning_items"][0]["type"] == "compaction"
    assert agent.context_compressor.compression_count == 1


def test_compress_context_falls_back_when_native_compaction_fails(monkeypatch):
    agent = _make_agent()
    generic_calls = []

    def _generic(messages, **_kwargs):
        generic_calls.append(1)
        agent.context_compressor._last_compression_made_progress = True
        return [
            {"role": "user", "content": "Hermes summary"},
            {"role": "assistant", "content": "recent reply"},
        ]

    agent.context_compressor.compress = _generic

    def _fail(*_args, **_kwargs):
        raise RuntimeError("unsupported")

    monkeypatch.setattr(
        "agent.codex_runtime.run_codex_backend_compaction",
        _fail,
    )
    messages = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"}
        for i in range(8)
    ]

    compressed, _ = compress_context(
        agent,
        messages,
        "system",
        approx_tokens=100_000,
    )

    assert generic_calls == [1]
    assert compressed[0]["content"] == "Hermes summary"
