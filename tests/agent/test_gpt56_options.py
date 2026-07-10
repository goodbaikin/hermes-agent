from types import SimpleNamespace

from agent.agent_init import _apply_gpt56_response_options


def _agent(**overrides):
    values = {
        "model": "gpt-5.6",
        "provider": "openai",
        "base_url": "https://api.openai.com/v1",
        "api_mode": "codex_responses",
        "reasoning_config": {"enabled": True, "effort": "high"},
        "request_overrides": {"service_tier": "priority"},
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_direct_openai_gpt56_options_merge_without_clobbering_existing_overrides():
    agent = _agent()
    _apply_gpt56_response_options(
        agent,
        {
            "agent": {
                "reasoning_mode": "pro",
                "reasoning_context": "all_turns",
                "text_verbosity": "medium",
            }
        },
    )

    assert agent.reasoning_config == {
        "enabled": True,
        "effort": "high",
        "mode": "pro",
        "context": "all_turns",
    }
    assert agent.request_overrides == {
        "service_tier": "priority",
        "extra_body": {"text": {"verbosity": "medium"}},
    }


def test_chatgpt_codex_backend_does_not_receive_public_api_only_options():
    agent = _agent(
        provider="openai-codex",
        base_url="https://chatgpt.com/backend-api/codex",
    )
    original_reasoning = dict(agent.reasoning_config)
    original_overrides = dict(agent.request_overrides)

    _apply_gpt56_response_options(
        agent,
        {
            "agent": {
                "reasoning_mode": "pro",
                "reasoning_context": "all_turns",
                "text_verbosity": "high",
            }
        },
    )

    assert agent.reasoning_config == original_reasoning
    assert agent.request_overrides == original_overrides


def test_openai_named_compatible_relay_does_not_receive_public_api_options():
    agent = _agent(base_url="https://relay.example/v1")
    _apply_gpt56_response_options(
        agent,
        {
            "agent": {
                "reasoning_mode": "pro",
                "reasoning_context": "all_turns",
                "text_verbosity": "high",
            }
        },
    )

    assert agent.reasoning_config == {"enabled": True, "effort": "high"}
    assert agent.request_overrides == {"service_tier": "priority"}


def test_invalid_or_non_gpt56_options_are_ignored():
    agent = _agent(model="gpt-5.5")
    _apply_gpt56_response_options(
        agent,
        {
            "agent": {
                "reasoning_mode": "turbo",
                "reasoning_context": "forever",
                "text_verbosity": "huge",
            }
        },
    )
    assert agent.reasoning_config == {"enabled": True, "effort": "high"}
    assert agent.request_overrides == {"service_tier": "priority"}
