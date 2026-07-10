from types import SimpleNamespace
from unittest.mock import patch

from api_server.handlers.sessions import _resolve_session_model_config


def _current_session():
    return {
        "model": "openai/gpt-5",
        "model_config": {
            "model": "openai/gpt-5",
            "provider": "openrouter",
            "base_url": "https://openrouter.ai/api/v1",
            "reasoning_config": {"enabled": True, "effort": "low"},
            "service_tier": "priority",
            "max_tokens": 8192,
            "_branched_from": "parent-session",
            "api_key": "must-not-survive",
        },
    }


def test_reasoning_update_preserves_other_session_runtime_config():
    model, config, error = _resolve_session_model_config(
        {"reasoning_config": {"enabled": True, "effort": "high"}},
        current_session=_current_session(),
    )

    assert error is None
    assert model == "openai/gpt-5"
    assert config == {
        "model": "openai/gpt-5",
        "provider": "openrouter",
        "base_url": "https://openrouter.ai/api/v1",
        "reasoning_config": {"enabled": True, "effort": "high"},
        "service_tier": "priority",
        "max_tokens": 8192,
        "_branched_from": "parent-session",
    }


def test_reasoning_null_only_clears_reasoning_override():
    model, config, error = _resolve_session_model_config(
        {"reasoning_config": None},
        current_session=_current_session(),
    )

    assert error is None
    assert model == "openai/gpt-5"
    assert config is not None
    assert "reasoning_config" not in config
    assert config["service_tier"] == "priority"
    assert config["_branched_from"] == "parent-session"


def test_model_change_keeps_reasoning_and_lifecycle_metadata():
    result = SimpleNamespace(
        success=True,
        new_model="anthropic/claude-sonnet-4",
        target_provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_mode="chat_completions",
        provider_label="OpenRouter",
        resolved_via_alias=False,
    )
    with (
        patch("hermes_cli.config.load_config", return_value={}),
        patch(
            "api_server.handlers.config._current_model_settings",
            return_value={"model": "openai/gpt-5", "provider": "openrouter"},
        ),
        patch("hermes_cli.model_switch.switch_model", return_value=result),
    ):
        model, config, error = _resolve_session_model_config(
            {"model": "anthropic/claude-sonnet-4", "provider": "openrouter"},
            current_session=_current_session(),
        )

    assert error is None
    assert model == "anthropic/claude-sonnet-4"
    assert config is not None
    assert config["reasoning_config"] == {"enabled": True, "effort": "low"}
    assert config["service_tier"] == "priority"
    assert config["_branched_from"] == "parent-session"
    assert "api_key" not in config
