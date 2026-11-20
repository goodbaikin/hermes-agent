"""Global WebUI defaults round-trip through the real isolated config store."""
from functools import partial
import json

import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from api_server.handlers import config as handlers
from hermes_cli.config import get_config_path, load_config, save_config


@pytest_asyncio.fixture
async def client(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    save_config({
        "model": {"default": "gpt-5.4", "provider": "openai", "context_length": 12345},
        "agent": {"max_turns": 19, "reasoning_overrides": {"other-model": "low"}},
        "display": {"show_reasoning": True},
    }, strip_defaults=False)
    app = web.Application()
    app.router.add_get("/api/config", partial(handlers.handle_get_config, check_auth=lambda _: None))
    app.router.add_patch("/api/config", partial(handlers.handle_update_config, check_auth=lambda _: None))
    async with TestClient(TestServer(app)) as http:
        yield http


@pytest.mark.asyncio
@pytest.mark.parametrize("raw,expected,speed,expected_speed", [
    ("", "", "", ""), (" HIGH ", "high", " FAST ", "priority"),
    (False, "none", "normal", ""), ("disabled", "none", "cold", "cold"),
    ({"enabled": True, "effort": "low"}, "low", "auto", "auto"), ("typo", "", "typo", ""),
])
async def test_get_normalizes_configured_global_not_model_override(client, raw, expected, speed, expected_speed):
    config = load_config()
    config["agent"].update(reasoning_effort=raw, service_tier=speed,
                           reasoning_overrides={"gpt-5.4": "max"})
    save_config(config)
    response = await client.get("/api/config")
    assert response.status == 200
    data = await response.json()
    assert data["reasoning_effort"] == expected
    assert data["service_tier"] == expected_speed
    assert data["config"]["agent"]["reasoning_effort"] == raw


@pytest.mark.asyncio
@pytest.mark.parametrize("effort", ["", "none", "minimal", "low", "medium", "high", "xhigh", "max"])
async def test_reasoning_patch_roundtrip_and_runtime_resolution(client, effort):
    initial = await (await client.get("/api/config")).json()
    assert initial["reasoning_effort"] == initial["service_tier"] == ""
    response = await client.patch("/api/config", json={"reasoning_effort": "high", "service_tier": "priority"})
    assert response.status == 200
    response = await client.patch("/api/config", json={"reasoning_effort": effort})
    assert response.status == 200
    assert (await response.json())["reasoning_effort"] == effort
    data = await (await client.get("/api/config")).json()
    assert data["reasoning_effort"] == effort
    assert data["service_tier"] == "priority"
    assert load_config()["agent"]["reasoning_effort"] == effort
    assert data["config"]["agent"]["max_turns"] == 19
    assert data["config"]["agent"]["reasoning_overrides"] == {"other-model": "low"}
    assert data["config"]["model"]["context_length"] == 12345
    from hermes_constants import parse_reasoning_effort, resolve_reasoning_config
    assert resolve_reasoning_config(load_config()) == parse_reasoning_effort(effort)


@pytest.mark.asyncio
@pytest.mark.parametrize("tier,expected", [
    ("priority", "priority"), (" FAST ", "priority"), ("auto", "auto"),
    ("cold", "cold"), ("", ""), ("normal", ""),
])
async def test_speed_patch_is_independent_and_resettable(client, tier, expected):
    config = load_config()
    config["agent"].update(reasoning_effort="high", service_tier="priority")
    save_config(config)
    response = await client.patch("/api/config", json={"service_tier": tier})
    assert response.status == 200
    data = await response.json()
    assert data["service_tier"] == expected
    assert data["reasoning_effort"] == "high"
    data = await (await client.get("/api/config")).json()
    assert data["service_tier"] == expected
    assert data["config"]["agent"]["reasoning_effort"] == "high"
    from hermes_cli.cli_config_load import _parse_service_tier_config
    assert _parse_service_tier_config(load_config()["agent"]["service_tier"]) == (expected or None)


@pytest.mark.asyncio
async def test_model_only_patch_preserves_agent_and_unrelated_fields(client):
    config = load_config()
    config["agent"].update(reasoning_effort=False, service_tier="cold")
    save_config(config)
    response = await client.patch("/api/config", json={"model": "replacement", "provider": "openrouter"})
    assert response.status == 200
    data = await response.json()
    assert data["reasoning_effort"] == "none"
    assert data["service_tier"] == "cold"
    saved = load_config()
    assert saved["agent"] == config["agent"]
    assert saved["display"] == config["display"]
    assert saved["model"]["context_length"] == 12345
    assert saved["model"]["default"] == "replacement"


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [
    {"reasoning_effort": "hgih"}, {"reasoning_effort": None},
    {"reasoning_effort": {"effort": "high"}}, {"service_tier": "turbo"},
    {"service_tier": []}, {"service_tier": False},
    {"reasoning_effort": "high", "service_tier": "turbo"},
    {"reasoning_effort": "typo", "service_tier": "priority"}, [], None,
])
async def test_invalid_patch_does_not_partially_save(client, body):
    before = get_config_path().read_bytes()
    if isinstance(body, dict):
        body = {"model": "must-not-save", **body}
    response = await client.patch("/api/config", data=json.dumps(body),
                                  headers={"Content-Type": "application/json"})
    assert response.status == 400
    assert "error" in await response.json()
    assert get_config_path().read_bytes() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("model,provider,url,tier", [
    ("unsupported-model", "openai", "", "priority"),
    ("gpt-5.4", "openrouter", "", "auto"),
    ("gpt-5.4", "openai", "https://proxy.invalid/v1", "cold"),
    ("gpt-5.4", "openai", "", "ultrafast"),
])
async def test_fast_capability_gate_uses_updated_model_route(client, model, provider, url, tier):
    before = get_config_path().read_bytes()
    response = await client.patch("/api/config", json={
        "model": model, "provider": provider, "base_url": url, "service_tier": tier,
    })
    assert response.status == 400
    assert get_config_path().read_bytes() == before


@pytest.mark.asyncio
async def test_ultrafast_uses_shared_capability_gate(client, monkeypatch):
    calls = []

    def supported(model, **kwargs):
        calls.append((model, kwargs))
        return {"service_tier": "ultrafast"}

    monkeypatch.setattr("hermes_cli.models.resolve_fast_mode_overrides", supported)
    response = await client.patch("/api/config", json={"service_tier": "ultrafast"})
    assert response.status == 200
    assert (await response.json())["service_tier"] == "ultrafast"
    assert calls == [("gpt-5.4", {"provider": "openai", "base_url": "", "tier": "ultrafast"})]


@pytest.mark.asyncio
async def test_fast_gate_honors_provider_config_endpoint(client):
    config = load_config()
    config["providers"] = {"openai": {"base_url": "https://proxy.invalid/v1"}}
    save_config(config)
    before = get_config_path().read_bytes()
    response = await client.patch("/api/config", json={"service_tier": "priority"})
    assert response.status == 400
    assert get_config_path().read_bytes() == before
