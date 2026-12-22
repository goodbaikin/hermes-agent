"""Session Fast overrides: real HTTP/SQLite, standalone factory, and native wire gates."""
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from api_server.server import StandaloneAPIServer
from api_server.session_store import ApiSessionDB as SessionDB


@pytest.fixture
def backend(tmp_path, monkeypatch):
    db = SessionDB(tmp_path / "state.db")
    server = StandaloneAPIServer()
    monkeypatch.setattr(server, "_ensure_session_db", lambda: db)
    monkeypatch.setattr(server, "_check_auth", lambda _: None)
    app = web.Application()
    for method, path, handler in [
        ("POST", "/api/sessions", server._handle_create_session),
        ("PATCH", "/api/sessions/{session_id}", server._handle_update_session),
        ("GET", "/api/sessions/{session_id}", server._handle_get_session),
        ("GET", "/api/available-models", server._handle_available_models),
    ]:
        app.router.add_route(method, path, handler)
    yield server, db, app
    db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", [False, True])
async def test_tier_only_http_persistence_and_validation(backend, nested):
    _, db, app = backend
    def body(value):
        return {"model_config": {"service_tier": value}} if nested else {"service_tier": value}

    async with TestClient(TestServer(app)) as client:
        for value, expected in [("fast", "priority"), ("priority", "priority"),
                                ("normal", ""), ("", ""), (None, None)]:
            response = await client.post("/api/sessions", json=body(value))
            assert response.status == 200
            created = (await response.json())["session"]
            sid = created["id"]
            assert (created["model_config"] or {}).get("service_tier") == expected
            for update, want in [("fast", "priority"), ("normal", ""), (None, None)]:
                response = await client.patch(f"/api/sessions/{sid}", json=body(update))
                assert response.status == 200
                response = await client.get(f"/api/sessions/{sid}")
                saved = (await response.json())["session"]
                assert (saved["model_config"] or {}).get("service_tier") == want
                assert (json.loads(db.get_session(sid)["model_config"] or "{}")) == (saved["model_config"] or {})
        for bad in [False, True, 0, 1, [], {}, "unknown", "auto", "cold", "ultrafast"]:
            for method, path in [(client.post, "/api/sessions"), (client.patch, f"/api/sessions/{sid}")]:
                response = await method(path, json=body(bad))
                assert response.status == 400
        response = await client.patch(f"/api/sessions/{sid}", json={
            "model_config": {"service_tier": "fast"}, "service_tier": "normal",
        })
        assert (await response.json())["session"]["model_config"]["service_tier"] == ""
        db.update_session_model(sid, "gpt-5.6", {
            "service_tier": "priority", "max_tokens": 8192, "_branched_from": "parent", "api_key": "secret",
        })
        for effort in ["xhigh", "max"]:
            response = await client.patch(f"/api/sessions/{sid}", json={"reasoning_config": {"effort": effort}})
            cfg = (await response.json())["session"]["model_config"]
            assert cfg == {"service_tier": "priority", "max_tokens": 8192, "_branched_from": "parent",
                           "reasoning_config": {"enabled": True, "effort": effort}}
        response = await client.patch(f"/api/sessions/{sid}", json=body(None))
        cfg = (await response.json())["session"]["model_config"]
        assert "service_tier" not in cfg and cfg["reasoning_config"]["effort"] == "max"
        response = await client.patch(f"/api/sessions/{sid}", json={"model_config": None})
        cleared = (await response.json())["session"]
        assert cleared["model_config"] is None and cleared["model"] is None


@pytest.mark.parametrize("provider,model,url,expected", [
    ("openai", "gpt-5.6", "https://api.openai.com/v1", {"service_tier": "priority"}),
    ("openai-codex", "gpt-5.6", "https://chatgpt.com/backend-api/codex", {"service_tier": "priority"}),
    ("anthropic", "claude-opus-5", "https://api.anthropic.com", {"speed": "fast"}),
    ("openai", "gpt-5.6", "https://proxy.invalid/v1", {}),
    ("openrouter", "openai/gpt-5.6", "https://openrouter.ai/api/v1", {}),
    ("openai", "gpt-5.3-codex", "https://api.openai.com/v1", {}),
])
def test_standalone_factory_profile_tier_cache_and_wire(backend, monkeypatch, tmp_path, provider, model, url, expected):
    # The runner already selected its interpreter; do not activate the deployed payload.
    monkeypatch.setattr("pm.environments.activate_dependencies", lambda _: None)
    from gateway.run import GatewayRunner
    from hermes_constants import get_hermes_home
    from agent.codex_runtime import _codex_turn_service_tier
    from run_agent import AIAgent

    server, db, _ = backend
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", lambda _: home)
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda: {
        "agent": {"service_tier": "priority" if get_hermes_home() == home else ""},
    })
    base_overrides = {"extra_body": {"keep": True}}
    monkeypatch.setattr("gateway.run._resolve_runtime_agent_kwargs", lambda: {
        "model": model, "provider": provider, "base_url": url, "api_key": "fake",
        "api_mode": "anthropic_messages" if provider == "anthropic" else "codex_responses",
        "request_overrides": base_overrides,
    })
    monkeypatch.setattr("gateway.run._current_max_iterations", lambda: 2)
    monkeypatch.setattr("hermes_cli.tools_config._get_platform_tools", lambda *a: [])
    monkeypatch.setattr(GatewayRunner, "_load_reasoning_config", dict)
    monkeypatch.setattr(GatewayRunner, "_load_fallback_model", lambda: None)
    monkeypatch.setattr("agent.process_bootstrap.OpenAI", MagicMock())
    monkeypatch.setattr("agent.anthropic_adapter.build_anthropic_client", MagicMock())
    monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda **kw: [])
    monkeypatch.setattr("tools.schemas.check_toolset_requirements", dict)
    def construct(**kw):
        agent = AIAgent(**kw, skip_memory=True, skip_context_files=True)
        agent.memory_manager = MagicMock()
        return agent
    monkeypatch.setattr("run_agent.AIAgent", construct)
    db.create_session("fast", source="web", profile_name="test")
    original_home = get_hermes_home()
    fast = server._create_agent(session_id="fast")
    assert get_hermes_home() == original_home
    assert fast.service_tier == "priority"
    assert fast.request_overrides == {**base_overrides, **expected}
    assert base_overrides == {"extra_body": {"keep": True}}
    assert server._create_agent(session_id="fast") is fast
    wire = fast._build_api_kwargs([{"role": "user", "content": "hi"}], tools_for_api=[])
    if provider == "anthropic":
        assert wire["extra_body"]["speed"] == "fast" and "service_tier" not in wire
    else:
        assert wire.get("service_tier") == expected.get("service_tier")
        if provider == "openai-codex":
            assert _codex_turn_service_tier(fast) == "fast"
    client = fast._anthropic_client.messages if provider == "anthropic" else fast.client.responses
    client.create(**wire)
    assert client.create.call_args.kwargs == wire
    db.update_session_model("fast", None, {"service_tier": ""})
    normal = server._create_agent(session_id="fast")
    assert normal is not fast and normal.service_tier == ""
    assert normal.request_overrides == base_overrides
    fast.memory_manager.shutdown_all.assert_called_once()
    db.update_session_model("fast", None, None)
    inherited = server._create_agent(session_id="fast")
    assert inherited is not normal and inherited.service_tier == "priority"
    db.create_session("other", source="web")
    assert server._create_agent(session_id="other").service_tier is None
    if model == "gpt-5.6":
        for effort in ["xhigh", "max"]:
            db.update_session_model("fast", None, {"reasoning_config": {"enabled": True, "effort": effort}})
            agent = server._create_agent(session_id="fast")
            assert agent.reasoning_config["effort"] == effort
            wire = agent._build_api_kwargs([{"role": "user", "content": "hi"}], [])
            assert wire["reasoning"]["effort"] == effort


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "openai-api", "openai-codex", "anthropic", "openrouter"])
async def test_model_capabilities_are_native_and_not_cached_per_route(backend, monkeypatch, provider):
    from api_server.handlers import config
    from agent.reasoning_effort import codex_supported_efforts

    _, _, app = backend
    models = ["gpt-5.4", "gpt-5.6", "gpt-5.3-codex"] if provider.startswith("openai") else ["claude-opus-5"]
    settings = {"model": {"provider": provider, "base_url": ""}}
    monkeypatch.setattr(config, "load_config", lambda: settings)
    monkeypatch.setattr(config, "curated_models_for_provider", lambda _: [(m, m) for m in models])
    monkeypatch.setattr(config, "_get_model_context_window", lambda *a, **kw: 100)
    monkeypatch.setattr(config, "list_available_providers", list)
    monkeypatch.setattr(config, "_models_cache", {})
    monkeypatch.setattr(config, "_models_cache_at", {})
    monkeypatch.setattr(config, "_providers_cache", None)
    async with TestClient(TestServer(app)) as client:
        for proxy in [False, True, False]:
            settings["model"]["base_url"] = "https://proxy.invalid/v1" if proxy else ""
            response = await client.get("/api/available-models")
            assert response.status == 200
            entries = (await response.json())["models"]
            for entry in entries:
                assert entry["supports_fast_mode"] is (not proxy and provider != "openrouter" and entry["id"] != "gpt-5.3-codex")
                if provider.startswith("openai"):
                    assert entry["reasoning_efforts"] == list(codex_supported_efforts(entry["id"]))
                else:
                    assert "reasoning_efforts" not in entry
            assert all("supports_fast_mode" not in m for m in config._models_cache[provider]["models"])


@pytest.mark.asyncio
async def test_named_custom_providers_are_listed_with_their_configured_models(backend, monkeypatch):
    from agent import model_metadata
    from api_server.handlers import config
    from hermes_cli import runtime_provider

    _, _, app = backend
    monkeypatch.setattr(config, "load_config", lambda: {
        "model": {"provider": "openrouter"},
        "custom_providers": [{
            "name": "strata", "base_url": "http://strata.invalid/v1",
            "models": {"pinned": {"context_length": 131072}, "live": {}},
        }],
    })
    monkeypatch.setattr(runtime_provider, "resolve_runtime_provider", lambda **_: {
        "provider": "custom", "base_url": "http://strata.invalid/v1", "api_key": "k",
    })
    monkeypatch.setattr(model_metadata, "fetch_endpoint_model_metadata", lambda *a, **kw: {"live": {"context_length": 524288}})
    monkeypatch.setattr(config, "curated_models_for_provider", lambda _: [])
    monkeypatch.setattr(config, "list_available_providers", list)
    monkeypatch.setattr(config, "_models_cache", {})
    monkeypatch.setattr(config, "_models_cache_at", {})
    monkeypatch.setattr(config, "_providers_cache", None)
    async with TestClient(TestServer(app)) as client:
        for provider, models in [("openrouter", []), ("custom:strata", [("pinned", 131072), ("live", 524288)])]:
            response = await client.get("/api/available-models", params={"provider": provider})
            data = await response.json()
            assert [p["id"] for p in data["providers"]] == ["custom:strata"]
            assert [(m["id"], m["context_window"]) for m in data["models"]] == models
