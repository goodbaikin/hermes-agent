"""Usage-limit route contracts: auth, profile/credential isolation and safe JSON."""
import asyncio
import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from aiohttp.test_utils import TestClient, TestServer

from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow
from api_server.server import StandaloneAPIServer
from gateway.config import PlatformConfig
from hermes_constants import get_hermes_home
from api_server.session_store import ApiSessionDB as SessionDB

AUTH = {"Authorization": "Bearer route-secret"}
URL = "/api/sessions/root/usage-limits"
NOW = datetime(2026, 11, 15, tzinfo=UTC)


@pytest_asyncio.fixture
async def limits(tmp_path, monkeypatch):
    monkeypatch.setattr("pm.environments.activate_dependencies", lambda _: None)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    work = home / "profiles" / "work"
    work.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / ".env").write_text("OPENAI_API_KEY=launch-secret\n")
    (work / ".env").write_text("OPENAI_API_KEY=work-secret\n")
    db = SessionDB(home / "state.db")
    db.ensure_session("root", source="web", model="stored-model", profile="work")
    db.ensure_session("tip", source="web", model="stored-model", profile="work")
    monkeypatch.setattr(db, "get_compression_tip", lambda sid: "tip" if sid == "root" else sid)
    server = StandaloneAPIServer(PlatformConfig(enabled=True, extra={"key": "route-secret"}))
    server._session_db, server._port = db, 0
    monkeypatch.setattr(server, "_create_agent", lambda **kw: pytest.fail("must not build an agent"))
    monkeypatch.setattr(server, "_resolve_session_model_override", lambda session: {
        "provider": "openai-codex", "base_url": "https://route.invalid", "api_key": "configured-key"})
    # Exercise connect's real route registration without starting a service listener.
    with patch("api_server.server.web.TCPSite") as site:
        site.return_value.start = AsyncMock()
        site.return_value.stop = AsyncMock()
        assert await server.connect()
    assert server._app is not None
    try:
        async with TestClient(TestServer(server._app)) as client:
            yield server, client, work
    finally:
        for task in server._background_tasks:
            task.cancel()
        await asyncio.gather(*server._background_tasks, return_exceptions=True)
        await server.disconnect()
        server._response_store.close()


@pytest.mark.asyncio
async def test_auth_missing_and_db_failure(limits, monkeypatch):
    server, client, _ = limits
    fetch = NS(called=False)
    monkeypatch.setattr("agent.account_usage.fetch_account_usage", lambda *a, **k: setattr(fetch, "called", True))
    assert (await client.get(URL)).status == 401
    assert (await client.get("/api/sessions/missing/usage-limits", headers=AUTH)).status == 404
    monkeypatch.setattr(server, "_ensure_session_db", lambda: None)
    assert (await client.get(URL, headers=AUTH)).status == 503
    assert not fetch.called


@pytest.mark.asyncio
@pytest.mark.parametrize("live_slot", ["_active_session_agents", "_session_agent_cache"])
async def test_live_route_allowlist_and_worker_scope(limits, monkeypatch, live_slot):
    server, client, work = limits
    main_thread = threading.get_ident()
    live = NS(provider="openai-codex", base_url="https://live.invalid", api_key="live-key",
              _credential_pool_entry_id="live-entry", _credential_pool=NS(current=lambda: pytest.fail("wrong cursor")))
    getattr(server, live_slot)["tip"] = live
    monkeypatch.setattr(server, "_resolve_session_model_override", lambda _: pytest.fail("live route must win"))
    calls = []

    def fetch(provider, **kwargs):
        from agent.secret_scope import get_secret
        assert threading.get_ident() != main_thread
        assert get_hermes_home() == work
        assert get_secret("OPENAI_API_KEY") == "work-secret"
        calls.append((provider, kwargs))
        return AccountUsageSnapshot(provider, "usage_api", NOW, plan="Pro", identity="private-id",
                                    raw={"access_token": "raw-secret"}, details=("Usage report",), windows=(
                                        AccountUsageWindow("Session", 25.5, NOW, "5 hours", "account"),
                                        AccountUsageWindow("Opus", None, None, None, "model")))

    monkeypatch.setattr("agent.account_usage.fetch_account_usage", fetch)
    response = await client.get(URL, headers=AUTH)
    payload = await response.json()
    assert response.status == 200
    assert payload == {"provider": "openai-codex", "plan": "Pro", "available": True,
                       "fetched_at": NOW.isoformat(), "windows": [
                           {"label": "Session", "used_percent": 25.5, "reset_at": NOW.isoformat(),
                            "detail": "5 hours", "scope": "account"},
                           {"label": "Opus", "used_percent": None, "reset_at": None,
                            "detail": None, "scope": "model"}],
                       "details": ["Usage report"], "unavailable_reason": None}
    provider, kwargs = calls.pop()
    assert provider == "openai-codex"
    assert kwargs["base_url"] == "https://live.invalid" and kwargs["api_key"] == "live-key"
    assert kwargs["read_only"] is True and kwargs["identity_id"].startswith("fp:")
    assert not any(secret in json.dumps(payload) for secret in ("private-id", "raw-secret", "live-key", "work-secret"))
    assert get_hermes_home() != work
    assert (await client.post(URL, headers=AUTH)).status == 405


@pytest.mark.asyncio
@pytest.mark.parametrize("state,reason", [("unsupported", "unsupported_provider"), ("missing", "credentials_unavailable"),
                                        ("none", "usage_limits_unavailable"), ("exception", "usage_limits_unavailable"),
                                        ("snapshot", "usage_limits_unavailable")])
async def test_explicit_unavailable(limits, monkeypatch, state, reason):
    server, client, work = limits
    from agent.secret_scope import get_secret

    def resolve(session):
        assert get_hermes_home() == work and get_secret("OPENAI_API_KEY") == "work-secret"
        assert session["id"] == "tip"
        return {"provider": "openai" if state == "unsupported" else "openai-codex",
                "base_url": "https://configured.invalid", "api_key": None if state == "missing" else "private-key"}

    def fetch(provider, **kwargs):
        assert kwargs["base_url"] == "https://configured.invalid" and kwargs["read_only"] is True
        if state == "exception":
            raise RuntimeError("Bearer private-key https://user:password@private.invalid?token=secret")
        return AccountUsageSnapshot(provider, "usage_api", NOW, unavailable_reason="Bearer private-key") if state == "snapshot" else None

    monkeypatch.setattr(server, "_resolve_session_model_override", resolve)
    monkeypatch.setattr("agent.account_usage.fetch_account_usage", fetch)
    response = await client.get(URL, headers=AUTH)
    payload = await response.json()
    assert response.status == 200 and payload["available"] is False
    assert payload["unavailable_reason"] == reason and payload["windows"] == []
    assert datetime.fromisoformat(payload["fetched_at"]).tzinfo is not None
    assert "private-key" not in json.dumps(payload)


@pytest.mark.asyncio
@pytest.mark.parametrize("override", [False, True])
async def test_existing_runtime_resolvers(limits, monkeypatch, override):
    server, client, work = limits
    session = {"id": "tip", "profile": "work", "model": "session-model", "model_config": json.dumps({
        "provider": "openai-codex", "base_url": "https://session.invalid"}) if override else None}
    monkeypatch.setattr(server._session_db, "get_session", lambda sid: session)
    monkeypatch.setattr(server, "_resolve_session_model_override",
                        StandaloneAPIServer._resolve_session_model_override.__get__(server))
    resolved = []

    def resolve(**kwargs):
        assert get_hermes_home() == work
        resolved.append(kwargs)
        return {"provider": "openai-codex", "base_url": "https://default.invalid", "api_key": "route-key"}

    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", resolve)
    monkeypatch.setattr("gateway.run._resolve_runtime_agent_kwargs", resolve)
    def fetch(provider, **kwargs):
        assert kwargs["base_url"] == ("https://session.invalid" if override else "https://default.invalid")
        assert kwargs["api_key"] == "route-key" and kwargs["read_only"] is True
        return AccountUsageSnapshot(provider, "usage_api", NOW, details=("Limits known",))
    monkeypatch.setattr("agent.account_usage.fetch_account_usage", fetch)
    assert (await (await client.get(URL, headers=AUTH)).json())["available"] is True
    assert resolved == ([{"requested": "openai-codex", "explicit_base_url": "https://session.invalid",
                          "target_model": "session-model"}] if override else [{}])


@pytest.mark.asyncio
async def test_landing_route_uses_requested_profile_and_model(limits, monkeypatch):
    server, client, work = limits
    seen = []

    def resolve(session):
        assert get_hermes_home() == work
        seen.append(json.loads(session["model_config"]))
        return {"provider": "openai-codex", "base_url": "https://landing.invalid", "api_key": "landing-key"}

    monkeypatch.setattr(server, "_resolve_session_model_override", resolve)
    monkeypatch.setattr("agent.account_usage.fetch_account_usage",
                        lambda provider, **kw: AccountUsageSnapshot(provider, "usage_api", NOW, details=("ok",)))
    url = "/api/usage-limits?profile=work&provider=openai-codex&model=gpt-x"
    assert (await client.get(url)).status == 401
    assert (await client.get("/api/usage-limits?profile=../x", headers=AUTH)).status == 400
    payload = await (await client.get(url, headers=AUTH)).json()
    assert payload["available"] is True and "landing-key" not in json.dumps(payload)
    assert seen == [{"model": "gpt-x", "provider": "openai-codex"}]
