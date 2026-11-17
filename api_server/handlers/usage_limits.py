"""Authenticated, read-only account limits for a session's effective route."""
import asyncio
import math
from datetime import UTC, datetime
from types import SimpleNamespace

from aiohttp import web

from api_server.handlers.sessions import _parse_model_config, _resolve_live_session_id


def _payload(provider, snapshot=None, reason=None):
    from agent.redact import redact_sensitive_text

    def text(value):
        return redact_sensitive_text(value, force=True, redact_url_credentials=True) if value else value

    return {
        "provider": text(provider), "plan": text(snapshot.plan) if snapshot else None,
        "available": bool(snapshot and snapshot.available),
        "fetched_at": (snapshot.fetched_at if snapshot else datetime.now(UTC)).isoformat(),
        "windows": [{
            "label": text(window.label),
            "used_percent": window.used_percent if isinstance(window.used_percent, (int, float))
            and not isinstance(window.used_percent, bool) and math.isfinite(window.used_percent) else None,
            "reset_at": window.reset_at.isoformat() if window.reset_at else None,
            "detail": text(window.detail), "scope": window.scope,
        } for window in snapshot.windows] if snapshot else [],
        "details": [text(detail) for detail in snapshot.details] if snapshot else [],
        "unavailable_reason": reason or ("usage_limits_unavailable" if snapshot and not snapshot.available else None),
    }


def _fetch_session_limits(adapter, session, session_id, requested_id):
    from agent.account_usage import fetch_account_usage
    from agent.account_usage_cache import _identity_id_for, has_account_usage
    from gateway.run import _profile_runtime_scope, _resolve_runtime_agent_kwargs
    from hermes_cli.profiles import get_profile_dir
    from hermes_constants import get_hermes_home

    config = _parse_model_config(session.get("model_config"))
    provider = config.get("provider") or ""
    try:
        profile = session.get("profile") or session.get("profile_name")
        home = get_profile_dir(profile) if profile else get_hermes_home()
        # Bind INSIDE the worker: both config and credentials must belong to this session.
        with _profile_runtime_scope(home):
            agent = next((mapping.get(sid) for mapping in
                          (adapter._active_session_agents, adapter._session_agent_cache)
                          for sid in (session_id, requested_id) if mapping.get(sid) is not None), None)
            if agent is not None:
                provider, base_url, api_key = agent.provider, agent.base_url, agent.api_key
                entry_id = getattr(agent, "_credential_pool_entry_id", None)
            else:
                runtime = adapter._resolve_session_model_override(session) or _resolve_runtime_agent_kwargs()
                provider, base_url, api_key = (runtime.get(key) for key in ("provider", "base_url", "api_key"))
                pool = runtime.get("credential_pool")
                entry_id = pool.entry_id_for_api_key(api_key) if pool is not None else None
            provider = str(provider or "")
            if not has_account_usage(provider):
                return _payload(provider, reason="unsupported_provider")
            if not api_key:
                return _payload(provider, reason="credentials_unavailable")
            # The live key, NOT pool.current(): another session can move the shared cursor.
            identity = _identity_id_for(provider, SimpleNamespace(runtime_api_key=api_key, id=entry_id))
            snapshot = fetch_account_usage(provider, base_url=base_url, api_key=api_key,
                                           read_only=True, identity_id=identity)
            return _payload(provider, snapshot, None if snapshot else "usage_limits_unavailable")
    except Exception:
        # Provider/auth exceptions can contain request URLs, tokens or account identifiers.
        return _payload(provider, reason="usage_limits_unavailable")


async def handle_get_session_usage_limits(request):
    adapter = request.app["api_server_adapter"]
    auth_error = adapter._check_auth(request)
    if auth_error is not None:
        return auth_error
    try:
        db = adapter._ensure_session_db()
        if db is None:
            return web.json_response({"error": "Session DB unavailable"}, status=503)
        requested_id = request.match_info["session_id"]
        session_id = _resolve_live_session_id(db, requested_id)
        session = db.get_session(session_id)
        if session is None:
            return web.json_response({"error": "Session not found"}, status=404)
        payload = await asyncio.to_thread(_fetch_session_limits, adapter, session, session_id, requested_id)
        return web.json_response(payload)
    except Exception:
        return web.json_response({"error": "Usage limits unavailable"}, status=503)


async def handle_get_usage_limits(request):
    """Limits for a not-yet-created session: the landing page's profile and model choice."""
    import json

    from hermes_cli.profiles import get_profile_dir, normalize_profile_name

    adapter = request.app["api_server_adapter"]
    auth_error = adapter._check_auth(request)
    if auth_error is not None:
        return auth_error
    query = request.query
    profile = normalize_profile_name(query.get("profile") or "default")
    try:
        get_profile_dir(profile)
    except ValueError:
        return web.json_response({"error": "Invalid profile"}, status=400)
    config = {key: query[key] for key in ("model", "provider", "base_url", "api_mode") if query.get(key)}
    session = {"profile": profile, "model_config": json.dumps(config)}
    payload = await asyncio.to_thread(_fetch_session_limits, adapter, session, None, None)
    return web.json_response(payload)
