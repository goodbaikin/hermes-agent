import json
import logging
import time
import uuid
from typing import Any, Optional
from aiohttp import web

from agent.model_metadata import estimate_messages_tokens_rough
from api_server.media import render_assistant_media

logger = logging.getLogger(__name__)


def _parse_model_config(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _normalize_session_record(record: dict[str, Any]) -> Optional[dict[str, Any]]:
    if record is None:
        return None
    normalized = dict(record)
    normalized["model_config"] = _parse_model_config(normalized.get("model_config")) or None
    return {
        "id": normalized.get("id") or normalized.get("session_id"),
        "session_id": normalized.get("session_id") or normalized.get("id"),
        "source": normalized.get("source"),
        "user_id": normalized.get("user_id"),
        "model": normalized.get("model"),
        "title": normalized.get("title"),
        "profile": normalized.get("profile") or normalized.get("profile_name"),
        "cwd": normalized.get("cwd"),
        "started_at": normalized.get("started_at"),
        "ended_at": normalized.get("ended_at"),
        "end_reason": normalized.get("end_reason"),
        "message_count": normalized.get("message_count") or 0,
        "tool_call_count": normalized.get("tool_call_count") or 0,
        "input_tokens": normalized.get("input_tokens") or 0,
        "output_tokens": normalized.get("output_tokens") or 0,
        "current_prompt_tokens": normalized.get("current_prompt_tokens") or 0,
        "last_active": normalized.get("last_active"),
        "parent_session_id": normalized.get("parent_session_id"),
        # Stable across compression, unlike the tip id the list shows.
        "lineage_root_id": normalized.get("_lineage_root_id") or normalized.get("id") or normalized.get("session_id"),
        "model_config": normalized.get("model_config"),
    }


def _clean_reasoning_config(value: Any) -> Optional[dict[str, Any]]:
    if not isinstance(value, dict):
        return None
    if value.get("enabled") is False:
        return {"enabled": False}
    from hermes_constants import parse_reasoning_effort
    return parse_reasoning_effort(str(value.get("effort") or ""))


def _clean_model_config(config: dict[str, Any]) -> dict[str, Any]:
    allowed = ("model", "provider", "base_url", "api_mode", "provider_label", "resolved_via_alias")
    cleaned: dict[str, Any] = {
        key: str(config.get(key) or "").strip()
        for key in allowed
        if str(config.get(key) or "").strip()
    }
    reasoning = _clean_reasoning_config(config.get("reasoning_config"))
    if reasoning is not None:
        cleaned["reasoning_config"] = reasoning
    return cleaned


_SECRET_MODEL_CONFIG_KEYS = {
    "api_key",
    "api_key_provider",
    "access_token",
    "auth_token",
    "credential_pool",
    "password",
    "secret",
}


def _preserve_session_model_config(value: Any) -> dict[str, Any]:
    """Keep existing runtime metadata, but never copy credentials."""
    return {
        key: item
        for key, item in _parse_model_config(value).items()
        if key.lower() not in _SECRET_MODEL_CONFIG_KEYS
    }


_PROFILE_DBS: dict[str, Any] = {}


def _profile_dbs(db: Any) -> list[Any]:
    """Read-only DBs of named profiles: their cron jobs write to their own state.db."""
    from pathlib import Path
    from api_server.session_store import ApiSessionDB
    dbs = []
    for path in sorted((Path(db.db_path).parent / "profiles").glob("*/state.db")):
        key = str(path)
        if key not in _PROFILE_DBS:
            try:
                _PROFILE_DBS[key] = ApiSessionDB(db_path=path, read_only=True)
            except Exception:
                logger.debug("Failed to open profile SessionDB %s", path, exc_info=True)
                continue
        dbs.append(_PROFILE_DBS[key])
    return dbs


def _profile_cron_sessions(db: Any, limit: int) -> list[dict[str, Any]]:
    items = []
    for profile_db in _profile_dbs(db):
        try:
            items.extend(profile_db.list_sessions_rich(source="cron", limit=limit))
        except Exception:
            logger.debug("Failed to list cron sessions in %s", profile_db.db_path, exc_info=True)
    return items


def _db_for_session(db: Any, session_id: str) -> tuple[Any, str]:
    """The DB holding ``session_id``: default first, then named profiles' cron sessions."""
    resolved = db.resolve_session_id(session_id) or session_id
    if db.get_session(resolved) is not None:
        return db, resolved
    for profile_db in _profile_dbs(db):
        candidate = profile_db.resolve_session_id(session_id) or session_id
        item = profile_db.get_session(candidate)
        if item is not None and item.get("source") == "cron":
            return profile_db, candidate
    return db, resolved


def _query_bool(value: Any) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _resolve_live_session_id(db: Any, requested_id: str) -> str:
    """Resolve an ID/prefix and project compression ancestors to the live tip."""
    resolved = requested_id
    resolver = getattr(db, "resolve_session_id", None)
    if callable(resolver):
        try:
            candidate = resolver(requested_id)
            if isinstance(candidate, str) and candidate:
                resolved = candidate
        except Exception:
            pass

    tip_resolver = getattr(db, "get_compression_tip", None)
    if callable(tip_resolver):
        try:
            tip = tip_resolver(resolved)
            if isinstance(tip, str) and tip:
                return tip
        except Exception:
            pass
    return resolved


def _lineage_ids(db: Any, session_id: str) -> list[str]:
    if not session_id:
        return []
    if hasattr(db, "_session_lineage_root_to_tip"):
        try:
            ids = db._session_lineage_root_to_tip(session_id)
            if ids:
                return list(ids)
        except Exception:
            logger.debug("Failed to resolve session lineage for %s", session_id, exc_info=True)
    return [session_id]


def _messages_for_lineage(db: Any, session_id: str, order: str = "asc") -> tuple[list[dict[str, Any]], list[str]]:
    ids = _lineage_ids(db, session_id)
    placed: list[tuple[float, int, dict[str, Any]]] = []
    for sid in ids:
        latest = 0.0  # a message is stamped before it is stored, so stamps alone can swap neighbours
        try:
            for msg in db.get_messages(sid, order="asc"):
                latest = max(latest, msg.get("timestamp") or 0)
                placed.append((latest, msg.get("id") or 0, msg))
        except Exception:
            logger.debug("Failed to load lineage messages for %s", sid, exc_info=True)
    items = [msg for _at, _id, msg in sorted(placed, key=lambda entry: entry[:2])]
    if order == "desc":
        items.reverse()
    return items, ids


def _resolve_session_model_config(body: dict[str, Any], current_session: Optional[dict[str, Any]] = None) -> tuple[Optional[str], Optional[dict[str, Any]], Optional[str]]:
    """Resolve a PATCH/POST body into a safe session model override.

    Returns (model, model_config, error). api_key is intentionally never stored.
    """
    raw_cfg = _parse_model_config(body.get("model_config"))
    if body.get("model_config") is None and "model_config" in body:
        return None, None, None

    session_cfg = _preserve_session_model_config((current_session or {}).get("model_config"))
    tier_requested = "service_tier" in body or "service_tier" in raw_cfg
    if tier_requested:
        raw_tier = body["service_tier"] if "service_tier" in body else raw_cfg["service_tier"]
        if raw_tier is None:
            session_cfg.pop("service_tier", None)
        else:
            from agent.fast_mode import parse_exact_service_tier
            if not isinstance(raw_tier, str) or raw_tier.strip().lower() not in {"", "normal", "fast", "priority"}:
                return None, None, "invalid service_tier"
            session_cfg["service_tier"] = parse_exact_service_tier(raw_tier)
    reasoning_requested = "reasoning_config" in body or "reasoning_config" in raw_cfg
    raw_reasoning = (
        body.get("reasoning_config")
        if "reasoning_config" in body
        else raw_cfg.get("reasoning_config", session_cfg.get("reasoning_config"))
    )
    reasoning_config = _clean_reasoning_config(raw_reasoning)
    if raw_reasoning is not None and reasoning_config is None:
        return None, None, "invalid reasoning_config"

    model = str(body.get("model") or raw_cfg.get("model") or "").strip()
    provider = str(body.get("provider") or raw_cfg.get("provider") or "").strip()
    base_url = str(body.get("base_url") or raw_cfg.get("base_url") or "").strip()
    api_mode = str(body.get("api_mode") or raw_cfg.get("api_mode") or "").strip()

    route_requested = any(
        key in body or key in raw_cfg
        for key in ("model", "provider", "base_url", "api_mode")
    )
    if reasoning_requested and reasoning_config is None:
        session_cfg.pop("reasoning_config", None)
    if (reasoning_requested or tier_requested) and not route_requested:
        if reasoning_config is not None:
            session_cfg["reasoning_config"] = reasoning_config
        return (current_session or {}).get("model"), session_cfg or None, None

    if not (model or provider or base_url or api_mode or reasoning_config):
        return None, None, "model, provider, or reasoning_config required"

    try:
        from api_server.handlers.config import _current_model_settings
        from hermes_cli.config import load_config
        from hermes_cli.model_switch import switch_model

        config = load_config()
        current = _current_model_settings(config)
        current_model = str(current.get("model") or "").strip()
        current_provider = str(current.get("provider") or "").strip()
        current_base_url = str(current.get("base_url") or "").strip()
        if session_cfg.get("model"):
            current_model = str(session_cfg.get("model") or "").strip()
        if session_cfg.get("provider"):
            current_provider = str(session_cfg.get("provider") or "").strip()
        if session_cfg.get("base_url"):
            current_base_url = str(session_cfg.get("base_url") or "").strip()

        result = switch_model(
            model or current_model,
            current_provider=current_provider,
            current_model=current_model,
            current_base_url=current_base_url,
            is_global=False,
            explicit_provider=provider,
            user_providers=config.get("providers") or {},
            custom_providers=config.get("custom_providers") or [],
        )
        if result.success:
            resolved = _clean_model_config({
                "model": result.new_model,
                "provider": result.target_provider,
                "base_url": result.base_url,
                "api_mode": result.api_mode,
                "provider_label": result.provider_label,
                "resolved_via_alias": result.resolved_via_alias,
            })
            if base_url:
                resolved["base_url"] = base_url
            if api_mode:
                resolved["api_mode"] = api_mode
            if reasoning_config is not None:
                resolved["reasoning_config"] = reasoning_config
            session_cfg.update(resolved)
            return resolved.get("model"), session_cfg, None
    except Exception as exc:
        logger.debug("Session model switch resolution failed; falling back to runtime provider: %s", exc, exc_info=True)

    # Deliberate fallback: allow provider-backed models that are not yet in the
    # catalog (subscription endpoints often expose new names before models.dev).
    try:
        from hermes_cli.runtime_provider import resolve_runtime_provider
        from hermes_cli.providers import determine_api_mode, get_label
        from hermes_cli.model_normalize import normalize_model_for_provider

        requested_provider = provider or raw_cfg.get("provider") or None
        runtime = resolve_runtime_provider(
            requested=requested_provider,
            explicit_base_url=base_url or None,
            target_model=model or None,
        )
        resolved_provider = str(runtime.get("provider") or requested_provider or "").strip()
        resolved_model = normalize_model_for_provider(model, resolved_provider) if model else model
        resolved_base_url = base_url or str(runtime.get("base_url") or "").strip()
        resolved_api_mode = api_mode or str(runtime.get("api_mode") or "").strip() or determine_api_mode(resolved_provider, resolved_base_url)
        resolved = _clean_model_config({
            "model": resolved_model,
            "provider": resolved_provider,
            "base_url": resolved_base_url,
            "api_mode": resolved_api_mode,
            "provider_label": get_label(resolved_provider),
        })
        if not resolved.get("model"):
            return None, None, "model required"
        if reasoning_config is not None:
            resolved["reasoning_config"] = reasoning_config
        session_cfg.update(resolved)
        return resolved.get("model"), session_cfg, None
    except Exception as exc:
        return None, None, f"Could not resolve session model: {exc}"


async def handle_list_sessions(request: web.Request, *, check_auth, ensure_session_db) -> web.Response:
    auth_err = check_auth(request)
    if auth_err:
        return auth_err
    try:
        db = ensure_session_db()
        if not db:
            return web.json_response({"items": [], "total": 0})
        from api_server.utils import _parse_int
        limit = _parse_int(request.query.get("limit"), 50)
        offset = _parse_int(request.query.get("offset"), 0)
        source = (request.query.get("source") or "").strip() or None
        items = db.list_sessions_rich(source=source, limit=limit, offset=offset)
        total = db.session_count(source=source)
        if source in (None, "cron") and offset == 0:
            extra = _profile_cron_sessions(db, limit)
            total += len(extra)
            items = sorted(items + extra, key=lambda s: s.get("started_at") or 0, reverse=True)[:limit]
        return web.json_response({
            "items": [_normalize_session_record(item) for item in items],
            "total": total,
        })
    except ValueError as e:
        return web.json_response({"error": str(e)}, status=400)
    except Exception as e:
        logger.exception("Error listing sessions")
        return web.json_response({"error": str(e)}, status=500)


async def handle_get_session(request: web.Request, *, check_auth, ensure_session_db) -> web.Response:
    auth_err = check_auth(request)
    if auth_err:
        return auth_err
    try:
        db = ensure_session_db()
        if not db:
            return web.json_response({"error": "Session DB unavailable"}, status=503)
        db, resolved = _db_for_session(db, request.match_info.get("session_id", ""))
        item = db.get_session(resolved)
        if not item:
            return web.json_response({"error": "Session not found"}, status=404)
        normalized = _normalize_session_record(item)
        if normalized and not normalized.get("current_prompt_tokens"):
            try:
                messages = db.get_messages(resolved, order="asc")
                conversation = [
                    {"role": msg.get("role"), "content": msg.get("content") or ""}
                    for msg in messages
                    if msg.get("role") in {"system", "user", "assistant", "tool"}
                ]
                estimated = estimate_messages_tokens_rough(conversation)
                if estimated > 0:
                    normalized["estimated_prompt_tokens"] = estimated
                    normalized["current_prompt_tokens"] = estimated
            except Exception:
                logger.debug("Failed to estimate prompt tokens for %s", resolved, exc_info=True)
        from api_server.handlers.session_child import child_info, is_child
        if normalized and is_child(normalized):
            normalized["subagent"] = child_info(db, normalized)
        return web.json_response({"session": normalized})
    except Exception as e:
        logger.exception("Error getting session")
        return web.json_response({"error": str(e)}, status=500)


async def handle_create_session(request: web.Request, *, check_auth, ensure_session_db) -> web.Response:
    auth_err = check_auth(request)
    if auth_err:
        return auth_err
    try:
        body = await request.json() if request.can_read_body else {}
    except (json.JSONDecodeError, Exception):
        return web.json_response({"error": "Invalid JSON in request body"}, status=400)
    try:
        requested_id = str(body.get("id") or "").strip()
        session_id = requested_id or f"sess_{uuid.uuid4().hex}"
        title = str(body.get("title") or "").strip() or None
        source = str(body.get("source") or "api_server").strip() or "api_server"
        model = str(body.get("model") or "").strip() or None
        model_config = None
        has_model_override = bool(model) or any(
            key in body for key in ("model_config", "provider", "base_url", "api_mode", "reasoning_config", "service_tier")
        )
        if has_model_override:
            resolved_model, resolved_config, err = _resolve_session_model_config(body)
            if err:
                return web.json_response({"error": err}, status=400)
            model = resolved_model
            model_config = resolved_config
        system_prompt = str(body.get("system_prompt") or "").strip() or None
        profile = str(body.get("profile") or "").strip() or None
        cwd = str(body.get("cwd") or "").strip() or None
        db = ensure_session_db()
        if not db:
            return web.json_response({"error": "Session DB unavailable"}, status=503)
        created_id = db.create_session(
            session_id=session_id,
            source=source,
            model=model,
            model_config=model_config,
            system_prompt=system_prompt,
            profile_name=profile,
            cwd=cwd,
        )
        if title:
            try:
                db.set_session_title(created_id, title)
            except Exception:
                pass
        item = db.get_session(created_id) or {"id": created_id, "model": model, "title": title, "source": source, "started_at": time.time()}
        return web.json_response({"session": _normalize_session_record(item)})
    except ValueError as e:
        return web.json_response({"error": str(e)}, status=400)
    except Exception as e:
        logger.exception("Error creating session")
        return web.json_response({"error": str(e)}, status=500)


async def handle_update_session(request: web.Request, *, check_auth, ensure_session_db) -> web.Response:
    auth_err = check_auth(request)
    if auth_err:
        return auth_err
    try:
        db = ensure_session_db()
        if not db:
            return web.json_response({"error": "Session DB unavailable"}, status=503)
        session_id = request.match_info.get("session_id", "")
        resolved = db.resolve_session_id(session_id) or session_id
        body = await request.json() if request.can_read_body else {}
        if "title" in body:
            title = str(body.get("title") or "").strip()
            if not title:
                return web.json_response({"error": "title required"}, status=400)
            ok = db.set_session_title(resolved, title)
            if not ok:
                return web.json_response({"error": "Session not found"}, status=404)
        if "system_prompt" in body:
            db.update_system_prompt(resolved, str(body.get("system_prompt") or "").strip())
        if "end_reason" in body:
            db.end_session(resolved, str(body.get("end_reason") or "updated"))
        if "profile" in body:
            current = db.get_session(resolved)
            if current is None:
                return web.json_response({"error": "Session not found"}, status=404)
            profile = str(body.get("profile") or "").strip() or None
            ok = db.set_session_profile(resolved, profile)
            if not ok:
                return web.json_response({"error": "Session not found"}, status=404)
        if any(key in body for key in ("model", "model_config", "provider", "base_url", "api_mode", "reasoning_config", "service_tier")):
            current = db.get_session(resolved)
            if current is None:
                return web.json_response({"error": "Session not found"}, status=404)
            resolved_model, resolved_config, err = _resolve_session_model_config(body, current_session=current)
            if err:
                return web.json_response({"error": err}, status=400)
            ok = db.update_session_model(resolved, resolved_model, resolved_config)
            if not ok:
                return web.json_response({"error": "Session not found"}, status=404)
        item = db.get_session(resolved)
        if item is None:
            return web.json_response({"error": "Session not found"}, status=404)
        return web.json_response({"session": _normalize_session_record(item)})
    except ValueError as e:
        return web.json_response({"error": str(e)}, status=400)
    except Exception as e:
        logger.exception("Error updating session")
        return web.json_response({"error": str(e)}, status=500)


async def handle_delete_session(request: web.Request, *, check_auth, ensure_session_db) -> web.Response:
    auth_err = check_auth(request)
    if auth_err:
        return auth_err
    try:
        db = ensure_session_db()
        if not db:
            return web.json_response({"error": "Session DB unavailable"}, status=503)
        session_id = request.match_info.get("session_id", "")
        deleted = db.delete_session(session_id)
        if not deleted:
            return web.json_response({"error": "Session not found"}, status=404)
        return web.json_response({"ok": True, "session_id": session_id})
    except Exception as e:
        logger.exception("Error deleting session")
        return web.json_response({"error": str(e)}, status=500)


def _display_messages(items, db, session_ids):
    """Copy assistant display fields only; evidence must come from the row's own session."""
    histories = {}
    displayed = []
    for item in items:
        content = item.get("content")
        sid = item.get("session_id", session_ids[0])
        if (sid in session_ids and item.get("role") == "assistant"
                and isinstance(content, str) and "MEDIA:" in content):
            if sid not in histories:
                histories[sid] = db.get_messages(sid)
            content = render_assistant_media(content, role="assistant", session_id=sid, history=histories[sid])
            item = {**item, "content": content}
        displayed.append(item)
    return displayed


async def handle_get_session_messages(request: web.Request, *, check_auth, ensure_session_db) -> web.Response:
    t_start = time.time()
    auth_err = check_auth(request)
    if auth_err:
        return auth_err
    try:
        db = ensure_session_db()
        if not db:
            return web.json_response({"items": [], "total": 0})
        db, resolved = _db_for_session(db, request.match_info.get("session_id", ""))
        if db.get_session(resolved) is None:
            db.ensure_session(resolved, source="web")
        from api_server.utils import _parse_int
        limit = _parse_int(request.query.get("limit"), None)
        offset = _parse_int(request.query.get("offset"), 0)
        order = request.query.get("order", "asc")  # "asc" | "desc"
        include_lineage = _query_bool(request.query.get("include_lineage"))
        t_db = time.time()
        if include_lineage:
            all_items, lineage = _messages_for_lineage(db, resolved, order=order)
            total = len(all_items)
            items = all_items[offset:]
            if limit is not None:
                items = items[:limit]
        else:
            lineage = None
            items = db.get_messages(resolved, limit=limit, offset=offset, order=order)
            total = db.message_count(resolved)
        t_items = time.time()
        t_total = time.time()
        elapsed = (t_total - t_start) * 1000
        db_elapsed = (t_items - t_db) * 1000
        count_elapsed = (t_total - t_items) * 1000
        if elapsed > 50:
            logger.warning(f"[SLOW MSG] session={resolved} total={elapsed:.0f}ms db={db_elapsed:.0f}ms count={count_elapsed:.0f}ms items={len(items)} limit={limit}")
        payload = {"items": _display_messages(items, db, lineage or [resolved]),
                   "total": total, "limit": limit, "offset": offset}
        if include_lineage:
            payload["lineage"] = lineage
        return web.json_response(payload)
    except Exception as e:
        logger.exception("Error getting session messages")
        return web.json_response({"error": str(e)}, status=500)


async def handle_fork_session(request: web.Request, *, check_auth, ensure_session_db) -> web.Response:
    auth_err = check_auth(request)
    if auth_err:
        return auth_err
    session_id = request.match_info.get("session_id", "")
    db = ensure_session_db()
    original = db.get_session(session_id)
    if original is None:
        return web.json_response({"error": "Session not found"}, status=404)

    try:
        body = await request.json() if request.can_read_body else {}
    except (json.JSONDecodeError, ValueError):
        return web.json_response({"error": "Invalid JSON body"}, status=400)
    if not isinstance(body, dict):
        return web.json_response({"error": "JSON body must be an object"}, status=400)

    messages = db.get_messages(session_id)
    message_id = str(body.get("message_id") or "").strip()
    if message_id:
        target_index = next(
            (i for i, message in enumerate(messages) if str(message.get("id")) == message_id),
            None,
        )
        if target_index is None:
            messages, _ = _messages_for_lineage(db, session_id)
            target_index = next(
                (i for i, message in enumerate(messages) if str(message.get("id")) == message_id),
                None,
            )
        if target_index is None:
            return web.json_response({"error": "Message not found"}, status=404)
        target = messages[target_index]
        if target.get("role") != "assistant" or target.get("tool_calls"):
            return web.json_response({"error": "Message is not a completed assistant response"}, status=400)
        messages = messages[:target_index + 1]

    from persistence.conversation.sessions import parse_model_config
    # The fork keeps the source's model route (minus lineage markers) so it runs, and caches, on the same model.
    model_config = {k: v for k, v in parse_model_config(original.get("model_config")).items()
                    if k not in ("_delegate_from", "_branched_from", "_reset_from")}
    forked_id = f"sess_{uuid.uuid4().hex}"
    try:
        db.create_session(
            session_id=forked_id,
            source=original.get("source") or "api_server",
            model=original.get("model"),
            system_prompt=original.get("system_prompt"),
            user_id=original.get("user_id"),
            parent_session_id=None if message_id else session_id,
            profile=original.get("profile"),
            profile_name=original.get("profile_name"),
            cwd=original.get("cwd"),
            model_config=model_config or None,
        )
        db.copy_tool_pin(session_id, forked_id)
        # Carry the title (and its provenance) so the first post-rewind turn does not re-title it.
        if original.get("title"):
            db.set_session_title(forked_id, db.get_next_title_in_lineage(original["title"]))
            title_source = db.get_session_title_source(session_id)
            if title_source:
                db.set_session_title_source(forked_id, title_source)
        for message in messages:
            db.append_message(
                session_id=forked_id,
                role=message.get("role"),
                content=message.get("content"),
                tool_name=message.get("tool_name"),
                tool_calls=message.get("tool_calls"),
                tool_call_id=message.get("tool_call_id"),
                token_count=message.get("token_count"),
                finish_reason=message.get("finish_reason"),
                reasoning=message.get("reasoning"),
            )
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)

    session = _normalize_session_record(db.get_session(forked_id))
    return web.json_response({"session": session, "forked_from": session_id})


async def handle_rewind_session(request: web.Request, *, check_auth, ensure_session_db,
                                is_session_running) -> web.Response:
    """POST /api/sessions/{session_id}/rewind -- drop every turn after ``message_id`` in this session."""
    auth_err = check_auth(request)
    if auth_err:
        return auth_err
    db = ensure_session_db()
    session_id = request.match_info.get("session_id", "")
    if db.get_session(session_id) is None:
        return web.json_response({"error": "Session not found"}, status=404)
    try:
        body = await request.json() if request.can_read_body else {}
    except (json.JSONDecodeError, ValueError):
        return web.json_response({"error": "Invalid JSON body"}, status=400)
    message_id = body.get("message_id") if isinstance(body, dict) else None
    if type(message_id) is not int:
        return web.json_response({"error": "message_id must be an integer"}, status=400)
    tip = db.get_compression_tip(session_id)
    if is_session_running(session_id) or is_session_running(tip):
        return web.json_response({"error": "Session is running"}, status=409)
    from persistence import CompressionBusy, RewindRefused, TurnLeaseLost
    from persistence.conversation.messages import RewindTargetUnavailable
    try:
        rewound = db.rewind_after(tip, message_id)
    except LookupError:
        return web.json_response({"error": "Message is not in the live history; fork it instead"}, status=400)
    except (CompressionBusy, RewindRefused, RewindTargetUnavailable, TurnLeaseLost) as e:
        return web.json_response({"error": str(e)}, status=409)
    return web.json_response({"ok": True, "session_id": tip, "rewound_count": rewound})


async def handle_search_sessions(request: web.Request, *, check_auth, ensure_session_db) -> web.Response:
    """GET /api/sessions/search -- search messages across sessions."""
    auth_err = check_auth(request)
    if auth_err:
        return auth_err
    query = (request.query.get("q") or "").strip()
    if not query:
        return web.json_response({"error": "Missing query parameter: q"}, status=400)
    try:
        db = ensure_session_db()
        if not db:
            return web.json_response({"items": [], "total": 0})
        from api_server.utils import _parse_int
        limit = _parse_int(request.query.get("limit"), 20)
        offset = _parse_int(request.query.get("offset"), 0)
        session_id = (request.query.get("session_id") or "").strip()
        if session_id:
            db, resolved = _db_for_session(db, session_id)
            results = db.search_session_messages(query, _lineage_ids(db, resolved), limit=limit, offset=offset)
        else:
            results = db.search_messages(query=query, limit=limit, offset=offset)
        return web.json_response({"query": query, "count": len(results), "results": results})
    except ValueError as e:
        return web.json_response({"error": str(e)}, status=400)
    except Exception as e:
        logger.exception("Error searching sessions")
        return web.json_response({"error": str(e)}, status=500)


# ============================================================================
# Discord Alternative — Phase 2: Session Status & Message Diff Sync
# ============================================================================

async def handle_session_status(request: web.Request, *, check_auth, ensure_session_db) -> web.Response:
    """GET /api/sessions/{session_id}/status — observe session state for cross-device sync.

    Returns: last_message_at, message_count, is_streaming, last_message_id
    """
    auth_err = check_auth(request)
    if auth_err:
        return auth_err
    try:
        db = ensure_session_db()
        if not db:
            return web.json_response({"error": "Session DB unavailable"}, status=503)
        session_id = request.match_info.get("session_id", "")
        resolved = db.resolve_session_id(session_id) or session_id
        session = db.get_session(resolved)
        if not session:
            return web.json_response({"error": "Session not found"}, status=404)

        messages = db.get_messages(resolved)
        last_message = messages[-1] if messages else None
        last_message_id = last_message.get("id") if last_message else None
        last_message_at = last_message.get("created_at") if last_message else None

        return web.json_response({
            "session_id": resolved,
            "last_message_at": last_message_at,
            "message_count": len(messages),
            "last_message_id": last_message_id,
            "last_message_role": last_message.get("role") if last_message else None,
        })
    except Exception as e:
        logger.exception("Error getting session status")
        return web.json_response({"error": str(e)}, status=500)


async def handle_session_messages_diff(request: web.Request, *, check_auth, ensure_session_db) -> web.Response:
    """GET /api/sessions/{session_id}/messages?since=message_id — differential sync.

    Returns only messages after the given message_id (exclusive).
    If since is not provided, returns all messages (fallback).
    """
    auth_err = check_auth(request)
    if auth_err:
        return auth_err
    try:
        db = ensure_session_db()
        if not db:
            return web.json_response({"items": [], "total": 0})
        db, resolved = _db_for_session(db, request.match_info.get("session_id", ""))
        if db.get_session(resolved) is None:
            db.ensure_session(resolved, source="web")

        since_id = (request.query.get("since") or "").strip()
        items = db.get_messages(resolved)

        if since_id:
            # Find index of since_id, return messages after it
            found_idx = -1
            for i, msg in enumerate(items):
                if str(msg.get("id", "")) == since_id:
                    found_idx = i
                    break
            if found_idx >= 0:
                items = items[found_idx + 1:]
            # If not found, return all (client may have stale since_id)

        return web.json_response({
            "items": _display_messages(items, db, [resolved]),
            "total": len(items),
            "since": since_id or None,
            "session_id": resolved,
        })
    except Exception as e:
        logger.exception("Error getting session messages diff")
        return web.json_response({"error": str(e)}, status=500)
