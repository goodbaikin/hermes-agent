"""Read-only execution inspector for API-server chat sessions."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, Optional
from urllib.parse import urlsplit, urlunsplit

from aiohttp import web

from api_server.handlers.sessions import (
    _lineage_ids,
    _parse_model_config,
    _resolve_live_session_id,
)


def _number(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return max(0, int(value))
    return 0


def _timestamp(value: Any) -> Optional[float]:
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _metric_number(value: Any) -> Optional[float]:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0 else None


def _union_ms(intervals) -> Optional[int]:
    merged = []
    for start, end in sorted((s, e) for s, e in intervals if s is not None and e is not None and e >= s):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return round(sum(end - start for start, end in merged) * 1000) if merged else None


def _performance(rows: list[Dict[str, Any]], agent: Any, turn: Dict[str, Any]) -> Dict[str, Any]:
    """Allowlisted latest instrumented turn; transcript spans are not execution timers."""
    start_index = next((i for i in range(len(rows) - 1, -1, -1) if rows[i].get("role") == "user"), len(rows))
    rows = rows[start_index:]
    records = []
    timing = {}
    for row in rows:
        metadata = row.get("display_metadata")
        if isinstance(metadata, dict) and isinstance(metadata.get("performance_requests"), list):
            records.extend(metadata["performance_requests"])
        if isinstance(metadata, dict) and isinstance(metadata.get("performance_turn"), dict):
            timing = metadata["performance_turn"]
    pending = getattr(agent, "_performance_pending", None) if agent is not None else None
    if isinstance(pending, list):
        records.extend(pending)
    records = [record for record in records if isinstance(record, dict)]
    latest_id = records[-1].get("turn_id") if records else None
    requests = {}
    token_keys = ("input_tokens", "output_tokens", "reasoning_tokens", "cache_read_tokens", "cache_write_tokens")
    for record in records:
        if record.get("turn_id") != latest_id:
            continue
        item = {key: record.get(key) if isinstance(record.get(key), str) else None for key in
                ("task_id", "turn_id", "request_id", "last_observed_compression_attempt_id")}
        item.update({key: _metric_number(record.get(key)) for key in
                     ("retry_count", "started_at", "ended_at", "duration_ms", "first_model_progress_ms")})
        item["status"] = record.get("status") if record.get("status") in {"pending", "complete", "error"} else "unknown"
        usage = record.get("usage")
        item["usage"] = {key: _metric_number(usage.get(key)) if isinstance(usage, dict) else None for key in token_keys}
        from agent.turn_usage import COMPRESSION_TIMING_FIELDS
        compression = record.get("last_observed_compression_timings")
        item["last_observed_compression_timings"] = {
            key: _metric_number(compression.get(key)) if isinstance(compression, dict) else None
            for key in COMPRESSION_TIMING_FIELDS}
        requests[(item["turn_id"], item["request_id"], item["started_at"])] = item
    attempts = list(requests.values())
    admission = {key: _metric_number(timing.get(key)) for key in
                 ("accepted_at", "queued_at", "worker_started_at", "started_at", "ended_at")}
    queued, worker = admission["queued_at"], admission["worker_started_at"]
    admission["queue_wait_ms"] = round((worker - queued) * 1000) if queued is not None and worker is not None and worker >= queued else None
    return {
        "scope": "latest_instrumented_turn", "requests": attempts,
        "observed_attempt_count": len(attempts),
        "observed_error_count": sum(item["status"] == "error" for item in attempts),
        "known_token_totals": {key: sum(item["usage"][key] for item in attempts if item["usage"][key] is not None)
                               if any(item["usage"][key] is not None for item in attempts) else None for key in token_keys},
        "token_observation_counts": {key: sum(item["usage"][key] is not None for item in attempts) for key in token_keys},
        "tool_recorded_union_ms": _union_ms((t["started_at"], t["completed_at"]) for t in turn["tool_calls"]),
        "tool_execution_union_ms": _union_ms((t.get("execution_started_at"), t.get("execution_ended_at")) for t in turn["tool_calls"]),
        **admission,
        "gaps": ["non_session_chat_admission_timestamps", "abandoned_tool_completion", "provider_internal_retries",
                 "attempts_without_durable_assistant_row", "nonstreaming_first_progress",
                 "responses_bypassing_usage_accounting", "native_codex_app_server_turns", "moa_advisor_fanout"],
    }


def _safe_endpoint(value: Any) -> str:
    """Return an endpoint without credentials, query parameters, or fragments."""
    raw = str(value or "").strip()
    if not raw:
        return ""
    try:
        parsed = urlsplit(raw)
        if not parsed.scheme or not parsed.hostname:
            return ""
        host = parsed.hostname
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        if parsed.port:
            host = f"{host}:{parsed.port}"
        return urlunsplit((parsed.scheme, host, parsed.path.rstrip("/"), "", ""))
    except (TypeError, ValueError):
        return ""


def _effective_reasoning(agent: Any, model_config: Dict[str, Any]) -> Dict[str, Any]:
    value = getattr(agent, "reasoning_config", None) if agent is not None else None
    if not isinstance(value, dict):
        value = model_config.get("reasoning_config")
    if not isinstance(value, dict):
        return {"enabled": None, "effort": "default"}
    if value.get("enabled") is False:
        return {"enabled": False, "effort": "off"}
    return {
        "enabled": True,
        "effort": str(value.get("effort") or "medium"),
    }


def _tool_name(call: Any) -> str:
    if not isinstance(call, dict):
        return "tool"
    fn = call.get("function")
    if isinstance(fn, dict) and fn.get("name"):
        return str(fn["name"])
    return str(call.get("name") or "tool")


def _latest_turn(messages: list[Dict[str, Any]], is_running: bool) -> Dict[str, Any]:
    start_index = -1
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") == "user":
            start_index = index
            break

    turn = messages[start_index:] if start_index >= 0 else []
    started_at = _timestamp(turn[0].get("timestamp")) if turn else None
    finished_at = None
    for message in reversed(turn):
        finished_at = _timestamp(message.get("timestamp"))
        if finished_at is not None:
            break

    results_by_id: Dict[str, Dict[str, Any]] = {}
    unmatched_results: list[Dict[str, Any]] = []
    for message in turn:
        if message.get("role") != "tool":
            continue
        call_id = str(message.get("tool_call_id") or "")
        if call_id:
            results_by_id[call_id] = message
        else:
            unmatched_results.append(message)

    tools = []
    seen_result_ids: set[int] = set()
    for message in turn:
        calls = message.get("tool_calls") or []
        if not isinstance(calls, list):
            continue
        call_started = _timestamp(message.get("timestamp"))
        for call in calls:
            if not isinstance(call, dict):
                continue
            call_id = str(call.get("id") or "")
            name = _tool_name(call)
            result = results_by_id.get(call_id) if call_id else None
            if result is None:
                for candidate in unmatched_results:
                    if id(candidate) in seen_result_ids:
                        continue
                    if str(candidate.get("tool_name") or "") == name:
                        result = candidate
                        break
            status = "running" if is_running else "incomplete"
            completed_at = None
            if result is not None:
                seen_result_ids.add(id(result))
                completed_at = _timestamp(result.get("timestamp"))
                try:
                    from agent.tool_guardrails import classify_tool_failure

                    failed, _ = classify_tool_failure(name, str(result.get("content") or ""))
                except Exception:
                    failed = False
                status = "error" if failed else "complete"
            duration_ms = None
            if call_started is not None and completed_at is not None:
                duration_ms = max(0, round((completed_at - call_started) * 1000))
            metadata = result.get("display_metadata") if result is not None else None
            execution = metadata.get("performance_tool") if isinstance(metadata, dict) else None
            execution = execution if isinstance(execution, dict) else {}
            tools.append({
                "call_id": call_id,
                "name": name,
                "status": status,
                "started_at": call_started,
                "completed_at": completed_at,
                "recorded_span_ms": duration_ms,
                **({"execution_started_at": _metric_number(execution.get("started_at")),
                    "execution_ended_at": _metric_number(execution.get("ended_at"))} if execution else {}),
            })

    elapsed_ms = None
    if started_at is not None and finished_at is not None:
        elapsed_ms = max(0, round((finished_at - started_at) * 1000))

    return {
        "started_at": started_at,
        "finished_at": finished_at,
        "recorded_span_ms": elapsed_ms,
        "message_count": len(turn),
        "tool_calls": tools,
    }


def _execution_context(session: Dict[str, Any], agent: Any) -> Dict[str, Any]:
    profile = str(
        (getattr(agent, "profile", None) if agent is not None else None)
        or session.get("profile")
        or "default"
    )
    workspace = str(getattr(agent, "_workspace", "") or "") if agent is not None else ""
    if not workspace:
        try:
            from agent.agent_init import _resolve_active_workspace

            workspace = _resolve_active_workspace(None, profile) or "default"
        except Exception:
            workspace = "default"

    mode = "extend"
    try:
        from agent.workspace_router import _get_workspace_mode

        mode = _get_workspace_mode()
    except Exception:
        pass

    node_id = "local"
    workdir = ""
    description = ""
    try:
        from agent.workspace_manager import get_workspace_manager

        definition = get_workspace_manager().get_workspace(workspace)
        if definition is not None:
            node_id = str(definition.node_id or "local")
            workdir = str(definition.path_prefixes[0]) if definition.path_prefixes else ""
            description = str(definition.description or "")
    except Exception:
        pass

    connected = node_id == "local"
    platform = "local" if node_id == "local" else ""
    if node_id != "local":
        try:
            from api_server.node_registry import NODE_REGISTRY

            node = NODE_REGISTRY.get(node_id)
            connected = node is not None
            if node is not None:
                platform = str(node.platform or "")
        except Exception:
            connected = False

    return {
        "profile": profile,
        "workspace": workspace,
        "workspace_mode": mode,
        "node_id": node_id,
        "node_connected": connected,
        "node_platform": platform,
        "remote_routing": mode == "replace" and workspace != "default" and node_id != "local",
        "workdir": workdir,
        "description": description,
    }


def build_session_inspector(
    session: Dict[str, Any],
    messages: Iterable[Dict[str, Any]],
    *,
    agent: Any = None,
    is_running: bool = False,
    context_breakdown: Optional[Dict[str, Any]] = None,
    lineage_ids: Optional[list[str]] = None,
) -> Dict[str, Any]:
    """Build a client-safe inspector payload from persisted and live state.

    Tool arguments, tool results, system prompts, and credentials are deliberately
    excluded. The inspector reports structure and counters, not conversation data.
    """
    rows = list(messages)
    model_config = _parse_model_config(session.get("model_config"))
    model = str(
        (getattr(agent, "model", None) if agent is not None else None)
        or model_config.get("model")
        or session.get("model")
        or ""
    )
    provider = str(
        (getattr(agent, "provider", None) if agent is not None else None)
        or model_config.get("provider")
        or ""
    )
    api_mode = str(
        (getattr(agent, "api_mode", None) if agent is not None else None)
        or model_config.get("api_mode")
        or ""
    )
    base_url = (
        (getattr(agent, "base_url", None) if agent is not None else None)
        or model_config.get("base_url")
        or ""
    )

    def counter(row_key: str, agent_key: str) -> int:
        stored = _number(session.get(row_key))
        live = _number(getattr(agent, agent_key, 0)) if agent is not None else 0
        return max(stored, live)

    compressor = getattr(agent, "context_compressor", None) if agent is not None else None
    context_max = _number(
        (context_breakdown or {}).get("context_max")
        or (getattr(compressor, "context_length", 0) if compressor is not None else 0)
    )
    context_used = _number(
        (context_breakdown or {}).get("context_used")
        or (getattr(compressor, "last_prompt_tokens", 0) if compressor is not None else 0)
        or session.get("current_prompt_tokens")
    )
    context_percent = round(context_used / context_max * 100) if context_max else 0

    lineage = list(lineage_ids or [str(session.get("id") or session.get("session_id") or "")])
    handoff_prefixes = (
        "[CONTEXT COMPACTION — REFERENCE ONLY]",
        "[CONTEXT COMPACTION - REFERENCE ONLY]",
        "[CONTEXT SUMMARY]:",
    )
    handoff_count = sum(
        1
        for message in rows
        if isinstance(message.get("content"), str)
        and message["content"].lstrip().startswith(handoff_prefixes)
    )

    latest_turn = _latest_turn(rows, is_running)
    return {
        "session": {
            "id": session.get("id") or session.get("session_id"),
            "title": session.get("title"),
            "source": session.get("source"),
            "started_at": session.get("started_at"),
            "last_active": session.get("last_active"),
            "is_running": bool(is_running),
        },
        "runtime": {
            "model": model,
            "provider": provider,
            "api_mode": api_mode,
            "endpoint": _safe_endpoint(base_url),
            "reasoning": _effective_reasoning(agent, model_config),
            "service_tier": str(model_config.get("service_tier") or ""),
        },
        "execution": _execution_context(session, agent),
        "usage": {
            "input_tokens": counter("input_tokens", "session_input_tokens"),
            "output_tokens": counter("output_tokens", "session_output_tokens"),
            "cache_read_tokens": counter("cache_read_tokens", "session_cache_read_tokens"),
            "cache_write_tokens": counter("cache_write_tokens", "session_cache_write_tokens"),
            "reasoning_tokens": counter("reasoning_tokens", "session_reasoning_tokens"),
            "api_calls": counter("api_call_count", "session_api_calls"),
            "tool_calls": max(_number(session.get("tool_call_count")), sum(
                len(message.get("tool_calls") or [])
                for message in rows
                if isinstance(message.get("tool_calls"), list)
            )),
            "estimated_cost_usd": float(session.get("estimated_cost_usd") or 0),
            "context_used": context_used,
            "context_max": context_max,
            "context_percent": max(0, min(100, context_percent)),
        },
        "context": context_breakdown or {
            "available": False,
            "reason": "live_agent_unavailable",
            "categories": [],
        },
        "latest_turn": latest_turn,
        "performance": _performance(rows, agent, latest_turn),
        "compression": {
            "lineage_length": len([sid for sid in lineage if sid]),
            "continuations": max(0, len([sid for sid in lineage if sid]) - 1),
            "handoff_blocks": handoff_count,
            "observed_count": max(max(0, len([sid for sid in lineage if sid]) - 1), handoff_count),
        },
    }


async def handle_get_session_inspector(
    request: web.Request,
    *,
    check_auth: Callable[[web.Request], Optional[web.Response]],
    ensure_session_db: Callable[[], Any],
    get_agent: Optional[Callable[[str], Any]] = None,
    is_session_running: Optional[Callable[[str], bool]] = None,
) -> web.Response:
    auth_error = check_auth(request)
    if auth_error:
        return auth_error

    db = ensure_session_db()
    if db is None:
        return web.json_response({"error": "Session DB unavailable"}, status=503)

    requested_id = request.match_info.get("session_id", "")
    resolved_id = _resolve_live_session_id(db, requested_id)
    session = db.get_session(resolved_id)
    if session is None:
        return web.json_response({"error": "Session not found"}, status=404)

    messages = db.get_messages(resolved_id, order="asc")
    agent = None
    if get_agent is not None:
        try:
            agent = get_agent(resolved_id) or get_agent(requested_id)
        except Exception:
            agent = None
    running = False
    if is_session_running is not None:
        try:
            running = bool(is_session_running(resolved_id) or is_session_running(requested_id))
        except Exception:
            running = False

    context_breakdown = None
    if agent is not None:
        try:
            from agent.context_breakdown import compute_session_context_breakdown

            try:
                history = db.get_messages_as_conversation(
                    resolved_id,
                    include_ancestors=False,
                )
            except TypeError:
                history = db.get_messages_as_conversation(resolved_id)
            context_breakdown = compute_session_context_breakdown(agent, history)
            context_breakdown["available"] = True
        except Exception:
            context_breakdown = {
                "available": False,
                "reason": "context_breakdown_failed",
                "categories": [],
            }

    payload = build_session_inspector(
        session,
        messages,
        agent=agent,
        is_running=running,
        context_breakdown=context_breakdown,
        lineage_ids=_lineage_ids(db, resolved_id),
    )
    return web.json_response(payload)
