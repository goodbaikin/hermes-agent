import asyncio
import json
import logging
import time
import uuid
from typing import Any, Dict, List, Optional

from aiohttp import web

from api_server.utils import _openai_error


logger = logging.getLogger(__name__)

_MAX_CONCURRENT_RUNS = 10
_RUN_STREAM_TTL = 300
_RUN_STATUS_TTL = 3600


def _approval_event_choices(*, smart_denied: bool, allow_permanent: bool, allow_session: bool = True) -> list[str]:
    if smart_denied or not allow_session:
        return ["once", "deny"]
    if allow_permanent:
        return ["once", "session", "always", "deny"]
    return ["once", "session", "deny"]


def _coerce_request_bool(value: Any, *, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off", ""}:
            return False
    return default


async def handle_runs(
    request: web.Request,
    *,
    adapter: Any,
) -> web.Response:
    """POST /v1/runs -- start an agent run, return run_id immediately."""
    auth_err = adapter._check_auth(request)
    if auth_err:
        return auth_err

    limited = adapter._concurrency_limited_response()
    if limited is not None:
        return limited

    try:
        body = await request.json()
    except Exception:
        return web.json_response(_openai_error("Invalid JSON"), status=400)

    raw_input = body.get("input")
    if not raw_input:
        return web.json_response(_openai_error("Missing 'input' field"), status=400)

    user_message = raw_input if isinstance(raw_input, str) else (raw_input[-1].get("content", "") if isinstance(raw_input, list) else "")
    if not user_message:
        return web.json_response(_openai_error("No user message found in input"), status=400)

    instructions = body.get("instructions")
    previous_response_id = body.get("previous_response_id")

    # Accept explicit conversation_history from the request body.
    conversation_history: List[Dict[str, str]] = []
    raw_history = body.get("conversation_history")
    if raw_history:
        if not isinstance(raw_history, list):
            return web.json_response(
                _openai_error("'conversation_history' must be an array of message objects"),
                status=400,
            )
        for i, entry in enumerate(raw_history):
            if not isinstance(entry, dict) or "role" not in entry or "content" not in entry:
                return web.json_response(
                    _openai_error(f"conversation_history[{i}] must have 'role' and 'content' fields"),
                    status=400,
                )
            conversation_history.append({"role": str(entry["role"]), "content": str(entry["content"])})
        if previous_response_id:
            logger.debug("Both conversation_history and previous_response_id provided; using conversation_history")

    stored_session_id = None
    if not conversation_history and previous_response_id:
        stored = adapter._response_store.get(previous_response_id)
        if stored:
            conversation_history = list(stored.get("conversation_history", []))
            stored_session_id = stored.get("session_id")
            if instructions is None:
                instructions = stored.get("instructions")

    # When input is a multi-message array, extract all but the last
    # message as conversation history (the last becomes user_message).
    # Only fires when no explicit history was provided.
    if not conversation_history and isinstance(raw_input, list) and len(raw_input) > 1:
        for msg in raw_input[:-1]:
            if isinstance(msg, dict) and msg.get("role") and msg.get("content"):
                content = msg["content"]
                if isinstance(content, list):
                    # Flatten multi-part content blocks to text
                    content = " ".join(
                        part.get("text", "") for part in content
                        if isinstance(part, dict) and part.get("type") == "text"
                    )
                conversation_history.append({"role": msg["role"], "content": str(content)})

    run_id = f"run_{uuid.uuid4().hex}"
    session_id = body.get("session_id") or stored_session_id or run_id
    approval_session_key = run_id
    ephemeral_system_prompt = instructions
    loop = asyncio.get_running_loop()
    q: "asyncio.Queue[Optional[Dict]]" = asyncio.Queue()
    created_at = time.time()
    adapter._run_streams[run_id] = q
    adapter._run_streams_created[run_id] = created_at
    adapter._run_approval_sessions[run_id] = approval_session_key

    event_cb = adapter._make_run_event_callback(run_id, loop)

    def _put_event_if_active(event: Optional[Dict]) -> None:
        if adapter._run_streams.get(run_id) is q:
            q.put_nowait(event)

    def _make_tool_complete_callback(run_id, loop):
        """Return a tool_complete_callback that pushes tool.completed events to the run's SSE queue."""
        def _callback(tool_call_id, tool_name, args, function_result):
            try:
                result_preview = ""
                is_error = False
                if isinstance(function_result, dict):
                    result_preview = function_result.get("preview", "") or function_result.get("output_preview", "")
                    is_error = function_result.get("is_error", False) or function_result.get("error", False)
                elif isinstance(function_result, str):
                    result_preview = function_result[:200]
                loop.call_soon_threadsafe(_put_event_if_active, {
                    "event": "tool.completed",
                    "run_id": run_id,
                    "timestamp": time.time(),
                    "tool": tool_name,
                    "tool_name": tool_name,
                    "tool_call_id": tool_call_id,
                    "result_preview": result_preview,
                    "is_error": is_error,
                })
            except Exception:
                pass
        return _callback

    # Also wire stream_delta_callback so message.delta events flow through.
    def _text_cb(delta: Optional[str]) -> None:
        if delta is None:
            return
        if run_id not in adapter._run_streams:
            return
        try:
            loop.call_soon_threadsafe(_put_event_if_active, {
                "event": "message.delta",
                "run_id": run_id,
                "timestamp": time.time(),
                "delta": delta,
            })
        except Exception:
            pass

    _set_run_status(
        adapter,
        run_id,
        "queued",
        created_at=created_at,
        session_id=session_id,
        model=body.get("model", adapter._model_name),
    )

    async def _run_and_close():
        try:
            _set_run_status(adapter, run_id, "running")
            if run_id in adapter._stopping_run_ids:
                _put_event_if_active({
                    "event": "run.cancelled",
                    "run_id": run_id,
                    "timestamp": time.time(),
                })
                _set_run_status(
                    adapter, run_id, "cancelled", last_event="run.cancelled"
                )
                return

            agent = adapter._create_agent(
                ephemeral_system_prompt=ephemeral_system_prompt,
                session_id=session_id,
                stream_delta_callback=_text_cb,
                tool_progress_callback=event_cb,
                tool_complete_callback=_make_tool_complete_callback(run_id, loop),
            )
            adapter._active_run_agents[run_id] = agent

            def _approval_notify(approval_data: Dict[str, Any]) -> None:
                event = dict(approval_data or {})
                if "command" in event:
                    from gateway.run import _redact_approval_command
                    event["command"] = _redact_approval_command(event.get("command"))
                event.update({
                    "event": "approval.request",
                    "run_id": run_id,
                    "timestamp": time.time(),
                    "choices": _approval_event_choices(
                        smart_denied=bool(event.get("smart_denied")),
                        allow_permanent=event.get("allow_permanent") is not False,
                        allow_session=event.get("allow_session") is not False,
                    ),
                })
                _set_run_status(
                    adapter,
                    run_id,
                    "waiting_for_approval",
                    last_event="approval.request",
                )
                try:
                    loop.call_soon_threadsafe(_put_event_if_active, event)
                except Exception:
                    pass

            def _run_sync():
                from gateway.session_context import clear_session_vars, set_session_vars
                from tools.approval import register_gateway_notify, unregister_gateway_notify
                from tools.approval_context import reset_current_session_key, set_current_session_key

                effective_task_id = session_id or run_id
                approval_token = None
                session_tokens = []
                try:
                    approval_token = set_current_session_key(approval_session_key)
                    session_tokens = set_session_vars(
                        platform="api_server",
                        session_key=approval_session_key,
                        session_id=session_id,
                        async_delivery=False,
                    )
                    register_gateway_notify(approval_session_key, _approval_notify)
                    result = agent.run_conversation(
                        user_message=user_message,
                        conversation_history=conversation_history,
                        task_id=effective_task_id,
                    )
                finally:
                    try:
                        unregister_gateway_notify(approval_session_key)
                    finally:
                        if approval_token is not None:
                            reset_current_session_key(approval_token)
                        if session_tokens:
                            clear_session_vars(session_tokens)
                usage = {
                    "input_tokens": getattr(agent, "session_prompt_tokens", 0) or 0,
                    "output_tokens": getattr(agent, "session_completion_tokens", 0) or 0,
                    "total_tokens": getattr(agent, "session_total_tokens", 0) or 0,
                }
                return result, usage

            result, usage = await asyncio.get_running_loop().run_in_executor(None, _run_sync)
            if run_id in adapter._stopping_run_ids:
                _put_event_if_active({
                    "event": "run.cancelled",
                    "run_id": run_id,
                    "timestamp": time.time(),
                })
                _set_run_status(
                    adapter, run_id, "cancelled", last_event="run.cancelled"
                )
            elif isinstance(result, dict) and result.get("failed"):
                error_msg = result.get("error") or "agent run failed"
                _put_event_if_active({
                    "event": "run.failed",
                    "run_id": run_id,
                    "timestamp": time.time(),
                    "error": error_msg,
                })
                _set_run_status(
                    adapter,
                    run_id,
                    "failed",
                    error=error_msg,
                    last_event="run.failed",
                )
            else:
                final_response = result.get("final_response", "") if isinstance(result, dict) else ""
                _put_event_if_active({
                    "event": "run.completed",
                    "run_id": run_id,
                    "timestamp": time.time(),
                    "output": final_response,
                    "usage": usage,
                })
                _set_run_status(
                    adapter,
                    run_id,
                    "completed",
                    output=final_response,
                    usage=usage,
                    last_event="run.completed",
                )
        except asyncio.CancelledError:
            _set_run_status(
                adapter, run_id, "cancelled", last_event="run.cancelled"
            )
            try:
                _put_event_if_active({
                    "event": "run.cancelled",
                    "run_id": run_id,
                    "timestamp": time.time(),
                })
            except Exception:
                pass
            raise
        except Exception as exc:
            logger.exception("[api_server] run %s failed", run_id)
            _set_run_status(
                adapter,
                run_id,
                "failed",
                error=str(exc),
                last_event="run.failed",
            )
            try:
                _put_event_if_active({
                    "event": "run.failed",
                    "run_id": run_id,
                    "timestamp": time.time(),
                    "error": str(exc),
                })
            except Exception:
                pass
        finally:
            try:
                from tools.approval import unregister_gateway_notify
                unregister_gateway_notify(approval_session_key)
            except Exception:
                pass
            try:
                _put_event_if_active(None)
            except Exception:
                pass
            adapter._active_run_agents.pop(run_id, None)
            adapter._active_run_tasks.pop(run_id, None)
            adapter._run_approval_sessions.pop(run_id, None)
            adapter._stopping_run_ids.discard(run_id)

    task = asyncio.create_task(_run_and_close())
    adapter._active_run_tasks[run_id] = task
    try:
        adapter._background_tasks.add(task)
    except TypeError:
        pass
    if hasattr(task, "add_done_callback"):
        task.add_done_callback(adapter._background_tasks.discard)

    return web.json_response({"run_id": run_id, "status": "started"}, status=202)


async def handle_get_run(
    request: web.Request,
    *,
    adapter: Any,
) -> web.Response:
    """GET /v1/runs/{run_id} -- return pollable run status for external UIs."""
    auth_err = adapter._check_auth(request)
    if auth_err:
        return auth_err

    run_id = request.match_info["run_id"]
    status = adapter._run_statuses.get(run_id)
    if status is None:
        return web.json_response(
            _openai_error(f"Run not found: {run_id}", code="run_not_found"),
            status=404,
        )
    return web.json_response(status)


async def handle_run_events(
    request: web.Request,
    *,
    adapter: Any,
) -> web.StreamResponse:
    """GET /v1/runs/{run_id}/events -- SSE stream of structured agent lifecycle events."""
    auth_err = adapter._check_auth(request)
    if auth_err:
        return auth_err

    run_id = request.match_info["run_id"]

    # Allow subscribing slightly before the run is registered (race condition window)
    for _ in range(20):
        if run_id in adapter._run_streams:
            break
        await asyncio.sleep(0.05)
    else:
        return web.json_response(_openai_error(f"Run not found: {run_id}", code="run_not_found"), status=404)

    q = adapter._run_streams[run_id]
    adapter._run_stream_subscribers.add(run_id)

    response = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
    await response.prepare(request)

    try:
        while True:
            try:
                event = await asyncio.wait_for(q.get(), timeout=30.0)
            except asyncio.TimeoutError:
                await response.write(b": keepalive\n\n")
                continue
            if event is None:
                # Run finished -- send final SSE comment and close
                await response.write(b": stream closed\n\n")
                break
            payload = f"data: {json.dumps(event)}\n\n"
            await response.write(payload.encode())
    except Exception as exc:
        logger.debug("[api_server] SSE stream error for run %s: %s", run_id, exc)
    finally:
        adapter._run_stream_subscribers.discard(run_id)
        adapter._run_streams.pop(run_id, None)
        adapter._run_streams_created.pop(run_id, None)

    return response


async def handle_run_approval(
    request: web.Request,
    *,
    adapter: Any,
) -> web.Response:
    """POST /v1/runs/{run_id}/approval -- resolve a pending run approval."""
    auth_err = adapter._check_auth(request)
    if auth_err:
        return auth_err

    run_id = request.match_info["run_id"]
    if run_id not in adapter._run_statuses:
        return web.json_response(
            _openai_error(f"Run not found: {run_id}", code="run_not_found"),
            status=404,
        )

    try:
        body = await request.json()
    except Exception:
        return web.json_response(_openai_error("Invalid JSON"), status=400)

    raw_choice = str(body.get("choice", "")).strip().lower()
    choice = {"approve": "once", "approved": "once", "allow": "once"}.get(
        raw_choice, raw_choice
    )
    if choice not in {"once", "session", "always", "deny"}:
        return web.json_response(
            _openai_error(
                "Invalid approval choice; expected one of: once, session, always, deny",
                code="invalid_approval_choice",
            ),
            status=400,
        )

    approval_session_key = adapter._run_approval_sessions.get(run_id)
    if not approval_session_key:
        return web.json_response(
            _openai_error(
                f"Run has no active approval session: {run_id}",
                code="approval_not_active",
            ),
            status=409,
        )

    resolve_all = (
        _coerce_request_bool(body.get("all"))
        or _coerce_request_bool(body.get("resolve_all"))
    )
    try:
        from tools.approval import resolve_gateway_approval
        resolved = resolve_gateway_approval(
            approval_session_key,
            choice,
            resolve_all=resolve_all,
        )
    except Exception as exc:
        logger.exception("[api_server] approval resolution failed for run %s", run_id)
        return web.json_response(_openai_error(str(exc)), status=500)

    if resolved <= 0:
        return web.json_response(
            _openai_error(
                f"Run has no pending approval: {run_id}",
                code="approval_not_pending",
            ),
            status=409,
        )

    _set_run_status(adapter, run_id, "running", last_event="approval.responded")
    q = adapter._run_streams.get(run_id)
    if q is not None:
        q.put_nowait({
            "event": "approval.responded",
            "run_id": run_id,
            "timestamp": time.time(),
            "choice": choice,
            "resolved": resolved,
        })

    return web.json_response({
        "object": "hermes.run.approval_response",
        "run_id": run_id,
        "choice": choice,
        "resolved": resolved,
    })


async def handle_stop_run(
    request: web.Request,
    *,
    adapter: Any,
) -> web.Response:
    """POST /v1/runs/{run_id}/stop -- interrupt a running agent."""
    auth_err = adapter._check_auth(request)
    if auth_err:
        return auth_err

    run_id = request.match_info["run_id"]
    agent = adapter._active_run_agents.get(run_id)
    task = adapter._active_run_tasks.get(run_id)

    if agent is None and task is None:
        return web.json_response(_openai_error(f"Run not found: {run_id}", code="run_not_found"), status=404)

    _set_run_status(adapter, run_id, "stopping", last_event="run.stopping")
    adapter._stopping_run_ids.add(run_id)

    if agent is not None:
        try:
            agent.interrupt("Stop requested via API")
        except Exception:
            pass

    return web.json_response({"run_id": run_id, "status": "stopping"})


async def sweep_orphaned_runs(adapter: Any) -> None:
    """Periodically expire transport buffers and terminal status records."""
    while True:
        await asyncio.sleep(60)
        sweep_orphaned_runs_once(adapter, time.time())


def sweep_orphaned_runs_once(adapter: Any, now: Optional[float] = None) -> None:
    """Expire old SSE buffers without detaching a still-running executor."""
    if now is None:
        now = time.time()
    stale = [
        run_id
        for run_id, created_at in list(adapter._run_streams_created.items())
        if now - created_at > adapter._RUN_STREAM_TTL
        and run_id not in adapter._run_stream_subscribers
    ]
    for run_id in stale:
        logger.debug("[api_server] sweeping expired run transport %s", run_id)
        task = adapter._active_run_tasks.get(run_id)
        task_done = task is None or task.done()
        if task_done:
            try:
                from tools.approval import unregister_gateway_notify
                approval_session_key = adapter._run_approval_sessions.get(run_id)
                if approval_session_key:
                    unregister_gateway_notify(approval_session_key)
            except Exception:
                pass
        adapter._run_streams.pop(run_id, None)
        adapter._run_streams_created.pop(run_id, None)
        if task_done:
            adapter._active_run_agents.pop(run_id, None)
            adapter._active_run_tasks.pop(run_id, None)
            adapter._run_approval_sessions.pop(run_id, None)
            adapter._stopping_run_ids.discard(run_id)

    stale_statuses = [
        run_id
        for run_id, status in list(adapter._run_statuses.items())
        if status.get("status") in {"completed", "failed", "cancelled"}
        and now - float(status.get("updated_at", 0) or 0) > adapter._RUN_STATUS_TTL
    ]
    for run_id in stale_statuses:
        adapter._run_statuses.pop(run_id, None)


def _set_run_status(
    adapter: Any,
    run_id: str,
    status: str,
    **fields: Any,
) -> Dict[str, Any]:
    """Update pollable run status without exposing private agent objects."""
    now = time.time()
    current = adapter._run_statuses.get(run_id, {})
    current.update({
        "object": "hermes.run",
        "run_id": run_id,
        "status": status,
        "updated_at": now,
    })
    current.setdefault("created_at", fields.pop("created_at", now))
    current.update(fields)
    adapter._run_statuses[run_id] = current
    return current
