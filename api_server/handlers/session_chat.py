"""Session chat handlers for the API Server."""

import asyncio
import json
import logging
import re
import time
import uuid
from contextlib import contextmanager
from typing import Any, Optional

from aiohttp import web

from agent.completion_notices.rendering import PROCESS_COMPLETE_DISPLAY_KIND
from api_server.handlers.session_child import adopt_child
from api_server.handlers.session_steer import SteerInbox
from api_server.handlers.sessions import _resolve_live_session_id
from api_server.media import render_assistant_media
from api_server.session_store import attach_session_db

logger = logging.getLogger(__name__)

CHAT_COMPLETIONS_SSE_KEEPALIVE_SECONDS = 15


def _effective_session_model(session: dict[str, Any], body: Optional[dict[str, Any]] = None) -> str:
    body = body or {}
    cfg = session.get("model_config") if isinstance(session, dict) else None
    if isinstance(cfg, str) and cfg.strip():
        try:
            cfg = json.loads(cfg)
        except json.JSONDecodeError:
            cfg = None
    if not isinstance(cfg, dict):
        cfg = {}
    return str(body.get("model") or cfg.get("model") or session.get("model") or "hermes-agent")


def _safe_int(value: Any, default: int = 0) -> int:
    """Coerce usage counters to JSON-safe ints; MagicMock/test doubles become 0."""
    try:
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, (int, float)):
            return int(value)
        if isinstance(value, str) and value.strip():
            return int(float(value))
    except (TypeError, ValueError, OverflowError):
        pass
    return default


def _agent_session_id(agent: Any, fallback: str) -> str:
    """Return the live agent session id after compression rotation, if known."""
    try:
        current = getattr(agent, "session_id", None)
    except Exception:
        current = None
    return current if isinstance(current, str) and current else fallback


@contextmanager
def _session_runtime_context(session: dict[str, Any], session_id: str, *, process_wake: bool = False):
    from gateway.run import _profile_runtime_scope
    from gateway.session_context import clear_session_vars, set_session_vars
    from hermes_cli.profiles import get_profile_dir
    from hermes_constants import get_hermes_home
    from tools.terminal_tool import register_task_env_overrides

    profile = session.get("profile") or session.get("profile_name")
    home = get_profile_dir(profile) if profile else get_hermes_home()
    cwd = str(session.get("cwd") or "")
    tokens = set_session_vars(
        platform="api_server",
        session_id=session_id,
        profile=str(profile or ""),
        cwd=cwd,
        async_delivery=False,
        process_wake=process_wake,
    )
    try:
        # Keep credentials bound through run_conversation and its provider workers,
        # not only while constructing the agent.
        with _profile_runtime_scope(home):
            if cwd:
                register_task_env_overrides(session_id, {"cwd": cwd})
            yield
    finally:
        clear_session_vars(tokens)


async def handle_session_chat(
    request: web.Request,
    *,
    check_auth,
    get_session_db,
    normalize_session_record,
    build_user_content,
    create_agent,
    register_active_session_task=None,
    register_active_session_agent=None,
    unregister_active_session=None,
) -> web.Response:
    """POST /api/sessions/{session_id}/chat -- run a session-aware chat turn."""
    auth_err = check_auth(request)
    if auth_err:
        return auth_err

    accepted_at = time.time()
    requested_session_id = request.match_info["session_id"]
    db = get_session_db()
    session_id = _resolve_live_session_id(db, requested_session_id)
    session = normalize_session_record(db.get_session(session_id))
    if session is None:
        db.ensure_session(session_id, source="web")
        session = normalize_session_record(db.get_session(session_id))
        if session is None:
            session = {"id": session_id, "title": None}

    try:
        body = await request.json()
    except (json.JSONDecodeError, Exception):
        return web.json_response({"error": "Invalid JSON in request body"}, status=400)

    message = body.get("message")
    if not isinstance(message, str):
        return web.json_response({"error": "Missing or invalid 'message' field"}, status=400)

    raw_attachments_sync = body.get("attachments")
    if raw_attachments_sync:
        logger.debug("[chat] Received %d attachment(s): %s",
                     len(raw_attachments_sync),
                     [(a.get("name"), a.get("contentType"), len(a.get("content", "") or a.get("base64", "") or "")) for a in raw_attachments_sync if isinstance(a, dict)])
    session, refusal = await adopt_child(db, session)
    if refusal is not None:
        return refusal
    user_content, persist_text = build_user_content(message, raw_attachments_sync)
    if isinstance(user_content, list):
        logger.debug("[chat] Built multimodal content with %d parts", len(user_content))

    model = _effective_session_model(session, body)
    system_message = body.get("system_message")
    # Agent replay must use the live session transcript only.  Lineage is a
    # display/API concern (`/messages?include_lineage=true`); feeding parent
    # compression sessions back into the model re-inflates compressed chats and
    # can trigger preflight compression on every turn.
    loop = asyncio.get_event_loop()

    def _run():
        worker_started_at = time.time()
        with _session_runtime_context(session, session_id):
            history = db.get_messages_as_conversation(session_id, include_ancestors=False)
            agent = create_agent(
                ephemeral_system_prompt=system_message,
                session_id=session_id,
                profile=session.get("profile"),
            )
            attach_session_db(agent, db)
            if register_active_session_agent is not None:
                try:
                    register_active_session_agent(session_id, agent)
                except Exception:
                    logger.debug("Failed to register active session agent %s", session_id, exc_info=True)
            result = agent.run_conversation(
                user_content,
                conversation_history=history,
                persist_user_message=persist_text,
                persist_user_display_metadata={"performance_turn": {
                    "accepted_at": accepted_at, "queued_at": queued_at,
                    "worker_started_at": worker_started_at}},
                task_id=session_id,
            )
            actual_session_id = _agent_session_id(agent, session_id)
            usage = {
                "input_tokens": _safe_int(getattr(agent, "session_prompt_tokens", 0)),
                "output_tokens": _safe_int(getattr(agent, "session_completion_tokens", 0)),
                "total_tokens": _safe_int(getattr(agent, "session_total_tokens", 0)),
            }
            return result, usage, actual_session_id

    run_task = None
    try:
        import contextvars
        ctx = contextvars.copy_context()
        queued_at = time.time()
        run_task = asyncio.ensure_future(loop.run_in_executor(None, ctx.run, _run))
        if register_active_session_task is not None:
            try:
                register_active_session_task(session_id, run_task)
            except Exception:
                logger.debug("Failed to register active session task %s", session_id, exc_info=True)
        result, usage, actual_session_id = await run_task
    except Exception as e:
        logger.error("Error running session chat for %s: %s", session_id, e, exc_info=True)
        return web.json_response({"error": str(e)}, status=500)
    finally:
        if unregister_active_session is not None:
            try:
                unregister_active_session(session_id, run_task)
            except Exception:
                logger.debug("Failed to unregister active session %s", session_id, exc_info=True)

    return web.json_response({
        "session_id": actual_session_id,
        "continued_from": (
            session_id
            if actual_session_id != session_id
            else requested_session_id if requested_session_id != session_id else None
        ),
        "run_id": f"run_{uuid.uuid4().hex}",
        "model": model,
        "final_response": render_assistant_media(
            result.get("final_response"), role="assistant", session_id=actual_session_id,
            history=db.get_messages(actual_session_id)),
        "completed": result.get("completed", False),
        "partial": result.get("partial", False),
        "interrupted": result.get("interrupted", False),
        "api_calls": result.get("api_calls", 0),
        "messages": result.get("messages", []),
        "last_reasoning": result.get("last_reasoning"),
        "response_previewed": result.get("response_previewed", False),
        "work_receipt": result.get("work_receipt"),
        "usage": usage,
    })


async def handle_session_chat_stream(
    request: web.Request,
    *,
    check_auth,
    get_session_db,
    normalize_session_record,
    build_user_content,
    create_agent,
    cors_headers_for_origin,
    register_active_session_task=None,
    register_active_session_agent=None,
    unregister_active_session=None,
    subagent_event_callback=None,
    executions=None,
    waker=None,
    questions=None,
) -> web.StreamResponse:
    """POST /api/sessions/{session_id}/chat/stream -- stream a session chat turn over SSE."""
    auth_err = check_auth(request)
    if auth_err:
        return auth_err

    accepted_at = time.time()
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON in request body"}, status=400)
    if not isinstance(body, dict) or not isinstance(body.get("message"), str):
        return web.json_response({"error": "Missing or invalid 'message' field"}, status=400)
    if not isinstance(body.get("background", False), bool):
        return web.json_response({"error": "'background' must be a boolean"}, status=400)
    request_id = body.get("request_id")
    if request_id is not None and (not isinstance(request_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", request_id)):
        return web.json_response({"error": "Invalid request_id"}, status=400)
    notice = body.get("notice")  # set by SessionWaker: the message is background results, not the user's
    if notice is not None and not isinstance(notice, str):
        return web.json_response({"error": "Invalid notice"}, status=400)
    message = body["message"]
    detached = body.get("background", False)
    requested_session_id = request.match_info["session_id"]
    db = get_session_db()
    session_id = _resolve_live_session_id(db, requested_session_id)
    session = normalize_session_record(db.get_session(session_id))
    if session is None:
        db.ensure_session(session_id, source="web")
        session = normalize_session_record(db.get_session(session_id)) or {"id": session_id, "title": None}

    session, refusal = await adopt_child(db, session)
    if refusal is not None:
        return refusal

    # Build multimodal content if image attachments are present
    raw_attachments = body.get("attachments")
    if raw_attachments:
        logger.debug("[chat/stream] Received %d attachment(s): %s",
                     len(raw_attachments),
                     [(a.get("name"), a.get("contentType"), len(a.get("content", "") or a.get("base64", "") or "")) for a in raw_attachments if isinstance(a, dict)])
    user_content, persist_text = build_user_content(message, raw_attachments)
    if isinstance(user_content, list):
        logger.debug("[chat/stream] Built multimodal content with %d parts", len(user_content))

    system_message = body.get("system_message")
    # Agent replay must use the live session transcript only.  Lineage is a
    # display/API concern (`/messages?include_lineage=true`); feeding parent
    # compression sessions back into the model re-inflates compressed chats and
    # can trigger preflight compression on every turn.
    history = []
    assistant_message_id = f"msg_asst_{uuid.uuid4().hex}"

    # Note: user message persistence is handled by AIAgent._flush_messages_to_session_db
    # Don't double-persist here or messages will appear twice

    loop = asyncio.get_running_loop()
    stream_q: asyncio.Queue = asyncio.Queue()

    def _encode_sse(event_name: str, payload: dict[str, Any]) -> bytes:
        return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()

    def _queue_event(event_name: str, payload: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(stream_q.put_nowait, _encode_sse(event_name, payload))

    def _tool_map(messages: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        mapping: dict[str, dict[str, Any]] = {}
        for item in messages:
            if item.get("role") != "assistant":
                continue
            for index, tool_call in enumerate(item.get("tool_calls") or []):
                tool_id = tool_call.get("id")
                if not tool_id:
                    continue
                fn = tool_call.get("function") or {}
                raw_args = fn.get("arguments")
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else {}
                except json.JSONDecodeError:
                    parsed_args = raw_args
                mapping[tool_id] = {
                    "tool_name": fn.get("name") or item.get("tool_name") or f"tool_{index + 1}",
                    "args": parsed_args,
                }
        return mapping

    def _result_preview(content: Any, limit: int = 4000) -> str:
        text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        return text[:limit] + ("..." if len(text) > limit else "")

    run_id = f"run_{uuid.uuid4().hex}"

    inbox = SteerInbox(lambda event, payload: _queue_event(event, {"session_id": session_id, "run_id": run_id, **payload}))

    def _on_delta(delta):
        inbox.note_progress()
        if delta and delta != "":
            _queue_event(
                "assistant.delta",
                {"session_id": session_id, "run_id": run_id, "message_id": assistant_message_id, "delta": delta},
            )

    def _on_reasoning(delta):
        inbox.note_progress()
        if delta:
            _queue_event("reasoning.delta", {
                "session_id": session_id, "run_id": run_id,
                "message_id": assistant_message_id, "delta": delta,
            })

    def _on_tool_start(tool_call_id, function_name, function_args):
        from agent.display import build_tool_preview
        inbox.note_progress()
        _queue_event("tool.started", {
            "session_id": session_id,
            "run_id": run_id,
            "tool_call_id": tool_call_id,
            "tool_name": function_name,
            "args": function_args,
            "preview": build_tool_preview(function_name, function_args) or function_name,
        })

    def _on_tool_progress(event_type, name, preview, args, **kwargs):
        if event_type.startswith("subagent."):
            def _publish_subagent():
                event = subagent_event_callback(session_id, event_type, name, **kwargs)
                if event is not None:
                    kind, payload = event
                    _queue_event(kind, {**payload, "session_id": session_id, "run_id": run_id})

            if subagent_event_callback is not None:
                loop.call_soon_threadsafe(_publish_subagent)
            return
        if name == "_thinking":
            _queue_event(
                "tool.progress",
                {"session_id": session_id, "run_id": run_id, "message_id": assistant_message_id, "delta": preview},
            )
            return
        tool_call_id = kwargs.get("tool_call_id", "")
        if event_type == "tool.started":
            # The dedicated start callback carries the actual call id, unlike progress.
            pass
        elif event_type == "tool.arguments.delta":
            _queue_event(event_type, {
                "session_id": session_id, "run_id": run_id,
                "tool_call_id": tool_call_id, "tool_name": name, "delta": kwargs["delta"],
            })
        elif event_type == "tool.completed":
            # tool.completed is handled by _make_tool_complete_callback for consistent
            # tool_call_id and result_preview. Skip here to avoid double-fire.
            pass
        elif event_type == "tool.progress":
            payload = {
                "session_id": session_id,
                "run_id": run_id,
                "tool_call_id": tool_call_id,
                "tool_name": name,
                "preview": preview,
                "args": args,
            }
            if kwargs.get("phase") in {"waiting_for_node", "running"}:
                payload["phase"] = kwargs["phase"]
            _queue_event("tool.progress", payload)

    clarify = {}
    # Only a Web UI chat has someone at a screen that shows the question.
    if questions is not None and session.get("source") == "webui":
        clarify["clarify_callback"] = lambda asked: questions.ask(session_id, asked, lambda event, payload: _queue_event(
            event, {"session_id": session_id, "run_id": run_id, **payload}))

    agent_ref = [None]
    completed_tool_call_ids = set()

    def _make_tool_complete_callback(run_id, loop):
        """Return a tool_complete_callback that pushes tool.completed events to the SSE queue."""
        def _callback(tool_call_id, tool_name, args, function_result):
            logger.info("[TOOL COMPLETE CALLBACK] tool_call_id=%s tool_name=%s", tool_call_id, tool_name)
            try:
                if tool_call_id:
                    completed_tool_call_ids.add(tool_call_id)
                result_preview = ""
                is_error = False
                if isinstance(function_result, dict):
                    result_preview = function_result.get("preview", "") or function_result.get("output_preview", "")
                    is_error = function_result.get("is_error", False) or function_result.get("error", False)
                elif isinstance(function_result, str):
                    result_preview = function_result[:200]
                loop.call_soon_threadsafe(
                    _queue_event,
                    "tool.completed",
                    {
                        "run_id": run_id,
                        "timestamp": time.time(),
                        "tool": tool_name,
                        "tool_name": tool_name,
                        "tool_call_id": tool_call_id,
                        "result_preview": result_preview,
                        "is_error": is_error,
                    }
                )
            except Exception:
                pass
        return _callback

    async def _run_agent_task():
        def _run():
            nonlocal history, session_id, assistant_message_id
            worker_started_at = time.time()
            with _session_runtime_context(session, session_id):
                history = db.get_messages_as_conversation(session_id, include_ancestors=False)
                agent = create_agent(
                    ephemeral_system_prompt=system_message,
                    session_id=session_id,
                    stream_delta_callback=_on_delta,
                    reasoning_callback=_on_reasoning,
                    tool_progress_callback=_on_tool_progress,
                    tool_start_callback=_on_tool_start,
                    tool_complete_callback=_make_tool_complete_callback(run_id, loop),
                    profile=session.get("profile"),
                    **clarify,
                )
                attach_session_db(agent, db)
                agent_ref[0] = agent
                inbox.attach(agent)
                if register_active_session_agent is not None:
                    try:
                        register_active_session_agent(session_id, agent)
                    except Exception:
                        logger.debug("Failed to register active session agent %s", session_id, exc_info=True)
                content, persisted = user_content, persist_text
                while True:
                    if goal_run.stop.is_set():
                        goal_run.pause("interrupted")
                        return {"completed": False, "interrupted": True, "messages": []}
                    with _session_runtime_context(session, session_id, process_wake=waker is not None):
                        result = agent.run_conversation(
                            content, conversation_history=history,
                            persist_user_message=persisted,
                            persist_user_display_kind=PROCESS_COMPLETE_DISPLAY_KIND if notice and content is user_content else None,
                            persist_user_display_metadata={"performance_turn": {
                                "accepted_at": accepted_at, "queued_at": queued_at,
                                "worker_started_at": worker_started_at},
                                **({"display_text": notice} if notice and content is user_content else {})},
                            task_id=session_id,
                        )
                    actual_id = _agent_session_id(agent, session_id)
                    if actual_id != session_id:
                        old_id = session_id
                        session_id = actual_id
                        goal_run.rotate(actual_id)
                        _queue_event("session.created", {
                            "session_id": actual_id, "run_id": run_id,
                            "title": session.get("title") or "New Chat",
                            "parent_session_id": old_id,
                            "session": normalize_session_record(db.get_session(actual_id)),
                        })
                        if register_active_session_task is not None:
                            loop.call_soon_threadsafe(register_active_session_task, actual_id, agent_task)
                        if register_active_session_agent is not None:
                            register_active_session_agent(actual_id, agent)
                    may_continue = not (goal_run.stop.is_set() or result.get("interrupted") or result.get("failed"))
                    steer = inbox.take() if may_continue else None
                    prompt = steer or goal_run.next_prompt(result, _queue_event)
                    if not prompt and may_continue and not goal_run.stop.is_set():
                        prompt = steer = inbox.take(closing=True)
                    if not prompt or goal_run.stop.is_set():
                        if goal_run.stop.is_set():
                            result = {**result, "completed": False, "interrupted": True}
                        return result
                    # A single run lifecycle spans all goal turns: WebUI Lite
                    # closes its upstream as soon as it sees run.completed.
                    _queue_event("assistant.completed", {
                        "session_id": session_id, "run_id": run_id,
                        "message_id": assistant_message_id,
                        "content": render_assistant_media(
                            result.get("final_response") or "", role="assistant", session_id=session_id,
                            history=db.get_messages(session_id)),
                        "completed": True, "partial": False, "interrupted": False,
                        "work_receipt": result.get("work_receipt"),
                    })
                    assistant_message_id = f"msg_asst_{uuid.uuid4().hex}"
                    completed_tool_call_ids.clear()
                    if not steer:
                        _queue_event("goal.continuing", {"session_id": session_id, "run_id": run_id})
                    _queue_event("message.started", {
                        "session_id": session_id, "run_id": run_id,
                        "message": {"id": assistant_message_id, "role": "assistant"},
                    })
                    history = db.get_messages_as_conversation(session_id, include_ancestors=False)
                    content = persisted = prompt

        import contextvars
        ctx = contextvars.copy_context()
        queued_at = time.time()
        try:
            return await loop.run_in_executor(None, ctx.run, _run)
        except Exception:
            goal_run.pause("agent run failed")
            raise
        finally:
            inbox.close()

    from api_server.handlers.session_goal_runner import claim_session_run

    goal_run = claim_session_run(db, session_id)
    if goal_run is None:
        return web.json_response({"error": "Session is actively running"}, status=409)
    started_as = session_id
    goal_run.inbox = inbox
    if waker is not None:
        waker.turn_started(session_id, by_user=notice is None)

    sse_headers = {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }
    origin = request.headers.get("Origin", "")
    cors = cors_headers_for_origin(origin) if origin else None
    if cors:
        sse_headers.update(cors)

    response = None
    if detached:
        from api_server.handlers.session_execution import SessionExecution
        execution = SessionExecution(executions, db, goal_run, run_id,
                                     session.get("profile") or session.get("profile_name") or "", sse_headers, request_id, notice)
    else:
        response = web.StreamResponse(status=200, headers=sse_headers)
        try:
            await response.prepare(request)
        except BaseException:
            goal_run.release()
            raise
    agent_task = asyncio.ensure_future(_run_agent_task())
    # Wake delivery on completion, after already-scheduled callback frames.
    agent_task.add_done_callback(lambda _: loop.call_soon(stream_q.put_nowait, None))
    if register_active_session_task is not None:
        try:
            register_active_session_task(session_id, agent_task)
        except Exception:
            logger.debug("Failed to register active session task %s", session_id, exc_info=True)

    def _release_session():
        if waker is not None:
            waker.turn_ended(started_as, goal_run.session_id, stopped=goal_run.stop.is_set())
        goal_run.release()

    async def _produce(response):
        try:
            try:
                user_message_id = f"msg_user_{uuid.uuid4().hex}"
                await response.write(_encode_sse("session.created", {
                    "session_id": session_id,
                    "run_id": run_id,
                    "title": session.get("title") or "New Chat",
                    "continued_from": requested_session_id if requested_session_id != session_id else None,
                }))
                await response.write(_encode_sse("run.started", {
                    "session_id": session_id,
                    "run_id": run_id,
                    "user_message": {
                        "id": user_message_id,
                        "role": "user",
                        "content": message,
                    },
                }))
                await response.write(_encode_sse("message.started", {
                    "session_id": session_id,
                    "run_id": run_id,
                    "message": {"id": assistant_message_id, "role": "assistant"},
                }))

                last_activity = time.monotonic()
                while True:
                    try:
                        frame = await asyncio.wait_for(
                            stream_q.get(),
                            timeout=max(0.001, CHAT_COMPLETIONS_SSE_KEEPALIVE_SECONDS - (time.monotonic() - last_activity)),
                        )
                    except TimeoutError:
                        # Send periodic keepalive to prevent client/proxy
                        # timeouts during agent init and long LLM API calls.
                        if time.monotonic() - last_activity >= CHAT_COMPLETIONS_SSE_KEEPALIVE_SECONDS:
                            await response.write(b": keepalive\n\n")
                            last_activity = time.monotonic()
                        continue

                    if frame is None:
                        break

                    await response.write(frame)
                    last_activity = time.monotonic()

                try:
                    result = await asyncio.shield(agent_task)
                except Exception as e:
                    logger.error("[session_chat] Agent task failed: %s", e)
                    result = {
                        "messages": [],
                        "final_response": "",
                        "completed": False,
                        "failed": True,
                        "error": str(e),
                    }

                agent = agent_ref[0]
                actual_session_id = _agent_session_id(agent, session_id)
                if actual_session_id != session_id:
                    try:
                        rotated_session = normalize_session_record(db.get_session(actual_session_id)) or {
                            "id": actual_session_id,
                            "session_id": actual_session_id,
                            "title": session.get("title") or "New Chat",
                            "parent_session_id": session_id,
                        }
                    except Exception:
                        rotated_session = {
                            "id": actual_session_id,
                            "session_id": actual_session_id,
                            "title": session.get("title") or "New Chat",
                            "parent_session_id": session_id,
                        }
                    await response.write(_encode_sse("session.created", {
                        "session_id": actual_session_id,
                        "run_id": run_id,
                        "title": rotated_session.get("title") or "New Chat",
                        "parent_session_id": rotated_session.get("parent_session_id") or session_id,
                        "session": rotated_session,
                    }))

                # Some test doubles and older agent paths return tool-call transcripts
                # without invoking the live tool_complete_callback. Backfill missing
                # tool.completed events from the final message list, but do not double-fire
                # calls already seen through the callback path.
                try:
                    tool_lookup = _tool_map(result.get("messages") or [])
                    for item in result.get("messages") or []:
                        if item.get("role") != "tool":
                            continue
                        tool_call_id = item.get("tool_call_id") or ""
                        if tool_call_id and tool_call_id in completed_tool_call_ids:
                            continue
                        meta = tool_lookup.get(tool_call_id, {})
                        await response.write(_encode_sse("tool.completed", {
                            "run_id": run_id,
                            "timestamp": time.time(),
                            "tool": item.get("tool_name") or meta.get("tool_name") or "tool",
                            "tool_name": item.get("tool_name") or meta.get("tool_name") or "tool",
                            "tool_call_id": tool_call_id,
                            "result_preview": _result_preview(item.get("content", ""), limit=4000),
                            "is_error": False,
                        }))
                        if tool_call_id:
                            completed_tool_call_ids.add(tool_call_id)
                except Exception:
                    logger.debug("Failed to backfill tool.completed SSE events", exc_info=True)

                # Auto-generate the session title from the opening user message.
                try:
                    from agent.title_generator import auto_title_session
                    conversation_history = (history or []) + (result.get("messages") or [])
                    user_msg = ""
                    for m in conversation_history:
                        if m.get("role") == "user" and not user_msg:
                            user_msg = m.get("content", "")
                            if isinstance(user_msg, list):
                                text_parts = [p.get("text", "") for p in user_msg if isinstance(p, dict) and p.get("type") == "text"]
                                user_msg = " ".join(text_parts)
                            user_msg = str(user_msg).strip()
                    auto_title_session(
                        session_db=db,
                        session_id=actual_session_id,
                        user_message=user_msg,
                        persistence=db.persistence,
                    )
                except Exception:
                    logger.debug("Auto-title failed for session %s", actual_session_id, exc_info=True)

                # Build usage from agent result
                usage = {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                }
                try:
                    agent = agent_ref[0]
                    if agent is not None:
                        # Use last_prompt_tokens (current turn) instead of session_prompt_tokens (cumulative)
                        last_prompt = 0
                        try:
                            compressor = getattr(agent, "context_compressor", None)
                            last_prompt = _safe_int(getattr(compressor, "last_prompt_tokens", 0))
                        except Exception:
                            last_prompt = _safe_int(getattr(agent, "session_prompt_tokens", 0))
                        if not last_prompt:
                            last_prompt = _safe_int(getattr(agent, "session_prompt_tokens", 0))
                        usage = {
                            "input_tokens": last_prompt,
                            "output_tokens": _safe_int(getattr(agent, "session_completion_tokens", 0)),
                            "total_tokens": _safe_int(getattr(agent, "session_total_tokens", 0)),
                        }
                        logger.info("[session_chat] Agent usage for %s: input=%s output=%s total=%s",
                                   actual_session_id, usage["input_tokens"], usage["output_tokens"], usage["total_tokens"])
                        # Save current prompt tokens to session DB for context gauge.
                        # Also persist cumulative token counters here: the agent loop may
                        # only have canonical input_tokens (excluding cache reads/writes),
                        # while the context gauge needs prompt_tokens as the actual context
                        # size. Keeping both in the session row lets the Web UI recover
                        # from /api/sessions/{id} alone.
                        try:
                            if hasattr(db, "update_token_counts"):
                                db.update_token_counts(
                                    actual_session_id,
                                    input_tokens=_safe_int(getattr(agent, "session_input_tokens", 0)) or usage["input_tokens"],
                                    output_tokens=_safe_int(getattr(agent, "session_output_tokens", 0)) or usage["output_tokens"],
                                    cache_read_tokens=_safe_int(getattr(agent, "session_cache_read_tokens", 0)),
                                    cache_write_tokens=_safe_int(getattr(agent, "session_cache_write_tokens", 0)),
                                    reasoning_tokens=_safe_int(getattr(agent, "session_reasoning_tokens", 0)),
                                    model=getattr(agent, "model", None),
                                    api_call_count=_safe_int(getattr(agent, "session_api_calls", 0)),
                                    absolute=True,
                                )
                            db.update_current_prompt_tokens(actual_session_id, last_prompt)
                            logger.info("[session_chat] Saved current_prompt_tokens=%s for session %s",
                                       last_prompt, actual_session_id)
                        except Exception as e:
                            logger.error("[session_chat] Failed to save token usage/current_prompt_tokens: %s", e)
                except Exception as e:
                    logger.error("[session_chat] Error building usage: %s", e)

                final_content = render_assistant_media(
                    result.get("final_response") or "", role="assistant", session_id=actual_session_id,
                    history=db.get_messages(actual_session_id))
                completed = bool(result.get("completed", False))
                partial = bool(result.get("partial", False))
                interrupted = bool(result.get("interrupted", False))
                failed = bool(result.get("failed", False))
                error_message = str(result.get("error") or final_content or "Agent run failed")

                await response.write(_encode_sse("assistant.completed", {
                    "session_id": actual_session_id,
                    "run_id": run_id,
                    "message_id": assistant_message_id,
                    "content": final_content,
                    "completed": completed,
                    "partial": partial,
                    "interrupted": interrupted,
                    "failed": failed,
                    "error": error_message if failed else None,
                    "work_receipt": result.get("work_receipt"),
                }))
                if failed and not interrupted:
                    await response.write(_encode_sse("run.failed", {
                        "session_id": actual_session_id,
                        "run_id": run_id,
                        "message_id": assistant_message_id,
                        "completed": completed,
                        "partial": partial,
                        "interrupted": interrupted,
                        "failed": True,
                        "error": error_message,
                        "api_calls": result.get("api_calls"),
                        "usage": usage,
                        "work_receipt": result.get("work_receipt"),
                    }))
                else:
                    await response.write(_encode_sse("run.completed", {
                        "session_id": actual_session_id,
                        "run_id": run_id,
                        "message_id": assistant_message_id,
                        "completed": completed,
                        "partial": partial,
                        "interrupted": interrupted,
                        "api_calls": result.get("api_calls"),
                        "usage": usage,
                        "work_receipt": result.get("work_receipt"),
                    }))
                await response.write(_encode_sse("done", {"session_id": actual_session_id, "run_id": run_id, "state": "final"}))
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, OSError, asyncio.CancelledError):
                goal_run.stop.set()
                agent = agent_ref[0]
                if agent is not None:
                    try:
                        agent.interrupt("SSE client disconnected")
                    except Exception:
                        pass
                # Cancelling an executor Future does not stop its worker. Retain the
                # session lease until persistence and the goal loop have really stopped.
                try:
                    await asyncio.shield(agent_task)
                except Exception:
                    logger.debug("Session worker failed during disconnect", exc_info=True)
                goal_run.pause("SSE client disconnected")
                logger.info("Session SSE client disconnected; interrupted session %s", session_id)

            # Ensure response is fully closed for clean SSE termination
            try:
                await response.write_eof()
            except Exception:
                pass
        finally:
            _release_session()
            for alias in goal_run.aliases:
                try:
                    if unregister_active_session is not None:
                        unregister_active_session(alias, agent_task)
                except Exception:
                    logger.debug("Failed to unregister active session %s", alias, exc_info=True)
        return response

    if detached:
        execution.task = asyncio.create_task(execution.execute(_produce))
        return await execution.subscribe(request)
    return await _produce(response)
