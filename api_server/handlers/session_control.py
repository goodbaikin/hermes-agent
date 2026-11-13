"""Authenticated Web UI controls for persisted session goals."""

from __future__ import annotations

import contextlib
import json
import logging
from typing import Any, Callable, Iterator, Optional

from aiohttp import web

from api_server.handlers.sessions import _resolve_live_session_id
from hermes_cli.goal_snapshot import goal_state_snapshot

logger = logging.getLogger(__name__)

_CONTRACT_FIELDS = (
    "outcome",
    "verification",
    "constraints",
    "boundaries",
    "stop_when",
)
_ALLOWED_GOAL_FIELDS = frozenset({"title", "contract", "max_turns"})
_ALLOWED_ACTIONS = frozenset({"pause", "resume", "clear"})
_WORK_RECEIPT_PREFIX = "work_receipt:"


@contextlib.contextmanager
def _session_profile_scope(session: dict[str, Any]) -> Iterator[None]:
    """Bind goal persistence to the session's profile-specific HERMES_HOME."""
    profile = str(session.get("profile") or session.get("profile_name") or "").strip()
    if not profile:
        yield
        return

    from hermes_cli.profiles import get_profile_dir
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    token = set_hermes_home_override(get_profile_dir(profile))
    try:
        yield
    finally:
        reset_hermes_home_override(token)


def _resolve_session(db: Any, requested_id: str) -> tuple[str, Optional[dict[str, Any]]]:
    resolved_id = _resolve_live_session_id(db, requested_id)
    return resolved_id, db.get_session(resolved_id)


def _is_running(
    callback: Optional[Callable[[str], bool]],
    requested_id: str,
    resolved_id: str,
) -> bool:
    if callback is None:
        return False
    try:
        if callback(resolved_id):
            return True
        return requested_id != resolved_id and bool(callback(requested_id))
    except Exception:
        logger.debug("Session running check failed for %s", resolved_id, exc_info=True)
        return False


def _load_work_receipt(db: Any, session_id: str) -> Optional[dict[str, Any]]:
    if db is None:
        return None
    try:
        raw = db.get_meta(f"{_WORK_RECEIPT_PREFIX}{session_id}")
        if not raw:
            return None
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except (json.JSONDecodeError, TypeError, ValueError):
        logger.debug("Ignoring malformed work receipt for %s", session_id, exc_info=True)
        return None
    except Exception:
        logger.debug("Could not load work receipt for %s", session_id, exc_info=True)
        return None


def _goal_manager(session_id: str):
    from hermes_cli.config import load_config_readonly
    from hermes_cli.goals import DEFAULT_MAX_TURNS, GoalManager

    config = load_config_readonly() or {}
    limit = (config.get("goals") or {}).get("max_turns", DEFAULT_MAX_TURNS)
    if type(limit) is not int or limit < 1:
        limit = DEFAULT_MAX_TURNS
    return GoalManager(session_id=session_id, default_max_turns=limit)


def _control_payload(session_id: str, manager: Any, session_db: Any) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "goal": goal_state_snapshot(manager.state),
        "continuation_prompt": manager.next_continuation_prompt(),
        "work_receipt": _load_work_receipt(session_db, session_id),
    }


def session_goal_is_active(session_db: Any, session_id: str) -> bool:
    """Cheap profile-scoped check used before announcing goal evaluation."""
    session = session_db.get_session(session_id)
    if session is None:
        return False
    with _session_profile_scope(session):
        return _goal_manager(session_id).is_active()


def evaluate_session_goal_after_turn(
    session_db: Any, session_id: str, result: dict[str, Any]
) -> Optional[dict[str, Any]]:
    """Evaluate an explicit Web UI goal after one successful turn.

    This deliberately returns the next prompt instead of starting another turn;
    the browser keeps the user in control of token spend.
    """
    session = session_db.get_session(session_id)
    if session is None:
        return None
    with _session_profile_scope(session):
        manager = _goal_manager(session_id)
        if not manager.is_active():
            return _control_payload(session_id, manager, session_db)
        final_response = result.get("final_response")
        if (
            result.get("completed") is False
            or result.get("failed")
            or result.get("interrupted")
            or not isinstance(final_response, str)
            or not final_response.strip()
        ):
            return _control_payload(session_id, manager, session_db)

        from hermes_cli.goals import count_active_delegations, gather_background_processes

        decision = manager.evaluate_after_turn(
            final_response,
            user_initiated=True,
            background_processes=gather_background_processes(owner_task_id=session_id),
            active_delegations=count_active_delegations(session_id),
        )
        payload = _control_payload(session_id, manager, session_db)
        payload["decision"] = {
            "message": str(decision.get("message") or ""),
            "should_continue": bool(decision.get("should_continue")),
        }
        return payload


def _json_error(message: str, status: int) -> web.Response:
    return web.json_response({"error": message}, status=status)


async def _request_json_object(request: web.Request) -> tuple[Optional[dict[str, Any]], Optional[web.Response]]:
    try:
        body = await request.json()
    except Exception:
        return None, _json_error("Invalid JSON in request body", 400)
    if not isinstance(body, dict):
        return None, _json_error("Request body must be an object", 400)
    return body, None


def _parse_contract(body: dict[str, Any]):
    from hermes_cli.goals import GoalContract

    unknown = set(body) - _ALLOWED_GOAL_FIELDS
    if unknown:
        return None, f"unknown goal field: {sorted(unknown)[0]}"

    title = body.get("title")
    if not isinstance(title, str) or not title.strip():
        return None, "title is required"

    raw_contract = body.get("contract", {})
    if raw_contract is None:
        raw_contract = {}
    if not isinstance(raw_contract, dict):
        return None, "contract must be an object"
    unknown_contract = set(raw_contract) - set(_CONTRACT_FIELDS)
    if unknown_contract:
        return None, f"unknown contract field: {sorted(unknown_contract)[0]}"

    values: dict[str, str] = {}
    for field in _CONTRACT_FIELDS:
        value = raw_contract.get(field, "")
        if value is None:
            value = ""
        if not isinstance(value, str):
            return None, f"contract.{field} must be a string"
        values[field] = value.strip()

    contract = GoalContract(
        outcome=values["outcome"],
        verification=values["verification"],
        constraints=values["constraints"],
        boundaries=values["boundaries"],
        stop_when=values["stop_when"],
    )
    max_turns = body.get("max_turns")
    if max_turns is not None and (type(max_turns) is not int or not 1 <= max_turns <= 100000):
        return None, "max_turns must be an integer from 1 to 100000"
    return (title.strip(), contract, max_turns), None


async def handle_get_session_control(
    request: web.Request,
    *,
    check_auth: Callable[[web.Request], Optional[web.Response]],
    ensure_session_db: Callable[[], Any],
) -> web.Response:
    auth_error = check_auth(request)
    if auth_error:
        return auth_error

    db = ensure_session_db()
    if db is None:
        return _json_error("Session DB unavailable", 503)
    requested_id = request.match_info.get("session_id", "")
    resolved_id, session = _resolve_session(db, requested_id)
    if session is None:
        return _json_error("Session not found", 404)

    try:
        with _session_profile_scope(session):
            manager = _goal_manager(resolved_id)
            payload = _control_payload(resolved_id, manager, db)
        return web.json_response(payload)
    except (OSError, ValueError) as exc:
        return _json_error(str(exc), 400)
    except Exception as exc:
        logger.exception("Error reading session controls for %s", resolved_id)
        return _json_error(str(exc), 500)


async def handle_put_session_goal(
    request: web.Request,
    *,
    check_auth: Callable[[web.Request], Optional[web.Response]],
    ensure_session_db: Callable[[], Any],
    is_session_running: Optional[Callable[[str], bool]] = None,
) -> web.Response:
    auth_error = check_auth(request)
    if auth_error:
        return auth_error

    db = ensure_session_db()
    if db is None:
        return _json_error("Session DB unavailable", 503)
    requested_id = request.match_info.get("session_id", "")
    resolved_id, session = _resolve_session(db, requested_id)
    if session is None:
        return _json_error("Session not found", 404)
    if _is_running(is_session_running, requested_id, resolved_id):
        return _json_error("Session is actively running", 409)

    body, body_error = await _request_json_object(request)
    if body_error:
        return body_error
    parsed, validation_error = _parse_contract(body or {})
    if validation_error:
        return _json_error(validation_error, 400)
    assert parsed is not None
    title, contract, max_turns = parsed

    try:
        with _session_profile_scope(session):
            manager = _goal_manager(resolved_id)
            manager.set(title, contract=contract, max_turns=max_turns)
            payload = _control_payload(resolved_id, manager, db)
        return web.json_response(payload)
    except (OSError, ValueError) as exc:
        return _json_error(str(exc), 400)
    except Exception as exc:
        logger.exception("Error setting session goal for %s", resolved_id)
        return _json_error(str(exc), 500)


async def handle_session_goal_action(
    request: web.Request,
    *,
    check_auth: Callable[[web.Request], Optional[web.Response]],
    ensure_session_db: Callable[[], Any],
    is_session_running: Optional[Callable[[str], bool]] = None,
) -> web.Response:
    auth_error = check_auth(request)
    if auth_error:
        return auth_error

    db = ensure_session_db()
    if db is None:
        return _json_error("Session DB unavailable", 503)
    requested_id = request.match_info.get("session_id", "")
    resolved_id, session = _resolve_session(db, requested_id)
    if session is None:
        return _json_error("Session not found", 404)

    body, body_error = await _request_json_object(request)
    if body_error:
        return body_error
    unknown = set(body or {}) - {"action"}
    if unknown:
        return _json_error(f"unknown action field: {sorted(unknown)[0]}", 400)
    raw_action = (body or {}).get("action")
    action = raw_action.strip().lower() if isinstance(raw_action, str) else ""
    if action not in _ALLOWED_ACTIONS:
        return _json_error("action must be pause, resume, or clear", 400)
    if action == "resume" and _is_running(is_session_running, requested_id, resolved_id):
        return _json_error("Session is actively running", 409)

    try:
        from api_server.handlers.session_goal_runner import _LOCK, _find_run
        with _LOCK, _session_profile_scope(session):
            run = _find_run(db, resolved_id)
            if run is not None and action in {"pause", "clear"}:
                run.stop_reason = "goal " + action
                run.clear_requested = action == "clear"
                run.stop.set()
            manager = _goal_manager(resolved_id)
            if action == "pause":
                manager.pause()
            elif action == "resume":
                manager.resume()
            else:
                manager.clear()
            payload = _control_payload(resolved_id, manager, db)
        return web.json_response(payload)
    except (OSError, ValueError) as exc:
        return _json_error(str(exc), 400)
    except Exception as exc:
        logger.exception("Error applying session goal action for %s", resolved_id)
        return _json_error(str(exc), 500)
