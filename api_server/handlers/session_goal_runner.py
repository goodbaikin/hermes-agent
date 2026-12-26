"""One bounded standing-goal run per API session (including compression aliases)."""
from __future__ import annotations

import threading

from api_server.handlers.session_control import _control_payload, _goal_manager, _session_profile_scope
from api_server.handlers.sessions import _resolve_live_session_id

_RUNS = {}
_LOCK = threading.Lock()


class SessionGoalRun:
    def __init__(self, db, session_id):
        self.db = db
        self.session_id = session_id
        self.aliases = {session_id}
        self.stop = threading.Event()
        self.stop_reason = "interrupted"
        self.clear_requested = False
        self.inbox = None  # SteerInbox of the run, set by the chat handler

    def rotate(self, session_id):
        with _LOCK:
            self.session_id = session_id
            self.aliases.add(session_id)
            _RUNS[(id(self.db), session_id)] = self

    def release(self):
        with _LOCK:
            for session_id in self.aliases:
                if _RUNS.get((id(self.db), session_id)) is self:
                    del _RUNS[(id(self.db), session_id)]

    def pause(self, reason):
        with _LOCK:
            session_id = _resolve_live_session_id(self.db, self.session_id)
            session = self.db.get_session(session_id) or {}
            with _session_profile_scope(session):
                manager = _goal_manager(session_id)
                if self.clear_requested:
                    manager.clear()
                elif manager.is_active():
                    manager.pause(reason)

    def next_prompt(self, result, publish):
        """Use the shared judge, gates, budget and lazy wait barriers, off-loop."""
        session = self.db.get_session(self.session_id) or {}
        with _session_profile_scope(session):
            manager = _goal_manager(self.session_id)
            if not manager.is_active():
                publish("session.control.updated", _control_payload(self.session_id, manager, self.db))
                return None
            if self.stop.is_set() or result.get("interrupted"):
                self.pause(self.stop_reason)
                manager = _goal_manager(self.session_id)
                publish("session.control.updated", _control_payload(self.session_id, manager, self.db))
                return None
            if (not result.get("completed") or result.get("failed") or result.get("partial")
                    or not str(result.get("final_response") or "").strip()):
                self.pause("turn did not complete successfully")
                manager = _goal_manager(self.session_id)
                publish("session.control.updated", _control_payload(self.session_id, manager, self.db))
                return None
            from hermes_cli.goals import count_active_delegations, gather_background_processes

            publish("goal.evaluating", {"session_id": self.session_id})
            decision = manager.evaluate_after_turn(
                result["final_response"], user_initiated=True,
                background_processes=gather_background_processes(owner_task_id=self.session_id),
                active_delegations=count_active_delegations(self.session_id),
            )
            if self.stop.is_set():
                # Apply control again after a judge that may have saved stale state.
                self.pause(self.stop_reason)
                manager = _goal_manager(self.session_id)
            state = manager.state
            if (state is not None and manager.is_active()
                    and decision.get("verdict") in {"wait", "waiting"}
                    and state.turns_used >= state.max_turns):
                decision = manager._budget_pause(state, "wait", decision.get("reason", ""))
            payload = _control_payload(self.session_id, manager, self.db)
            payload["decision"] = decision
            publish("session.control.updated", payload)
            if self.stop.is_set():
                return None
            while manager.is_active() and manager.is_waiting():
                if self.inbox is not None and self.inbox.waiting:
                    return None  # the user wrote meanwhile: the caller runs that as the next turn
                if self.stop.wait(1):
                    self.pause(self.stop_reason)
                    manager = _goal_manager(self.session_id)
                    publish("session.control.updated", _control_payload(self.session_id, manager, self.db))
                    return None
                # Reload so persistent pause/clear is respected while parked.
                manager = _goal_manager(self.session_id)
            if not manager.is_active():
                return None
            if decision.get("should_continue"):
                return decision.get("continuation_prompt") or manager.next_continuation_prompt()
            if decision.get("verdict") in {"wait", "waiting"}:
                # WAIT counted the completed turn; waking must not judge/count it again.
                return manager.next_continuation_prompt()
            return None


def _find_run(db, session_id):
    current, seen = session_id, set()
    while current and current not in seen:
        run = _RUNS.get((id(db), current))
        if run is not None:
            return run
        seen.add(current)
        current = (db.get_session(current) or {}).get("parent_session_id")
    return None


def session_run_active(db, session_id):
    with _LOCK:
        return _find_run(db, session_id) is not None


def claim_session_run(db, session_id):
    with _LOCK:
        if _find_run(db, session_id) is not None:
            return None
        run = SessionGoalRun(db, session_id)
        _RUNS[(id(db), session_id)] = run
        return run


def stop_session_goal_run(db, session_id, reason="interrupted"):
    """Call before server agent interrupt, including while the runner is judging/waiting."""
    session_id = _resolve_live_session_id(db, session_id)
    with _LOCK:
        run = _find_run(db, session_id)
        if run is not None:
            run.stop_reason = reason
            run.stop.set()
    if run is not None:
        run.pause(reason)
    return run is not None
