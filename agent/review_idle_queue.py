"""Idle deferral for background reviews on the managed local runtime.

On the managed llama-server the post-turn review fork monopolizes the GPU the next prompt
needs and the next live turn cancels it (decode cost paid, learning lost). Reviews bound for
the managed endpoint are therefore queued and dispatched when the machine is quiet
(``auxiliary.background_review.defer``: ``auto`` = exactly that case, ``never`` = old behavior;
explicit /refine never defers). One slot per session, newest snapshot wins (a review replays
the whole conversation, so coalescing is dedup, not loss); aged-out items (defer_max_age_s,
default 30 min) dispatch regardless of idleness; in-memory best-effort like the immediate
fork. Idle truth is the supervisor's /slots held for a settle window.

``defer: idle`` queues the reviews of every runtime for another reason: each one re-reads the whole
conversation, so a burst of turns pays for the same history again and again. Such an item waits until
its own session has had no turn for ``defer_idle_s`` (other sessions and the age limit do not count),
and one review then covers the burst.
"""

from __future__ import annotations

import contextvars
import json
import logging
import threading
import time
import urllib.request
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

_IDLE_SETTLE_S = 15.0  # quiet window: two back-to-back prompts must not look idle, a coffee break must
_POLL_INTERVAL_S = 5.0  # poll cadence while non-empty; the thread parks when empty
_MAX_AGE_DEFAULT_S = 30.0 * 60.0  # dispatch regardless of idleness past this age
_SESSION_IDLE_DEFAULT_S = 25.0 * 60.0  # ``defer: idle``: under the 30-minute prompt cache, so the replay is still a read


def defer_mode(task_cfg: Optional[dict[str, Any]]) -> str:
    """'auto' (default), 'idle' or 'never' from auxiliary.background_review.defer."""
    raw = str((task_cfg or {}).get("defer", "auto")).strip().lower()
    return raw if raw in ("auto", "idle", "never") else "auto"


def _positive_seconds(task_cfg: Optional[dict[str, Any]], key: str, default: float) -> float:
    try:
        value = float((task_cfg or {}).get(key, default))
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def defer_max_age_s(task_cfg: Optional[dict[str, Any]]) -> float:
    return _positive_seconds(task_cfg, "defer_max_age_s", _MAX_AGE_DEFAULT_S)


def defer_idle_s(task_cfg: Optional[dict[str, Any]]) -> float:
    return _positive_seconds(task_cfg, "defer_idle_s", _SESSION_IDLE_DEFAULT_S)


def review_targets_managed_local(agent: Any, task_cfg: Optional[dict[str, Any]]) -> bool:
    """Would this review fork decode on the llama-server WE manage? Exact netloc match against the
    supervisor state file; any failure reads False (immediate spawn is the safe default). The cheap
    TTL-cached netloc probe runs FIRST so cloud-only installs skip runtime resolution on the turn's tail."""
    try:
        from agent.auxiliary_managed_local import _is_managed_local_endpoint, _managed_local_netloc

        if not _managed_local_netloc():
            return False
        from agent.background_review import _resolve_review_runtime

        runtime = _resolve_review_runtime(agent, task_cfg)
        return _is_managed_local_endpoint(runtime.get("base_url"))
    except Exception:
        return False


@dataclass(slots=True)
class _PendingReview:
    agent: Any
    session_key: str
    kwargs: dict[str, Any]
    enqueued_at: float
    context: contextvars.Context
    # Other review-shaped work under the same idle rules (a plugin session fork): run this instead
    # of the agent's review spawn. ``kwargs["task_cfg"]`` still drives the age-out.
    dispatch: Optional[Callable[[], None]] = None
    session_quiet_since: float = 0.0  # ``defer: idle``: when this session's last turn ended

    @property
    def waits_for_session(self) -> bool:
        return defer_mode(self.kwargs.get("task_cfg")) == "idle"


class ReviewIdleQueue:
    """Session-coalescing queue + idle-gated dispatcher thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: dict[str, _PendingReview] = {}
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._live_turns = 0
        self._live_sessions: dict[str, int] = {}
        self._quiet_since: Optional[float] = None
        # Test seams — replaced by unit tests, never in production.
        self._now: Callable[[], float] = time.monotonic
        self._server_idle: Callable[[], bool] = _managed_server_idle

    def note_turn_started(self, session_key: str = "") -> None:
        with self._lock:
            self._live_turns += 1
            self._live_sessions[session_key] = self._live_sessions.get(session_key, 0) + 1
            self._quiet_since = None

    def note_turn_finished(self, session_key: str = "") -> None:
        with self._lock:
            self._live_turns = max(0, self._live_turns - 1)
            if (left := self._live_sessions.pop(session_key, 0) - 1) > 0:
                self._live_sessions[session_key] = left
            if (item := self._pending.get(session_key)) is not None:
                item.session_quiet_since = self._now()
            if self._live_turns == 0:
                self._quiet_since = self._now()
        self._wake.set()

    def enqueue(self, agent: Any, session_key: str, kwargs: dict[str, Any],
                dispatch: Optional[Callable[[], None]] = None) -> None:
        """Add (or replace — newest snapshot wins) a session's pending review, keeping the ORIGINAL
        enqueue time on coalesce so a busy session cannot push its age-out forever. Two automatic
        reviews become one covering both scopes, with the higher retry count so the cap holds; a
        plugin's ``dispatch`` item only replaces."""
        with self._lock:
            existing = self._pending.get(session_key)
            enqueued_at = existing.enqueued_at if existing is not None else self._now()
            item = _PendingReview(agent, session_key, kwargs, enqueued_at, contextvars.copy_context(), dispatch,
                                  session_quiet_since=self._now())
            if existing is not None and existing.dispatch is None and dispatch is None:
                # A preempted review comes back with its old snapshot; the one queued since is newer.
                newest = existing if kwargs.get("_requeue_attempts") else item
                both = (existing.kwargs, kwargs)
                item = replace(newest, session_quiet_since=item.session_quiet_since, kwargs={
                    **newest.kwargs, "_requeue_attempts": max(kw.get("_requeue_attempts", 0) for kw in both),
                    **{scope: any(kw.get(scope) for kw in both) for scope in ("review_memory", "review_skills")}})
            self._pending[session_key] = item
        self._ensure_thread()
        self._wake.set()
        logger.info("Background review deferred (session=%s, queued=%d)", session_key[-12:], len(self._pending))

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def discard(self, session_key: str, dispatch: Callable[[], None]) -> None:
        """Drop the session's pending item when it is still ``dispatch``'s (a fenced plugin fork);
        a newer item that replaced it stays queued."""
        with self._lock:
            item = self._pending.get(session_key)
            if item is not None and item.dispatch is dispatch:
                del self._pending[session_key]

    def _ensure_thread(self) -> None:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, daemon=True, name="bg-review-idle-queue")
                self._thread.start()

    def quiet_period(self) -> tuple[float, Optional[float]]:
        """Process-wide quiet clock: (seconds since the last live turn ended, the stamp that quiet period began
        at). ``(0.0, None)`` while any turn runs or before the first turn ends."""
        with self._lock:
            if self._live_turns > 0 or self._quiet_since is None:
                return 0.0, None
            return self._now() - self._quiet_since, self._quiet_since

    def _quiet_for(self) -> float:
        """Seconds this process has been turn-free (0 while a turn runs)."""
        return self.quiet_period()[0]

    def _pop_dispatchable(self) -> Optional[_PendingReview]:
        """Oldest item that is due by itself (aged out, or its session is idle), else the oldest
        machine-idle item once quiet+idle hold."""
        with self._lock:
            now = self._now()
            due = [p for p in self._pending.values() if self._due(p, now)]
            if due:
                return self._pending.pop(min(due, key=lambda p: p.enqueued_at).session_key)
            if all(p.waits_for_session for p in self._pending.values()):
                return None
        if self._quiet_for() < _IDLE_SETTLE_S or not self._server_idle():
            return None
        with self._lock:
            waiting = [p for p in self._pending.values() if not p.waits_for_session]
            return self._pending.pop(min(waiting, key=lambda p: p.enqueued_at).session_key) if waiting else None

    def _due(self, item: _PendingReview, now: float) -> bool:
        task_cfg = item.kwargs.get("task_cfg")
        if item.waits_for_session:
            return (item.session_key not in self._live_sessions
                    and now - item.session_quiet_since >= defer_idle_s(task_cfg))
        return now - item.enqueued_at >= defer_max_age_s(task_cfg)

    def _run(self) -> None:
        while True:
            self._wake.wait()
            with self._lock:
                if not self._pending:
                    self._wake.clear()
                    continue
            item = None
            try:
                item = self._pop_dispatchable()
                if item is not None:
                    # The shared dispatcher has no caller profile. Enter the item's context
                    # before reading config AND spawning the context-propagating review worker.
                    item.context.run(self._dispatch, item)
            except Exception:
                logger.warning("Deferred review dispatch failed", exc_info=True)
            if item is None:
                time.sleep(_POLL_INTERVAL_S)

    def _dispatch(self, item: _PendingReview) -> None:
        if item.dispatch is not None:
            item.dispatch()
            return
        if not self._still_enabled(item):
            logger.info(
                "Deferred background review dropped: reviews were disabled while it was queued (session=%s)",
                item.session_key[-12:])
            return
        logger.info(
            "Dispatching deferred background review (session=%s, waited=%.0fs, queued=%d)",
            item.session_key[-12:], self._now() - item.enqueued_at, self.pending_count())
        item.agent._spawn_background_review_now(**item.kwargs)

    @staticmethod
    def _still_enabled(item: _PendingReview) -> bool:
        """Re-check the enabled gate at DISPATCH time (disabling reviews while queued must stick). Fail-open."""
        try:
            from agent.background_review import load_background_review_settings

            return load_background_review_settings()[0]
        except Exception:
            return True


def _managed_server_idle() -> bool:
    """No processing slot on any loaded model of the managed router; unreachable/no state file reads idle."""
    try:
        from hermes_cli.local_runtime.supervisor import state_path
        from urllib.parse import quote

        state = json.loads(state_path().read_text(encoding="utf-8-sig"))
        base = str(state.get("base_url", "")).rsplit("/v1", 1)[0]
        headers = {"Authorization": f"Bearer {state.get('api_key', '')}"}
        if not base:
            return True

        def _get(path: str) -> Any:
            with urllib.request.urlopen(urllib.request.Request(f"{base}{path}", headers=headers), timeout=3) as r:
                return json.loads(r.read())

        loaded = [m["id"] for m in _get("/models").get("data", [])
                  if (m.get("status") or {}).get("value") in ("loaded", "ready")]
        return not any(
            # autoload=false: a model unloaded since the /models read must not load again for a status read.
            s.get("is_processing") for mid in loaded
            for s in _get(f"/slots?model={quote(mid)}&autoload=false") if isinstance(s, dict)
        )
    except Exception:
        return True


# Module singleton — one queue per process, like the load-progress watcher.
QUEUE = ReviewIdleQueue()
