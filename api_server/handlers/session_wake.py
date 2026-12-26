"""Start a session's next turn when a background process it launched reports back.

A web client sees only what a run streams, so a notice cannot be pushed to it. It becomes an ordinary detached run
through the server's own chat endpoint instead, and clients find such runs in ``GET /api/session-wakes``.

A notice waits on the registry's queue while its session works (that turn may still read the result itself) and
after the user stopped a run or ``MAX_WAKES`` turns ran without them, until their next turn has ended normally.
Like the processes themselves, notices live in this process only.
"""
from __future__ import annotations

import asyncio
import logging
import time
from contextlib import suppress
from typing import Any

import aiohttp
from aiohttp import web

from agent.completion_notices.rendering import ProcessNotificationBatch
from api_server.handlers.session_control import _session_profile_scope
from api_server.handlers.session_goal_runner import session_run_active
from api_server.handlers.sessions import _resolve_live_session_id
from terminal_backends.process_registry import process_registry
from tools.process_registry_wait_policy import _notifications_on

logger = logging.getLogger(__name__)

POLL_SECONDS = 2.0
RETRY_SECONDS = 30.0
LISTED_SECONDS = 60.0  # a client that asks more often than this misses no run
LONG_POLL_SECONDS = 20.0
MAX_WAKES = 10
STOPPED_BY_USER = "the user"  # termination source of a job stopped in the Web UI

LAST_WAKE_NOTE = (
    f"\n\n[This is automatic turn {MAX_WAKES} without a message from the user. Later results wait until the user "
    "writes: tell them briefly where things stand and what is still running.]"
)


class SessionWaker:
    def __init__(self, server: Any) -> None:
        self._server = server
        self._wakes: dict[str, int] = {}  # session id -> automatic turns since the user last wrote
        self._stopped: set[str] = set()   # sessions whose latest run the user stopped
        self.started = asyncio.Event()    # replaced each time it is set: a turn started without the user

    def turn_started(self, session_id: str, *, by_user: bool) -> None:
        if by_user:
            self._wakes.pop(session_id, None)
        else:
            self._wakes[session_id] = self._wakes.get(session_id, 0) + 1
            self.release_listeners()

    def release_listeners(self) -> None:
        self.started.set()
        self.started = asyncio.Event()

    def turn_ended(self, started_as: str, session_id: str, *, stopped: bool) -> None:
        """``started_as`` differs from ``session_id`` when compression moved the chat to a new id."""
        if started_as != session_id and started_as in self._wakes:
            self._wakes[session_id] = self._wakes.pop(started_as)
        self._stopped.discard(started_as)
        (self._stopped.add if stopped else self._stopped.discard)(session_id)

    async def run(self) -> None:
        while True:
            await asyncio.sleep(POLL_SECONDS)
            try:
                await self.deliver()
            except Exception:
                logger.exception("Could not deliver background process notices")
                await asyncio.sleep(RETRY_SECONDS)

    async def deliver(self) -> None:
        """Start one turn for every idle session that has notices waiting."""
        queue = process_registry.completion_queue
        with queue.mutex:
            owners = {str(event.get("owner_task_id") or "") for event in queue.queue}
            for event in queue.queue:
                if event.get("termination_source") == STOPPED_BY_USER:
                    event["completion_reason"] = "killed"  # not a crash with exit code -9
        for owner in owners - {""}:
            db = self._server._get_session_db()
            session_id = _resolve_live_session_id(db, owner)
            session = db.get_session(session_id)
            if session is not None and (
                    session_run_active(db, session_id) or session_id in self._stopped
                    or self._wakes.get(session_id, 0) >= MAX_WAKES):
                continue
            # Skips what the finished turn already read, and what subagents' own processes report.
            notices = process_registry.drain_notifications(
                owns_event=lambda event, owner=owner: event.get("owner_task_id") == owner, include_delegations=False)
            if not notices or session is None:  # nobody is left to tell
                continue
            with _session_profile_scope(session):
                if not _notifications_on():
                    continue
            batch = ProcessNotificationBatch(tuple(notices))
            text = batch.render(process_registry)
            if text is None:
                continue
            if self._wakes.get(session_id, 0) == MAX_WAKES - 1:
                text += LAST_WAKE_NOTE
            try:
                started = await self._start_turn(session_id, text, batch.display_text(process_registry))
            except (aiohttp.ClientError, TimeoutError):
                started = False
            if not started:
                for event, _text in notices:
                    queue.put(event)

    async def _start_turn(self, session_id: str, text: str, notice: str) -> bool:
        """False when the session was busy after all."""
        host = self._server._host if self._server._host not in ("0.0.0.0", "::", "*") else "127.0.0.1"
        host = f"[{host}]" if ":" in host else host
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as http, http.post(
                f"http://{host}:{self._server._port}/api/sessions/{session_id}/chat/stream",
                headers={"Authorization": f"Bearer {self._server._api_key}"},
                json={"message": text, "notice": notice, "background": True}) as response:
            if response.status == 409:
                return False
            response.raise_for_status()
            return True  # leaving the stream does not stop a background run


async def handle_list_session_wakes(request: web.Request, *, server: Any) -> web.Response:
    """GET /api/session-wakes -- turns the server started itself: running ones and those that just ended.

    ``known`` (comma-separated run ids) holds the answer back until there is another one, up to ``LONG_POLL_SECONDS``."""
    if (refusal := server._check_auth(request)) is not None:
        return refusal

    def listed() -> list[dict[str, Any]]:
        now = time.monotonic()
        return [{**run.snapshot(), "notice": run.notice} for run in server._session_executions.values()
                if run.notice and (run.finished_at is None or now - run.finished_at < LISTED_SECONDS)]

    known, started = request.query.get("known"), server._session_waker.started
    runs = listed()
    if known is not None and {run["run_id"] for run in runs} <= set(known.split(",")):
        with suppress(TimeoutError):
            await asyncio.wait_for(started.wait(), LONG_POLL_SECONDS)
        runs = listed()
    return web.json_response({"runs": runs})
