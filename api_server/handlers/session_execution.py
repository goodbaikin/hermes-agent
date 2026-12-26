"""API-owned session SSE delivery; replay is process-local, not restart durable."""
import asyncio
import json
import re
import time
from collections import deque

from aiohttp import web

from api_server.handlers.sessions import _resolve_live_session_id

MAX_EVENTS = 2048
MAX_BYTES = 8 * 1024 * 1024
TERMINAL_TTL = 300
MAX_TERMINAL_RUNS = 64
KEEPALIVE_SECONDS = 15


class SessionExecution:
    """Internal producer sink, independent of any subscriber transport."""
    def __init__(self, store, db, lease, run_id, profile, headers, request_id=None, notice=None):
        self.store, self.db, self.lease = store, db, lease
        self.run_id, self.profile, self.headers = run_id, profile, headers
        self.request_id = request_id
        self.notice = notice  # title of the background results that started it; None: a user did
        self.session_id = lease.session_id
        self.status, self.last_event_id = "running", 0
        self.frames, self.size = deque(), 0
        self.changed = asyncio.Event()
        self.task = None
        self.finished_at = None
        store[run_id] = self

    @property
    def earliest_event_id(self):
        return self.frames[0][0] if self.frames else self.last_event_id + 1

    def snapshot(self):
        return {"run_id": self.run_id, "session_id": self.session_id,
                "status": self.status, "last_event_id": self.last_event_id, "request_id": self.request_id}

    async def write(self, frame):
        if frame.startswith(b":"):
            return
        event, data = frame.decode().rstrip("\n").split("\ndata: ", 1)
        payload = json.loads(data)
        payload["run_id"] = self.run_id
        payload.setdefault("session_id", self.lease.session_id)
        self.session_id = payload["session_id"]
        self.last_event_id += 1
        frame = (f"id: {self.last_event_id}\n{event}\ndata: "
                 f"{json.dumps(payload, ensure_ascii=False)}\n\n").encode()
        self.frames.append((self.last_event_id, frame))
        self.size += len(frame)
        while len(self.frames) > MAX_EVENTS or self.size > MAX_BYTES:
            self.size -= len(self.frames.popleft()[1])
        if event == "event: tool.progress" and payload.get("phase") in {"waiting_for_node", "running"}:
            self.status = payload["phase"]
        if event in {"event: run.completed", "event: run.failed"}:
            self.status = ("failed" if event.endswith("failed") else
                           "stopped" if payload.get("interrupted") else "completed")
        self.changed.set()

    async def write_eof(self):
        pass

    async def execute(self, producer):
        try:
            await producer(self)
        except Exception as exc:
            await self.write(f"event: run.failed\ndata: {json.dumps({'error': str(exc)})}\n\n".encode())
            await self.write(b'event: done\ndata: {"state":"final"}\n\n')
        finally:
            self.finished_at = time.monotonic()
            self.changed.set()
            # Timers also expire unused terminal runs (not only on later reads).
            asyncio.get_running_loop().call_later(TERMINAL_TTL, self.store.pop, self.run_id, None)
            terminal = [r for r in self.store.values() if r.finished_at is not None]
            for old in terminal[:-MAX_TERMINAL_RUNS]:
                self.store.pop(old.run_id, None)

    def expired(self, after):
        return after < self.earliest_event_id - 1

    async def subscribe(self, request, after=0):
        if self.expired(after):
            return web.json_response({"error": "replay_expired",
                                      "earliest_event_id": self.earliest_event_id}, status=409)
        response = web.StreamResponse(headers=self.headers)
        await response.prepare(request)
        try:
            while True:
                # No await between reading the log and clearing the wakeup:
                # appends cannot fall into the replay-to-tail gap.
                self.changed.clear()
                if self.expired(after):
                    # Headers are already sent: report the gap explicitly and close.
                    error = {"error": "replay_expired", "earliest_event_id": self.earliest_event_id,
                             "run_id": self.run_id, "session_id": self.session_id}
                    await response.write(f"id: {self.last_event_id}\nevent: error\ndata: {json.dumps(error)}\n\n".encode())
                    break
                batch = [(i, frame) for i, frame in self.frames if i > after]
                for after, frame in batch:
                    await response.write(frame)
                if self.finished_at is not None and after == self.last_event_id:
                    break
                try:
                    await asyncio.wait_for(self.changed.wait(), KEEPALIVE_SECONDS)
                except TimeoutError:
                    await response.write(b": keepalive\n\n")
            await response.write_eof()
        except (OSError, asyncio.CancelledError):
            pass  # Transport loss never controls the producer or its lease.
        return response


def _find_execution(server, db, session_id, run_id, request_id=None):
    session_id = _resolve_live_session_id(db, session_id)
    session = db.get_session(session_id)
    if session is None:
        return None
    profile = session.get("profile") or session.get("profile_name") or ""
    for run in reversed(list(server._session_executions.values())):
        if (run.db is db and (not run_id or run.run_id == run_id)
                and (not request_id or run.request_id == request_id)
                and run.profile == profile
                and _resolve_live_session_id(db, run.session_id) == session_id):
            return run
    return None


async def _steer(request, run):
    """Give the running turn a message without stopping it; 409 when the run no longer takes input."""
    try:
        text = (await request.json())["text"]
    except (ValueError, KeyError, TypeError):
        text = None
    if not isinstance(text, str) or not text.strip():
        return web.json_response({"error": "Missing or invalid 'text' field"}, status=400)
    # Off the event loop: an agent backed by an external runtime may wait for its acknowledgement.
    steer_id = await asyncio.to_thread(run.lease.inbox.add, text.strip())
    if steer_id is None:
        return web.json_response({"error": "not_running"}, status=409)
    return web.json_response({"steer_id": steer_id, "run_id": run.run_id})


async def handle_session_execution(request, *, server):
    auth_error = server._check_auth(request)
    if auth_error:
        return auth_error
    request_id, run_id = request.query.get("request_id"), request.query.get("run_id")
    if ((run_id is not None and not re.fullmatch(r"run_[a-f0-9]{32}", run_id)) or
            (request_id is not None and not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", request_id))):
        return web.json_response({"error": "Invalid run_id or request_id"}, status=400)
    db = server._get_session_db()
    if request.method == "POST":
        from api_server.handlers.session_child import control_running_child
        handled = await control_running_child(request, _resolve_live_session_id(db, request.match_info["session_id"]))
        if handled is not None:
            return handled
    run = _find_execution(server, db, request.match_info["session_id"], run_id, request_id)
    if run is None:
        return web.json_response({"error": "Run not found"}, status=404)
    if request.path.endswith("/run/steer"):
        response = await _steer(request, run)
        if response.status == 200:
            server._session_questions.user_wrote(db, _resolve_live_session_id(db, run.session_id))
        return response
    if request.method == "POST":
        if run.finished_at is None:
            await server._stop_active_session(run.session_id, reason="Session run stopped via API", wait_timeout=0.1)
        return web.json_response(run.snapshot())
    if request.path.endswith("/events"):
        try:
            after = int(request.query.get("after", "0"))
        except ValueError:
            after = -1
        if not request.query.get("run_id") or after < 0 or after > run.last_event_id:
            return web.json_response({"error": "Invalid run_id or after cursor"}, status=400)
        return await run.subscribe(request, after)
    return web.json_response(run.snapshot())
