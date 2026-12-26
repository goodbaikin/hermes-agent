"""What a Web UI chat shows beside its transcript: the open question, the task list and background jobs.

``GET /api/sessions/{id}/live`` returns all three. A question blocks the agent's ``clarify`` call until
``POST .../question`` answers it, the user writes a message instead, the run stops or ``ANSWER_SECONDS`` pass.
Questions and jobs live in this process only.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any, Callable, Optional

from aiohttp import web

from api_server.handlers.session_goal_runner import session_run_active
from api_server.handlers.session_wake import STOPPED_BY_USER
from api_server.handlers.sessions import _resolve_live_session_id
from approval import clarify_gateway
from terminal_backends.process_registry import process_registry
from utils.text import strip_ansi

# Long enough to come back to the desk; an unattended run must not stand still all night.
ANSWER_SECONDS = 1800
OUTPUT_CHARS = 4000

_TIMED_OUT = (f"The user did not answer within {ANSWER_SECONDS // 60} minutes. Go on with what is safe without the "
              "answer, and repeat the open question in your reply.")
_WROTE_INSTEAD = "The user wrote a message instead of answering. It follows; treat it as the reply."


class SessionQuestions:
    """The open ``clarify`` call of each session."""

    def __init__(self) -> None:
        self._open: dict[str, dict[str, Any]] = {}  # session id at the time of asking -> question

    def ask(self, session_id: str, questions: list[dict[str, Any]],
            publish: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
        """``clarify`` callback, on the agent's thread."""
        shown = {"question_id": f"ask_{uuid.uuid4().hex}", "questions": [
            {"qid": q["qid"], "question": q["question"], "choices": q["choices_offered"] or [],
             "multi_select": q["multi_select"]} for q in questions]}
        clarify_gateway.register(shown["question_id"], session_id, questions[0]["question"], None, authority={})
        self._open[session_id] = shown
        publish("question.asked", shown)
        reply: dict[str, Any] = {"answers": {}, "outcome": "cancelled"}
        try:
            raw = clarify_gateway.wait_for_response(shown["question_id"], ANSWER_SECONDS)
            if raw is None:
                reply = {"answers": {}, "outcome": "timed_out", "notice": _TIMED_OUT}
            elif raw != clarify_gateway.CANCELLED:
                reply = json.loads(raw)
            return reply
        finally:
            self._open.pop(session_id, None)
            publish("question.closed", {**shown, "answers": reply["answers"], "outcome": reply["outcome"]})

    def pending(self, db: Any, session_id: str) -> Optional[dict[str, Any]]:
        """Compression may have moved the chat to a new id while the question was open."""
        return next((shown for asked_as, shown in list(self._open.items())
                     if _resolve_live_session_id(db, asked_as) == session_id), None)

    def answer(self, question: dict[str, Any], answers: dict[str, Any]) -> bool:
        return clarify_gateway.resolve_gateway_clarify(
            question["question_id"], json.dumps({"answers": answers, "outcome": "submitted"}))

    def user_wrote(self, db: Any, session_id: str) -> None:
        """A message sent past the card answers it, or the agent would never get to read the message."""
        if (question := self.pending(db, session_id)) is not None:
            clarify_gateway.resolve_gateway_clarify(question["question_id"], json.dumps(
                {"answers": {}, "outcome": "cancelled", "notice": _WROTE_INSTEAD}))


def _valid_answer(question: dict[str, Any], answer: Any) -> bool:
    if answer is None or isinstance(answer, str):
        return True
    return question["multi_select"] and isinstance(answer, list) and all(isinstance(item, str) for item in answer)


def _todos(server: Any, db: Any, session_id: str) -> list[dict[str, Any]]:
    agent = server._session_agent_cache.get(session_id)
    if agent is not None and agent._todo_store.has_items():
        return agent._todo_store.read()
    for message in reversed(db.get_messages(session_id)):  # a restart dropped the agent
        if message.get("role") == "tool" and message.get("tool_name") == "todo_list":
            try:
                return json.JSONDecoder().raw_decode(message["content"])[0]["todos"]
            except (KeyError, TypeError, ValueError):
                continue  # a refused call
    return []


def _jobs(db: Any, session_id: str) -> list[dict[str, Any]]:
    jobs = []
    for entry in process_registry.list_sessions():
        owner = entry["owner_task_id"]
        if entry["status"] != "running" or not owner or _resolve_live_session_id(db, owner) != session_id:
            continue
        process = process_registry.get(entry["session_id"])
        if process is not None:
            # Not read_log(): that counts as the agent having read the result.
            jobs.append({"id": process.id, "command": entry["command"], "started_at": process.started_at,
                         "output": strip_ansi(process.output_buffer[-OUTPUT_CHARS:])})
    return jobs


async def handle_session_live(request: web.Request, *, server: Any) -> web.Response:
    """GET .../live, POST .../question {question_id, answers: {qid: text | [text] | null}}, POST .../jobs/{job_id}/stop."""
    if (refusal := server._check_auth(request)) is not None:
        return refusal
    db = server._get_session_db()
    session_id = _resolve_live_session_id(db, request.match_info["session_id"])
    if db.get_session(session_id) is None:
        return web.json_response({"error": "Session not found"}, status=404)
    if request.path.endswith("/question"):
        return await _answer(request, server._session_questions, db, session_id)
    jobs = await asyncio.to_thread(_jobs, db, session_id)
    if job_id := request.match_info.get("job_id"):
        if job_id not in {job["id"] for job in jobs}:
            return web.json_response({"error": "Job not found"}, status=404)
        # Marked first: the reader thread may record the exit before the kill does. The notice then tells the agent.
        if (process := process_registry.get(job_id)) is not None:
            process.termination_source = STOPPED_BY_USER
        await asyncio.to_thread(process_registry.kill_process, job_id, source=STOPPED_BY_USER, consume_output=False)
        return web.json_response({"stopped": job_id})
    return web.json_response({
        "running": session_run_active(db, session_id), "jobs": jobs,
        "question": server._session_questions.pending(db, session_id),
        "todos": await asyncio.to_thread(_todos, server, db, session_id)})


async def _answer(request: web.Request, questions: SessionQuestions, db: Any, session_id: str) -> web.Response:
    try:
        body = await request.json()
        question_id, answers = body["question_id"], body["answers"]
    except (ValueError, KeyError, TypeError):
        question_id = answers = None
    question = questions.pending(db, session_id)
    if question is None or question["question_id"] != question_id:
        return web.json_response({"error": "This question is no longer open"}, status=409)
    known = {entry["qid"]: entry for entry in question["questions"]}
    if not isinstance(answers, dict) or not all(
            qid in known and _valid_answer(known[qid], answer) for qid, answer in answers.items()):
        return web.json_response({"error": "Invalid answers"}, status=400)
    if not questions.answer(question, answers):
        return web.json_response({"error": "This question is no longer open"}, status=409)
    return web.json_response({"question_id": question_id})
