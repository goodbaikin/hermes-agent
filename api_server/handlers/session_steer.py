"""Text the user sends while a session run is working (POST /api/sessions/{id}/run/steer).

Each message goes to the live agent as one ticketed ``steer``: the model reads it after the current tool batch,
and the ticket tells whether it did. One the turn ended without reading becomes the run's next turn; when the run
stops or fails instead, it is handed back to the client (``steer.returned``), so accepted text is never lost.
"""
from __future__ import annotations

import threading
import uuid
from typing import Any, Callable, Optional


class SteerInbox:
    def __init__(self, publish: Callable[[str, dict[str, Any]], None]) -> None:
        self._publish = publish
        self._lock = threading.Lock()
        self._agent: Any = None
        self._open = True
        self._waiting: dict[str, str] = {}

    @property
    def waiting(self) -> bool:
        return bool(self._waiting)

    def add(self, text: str) -> Optional[str]:
        """Accept ``text`` and return its id; None once the run takes no more input."""
        with self._lock:
            if not self._open:
                return None
            steer_id = f"steer_{uuid.uuid4().hex}"
            self._waiting[steer_id] = text
            self._publish("steer.accepted", {"steer_id": steer_id, "text": text})
            if self._agent is not None:
                self._hand_over(steer_id, text)
            return steer_id

    def attach(self, agent: Any) -> None:
        """The run's agent exists: give it what arrived while it was being built."""
        with self._lock:
            self._agent = agent
            for steer_id, text in self._waiting.items():
                self._hand_over(steer_id, text)

    def _hand_over(self, steer_id: str, text: str) -> None:
        # While tools run, redirect() is steer() plus a request that a waiting terminal command moves to the
        # background, so the text does not sit behind a ten-minute build. It never kills the command.
        if getattr(self._agent, "_executing_tools", False) and self._agent.redirect(text, ticket=steer_id):
            return
        self._agent.steer(text, ticket=steer_id)

    def note_progress(self) -> None:
        """Model output or a tool call arrived: report the messages that request carried."""
        if not self._waiting:
            return
        with self._lock:
            read = [i for i in self._waiting if self._agent is not None and self._agent.steer_evidence(i)]
            self._report_delivered(read)

    def take(self, *, closing: bool = False) -> Optional[str]:
        """Between turns: the text the finished turn did not read, to run as the next one. ``closing`` ends
        input when there is none, in one step with the check, so a late message is refused, not dropped."""
        with self._lock:
            unread = [text for steer_id, text in self._waiting.items() if self._withdraw(steer_id)]
            self._report_delivered(list(self._waiting))
            if closing and not unread:
                self._open = False
            return "\n".join(unread) or None

    def close(self) -> None:
        """The run is over: hand back whatever nobody read. A second call does nothing."""
        with self._lock:
            self._open = False
            unread = {i: text for i, text in self._waiting.items() if self._withdraw(i)}
            self._report_delivered([i for i in self._waiting if i not in unread])
            self._waiting.clear()
            for steer_id, text in unread.items():
                self._publish("steer.returned", {"steer_id": steer_id, "text": text})

    def _withdraw(self, steer_id: str) -> bool:
        return self._agent is None or self._agent.withdraw_steer(steer_id)

    def _report_delivered(self, steer_ids: list[str]) -> None:
        for steer_id in steer_ids:
            self._publish("steer.delivered", {"steer_id": steer_id, "text": self._waiting.pop(steer_id)})
