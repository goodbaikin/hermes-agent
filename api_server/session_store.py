"""Session store adapter for the standalone API server.

The API server keeps the old ``SessionDB`` call shape over one ``persistence_assembly`` handle: the dict, list and
scalar shapes its handlers read, plus what the storage interface does not carry, namely the workspace-routing
``profile`` column, the context-gauge ``current_prompt_tokens`` column, full model-config replacement and a few
lookups. Both extra columns live only in this fork, so they are added on first open when a store lacks them.
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Optional

from persistence_assembly import open_persistence, open_persistence_reader, profile_scope, store_location

logger = logging.getLogger(__name__)

_EXTRA_COLUMNS = (("profile", "TEXT"), ("current_prompt_tokens", "INTEGER DEFAULT 0"))


# Per-call usage rows carry no day, so a session's usage is spread over the days its replies fell on (one reply is
# one API call). Replies older than the session were copied in by a fork and belong to the original chat. A subagent
# counts toward the chat that started it.
_USAGE_BY_DAY_SQL = """
WITH active AS (
    SELECT id, source, title, parent_session_id, started_at, COALESCE(profile, profile_name) AS profile,
           COALESCE(last_activity_at, started_at) AS last_at
    FROM sessions WHERE COALESCE(last_activity_at, started_at) >= :since
), replies AS (
    SELECT a.id, date(m.timestamp + :offset, 'unixepoch') AS day,
           COUNT(*) * 1.0 / SUM(COUNT(*)) OVER (PARTITION BY a.id) AS share
    FROM active a JOIN messages m ON m.session_id = a.id AND m.timestamp >= a.started_at - 1
    WHERE m.role = 'assistant' GROUP BY 1, 2
)
SELECT COALESCE(r.day, date(a.last_at + :offset, 'unixepoch')) AS day,
       COALESCE(p.id, a.id) AS chat_id, COALESCE(p.title, a.title) AS title,
       COALESCE(p.profile, p.profile_name, a.profile) AS profile, a.source, u.model, u.task,
       SUM(u.api_call_count * COALESCE(r.share, 1)) AS api_calls,
       SUM(u.input_tokens * COALESCE(r.share, 1)) AS input_tokens,
       SUM(u.output_tokens * COALESCE(r.share, 1)) AS output_tokens,
       SUM(u.cache_read_tokens * COALESCE(r.share, 1)) AS cache_read_tokens,
       SUM(u.cache_write_tokens * COALESCE(r.share, 1)) AS cache_write_tokens,
       SUM(u.estimated_cost_usd * COALESCE(r.share, 1)) AS estimated_cost
FROM active a
JOIN session_model_usage u ON u.session_id = a.id
LEFT JOIN replies r ON r.id = a.id
LEFT JOIN sessions p ON a.source = 'subagent' AND p.id = a.parent_session_id
WHERE COALESCE(r.day, date(a.last_at + :offset, 'unixepoch')) >= date(:since + :offset, 'unixepoch')
GROUP BY 1, 2, 5, 6, 7 ORDER BY 1
"""


def attach_session_db(agent: Any, db: ApiSessionDB) -> None:
    """Give an already-built agent ``db``'s storage interface handle as its store and the handle it writes through."""
    agent._session_db = db.persistence
    if getattr(agent, "persistence", None) is None:
        agent.persistence = db.persistence


def _hit_dict(hit: Any, names: tuple[str, ...]) -> dict[str, Any]:
    """One search hit as a result dict: ``id`` is the message id, ``context`` a list of role/content dicts."""
    row: dict[str, Any] = {}
    for name in names:
        if name == "id":
            row[name] = hit.message_id
        elif name == "context":
            row[name] = [{"role": item.role, "content": item.content} for item in hit.context]
        else:
            row[name] = getattr(hit, name)
    return row


class ApiSessionDB:
    """One profile's store for the API server: ``open_persistence`` for the writable store of ``db_path``'s folder
    (the active profile without one), ``open_persistence_reader`` with ``read_only``. ``close()`` releases it."""

    def __init__(self, db_path: Optional[Path] = None, read_only: bool = False) -> None:
        self.read_only = read_only
        self._stack = ExitStack()
        if read_only:
            self._target: Any = Path(db_path) if db_path is not None else profile_scope().profile_dir
            self.persistence = self._stack.enter_context(open_persistence_reader(self._target))
            self.persistence.ready()
        else:
            self._target = profile_scope() if db_path is None else profile_scope(home=Path(db_path).parent)
            self.persistence = self._stack.enter_context(open_persistence(self._target, eager=True))
            self._ensure_extra_columns()

    def close(self) -> None:
        self._stack.close()

    @property
    def db_path(self) -> Path:
        if self.read_only:
            target = Path(self._target)
            return target if target.suffix == ".db" else target / "state.db"
        return store_location(self._target) or self._target.profile_dir / "state.db"

    def _holder(self) -> Any:
        return self.persistence._bound_store().holder()

    def _ensure_extra_columns(self) -> None:
        def _do(conn: sqlite3.Connection) -> None:
            live = {row[1] for row in conn.execute('PRAGMA table_info("sessions")').fetchall()}
            for name, decl in _EXTRA_COLUMNS:
                if name not in live:
                    try:
                        conn.execute(f"ALTER TABLE sessions ADD COLUMN {name} {decl}")
                    except sqlite3.OperationalError as exc:
                        if "duplicate column" not in str(exc).lower():
                            raise
        self._holder()._execute_write(_do)

    def _extras(self, session_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not session_ids:
            return {}
        marks = ",".join("?" * len(session_ids))
        try:
            rows = self._holder()._read_all(
                f"SELECT id, profile, current_prompt_tokens, parent_session_id FROM sessions WHERE id IN ({marks})",
                tuple(session_ids))
        except sqlite3.OperationalError:  # a read-only store from before these columns existed
            return {}
        return {row["id"]: dict(row) for row in rows}

    def _inherited_profile(self, parent_id: Optional[str]) -> Optional[str]:
        """Children created without a profile (compression, delegation) route like their nearest ancestor."""
        seen: set[str] = set()
        while parent_id and parent_id not in seen:
            seen.add(parent_id)
            row = self._extras([parent_id]).get(parent_id)
            if row is None:
                return None
            if row.get("profile"):
                return row["profile"]
            parent_id = row.get("parent_session_id")
        return None

    def _with_extras(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        extras = self._extras([str(row["id"]) for row in rows if row.get("id")])
        for row in rows:
            extra = extras.get(str(row.get("id")), {})
            profile = extra.get("profile") or self._inherited_profile(extra.get("parent_session_id"))
            row["profile"] = profile
            row["current_prompt_tokens"] = extra.get("current_prompt_tokens") or 0
        return rows

    # -- sessions --------------------------------------------------------------------------
    def get_session(self, session_id: str) -> Optional[dict[str, Any]]:
        record = self.persistence.sessions.get(session_id)
        return None if record is None else self._with_extras([record.as_session_row()])[0]

    def list_sessions_rich(self, source: Optional[str] = None, limit: int = 20, offset: int = 0) -> list[dict[str, Any]]:
        from persistence.conversation.sessions import SessionQuery, SessionWindow
        entries = self.persistence.sessions.list_sessions(
            SessionQuery(sources=(source,) if source else None), SessionWindow(limit=limit, offset=max(offset, 0)))
        return self._with_extras([entry.as_list_row() for entry in entries])

    def session_count(self, source: Optional[str] = None) -> int:
        from persistence.conversation.sessions import SessionCountQuery
        return self.persistence.sessions.count_sessions(SessionCountQuery(sources=(source,) if source else None))

    def usage_by_day(self, since: float, utc_offset: int) -> list[dict[str, Any]]:
        """Token usage since ``since`` per (day, chat, source, model, task); days are ``utc_offset`` seconds off UTC."""
        return [dict(row) for row in self._holder()._read_all(
            _USAGE_BY_DAY_SQL, {"since": since, "offset": utc_offset})]

    def create_session(self, session_id: str, source: str, profile: Optional[str] = None, **kwargs: Any) -> str:
        from persistence.conversation.sessions import NewSession
        from persistence.core.identity import SessionId
        created = self.persistence.sessions.create(
            NewSession(session_id=SessionId(session_id), source=source, **kwargs))
        if profile:
            # Keep-existing like the other routing columns: a later writer cannot move a session.
            self._holder()._write_sql(
                "UPDATE sessions SET profile = COALESCE(profile, ?) WHERE id = ?", (profile, created))
        return created

    def end_session(self, session_id: str, end_reason: str) -> None:
        self.persistence.sessions.end(session_id, end_reason)

    def delete_session(self, session_id: str) -> bool:
        from gateway.session_ingress_media import native_inputs_root
        from session_retention import after_sessions_removed
        removed = self.persistence.sessions.delete(session_id, media_root=str(native_inputs_root()))
        after_sessions_removed(self.persistence, self.persistence.scope.profile_dir, removed, reason="delete",
                               primary=session_id)
        return bool(removed)

    def set_session_title(self, session_id: str, title: str) -> bool:
        return self.persistence.sessions.set_title(session_id, title)

    def resolve_session_id(self, session_id_or_prefix: str) -> Optional[str]:
        return self.persistence.sessions.resolve_id(session_id_or_prefix)

    def get_next_title_in_lineage(self, base_title: str) -> str:
        return self.persistence.sessions.next_title_in_lineage(base_title)

    def get_meta(self, key: str) -> Optional[str]:
        return self.persistence.state_meta.get(key)

    def ensure_session(self, session_id: str, source: str = "web", **kwargs: Any) -> str:
        if self.get_session(session_id) is not None:
            return session_id
        return self.create_session(session_id, source, **kwargs)

    def _update_row(self, sql: str, params: tuple[Any, ...]) -> bool:
        return (self._holder()._execute_write(lambda conn: conn.execute(sql, params).rowcount) or 0) > 0

    def set_session_profile(self, session_id: str, profile: Optional[str]) -> bool:
        return self._update_row("UPDATE sessions SET profile = ? WHERE id = ?", (profile, session_id))

    def adopt_child_session(self, session_id: str, *, cwd: Optional[str], profile: Optional[str]) -> None:
        """Put a finished subagent's working directory, profile and provider on its row, and reopen it."""
        self._update_row(
            """UPDATE sessions SET cwd = ?, profile = ?, model_config = CASE
                 WHEN json_extract(model_config, '$.provider') IS NOT NULL OR billing_provider IS NULL THEN model_config
                 WHEN billing_provider = 'custom' THEN json_set(model_config, '$.provider', billing_provider,
                                                                '$.base_url', billing_base_url)
                 ELSE json_set(model_config, '$.provider', billing_provider) END WHERE id = ?""",
            (cwd, profile, session_id))
        self.persistence.sessions.reopen(session_id)

    def list_children(self, session_ids: list[str], limit: int) -> list[dict[str, Any]]:
        """Stored subagent runs delegated from ``session_ids``, newest first, with their first user message."""
        marks = ",".join("?" * len(session_ids))
        return [dict(row) for row in self._holder()._read_all(
            f"""SELECT s.id, s.model, s.started_at, s.ended_at, s.tool_call_count,
                       json_extract(s.model_config, '$._subagent_id') AS subagent_id,
                       (SELECT m.content FROM messages m WHERE m.session_id = s.id AND m.role = 'user'
                        ORDER BY m.id LIMIT 1) AS task
                FROM sessions s WHERE s.source = 'subagent' AND s.parent_session_id IN ({marks})
                  AND json_extract(s.model_config, '$._delegate_from') = s.parent_session_id
                ORDER BY s.started_at DESC LIMIT ?""", (*session_ids, limit))]

    def update_current_prompt_tokens(self, session_id: str, prompt_tokens: int) -> bool:
        return self._update_row(
            "UPDATE sessions SET current_prompt_tokens = ? WHERE id = ?", (prompt_tokens, session_id))

    def update_session_model(self, session_id: str, model: Optional[str], *model_config: Optional[dict[str, Any]],
                             provider: Optional[str] = None) -> bool:
        """Set the model. A positional ``model_config`` (``None`` clears it) replaces the model and the whole
        stored config and drops the prompt snapshot, as the API server's session PATCH expects."""
        sessions = self.persistence.sessions
        if sessions.get(session_id) is None:
            return False
        if not model_config:
            if model:
                sessions.update_model(session_id, model, provider)
            return True
        from persistence.conversation.sessions import ReplaceSessionConfig
        sessions.replace_session_config(
            session_id, ReplaceSessionConfig(model_config=model_config[0] or {}, model=model or None))
        if not model:
            self._holder()._write_sql("UPDATE sessions SET model = NULL WHERE id = ?", (session_id,))
        sessions.update_system_prompt(session_id, None)
        return True

    def update_system_prompt(self, session_id: str, system_prompt: Optional[str]) -> None:
        self.persistence.sessions.update_system_prompt(session_id, system_prompt)

    def get_session_title_source(self, session_id: str) -> Optional[str]:
        source = self.persistence.sessions.get_title_source(session_id)
        return None if source is None else source.value

    def set_session_title_source(self, session_id: str, source: str) -> bool:
        from persistence.conversation.sessions import TitleSource
        return self.persistence.sessions.set_title_source(session_id, TitleSource(source))

    def get_compression_tip(self, session_id: str) -> str:
        return self.persistence.lineage.tip(session_id)

    def copy_tool_pin(self, source_id: str, target_id: str) -> None:
        """Pin ``target_id`` to the source's tools[] so its first turn keeps the source's prompt-cache prefix."""
        record = self.persistence.sessions.get(source_id)
        if record is not None and record.tool_pin is not None:
            self.persistence.sessions.update_tool_pin(target_id, record.tool_pin)

    def rewind_after(self, session_id: str, message_id: int) -> int:
        """Deactivate every turn after active row ``message_id`` in place (the ``/undo`` storage verb, so a live
        turn lease or compression refuses); returns the rows rewound. ``LookupError``: not an active row."""
        from persistence.conversation.messages import ConversationRequest
        from session_rules.turns import user_indices
        messages = self.persistence.messages
        if message_id not in messages.active_message_ids(session_id):
            raise LookupError(message_id)
        conversation = [m.as_openai_message() for m in messages.read_conversation(
            session_id, ConversationRequest(repair_alternation=True, include_row_ids=True))]
        turns = user_indices(conversation)
        ordinal = sum(1 for i in turns if (conversation[i].get("_row_id") or 0) <= message_id)
        return messages.rewind_user_turn(session_id, ordinal).rewound_count if ordinal < len(turns) else 0

    def get_session_title(self, session_id: str) -> Optional[str]:
        return self.persistence.sessions.get_title(session_id)

    def _session_lineage_root_to_tip(self, session_id: str) -> list[str]:
        """Every ``parent_session_id`` ancestor (not only compression parents), root first. A subagent's chat
        starts at the subagent: the conversation that delegated it is not its history."""
        chain: list[str] = []
        current: Optional[str] = session_id
        while current and current not in chain and len(chain) < 100:
            chain.append(current)
            row = self._holder()._read_one(
                "SELECT CASE WHEN json_valid(model_config) AND json_extract(model_config, '$._delegate_from') = "
                "parent_session_id THEN NULL ELSE parent_session_id END FROM sessions WHERE id = ?", (current,))
            current = row[0] if row is not None else None
        return list(reversed(chain)) or [session_id]

    # -- messages --------------------------------------------------------------------------
    def append_message(self, session_id: str, role: str, content: Any = None, **fields: Any) -> int:
        """``fields`` are live message keys (``tool_name``, ``tool_calls``, ``reasoning``...)."""
        from persistence.conversation.messages import NewMessage
        return self.persistence.messages.append(
            session_id, NewMessage.from_live({"role": role, "content": content, **fields}))

    def get_messages_as_conversation(self, session_id: str, include_ancestors: bool = False) -> list[dict[str, Any]]:
        from persistence.conversation.messages import ConversationRequest
        return [message.as_openai_message() for message in self.persistence.messages.read_conversation(
            session_id, ConversationRequest(include_lineage=include_ancestors))]

    def search_messages(self, query: str, limit: int = 20, offset: int = 0) -> list[dict[str, Any]]:
        from persistence.conversation.search import SEARCH_RESULT_FIELDS
        hits = self.persistence.search.search_messages(query, limit=limit, offset=offset)
        return [_hit_dict(hit, SEARCH_RESULT_FIELDS) for hit in hits]

    def search_session_messages(self, query: str, session_ids: list[str], limit: int = 50,
                                offset: int = 0) -> list[dict[str, Any]]:
        """Newest-first user/assistant hits inside ``session_ids`` (one chat's compression lineage)."""
        from persistence.conversation.search import SearchSort

        fields = ("id", "session_id", "role", "snippet", "timestamp")
        hits = self.persistence.search.search_messages(
            query, role_filter=["user", "assistant"], session_ids=session_ids, limit=limit, offset=offset,
            sort=SearchSort.NEWEST, fields=fields)
        return [_hit_dict(hit, fields) for hit in hits]

    def message_count(self, session_id: str) -> int:
        return self.persistence.messages.display_count(session_id)

    def get_messages(self, session_id: str, include_inactive: bool = False, include_compacted: bool = False,
                     limit: Optional[int] = None, offset: int = 0, latest: bool = False,
                     after_id: Optional[int] = None, include_ancestors: bool = False,
                     order: str = "asc") -> list[dict[str, Any]]:
        """``order="desc"`` returns the newest page first."""
        from persistence.conversation.messages import TranscriptRead, TranscriptView
        from persistence.core.identity import MessageId
        descending = order == "desc"
        view = (TranscriptView.ALL if include_inactive
                else TranscriptView.DISPLAY if include_compacted else TranscriptView.ACTIVE)
        request = TranscriptRead(view=view, limit=limit, offset=offset, latest=latest or descending,
                                 after_id=None if after_id is None else MessageId(after_id),
                                 include_lineage=include_ancestors)
        rows = [row.as_wire_row() for row in self.persistence.messages.read_transcript(session_id, request)]
        if descending:
            rows.reverse()
        return rows
