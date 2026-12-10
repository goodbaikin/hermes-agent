"""Session store adapter for the standalone API server.

The API server keeps the old ``SessionDB`` call shape on top of the storage interface's ``hermes_state``
stand-in. This subclass adds what the stand-in does not carry: the workspace-routing ``profile`` column,
the context-gauge ``current_prompt_tokens`` column, full model-config replacement and a few lookups.
Both extra columns live only in this fork, so they are added on first open when a store lacks them.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any, Optional

from hermes_state import _held, _SessionDB

logger = logging.getLogger(__name__)

_EXTRA_COLUMNS = (("profile", "TEXT"), ("current_prompt_tokens", "INTEGER DEFAULT 0"))


def attach_session_db(agent: Any, db: Any) -> None:
    """Give an already-built agent ``db`` and the storage interface handle the agent writes through."""
    from agent.agent_init_session import stand_in_interface
    agent._session_db = db
    if getattr(agent, "persistence", None) is None:
        agent.persistence = stand_in_interface(db)


class ApiSessionDB(_SessionDB):
    """``hermes_state.SessionDB`` plus the API server's fork-only session fields."""

    def __init__(self, db_path: Optional[Path] = None, read_only: bool = False) -> None:
        super().__init__(db_path=db_path, read_only=read_only)
        if not read_only:
            self._ensure_extra_columns()

    @property
    def db_path(self) -> Path:
        if self.read_only:
            target = Path(self._target)
            return target if target.suffix == ".db" else target / "state.db"
        from persistence_assembly import store_location
        return store_location(self._target) or self._target.profile_dir / "state.db"

    def _holder(self) -> Any:
        return self._store._bound_store().holder()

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
    @_held
    def get_session(self, session_id: str) -> Optional[dict[str, Any]]:
        row = super().get_session(session_id)
        return None if row is None else self._with_extras([row])[0]

    @_held
    def list_sessions_rich(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        return self._with_extras(super().list_sessions_rich(*args, **kwargs))

    @_held
    def create_session(self, session_id: str, source: str, profile: Optional[str] = None, **kwargs: Any) -> str:
        created = super().create_session(session_id, source, **kwargs)
        if profile:
            # Keep-existing like the other routing columns: a later writer cannot move a session.
            self._holder()._write_sql(
                "UPDATE sessions SET profile = COALESCE(profile, ?) WHERE id = ?", (profile, created))
        return created

    def ensure_session(self, session_id: str, source: str = "web", **kwargs: Any) -> str:
        if self.get_session(session_id) is not None:
            return session_id
        return self.create_session(session_id, source, **kwargs)

    def _update_row(self, sql: str, params: tuple[Any, ...]) -> bool:
        return (self._holder()._execute_write(lambda conn: conn.execute(sql, params).rowcount) or 0) > 0

    @_held
    def set_session_profile(self, session_id: str, profile: Optional[str]) -> bool:
        return self._update_row("UPDATE sessions SET profile = ? WHERE id = ?", (profile, session_id))

    @_held
    def update_current_prompt_tokens(self, session_id: str, prompt_tokens: int) -> bool:
        return self._update_row(
            "UPDATE sessions SET current_prompt_tokens = ? WHERE id = ?", (prompt_tokens, session_id))

    @_held
    def update_session_model(self, session_id: str, model: Optional[str], *model_config: Optional[dict[str, Any]],
                             provider: Optional[str] = None) -> bool:
        """Set the model. A positional ``model_config`` (``None`` clears it) replaces the model and the whole
        stored config and drops the prompt snapshot, as the API server's session PATCH expects."""
        sessions = self._store.sessions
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

    @_held
    def update_system_prompt(self, session_id: str, system_prompt: Optional[str]) -> None:
        self._store.sessions.update_system_prompt(session_id, system_prompt)

    @_held
    def get_session_title_source(self, session_id: str) -> Optional[str]:
        source = self._store.sessions.get_title_source(session_id)
        return None if source is None else source.value

    @_held
    def set_session_title_source(self, session_id: str, source: str) -> bool:
        from persistence.conversation.sessions import TitleSource
        return self._store.sessions.set_title_source(session_id, TitleSource(source))

    @_held
    def get_compression_tip(self, session_id: str) -> str:
        return self._store.lineage.tip(session_id)

    @_held
    def copy_tool_pin(self, source_id: str, target_id: str) -> None:
        """Pin ``target_id`` to the source's tools[] so its first turn keeps the source's prompt-cache prefix."""
        record = self._store.sessions.get(source_id)
        if record is not None and record.tool_pin is not None:
            self._store.sessions.update_tool_pin(target_id, record.tool_pin)

    @_held
    def rewind_after(self, session_id: str, message_id: int) -> int:
        """Deactivate every turn after active row ``message_id`` in place (the ``/undo`` storage verb, so a live
        turn lease or compression refuses); returns the rows rewound. ``LookupError``: not an active row."""
        from persistence.conversation.messages import ConversationRequest
        from session_rules.turns import user_indices
        messages = self._store.messages
        if message_id not in messages.active_message_ids(session_id):
            raise LookupError(message_id)
        conversation = [m.as_openai_message() for m in messages.read_conversation(
            session_id, ConversationRequest(repair_alternation=True, include_row_ids=True))]
        turns = user_indices(conversation)
        ordinal = sum(1 for i in turns if (conversation[i].get("_row_id") or 0) <= message_id)
        return messages.rewind_user_turn(session_id, ordinal).rewound_count if ordinal < len(turns) else 0

    @_held
    def get_session_title(self, session_id: str) -> Optional[str]:
        return self._store.sessions.get_title(session_id)

    @_held
    def _session_lineage_root_to_tip(self, session_id: str) -> list[str]:
        """Every ``parent_session_id`` ancestor (not only compression parents), root first."""
        chain: list[str] = []
        current: Optional[str] = session_id
        while current and current not in chain and len(chain) < 100:
            chain.append(current)
            row = self._holder()._read_one("SELECT parent_session_id FROM sessions WHERE id = ?", (current,))
            current = row[0] if row is not None else None
        return list(reversed(chain)) or [session_id]

    # -- messages --------------------------------------------------------------------------
    @_held
    def search_session_messages(self, query: str, session_ids: list[str], limit: int = 50,
                                offset: int = 0) -> list[dict[str, Any]]:
        """Newest-first user/assistant hits inside ``session_ids`` (one chat's compression lineage)."""
        from hermes_state import _hit_dict
        from persistence.conversation.search import SearchSort

        fields = ("id", "session_id", "role", "snippet", "timestamp")
        hits = self._store.search.search_messages(
            query, role_filter=["user", "assistant"], session_ids=session_ids, limit=limit, offset=offset,
            sort=SearchSort.NEWEST, fields=fields)
        return [_hit_dict(hit, fields) for hit in hits]

    @_held
    def message_count(self, session_id: str) -> int:
        return self._store.messages.display_count(session_id)

    @_held
    def get_messages(self, session_id: str, include_inactive: bool = False, include_compacted: bool = False,
                     limit: Optional[int] = None, offset: int = 0, latest: bool = False,
                     after_id: Optional[int] = None, include_ancestors: bool = False,
                     order: str = "asc") -> list[dict[str, Any]]:
        """``order="desc"`` returns the newest page first."""
        descending = order == "desc"
        rows = super().get_messages(
            session_id, include_inactive=include_inactive, include_compacted=include_compacted, limit=limit,
            offset=offset, latest=latest or descending, after_id=after_id, include_ancestors=include_ancestors)
        if descending:
            rows.reverse()
        return rows
