"""GET /api/usage spreads a chat's usage over the local days it was active on."""

import time
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from api_server.handlers import sessions, usage
from api_server.session_store import ApiSessionDB
from persistence.conversation.usage import BillingRoute, TokenCounts, UsageDelta

DAY = 86400
NOW = 1_750_000_000.0  # 2025-06-15 15:06 UTC, already the 16th in Japan


def _use(db, session_id, tokens, task=""):
    if task:
        db.persistence.usage.record_auxiliary_usage(
            session_id, task, model="aux", tokens=TokenCounts(output_tokens=tokens)
        )
        return
    db.persistence.usage.queue_usage(
        session_id,
        UsageDelta(
            tokens=TokenCounts(output_tokens=tokens),
            api_call_count=1,
            estimated_cost_usd=1.0,
            route=BillingRoute("main", "p"),
        ),
    )
    assert db.persistence.usage.flush_usage()


def _chat(db, session_id, started_at, replies, **fields):
    db.create_session(session_id, fields.pop("source", "webui"), **fields)
    for at in replies:
        db.append_message(session_id, "assistant", "x", timestamp=at)
    db._holder()._write_sql(
        "UPDATE sessions SET started_at = ?, last_activity_at = ? WHERE id = ?",
        (started_at, max([started_at, *replies]), session_id),
    )


@pytest.mark.asyncio
async def test_usage_is_split_by_local_day_and_grouped_by_chat(tmp_path, monkeypatch):
    monkeypatch.setattr(sessions, "_PROFILE_DBS", {})
    monkeypatch.setattr(usage.time, "time", lambda: NOW)
    db = ApiSessionDB(tmp_path / "state.db")
    # Three replies today (Japan), one the day before, one outside the window.
    _chat(
        db,
        "long",
        NOW - 40 * DAY,
        [NOW - 39 * DAY, NOW - DAY, NOW - 60, NOW - 50, NOW - 40],
        profile="infra",
    )
    _use(db, "long", 500)
    _use(db, "long", 50, task="compression")
    _chat(db, "child", NOW - 30, [], source="subagent", parent_session_id="long")
    _use(db, "child", 7)
    # A fork carries its parent's older reply; only its own reply is its usage.
    _chat(db, "fork", NOW - 100, [NOW - DAY, NOW - 90])
    _use(db, "fork", 9)
    (tmp_path / "profiles" / "work").mkdir(parents=True)
    work = ApiSessionDB(tmp_path / "profiles" / "work" / "state.db")
    _chat(work, "report", NOW - 20, [NOW - 10], source="cron")
    _use(work, "report", 3)

    app = web.Application()
    app["api_server_adapter"] = SimpleNamespace(
        _check_auth=lambda _: None, _ensure_session_db=lambda: db
    )
    app.router.add_get("/api/usage", usage.handle_get_usage)
    try:
        async with TestClient(TestServer(app)) as client:
            url = "/api/usage?days=7&utc_offset=540"
            rows = (await (await client.get(url)).json())["rows"]
            for bad in ("days=0", "days=x", "utc_offset=9999"):
                assert (await client.get(f"/api/usage?{bad}")).status == 400
        got = {
            (r["day"], r["chat_id"], r["profile"], r["source"], r["task"]): r[
                "output_tokens"
            ]
            for r in rows
        }
        assert got == {
            ("2025-06-15", "long", "infra", "webui", ""): 100,
            ("2025-06-16", "long", "infra", "webui", ""): 300,
            ("2025-06-15", "long", "infra", "webui", "compression"): 10,
            ("2025-06-16", "long", "infra", "webui", "compression"): 30,
            ("2025-06-16", "long", "infra", "subagent", ""): 7,
            ("2025-06-16", "fork", "default", "webui", ""): 9,
            ("2025-06-16", "report", "work", "cron", ""): 3,
        }
        cost = sum(r["estimated_cost"] for r in rows if r["source"] == "webui")
        assert cost == pytest.approx(0.8 + 1)
    finally:
        for opened in sessions._PROFILE_DBS.values():
            opened.close()
        work.close()
        db.close()
