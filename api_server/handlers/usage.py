"""Token usage over time, across every profile's store."""

import asyncio
import logging
import time
from pathlib import Path
from typing import Any

from aiohttp import web

from api_server.handlers.sessions import _profile_dbs

logger = logging.getLogger(__name__)

MAX_DAYS = 90
_COUNTS = (
    "api_calls",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
)


def _collect(db: Any, since: float, utc_offset: int) -> list[dict[str, Any]]:
    rows = [
        {**row, "profile": row["profile"] or "default"}
        for row in db.usage_by_day(since, utc_offset)
    ]
    # Named profiles keep their cron and CLI sessions in their own stores.
    for profile_db in _profile_dbs(db):
        name = Path(profile_db.db_path).parent.name
        try:
            rows += [
                {**row, "profile": name}
                for row in profile_db.usage_by_day(since, utc_offset)
            ]
        except Exception:
            logger.warning("Failed to read usage of profile %s", name, exc_info=True)
    for row in rows:
        row.update({key: round(row[key] or 0) for key in _COUNTS})
        row["estimated_cost"] = round(row["estimated_cost"] or 0, 4)
    return rows


async def handle_get_usage(request: web.Request) -> web.Response:
    """GET /api/usage?days=30&utc_offset=540 -- usage rows of the last calendar days.

    ``utc_offset`` is minutes east of UTC and decides where a day starts.
    """
    adapter = request.app["api_server_adapter"]
    auth_error = adapter._check_auth(request)
    if auth_error is not None:
        return auth_error
    try:
        days = int(request.query.get("days", 30))
        offset = int(request.query.get("utc_offset", 0)) * 60
    except ValueError:
        return web.json_response({"error": "Invalid days or utc_offset"}, status=400)
    if not 1 <= days <= MAX_DAYS or abs(offset) > 14 * 3600:
        return web.json_response({"error": "Invalid days or utc_offset"}, status=400)
    db = adapter._ensure_session_db()
    if db is None:
        return web.json_response({"error": "Session DB unavailable"}, status=503)
    local_now = time.time() + offset
    since = local_now - local_now % 86400 - (days - 1) * 86400 - offset
    try:
        rows = await asyncio.to_thread(_collect, db, since, offset)
    except Exception as e:
        logger.exception("Error reading usage")
        return web.json_response({"error": str(e)}, status=500)
    return web.json_response({"days": days, "rows": rows})
