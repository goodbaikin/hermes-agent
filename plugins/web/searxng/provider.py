"""SearXNG search via a user-hosted instance (``/search?format=json``).

Search-only — SearXNG aggregates upstream engines but does not fetch URLs.
Config: ``web.searxng_url``. ``SEARXNG_URL`` remains an operator override.
"""

from __future__ import annotations

import logging
from typing import Any

from plugins.web._common import BaseWebSearchProvider, http_get_json, provider_env, search_fail, search_ok, setup_schema, titled_rows

logger = logging.getLogger(__name__)


def _searxng_url() -> str:
    override = provider_env("SEARXNG_URL")
    if override:
        return override
    try:
        from hermes_cli.config import load_config_readonly

        web = (load_config_readonly() or {}).get("web") or {}
        return str(web.get("searxng_url") or "").strip() if isinstance(web, dict) else ""
    except Exception:
        return ""


class SearXNGWebSearchProvider(BaseWebSearchProvider):
    """Search via a user-hosted SearXNG instance."""

    NAME = "searxng"
    DISPLAY_NAME = "SearXNG"
    KEY_ENV = "SEARXNG_URL"

    def is_available(self) -> bool:
        return bool(_searxng_url())

    def search(self, query: str, limit: int = 5) -> dict[str, Any]:
        base_url = _searxng_url().rstrip("/")
        if not base_url:
            return search_fail("web.searxng_url is not configured")
        data, failure = http_get_json(
            "SearXNG", f"{base_url}/search", params={"q": query, "format": "json", "pageno": 1},
            headers={"Accept": "application/json"}, timeout=15, logger=logger, reach_target=f"SearXNG at {base_url}",
        )
        if failure is not None:
            return failure
        raw_results = data.get("results", [])
        # SearXNG may return a score field; sort descending and cap to limit.
        sorted_results = sorted(raw_results, key=lambda r: float(r.get("score", 0)), reverse=True)[:limit]
        web_results = titled_rows(sorted_results, "content")
        logger.info("SearXNG search '%s': %d results (from %d raw, limit %d)", query, len(web_results), len(raw_results), limit)
        return search_ok(web_results)

    def get_setup_schema(self) -> dict[str, Any]:
        return setup_schema(
            "SearXNG", "free · self-hosted", "Free, privacy-respecting metasearch. Point SEARXNG_URL at your instance.",
            "SEARXNG_URL", "SearXNG instance URL (e.g. http://localhost:8080)", "https://searx.space/",
        )
