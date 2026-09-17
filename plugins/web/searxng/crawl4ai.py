"""Crawl4AI extraction through a self-hosted REST endpoint.

The endpoint is behavioral configuration, not a secret::

    web:
      extract_backend: crawl4ai
      crawl4ai_url: http://192.168.13.10:11235

``CRAWL4AI_URL`` remains an operator override for existing installations.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import httpx

from agent.web_search_provider import WebSearchProvider, get_provider_env

logger = logging.getLogger(__name__)


def _get_crawl4ai_url() -> str:
    """Resolve the profile-scoped override, then ``web.crawl4ai_url``."""
    override = get_provider_env("CRAWL4AI_URL")
    if override:
        return override
    try:
        from hermes_cli.config import load_config_readonly

        web = (load_config_readonly() or {}).get("web") or {}
        return str(web.get("crawl4ai_url") or "").strip() if isinstance(web, dict) else ""
    except Exception:
        return ""


class Crawl4AIExtractProvider(WebSearchProvider):
    """Extract pages through the user's self-hosted Crawl4AI API."""

    @property
    def name(self) -> str:
        return "crawl4ai"

    @property
    def display_name(self) -> str:
        return "Crawl4AI"

    def is_available(self) -> bool:
        return bool(_get_crawl4ai_url())

    def supports_search(self) -> bool:
        return False

    def supports_extract(self) -> bool:
        return True

    def extract(self, urls: List[str], **kwargs: Any) -> List[Dict[str, Any]]:
        base_url = _get_crawl4ai_url().rstrip("/")
        if not base_url:
            raise ValueError("web.crawl4ai_url is not configured")

        fmt = kwargs.get("format") or "markdown"
        results: List[Dict[str, Any]] = []
        for url in urls:
            try:
                response = httpx.post(
                    f"{base_url}/extract",
                    json={"url": url, "format": fmt},
                    timeout=60,
                    headers={"Content-Type": "application/json"},
                )
                response.raise_for_status()
                data = response.json()
                if data.get("success"):
                    results.append({
                        "url": data.get("url", url),
                        "title": data.get("title", ""),
                        "content": data.get("content", ""),
                        "raw_content": data.get("raw_content", ""),
                        "metadata": data.get("metadata", {}),
                    })
                else:
                    results.append({"url": url, "title": "", "content": "", "raw_content": "",
                                    "error": data.get("error", "Unknown error")})
            except httpx.HTTPStatusError as exc:
                logger.warning("Crawl4AI HTTP error: %s", exc)
                results.append({"url": url, "title": "", "content": "", "raw_content": "",
                                "error": f"Crawl4AI returned HTTP {exc.response.status_code}"})
            except httpx.RequestError as exc:
                logger.warning("Crawl4AI request error: %s", exc)
                results.append({"url": url, "title": "", "content": "", "raw_content": "",
                                "error": f"Could not reach Crawl4AI at {base_url}: {exc}"})

        logger.info("Crawl4AI extract: %d URL(s), %d results", len(urls), len(results))
        return results
