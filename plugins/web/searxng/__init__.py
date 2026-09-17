"""Self-hosted SearXNG search and Crawl4AI extraction providers."""
from __future__ import annotations
from plugins.web.searxng.crawl4ai import Crawl4AIExtractProvider
from plugins.web.searxng.provider import SearXNGWebSearchProvider


def register(ctx) -> None:
    ctx.register_web_search_provider(SearXNGWebSearchProvider())
    ctx.register_web_search_provider(Crawl4AIExtractProvider())
