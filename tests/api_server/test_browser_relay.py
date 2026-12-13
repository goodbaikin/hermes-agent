"""The shared-tab CDP relay: browser-level target answers, forwarding, events and tab removal."""

import asyncio

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from api_server import browser_relay
from api_server.browser_relay import BROWSER_RELAY, BrowserRelay
from api_server.handlers.ws import handle_ws_real
from api_server.handlers.ws_node import handle_ws_node
from tests.waiting import async_wait_until

TAB = {"tabId": 7, "url": "https://example.com/", "title": "Example"}


def test_relay_exposes_only_shared_tabs_and_forwards_page_commands(monkeypatch):
    invoked = []

    async def fake_invoke(node_id, command, params, timeout_ms=0):
        invoked.append((node_id, command, params))
        return {"ok": True, "payload": {"result": {"value": 2}}}

    monkeypatch.setattr(browser_relay.NODE_REGISTRY, "invoke", fake_invoke)
    relay = BrowserRelay()

    async def scenario():
        app = web.Application()
        app.router.add_get("/cdp", lambda request: relay.serve(request, "win"))
        async with TestClient(TestServer(app)) as client:
            await relay.update_tabs("win", [TAB])
            ws = await client.ws_connect("/cdp")

            await ws.send_json({"id": 1, "method": "Target.getTargets"})
            targets = (await ws.receive_json())["result"]["targetInfos"]
            assert [(t["targetId"], t["url"]) for t in targets] == [("tab-7", TAB["url"])]

            await ws.send_json({"id": 2, "method": "Target.attachToTarget", "params": {"targetId": "tab-7", "flatten": True}})
            attached = await ws.receive_json()
            assert attached["method"] == "Target.attachedToTarget"
            session_id = (await ws.receive_json())["result"]["sessionId"]
            assert session_id == attached["params"]["sessionId"]

            await ws.send_json({"id": 3, "sessionId": session_id, "method": "Runtime.evaluate",
                                "params": {"expression": "1+1"}})
            assert (await ws.receive_json()) == {"id": 3, "sessionId": session_id, "result": {"result": {"value": 2}}}
            assert invoked == [("win", "browser.cdp", {"tabId": 7, "method": "Runtime.evaluate",
                                                       "params": {"expression": "1+1"}})]

            await ws.send_json({"id": 4, "method": "Target.attachToTarget", "params": {"targetId": "tab-8"}})
            assert "error" in await ws.receive_json()

            await relay.dispatch_event("win", {"tabId": 7, "method": "Page.loadEventFired", "params": {"timestamp": 1}})
            assert (await ws.receive_json()) == {"method": "Page.loadEventFired", "params": {"timestamp": 1},
                                                 "sessionId": session_id}

            await relay.update_tabs("win", [])
            assert (await ws.receive_json())["method"] == "Target.detachedFromTarget"
            assert (await ws.receive_json())["method"] == "Target.targetDestroyed"
            assert relay.info("win")["browserTabs"] == 0
            await ws.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("handler", [handle_ws_real, handle_ws_node], ids=["/ws", "/ws/node"])
def test_both_node_endpoints_feed_shared_tabs_to_the_relay(handler):
    """Deployed nodes connect at /ws (node_client's --api-server default), newer ones at /ws/node."""
    async def scenario():
        app = web.Application()
        app.router.add_get("/node", lambda request: handler(request, api_key=""))
        async with TestClient(TestServer(app)) as client:
            ws = await client.ws_connect("/node")
            await ws.send_json({"type": "req", "id": "c", "method": "connect",
                                "params": {"role": "node", "client": {"id": "relay-test"}, "commands": []}})
            assert (await ws.receive_json())["ok"]
            await ws.send_json({"type": "event", "event": "node.browser.tabs", "payload": {"tabs": [TAB]}})
            await async_wait_until(lambda: BROWSER_RELAY.info("relay-test")["browserTabs"] == 1,
                                   what="relay received the shared tab")
            await ws.close()

    asyncio.run(scenario())

