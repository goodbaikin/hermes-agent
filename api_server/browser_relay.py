"""CDP relay for tabs shared through the Hermes browser extension on a node.

The extension (node_client/browser_extension) attaches ``chrome.debugger`` to tabs the user shares;
the node pushes that tab list (``node.browser.tabs``) and the tabs' CDP events (``node.browser.event``).
``GET /v1/nodes/{node_id}/browser/cdp`` speaks browser-level CDP to local clients (the browser-harness
daemon, the CDP supervisor): target discovery and attach are answered here from the shared tabs only,
and page-session commands are forwarded to the node as ``browser.cdp``. Child targets (OOPIFs,
workers) are not relayed.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import time
import uuid
from typing import Any, Optional

from aiohttp import WSMsgType, web

from api_server.node_registry import NODE_REGISTRY

logger = logging.getLogger(__name__)

COMMAND_TIMEOUT_MS = 30000
_LOOPBACK = {"127.0.0.1", "::1"}


class CDPError(Exception):
    def __init__(self, message: str, code: int = -32000):
        super().__init__(message)
        self.code = code


def _target_id(tab_id: int) -> str:
    return f"tab-{tab_id}"


def _target_info(tab: dict[str, Any]) -> dict[str, Any]:
    return {
        "targetId": _target_id(tab["tabId"]), "type": "page", "title": tab.get("title", ""),
        "url": tab.get("url", ""), "attached": True, "canAccessOpener": False,
        "browserContextId": "hermes-shared-tabs",
    }


class _Client:
    def __init__(self, ws: web.WebSocketResponse):
        self.ws = ws
        self.sessions: dict[str, int] = {}  # sessionId -> tabId
        self.auto_attach = False
        self._send_lock = asyncio.Lock()

    async def send(self, message: dict[str, Any]) -> None:
        if self.ws.closed:
            return
        async with self._send_lock:
            await self.ws.send_str(json.dumps(message))

    async def attach(self, tab: dict[str, Any]) -> str:
        session_id = uuid.uuid4().hex.upper()
        self.sessions[session_id] = tab["tabId"]
        await self.send({"method": "Target.attachedToTarget", "params": {
            "sessionId": session_id, "targetInfo": _target_info(tab), "waitingForDebugger": False}})
        return session_id

    async def detach_tab(self, tab_id: int) -> None:
        for session_id in [sid for sid, tid in self.sessions.items() if tid == tab_id]:
            del self.sessions[session_id]
            await self.send({"method": "Target.detachedFromTarget", "params": {
                "sessionId": session_id, "targetId": _target_id(tab_id)}})


class _NodeBrowser:
    def __init__(self):
        self.tabs: dict[int, dict[str, Any]] = {}
        self.clients: set[_Client] = set()
        self.shared_at = 0.0


class BrowserRelay:
    def __init__(self):
        self._nodes: dict[str, _NodeBrowser] = {}

    def _node(self, node_id: str) -> _NodeBrowser:
        return self._nodes.setdefault(node_id, _NodeBrowser())

    def info(self, node_id: str) -> dict[str, Any]:
        node = self._nodes.get(node_id)
        return {"browserTabs": len(node.tabs) if node else 0, "browserSharedAt": node.shared_at if node else 0.0}

    async def update_tabs(self, node_id: str, tabs: list[dict[str, Any]]) -> None:
        node = self._node(node_id)
        incoming = {int(t["tabId"]): {**t, "tabId": int(t["tabId"])} for t in tabs if t.get("tabId") is not None}
        added = incoming.keys() - node.tabs.keys()
        if added:
            node.shared_at = time.time()
        for tab_id in node.tabs.keys() - incoming.keys():
            for client in list(node.clients):
                await client.detach_tab(tab_id)
                await client.send({"method": "Target.targetDestroyed", "params": {"targetId": _target_id(tab_id)}})
        for tab_id, tab in incoming.items():
            event = "Target.targetCreated" if tab_id in added else "Target.targetInfoChanged"
            if tab_id not in added and tab == node.tabs[tab_id]:
                continue
            for client in list(node.clients):
                await client.send({"method": event, "params": {"targetInfo": _target_info(tab)}})
                if tab_id in added and client.auto_attach:
                    await client.attach(tab)
        node.tabs = incoming

    async def dispatch_event(self, node_id: str, payload: dict[str, Any]) -> None:
        node = self._nodes.get(node_id)
        if node is None or payload.get("tabId") is None:
            return
        tab_id = int(payload["tabId"])
        for client in list(node.clients):
            for session_id, tid in list(client.sessions.items()):
                if tid == tab_id:
                    await client.send({"method": payload.get("method"), "params": payload.get("params") or {},
                                       "sessionId": session_id})

    async def drop_node(self, node_id: str) -> None:
        node = self._nodes.pop(node_id, None)
        for client in list(node.clients if node else ()):
            await client.ws.close(code=1001, message=b"node disconnected")

    async def _invoke(self, node_id: str, command: str, params: dict[str, Any]) -> Any:
        result = await NODE_REGISTRY.invoke(node_id, command, params, timeout_ms=COMMAND_TIMEOUT_MS)
        if not result.get("ok"):
            raise CDPError(str((result.get("error") or {}).get("message") or "browser command failed"))
        return result.get("payload")

    def _tab(self, node_id: str, target_id: Any) -> dict[str, Any]:
        for tab in self._node(node_id).tabs.values():
            if _target_id(tab["tabId"]) == target_id:
                return tab
        raise CDPError(f"No target with given id found: {target_id}")

    async def _browser_command(self, node_id: str, client: _Client, method: str, params: dict[str, Any]) -> Any:
        node = self._node(node_id)
        if method == "Browser.getVersion":
            return {"protocolVersion": "1.3", "product": "Hermes shared tabs", "revision": "",
                    "userAgent": "", "jsVersion": ""}
        if method == "Target.getTargets":
            return {"targetInfos": [_target_info(t) for t in node.tabs.values()]}
        if method == "Target.getTargetInfo":
            if "targetId" not in params:
                return {"targetInfo": {"targetId": "browser", "type": "browser", "title": "", "url": "",
                                       "attached": True, "canAccessOpener": False}}
            return {"targetInfo": _target_info(self._tab(node_id, params["targetId"]))}
        if method == "Target.setDiscoverTargets":
            if params.get("discover"):
                for tab in list(node.tabs.values()):
                    await client.send({"method": "Target.targetCreated", "params": {"targetInfo": _target_info(tab)}})
            return {}
        if method == "Target.setAutoAttach":
            client.auto_attach = bool(params.get("autoAttach"))
            if client.auto_attach:
                attached = set(client.sessions.values())
                for tab in [t for t in node.tabs.values() if t["tabId"] not in attached]:
                    await client.attach(tab)
            return {}
        if method == "Target.attachToTarget":
            return {"sessionId": await client.attach(self._tab(node_id, params.get("targetId")))}
        if method == "Target.detachFromTarget":
            client.sessions.pop(str(params.get("sessionId")), None)
            return {}
        if method == "Target.createTarget":
            tab = await self._invoke(node_id, "browser.open", {"url": params.get("url") or "about:blank"})
            tab = {**tab, "tabId": int(tab["tabId"])}
            node.tabs.setdefault(tab["tabId"], tab)  # the attach may arrive before the tab list update
            return {"targetId": _target_id(tab["tabId"])}
        if method == "Target.closeTarget":
            await self._invoke(node_id, "browser.close", {"tabId": self._tab(node_id, params.get("targetId"))["tabId"]})
            return {"success": True}
        if method == "Target.activateTarget":
            tab = self._tab(node_id, params.get("targetId"))
            await self._invoke(node_id, "browser.cdp", {"tabId": tab["tabId"], "method": "Page.bringToFront"})
            return {}
        raise CDPError(f"'{method}' wasn't found", code=-32601)

    async def _session_command(self, node_id: str, client: _Client, session_id: str, method: str,
                               params: dict[str, Any]) -> Any:
        tab_id = client.sessions.get(session_id)
        if tab_id is None:
            raise CDPError(f"Session with given id not found: {session_id}")
        if method == "Target.getTargetInfo":
            return {"targetInfo": _target_info(self._node(node_id).tabs.get(tab_id) or {"tabId": tab_id})}
        if method.startswith("Target."):
            return {}  # child-target plumbing (OOPIF auto-attach) is not relayed
        return await self._invoke(node_id, "browser.cdp", {"tabId": tab_id, "method": method, "params": params})

    async def _handle(self, node_id: str, client: _Client, message: dict[str, Any]) -> None:
        method = str(message.get("method") or "")
        params = message.get("params") or {}
        session_id = message.get("sessionId")
        reply: dict[str, Any] = {"id": message.get("id")}
        if session_id:
            reply["sessionId"] = session_id
        try:
            if session_id:
                reply["result"] = await self._session_command(node_id, client, session_id, method, params)
            else:
                reply["result"] = await self._browser_command(node_id, client, method, params)
        except CDPError as exc:
            reply["error"] = {"code": exc.code, "message": str(exc)}
        await client.send(reply)

    async def serve(self, request: web.Request, node_id: str) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(max_msg_size=64 * 1024 * 1024)
        await ws.prepare(request)
        client = _Client(ws)
        node = self._node(node_id)
        node.clients.add(client)
        tasks: set[asyncio.Task] = set()
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                task = asyncio.create_task(self._handle(node_id, client, json.loads(msg.data)))
                tasks.add(task)
                task.add_done_callback(tasks.discard)
        finally:
            node.clients.discard(client)
            for task in tasks:
                task.cancel()
        return ws


BROWSER_RELAY = BrowserRelay()
NODE_EVENTS = ("node.browser.tabs", "node.browser.event")


async def handle_node_event(node_id: str, event: str, payload: dict[str, Any]) -> None:
    """Apply a ``NODE_EVENTS`` message from a node connection (``/ws`` or ``/ws/node``)."""
    if event == "node.browser.tabs":
        await BROWSER_RELAY.update_tabs(node_id, payload.get("tabs") or [])
    else:
        await BROWSER_RELAY.dispatch_event(node_id, payload)


async def handle_browser_cdp_ws(request: web.Request, api_key: str = "") -> web.StreamResponse:
    """GET /v1/nodes/{node_id}/browser/cdp -- loopback-only CDP endpoint for a node's shared tabs."""
    if request.remote not in _LOOPBACK:
        return web.json_response({"ok": False, "error": {"message": "Loopback only"}}, status=403)
    token: Optional[str] = request.query.get("token")
    if api_key and not (token and hmac.compare_digest(token, api_key)):
        return web.json_response({"ok": False, "error": {"message": "Authentication failed"}}, status=401)
    node_id = request.match_info.get("node_id", "")
    if NODE_REGISTRY.get(node_id) is None:
        return web.json_response({"ok": False, "error": {"message": f"Node {node_id} not connected"}}, status=404)
    return await BROWSER_RELAY.serve(request, node_id)
