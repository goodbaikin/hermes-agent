"""browser_exec routes to tabs a node's browser extension shares, and restarts its daemon on route changes."""

from tools import browser_use_cli as cli
from tools import node_invoke


def _nodes(monkeypatch, nodes):
    monkeypatch.setattr(node_invoke, "_api_request", lambda path, **kw: {"ok": True, "nodes": nodes})
    monkeypatch.setattr(node_invoke, "API_BASE", "http://127.0.0.1:8642")
    monkeypatch.setattr(node_invoke, "API_KEY", "k&y")


def test_routes_to_the_latest_shared_node_unless_an_operator_override_is_set(monkeypatch):
    _nodes(monkeypatch, [
        {"nodeId": "old", "browserTabs": 1, "browserSharedAt": 10.0},
        {"nodeId": "dev/win", "browserTabs": 2, "browserSharedAt": 20.0},
        {"nodeId": "idle", "browserTabs": 0, "browserSharedAt": 30.0},
    ])
    monkeypatch.setattr("browser.session_cdp.get_cdp_override_raw", lambda: "")
    env: dict = {}
    cli._resolve_shared_tab_cdp(env)
    assert env["BU_CDP_WS"] == "ws://127.0.0.1:8642/v1/nodes/dev%2Fwin/browser/cdp?token=k%26y"
    assert env[cli._SHARED_TABS_SENTINEL] == "1"

    monkeypatch.setattr("browser.session_cdp.get_cdp_override_raw", lambda: "ws://127.0.0.1:9222")
    env = {}
    cli._resolve_shared_tab_cdp(env)
    assert env == {}

    _nodes(monkeypatch, [{"nodeId": "idle", "browserTabs": 0}])
    monkeypatch.setattr("browser.session_cdp.get_cdp_override_raw", lambda: "")
    cli._resolve_shared_tab_cdp(env)
    assert env == {}


def test_daemon_restarts_only_when_the_shared_tab_route_changes(monkeypatch):
    reloaded = []
    monkeypatch.setattr(cli, "_reload_daemons", lambda daemons: reloaded.extend(d[-1] for d in daemons))
    monkeypatch.setattr(cli, "_shared_tab_routes", {})
    relay = {"BU_NAME": "default", "BU_CDP_WS": "ws://127.0.0.1:8642/v1/nodes/a/browser/cdp?token=t"}

    cli._follow_shared_tab_route({"BU_NAME": "default"}, False)  # local, never shared: no restart
    cli._follow_shared_tab_route(relay, True)                     # first share: restart onto the relay
    cli._follow_shared_tab_route(relay, True)                     # same relay: keep the daemon
    cli._follow_shared_tab_route({"BU_NAME": "default"}, False)  # last tab unshared: back to local
    assert reloaded == ["default", "default"]
