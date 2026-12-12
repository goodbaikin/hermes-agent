"""Remote command deadlines must outlive execution, without duplicate retries."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock

import pytest

from tools import node_invoke, node_lib, terminal_tool
from terminal_backends.node import NodeEnvironment


def test_node_exec_http_wait_covers_invocation_deadline(monkeypatch):
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            data = json.dumps({"ok": True, "payload": {
                "stdout": "done", "stderr": "", "exitCode": 0,
            }}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(node_invoke, "API_BASE", f"http://127.0.0.1:{server.server_port}")
    urlopen = node_invoke.urllib.request.urlopen
    waits = []

    def record_wait(request, *, timeout):
        waits.append(timeout)
        return urlopen(request, timeout=timeout)

    monkeypatch.setattr(node_invoke.urllib.request, "urlopen", record_wait)
    try:
        for seconds in (30, 60, 300):
            result = node_lib.node_exec("node-test", "read-only-probe", timeout=seconds)
            assert result["payload"]["output"] == "done"
            assert bodies[-1]["params"]["timeoutMs"] == seconds * 1000
            assert waits[-1] > bodies[-1]["timeoutMs"] / 1000
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize("message", ["timed out", "connection reset", "Node disconnected"])
def test_node_foreground_error_does_not_resubmit_command(monkeypatch, message):
    invoke = Mock(return_value=json.dumps({"ok": False, "error": {
        "code": "REQUEST_FAILED", "message": message,
    }}))
    monkeypatch.setattr(node_lib, "node_invoke", invoke)
    monkeypatch.setattr(terminal_tool.time, "sleep", lambda seconds: None)
    plan = terminal_tool._ExecPlan(config={}, env_type="node", effective_task_id="test",
                                  image="", cwd="/tmp", host_cwd=None, effective_timeout=60,
                                  backends=frozenset({"node"}))
    result = json.loads(terminal_tool._run_foreground(
        "read-only-probe", NodeEnvironment(node_id="node-test", cwd="/tmp", timeout=60), plan,
        task_id="test", session_id=None, session_key="test", cwd_key="test", workdir=None,
        approval_note=None, clear_interrupt=False,
    ))
    invoke.assert_called_once()
    assert result["exit_code"] == -1
    assert "not automatically retried" in result["error"]
    assert "may still be running" in result["error"]
