"""An agent built by the standalone API server can compact its stored session."""
from unittest.mock import MagicMock

from api_server.server import StandaloneAPIServer
from api_server.session_store import ApiSessionDB, attach_session_db


def test_factory_agent_compacts_its_stored_session(tmp_path, monkeypatch):
    from gateway.run import GatewayRunner

    db = ApiSessionDB(tmp_path / "state.db")
    server = StandaloneAPIServer()
    monkeypatch.setattr(server, "_ensure_session_db", lambda: db)
    monkeypatch.setattr("gateway.run._load_gateway_config", dict)
    monkeypatch.setattr("gateway.run._resolve_runtime_agent_kwargs", lambda: {
        "model": "gpt-5.6", "provider": "openai", "base_url": "https://api.openai.com/v1", "api_key": "fake",
        "api_mode": "codex_responses",
    })
    monkeypatch.setattr("hermes_cli.tools_config._get_platform_tools", lambda *a: [])
    monkeypatch.setattr(GatewayRunner, "_load_fallback_model", lambda: None)
    monkeypatch.setattr("agent.process_bootstrap.OpenAI", MagicMock())
    monkeypatch.setattr("agent.conversation_compression.lazy_compression_feasibility_check", lambda agent: None)
    monkeypatch.setattr("agent.context_compressor.ContextCompressor._generate_summary", lambda *a, **kw: "summary")

    db.create_session("long", source="webui")
    for i in range(120):
        db.append_message("long", role="assistant" if i % 2 else "user", content=f"message {i} " + "word " * 2000)
    agent = server._create_agent(session_id="long")
    attach_session_db(agent, db)
    history = db.get_messages_as_conversation("long")

    compacted, _ = agent._compress_context(history, "", approx_tokens=300_000)

    assert len(compacted) < len(history)
    assert len(db.get_messages_as_conversation(agent.session_id)) < len(history)
    db.close()
