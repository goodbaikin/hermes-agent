from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import threading
from unittest.mock import Mock

import pytest
import run_agent
from hermes_constants import get_hermes_home


def test_aiagent_resolves_profile_configured_workspace(monkeypatch, tmp_path):
    import agent.agent_init as agent_init
    import hermes_cli.profiles as profiles

    default_dir = tmp_path / "default"
    profile_dir = tmp_path / "profiles" / "webui-lite-eng"
    default_dir.mkdir(parents=True)
    profile_dir.mkdir(parents=True)
    (default_dir / "config.yaml").write_text("workspace_mode: replace\n", encoding="utf-8")
    (profile_dir / "config.yaml").write_text(
        "workspace_mode: replace\nactive_workspace: webui\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(agent_init, "get_hermes_home", lambda: str(default_dir))
    monkeypatch.setattr(profiles, "get_profile_dir", lambda name: profile_dir)

    assert agent_init._resolve_active_workspace(None, "webui-lite-eng") == "webui"


@pytest.mark.parametrize("same_home, profile_workspace", [(True, ""), (True, "dev"), (False, ""), (False, "dev")])
def test_workspace_config_reads_only_needed_unique_paths(monkeypatch, tmp_path, same_home, profile_workspace):
    import agent.agent_init as agent_init
    import hermes_cli.profiles as profiles

    home = tmp_path / "home"
    profile_home = home if same_home else tmp_path / "profile"
    home.mkdir()
    profile_home.mkdir(exist_ok=True)
    (home / "config.yaml").write_text("active_workspace: fallback\n", encoding="utf-8")
    (profile_home / "config.yaml").write_text(
        f"active_workspace: {profile_workspace}\n", encoding="utf-8")
    monkeypatch.setattr(agent_init, "get_hermes_home", lambda: home)
    monkeypatch.setattr(profiles, "get_profile_dir", lambda _: profile_home)
    monkeypatch.setattr("agent.workspace_manager.get_workspace_manager", lambda: SimpleNamespace(active_name="default"))
    loader = Mock(wraps=agent_init._load_yaml_config)
    monkeypatch.setattr(agent_init, "_load_yaml_config", loader)

    expected = profile_workspace or (None if same_home else "fallback")
    assert agent_init._resolve_active_workspace(None, "default") == expected
    paths = [call.args[0] for call in loader.call_args_list]
    assert paths == ([profile_home / "config.yaml", home / "config.yaml"]
                     if not same_home and not profile_workspace else [profile_home / "config.yaml"])
    loader.reset_mock()
    assert agent_init._resolve_active_workspace("explicit", "default") == "explicit"
    loader.assert_not_called()


def test_aiagent_accepts_profile_workspace_and_forwards(monkeypatch):
    captured = {}

    import agent.agent_init as agent_init

    def fake_init(agent, **kwargs):
        captured.update(kwargs)
        setattr(agent, "profile", kwargs.get("profile"))
        setattr(agent, "_workspace", kwargs.get("workspace"))

    monkeypatch.setattr(agent_init, "init_agent", fake_init)

    agent = run_agent.AIAgent(
        model="dummy-model",
        profile="webui-lite-eng",
        workspace="dev",
    )

    assert captured["profile"] == "webui-lite-eng"
    assert captured["workspace"] == "dev"
    assert getattr(agent, "profile") == "webui-lite-eng"
    assert getattr(agent, "_workspace") == "dev"


def test_ensure_db_session_persists_profile_metadata():
    class FakeSessionDB:
        def __init__(self):
            self.created = {}

        def create_session(self, **kwargs):
            self.created = kwargs
            return kwargs["session_id"]

    db = FakeSessionDB()
    agent = SimpleNamespace(
        _session_db_created=False,
        _session_db=db,
        session_id="session-1",
        platform="api_server",
        model="dummy-model",
        _session_init_model_config={},
        _cached_system_prompt="system",
        _parent_session_id=None,
        profile="webui-lite-eng",
    )

    run_agent.AIAgent._ensure_db_session(agent)  # type: ignore[arg-type]

    assert agent._session_db_created is True
    assert db.created["profile"] == "webui-lite-eng"


def test_run_conversation_binds_agent_workspace_context(monkeypatch):
    captured = {}

    import agent.agent_init as agent_init
    import agent.conversation_loop as conversation_loop
    from agent.workspace_context import get_workspace

    def fake_init(agent, **kwargs):
        setattr(agent, "profile", kwargs.get("profile"))
        setattr(agent, "_workspace", kwargs.get("workspace"))

    def fake_run_conversation(agent, *args, **kwargs):
        captured["workspace_during_turn"] = get_workspace()
        return {"final_response": "ok"}

    monkeypatch.setattr(agent_init, "init_agent", fake_init)
    monkeypatch.setattr(conversation_loop, "run_conversation", fake_run_conversation)

    agent = run_agent.AIAgent(
        model="dummy-model",
        profile="csharp-eng",
        workspace="dev",
    )

    result = agent.run_conversation("hello")

    assert result["final_response"] == "ok"
    assert captured["workspace_during_turn"] == "dev"
    assert get_workspace() is None


def test_run_conversation_binds_agent_hermes_home_context(monkeypatch, tmp_path):
    captured = {}
    profile_home = tmp_path / "profiles" / "csharp-eng"
    profile_home.mkdir(parents=True)
    ambient_home = get_hermes_home()

    import agent.agent_init as agent_init
    import agent.conversation_loop as conversation_loop

    def fake_init(agent, **kwargs):
        agent.profile = kwargs.get("profile")
        agent._workspace = kwargs.get("workspace")
        agent._hermes_home = str(profile_home)

    def fake_run_conversation(agent, *args, **kwargs):
        captured["home_during_turn"] = get_hermes_home()
        return {"final_response": "ok"}

    monkeypatch.setattr(agent_init, "init_agent", fake_init)
    monkeypatch.setattr(conversation_loop, "run_conversation", fake_run_conversation)

    agent = run_agent.AIAgent(
        model="dummy-model",
        profile="csharp-eng",
        workspace="dev",
    )
    result = agent.run_conversation("hello")

    assert result["final_response"] == "ok"
    assert captured["home_during_turn"] == profile_home
    assert get_hermes_home() == ambient_home


def test_concurrent_agents_keep_profile_homes_isolated(monkeypatch, tmp_path):
    homes = {
        "csharp-eng": tmp_path / "profiles" / "csharp-eng",
        "webui-lite-eng": tmp_path / "profiles" / "webui-lite-eng",
    }
    for home in homes.values():
        home.mkdir(parents=True)
    barrier = threading.Barrier(2)

    import agent.agent_init as agent_init
    import agent.conversation_loop as conversation_loop

    def fake_init(agent, **kwargs):
        profile = str(kwargs.get("profile") or "")
        agent.profile = profile
        agent._workspace = kwargs.get("workspace")
        agent._hermes_home = str(homes[profile])

    def fake_run_conversation(agent, *args, **kwargs):
        barrier.wait(timeout=5)
        return {
            "final_response": "ok",
            "profile": agent.profile,
            "home": str(get_hermes_home()),
        }

    monkeypatch.setattr(agent_init, "init_agent", fake_init)
    monkeypatch.setattr(conversation_loop, "run_conversation", fake_run_conversation)
    agents = [
        run_agent.AIAgent(model="dummy", profile=profile, workspace="dev")
        for profile in homes
    ]

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda agent: agent.run_conversation("hello"), agents))

    assert {result["profile"]: result["home"] for result in results} == {
        profile: str(home) for profile, home in homes.items()
    }