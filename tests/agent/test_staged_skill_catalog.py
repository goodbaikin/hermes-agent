"""Staged catalogs preserve discovery and a session's cached prompt bytes."""
import json
from contextlib import closing
from types import SimpleNamespace

import pytest

from agent import prompt_builder as pb
from agent.conversation_loop import _restore_or_build_system_prompt
from agent.system_prompt import _skills_prompt
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from api_server.session_store import ApiSessionDB as SessionDB
from tools import skills_tool as st
from tools.registry import registry


def write_skill(home, category, name, description):
    path = home / "skills" / category / name / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\nname: {name}\ndescription: {description}\n---\nInstructions for {name}.\n")
    return path


def call(tool_name="skills_list", **args):
    result = registry.dispatch(tool_name, args)
    return json.loads(result) if isinstance(result, str) else result


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    pb.clear_skills_system_prompt_cache()
    st._SKILLS_CACHE.clear()
    yield tmp_path
    pb.clear_skills_system_prompt_cache()
    st._SKILLS_CACHE.clear()


@pytest.mark.parametrize("categories", ["media,unused", "[media]"])
def test_profile_config_routes_discovery_and_separates_caches(home, categories):
    profile = home / "profiles" / "work"
    write_skill(profile, "engineering", "node-ops", "Manage remote nodes")
    write_skill(profile, "media/audio", "hidden-song", "Compose songs")
    write_skill(home, "media", "default-only", "Must not leak")
    (profile / "config.yaml").write_text(
        f"skills:\n  catalog_mode: discovery\n  compact_categories: {categories}\n")
    desc = profile / "skills" / "media/audio" / "DESCRIPTION.md"
    desc.write_text("---\ndescription: Audio workflows\n---\n")
    agent = SimpleNamespace(platform="cli", valid_tool_names={"skills_list", "skill_view", "node_list"},
                            _session_db=SimpleNamespace(db_path=profile / "state.db"))
    staged = _skills_prompt(agent)
    assert "node-ops: Manage remote nodes" in staged and "default-only" not in staged
    assert "hidden-song" not in staged and "media/audio [discovery, 1 skills]" in staged
    assert "Audio workflows" in staged and "skills_list(category='media/audio')" in staged
    token = set_hermes_home_override(str(profile))
    try:
        assert [s["name"] for s in call(category="media/audio")["skills"]] == ["hidden-song"]
        assert call("skill_view", name="hidden-song")["success"]
    finally:
        reset_hermes_home_override(token)
    (profile / "config.yaml").write_text("skills:\n  compact_categories: [media]\n")
    assert "hidden-song: Compose songs" in _skills_prompt(agent)
    assert "names only" in pb.build_skills_system_prompt(
        compact_categories=frozenset({"media"}), skills_dir_override=profile / "skills")
    (profile / "config.yaml").write_text("skills:\n  catalog_mode: discovery\n  compact_categories: [media]\n")
    assert "hidden-song" in pb.build_skills_system_prompt(
        available_tools={"skill_view"}, skills_dir_override=profile / "skills")


def test_updated_tools_and_new_catalog_do_not_mutate_restored_session(home):
    (home / "config.yaml").write_text("skills:\n  catalog_mode: discovery\n  compact_categories: [media]\n")
    path = write_skill(home, "media/audio", "song", "Old melody")
    with closing(SessionDB(db_path=home / "state.db")) as db:
        agent = SimpleNamespace(platform="cli", model="test", provider="test", session_id="staged",
                                valid_tool_names={"skills_list", "skill_view"}, _session_db=db,
                                _use_prompt_caching=False, _bot_mode_protocol=False)
        pinned = _skills_prompt(agent) + "\nModel: test\nProvider: test\nPlatform: cli"
        db.create_session(agent.session_id, source="cli")
        db.update_system_prompt(agent.session_id, pinned)
        assert call(query="melody")["count"] == 1
        path.write_text(path.read_text().replace("Old melody", "Updated harmony"))
        write_skill(home, "media/audio", "new-song", "New harmony")
        assert call(query="harmony")["total_matches"] == 2
        assert call(query="melody")["count"] == 0
        assert call("skill_view", name="new-song")["success"]
        agent._build_system_prompt = lambda _: pytest.fail("restored session rebuilt its prompt")
        _restore_or_build_system_prompt(agent, None, [{"role": "user", "content": "continue"}])
        assert agent._cached_system_prompt == pinned == db.get_session(agent.session_id)["system_prompt"]
        assert "media/audio [discovery, 2 skills]" in _skills_prompt(agent)


def test_search_broadens_only_empty_multi_term_queries_and_reports_omissions(home):
    for i in range(12):
        write_skill(home, "media", f"song-{i:02}", "Music harmony")
    write_skill(home, "engineering", "remote-node", "Music operations")
    write_skill(home, "media", "long-description", "x" * 4100 + " uniqueterm")
    assert call(query="song-01")["skills"][0]["name"] == "song-01"
    assert call(query="uniqueterm")["skills"][0]["description_truncated"]
    result = call(category="media", query="harmony absent", limit=2)
    assert result["match_mode"] == "any_term" and result["count"] == len(result["skills"]) == 2
    assert result["total_matches"] == 12 and result["omitted_count"] == 10 and result["has_more"]
    assert result == call(category="media", query="harmony absent", limit=2)
    strict = call(category="media", query="music harmony")
    assert strict["match_mode"] == "all_terms" and strict["count"] == 10
    assert call(category="missing", query="music absent")["total_matches"] == 0
    for query in ("absent", "absent missing", "!!!"):
        assert call(category="media", query=query)["total_matches"] == 0
    complete = call(category="media")
    assert complete["count"] == complete["total_matches"] == 13 and not complete["has_more"]
