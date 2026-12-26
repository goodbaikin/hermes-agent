"""A task's own ``worktree``: a checkout of the named repository, or no run at all."""
import subprocess
from types import SimpleNamespace

import pytest

from agent.subagents import child_run, worktree
from agent.subagents.progress import task_of_message
from agent.title_generator import apply_subagent_title
from tools.delegate_tool_tasks import _resolve_task_worktrees


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    run = lambda *args: subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                                       check=True, capture_output=True, text=True).stdout
    run("init", "-q")
    (root / "a.txt").write_text("a\n")
    run("add", ".")
    run("commit", "-qm", "one")
    return SimpleNamespace(path=root, git=run)


def test_a_task_gets_its_own_checkout_without_the_setting_and_the_repository_stays_clean(repo):
    (repo.path / "sub").mkdir()
    roots, err = _resolve_task_worktrees([{"goal": "x", "worktree": str(repo.path / "sub")}, {"goal": "y"}])
    assert err is None and roots == [str(repo.path), None]
    info = child_run._create_isolated_worktree(None, None, "sa-0-1", repo=roots[0])
    assert info["path"] != str(repo.path) and info["repo_root"] == str(repo.path)
    assert repo.git("status", "--porcelain") == ""
    note = worktree.build_worktree_context_note(info)
    assert str(repo.path) in note and task_of_message(f"CONTEXT:\nbrief\n\nTASK:\nfix it{note}") == "fix it"


def test_every_advertised_task_field_is_cores_own():
    """A field missing from the reserved names is refused at the call, by every delegation backend."""
    from agent.delegation_provider import RESERVED_TASK_PARAMETERS
    from tools.delegate_task_tool import DELEGATE_TASK_SCHEMA
    assert set(DELEGATE_TASK_SCHEMA["parameters"]["properties"]["tasks"]["items"]["properties"]) <= RESERVED_TASK_PARAMETERS


def test_a_path_that_is_no_repository_refuses_the_call(tmp_path):
    for bad in (str(tmp_path), str(tmp_path / "missing"), 3):
        roots, err = _resolve_task_worktrees([{"goal": "x", "worktree": bad}])
        assert not roots and "Task 0 'worktree'" in err


def test_a_checkout_that_cannot_be_made_stops_the_child_instead_of_sharing(repo, monkeypatch):
    monkeypatch.setattr(worktree, "create_subagent_worktree", lambda *a, **kw: None)
    with pytest.raises(RuntimeError, match="did not run"):
        child_run._create_isolated_worktree(None, None, "sa-0-1", repo=str(repo.path))


def test_a_child_with_a_brief_is_titled_by_its_task():
    titles = []
    db = SimpleNamespace(set_session_title=lambda sid, title: titles.append(title) or True)
    apply_subagent_title(db, "kid", "CONTEXT:\nlong brief\n\nTASK:\nFix the flaky login test")
    assert titles == ["Subagent: Fix the flaky login test"]
