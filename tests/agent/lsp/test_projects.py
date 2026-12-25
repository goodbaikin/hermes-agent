from agent.lsp.client import LSPClient, file_uri
from agent.lsp.projects import project_settings

PROJECTS = {
    "C:/Work/App": {"python": {"analysis": {"extraPaths": ["${workspaceFolder}/src"]}}},
    "C:/Work/App/nested/": {"python": {}},
    "/srv/app": {"ty": {"a": 1}, "python": {"analysis": {"extraPaths": ["src"]}}},
}


def test_the_innermost_project_holding_the_path_applies():
    assert project_settings(PROJECTS, "c:\\work\\app\\src\\x.py") == (
        "C:/Work/App", {"python": {"analysis": {"extraPaths": ["C:/Work/App/src"]}}})
    assert project_settings(PROJECTS, "C:/Work/App/nested/x.py") == ("C:/Work/App/nested", {"python": {}})
    assert project_settings(PROJECTS, "C:/Work/Application/x.py") is None
    assert project_settings(None, "/srv/app/x.py") is None


def test_a_server_gets_project_settings_only_for_that_project():
    client = LSPClient(server_id="x", workspace_root="/srv/other", command=["x"], projects=PROJECTS,
                       initialization_options={"python": {"pythonPath": "/py"}})
    ask = lambda section, root: client._config_section({"section": section, "scopeUri": file_uri(root)})
    assert ask("python", "/srv/app") == {"pythonPath": "/py", "analysis": {"extraPaths": ["src"]}}
    assert ask("ty", "/srv/app") == {"a": 1}
    assert ask("python", "/srv/other") == client._config_section({"section": "python"}) == {"pythonPath": "/py"}
    assert ask("ty", "/srv/other") is None
