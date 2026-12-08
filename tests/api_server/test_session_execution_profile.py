"""Session rows retain the execution profile used for dynamic workspace routing."""

from api_server.session_store import ApiSessionDB as SessionDB


def test_session_upsert_persists_and_inherits_execution_profile(tmp_path):
    db = SessionDB(tmp_path / "state.db")
    try:
        # The gateway can create a bare row before the agent contributes its execution profile.
        db.create_session("parent", source="api_server")
        db.create_session("parent", source="api_server", profile="csharp-eng")

        # Continuations that do not repeat the value retain the parent's routing profile.
        db.create_session("child", source="api_server", parent_session_id="parent")

        parent = db.get_session("parent")
        child = db.get_session("child")
        assert parent is not None and parent["profile"] == "csharp-eng"
        assert child is not None and child["profile"] == "csharp-eng"

        # A later writer cannot silently move an established session to another profile.
        db.create_session("parent", source="unknown", profile="hobby")
        parent = db.get_session("parent")
        assert parent is not None and parent["profile"] == "csharp-eng"
    finally:
        db.close()
