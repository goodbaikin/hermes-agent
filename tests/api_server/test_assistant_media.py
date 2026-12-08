"""Real files/SessionDB/HTTP: media is a display projection, not new model context."""
import base64
import json
from functools import partial

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from api_server import media
from api_server.handlers.sessions import handle_get_session_messages, handle_session_messages_diff
from hermes_constants import get_hermes_home
from api_server.session_store import ApiSessionDB as SessionDB


@pytest.fixture
def image_path(tmp_path):
    path = tmp_path / "screen shot.png"
    Image.new("RGB", (1, 1)).save(path)
    return path


def render(text, path, **kwargs):
    defaults = dict(role="assistant", session_id="own", history=[
        {"role": "tool", "session_id": "own", "content": json.dumps({"screenshot_path": str(path)})},
    ])
    return media.render_assistant_media(text, **(defaults | kwargs))


def test_explicit_images_are_display_only_and_session_evidenced(image_path):
    text = f'Here: `MEDIA:{image_path}`\nDone.'
    data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    assert render(text, image_path) == f"Here: ![image](data:image/png;base64,{data})\nDone."
    assert render(f'MEDIA:"{image_path}"', image_path).startswith("![image](data:")
    live_history = [{"role": "tool", "content": [{"type": "text", "text": str(image_path)}]}]
    assert render(text, image_path, history=live_history).startswith("Here: ![image](data:")
    for role in ("user", "tool", "system"):
        assert render(text, image_path, role=role) == text
    for history in ([], [{"role": "user", "content": str(image_path)}],
                    [{"role": "tool", "session_id": "other", "content": str(image_path)}],
                    [{"role": "tool", "content": str(image_path) + ".private"}]):
        assert render(text, image_path, history=history) == text
    assert render("ordinary **text**\n/media/image.png", image_path) == "ordinary **text**\n/media/image.png"
    assert render(None, image_path) is None
    assert render([{"type": "text", "text": text}], image_path) == [{"type": "text", "text": text}]


def test_unsafe_missing_non_image_and_size_boundaries(image_path, monkeypatch):
    home = get_hermes_home()
    assert home != home.home() / ".hermes"  # This test must never touch the production profile.
    secret = home / "browser-profile" / "secret.png"
    secret.parent.mkdir(parents=True)
    secret.write_bytes(image_path.read_bytes())
    linked = image_path.parent / "linked.png"
    linked.symlink_to(secret)
    invalid = image_path.parent / "not-image.png"
    invalid.write_text("private text, not an image")
    svg = image_path.parent / "active.svg"
    svg.write_text('<svg xmlns="http://www.w3.org/2000/svg"/>')
    wrong_type = image_path.parent / "wrong.jpg"
    wrong_type.write_bytes(image_path.read_bytes())
    for path in (secret, linked, invalid, svg, wrong_type, image_path.parent / "missing.png"):
        text = f"MEDIA:{path}"
        assert render(text, path) == text
    monkeypatch.setattr(media, "MAX_IMAGE_BYTES", image_path.stat().st_size)
    text = f"MEDIA:{image_path}\nMEDIA:{image_path}"
    out = render(text, image_path)
    assert out.count("data:image/png;base64,") == 1
    assert out.endswith(f"MEDIA:{image_path}")
    monkeypatch.setattr(media, "MAX_IMAGE_BYTES", image_path.stat().st_size - 1)
    assert render(text, image_path) == text


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["normal", "paged", "diff", "lineage", "denied"])
async def test_history_http_projects_only_authorized_assistant_images(mode, image_path):
    db = SessionDB(get_hermes_home() / "state.db")
    db.create_session("parent-session", "web")
    db.create_session("own-session", "web", parent_session_id="parent-session")
    db.create_session("foreign-session", "web")
    text = f"Image:\nMEDIA:{image_path}"
    try:
        # An image found only in a different session must not become readable here.
        db.append_message("foreign-session", "tool", str(image_path), tool_name="computer_use")
        db.append_message("parent-session", "assistant", text)
        db.append_message("own-session", "user", text)
        tool_id = db.append_message("own-session", "tool", json.dumps({"screenshot_path": str(image_path)}),
                                    tool_name="computer_use")
        db.append_message("own-session", "assistant", text, reasoning="kept", finish_reason="stop")
        before = db.get_messages("own-session")
        parent_before = db.get_messages("parent-session")
        app = web.Application()
        args = dict(check_auth=(lambda _: web.json_response({"error": "denied"}, status=401))
                    if mode == "denied" else (lambda _: None), ensure_session_db=lambda: db)
        handler = handle_session_messages_diff if mode == "diff" else handle_get_session_messages
        app.router.add_get("/api/sessions/{session_id}/messages", partial(handler, **args))
        query = {"paged": "?limit=1&offset=2", "diff": f"?since={tool_id}",
                 "lineage": "?include_lineage=true"}.get(mode, "")
        async with TestClient(TestServer(app)) as client:
            response = await client.get("/api/sessions/own-session/messages" + query)
            if mode == "denied":
                assert response.status == 401
                return
            assert response.status == 200
            payload = await response.json()
        items = payload["items"]
        final = next(row for row in items if row["session_id"] == "own-session" and row["role"] == "assistant")
        expected = {**before[-1], "content": render(text, image_path)}
        assert final == expected
        expected_count = {"normal": 3, "paged": 1, "diff": 1, "lineage": 4}[mode]
        assert len(items) == expected_count
        assert payload["total"] == (3 if mode == "paged" else expected_count)
        if mode in {"normal", "lineage"}:
            assert next(row for row in items if row["role"] == "user")["content"] == text
        if mode == "lineage":
            assert payload["lineage"] == ["parent-session", "own-session"]
            assert next(row for row in items if row["session_id"] == "parent-session")["content"] == text
        assert db.get_messages("own-session") == before
        assert db.get_messages("parent-session") == parent_before
    finally:
        db.close()
