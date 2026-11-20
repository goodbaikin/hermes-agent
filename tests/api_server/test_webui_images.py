"""WebUI image attachments stay displayable after the turn: the DB keeps only text."""
import base64

from api_server import utils

PNG = bytes.fromhex("89504e470d0a1a0a") + b"pixels"


def test_image_attachment_is_kept_and_referenced(tmp_path, monkeypatch):
    images = tmp_path / "webui-images"
    monkeypatch.setattr(utils, "webui_image_dir", lambda: images)
    attachment = {"contentType": "image/png", "base64": base64.b64encode(PNG).decode()}

    content, persisted = utils._build_user_content("look", [attachment])

    (kept,) = images.iterdir()
    assert kept.read_bytes() == PNG
    assert utils.WEBUI_IMAGE_NAME_RE.fullmatch(kept.name)
    assert persisted == f"look\n\n[Image attached at: {kept}]"
    assert content[0] == {"type": "text", "text": persisted}
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    # Same bytes reuse the same file.
    assert utils._build_user_content("again", [attachment])[1].endswith(f"{kept}]")
    assert len(list(images.iterdir())) == 1
