"""Display-only image delivery for the standalone API; never rewrite model history."""

import base64
import json
import os
import re
import stat
from pathlib import Path

from gateway.platforms.base import MEDIA_TAG_CLEANUP_RE, validate_media_delivery_path
from tools.vision_tools_image_prep import (
    _EXTENSION_MIME_TYPES,
    _detect_image_mime_type_from_bytes,
)

MAX_IMAGE_BYTES = 5 * 1024 * 1024  # Same limit as the gateway API resolver.


def render_assistant_media(content, *, role, session_id, history):
    """Inline explicit images evidenced in this session's tool results, or return unchanged.

    Call only at an authorized display boundary, with raw history belonging to the
    given session. Live model history may omit session_id; persisted rows may not
    borrow evidence from another session. Tool evidence is a disclosure gate, not
    a file-ownership registry. User text and unsupported/missing files stay literal.
    """
    if role != "assistant" or not session_id or not isinstance(content, str) or "MEDIA:" not in content:
        return content
    evidence = [
        message["content"] if isinstance(message["content"], str) else json.dumps(message["content"])
        for message in history
        if message.get("role") == "tool"
        and message.get("session_id", session_id) == session_id
        and isinstance(message.get("content"), (str, list, dict))
    ]
    remaining = MAX_IMAGE_BYTES  # Bound the entire response, not just each image.

    def replace(match):
        nonlocal remaining
        raw_path = match.group("path").strip("`\"'")
        # Exact path-token evidence: a path in user prose or another session is not consent.
        token = re.compile(r"(?<![\w/\\.-])" + re.escape(raw_path) + r"(?![\w/\\.-])")
        if not any(token.search(text) for text in evidence):
            return match.group(0)
        safe_path = validate_media_delivery_path(raw_path, session_key=session_id)
        if not safe_path:
            return match.group(0)
        path = Path(safe_path)
        expected_mime = _EXTENSION_MIME_TYPES.get(path.suffix.lower())
        if not expected_mime or expected_mime == "image/svg+xml":
            return match.group(0)
        try:
            # Bound reads even if the file grows; don't block on a swapped FIFO or follow a leaf symlink.
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
            with os.fdopen(os.open(path, flags), "rb") as image:
                opened = os.fstat(image.fileno())
                current = path.stat()
                if (not stat.S_ISREG(opened.st_mode) or opened.st_size > remaining
                        or (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino)
                        or validate_media_delivery_path(str(path), session_key=session_id) != str(path)):
                    return match.group(0)
                data = image.read(remaining + 1)
        except (OSError, ValueError):
            return match.group(0)
        if len(data) > remaining or _detect_image_mime_type_from_bytes(data) != expected_mime:
            return match.group(0)
        remaining -= len(data)
        return f"![image](data:{expected_mime};base64,{base64.b64encode(data).decode('ascii')})"

    return MEDIA_TAG_CLEANUP_RE.sub(replace, content)
