"""Remote capture results must be bounded; unsupported input must not be delivered."""
import asyncio
import base64
import json
from pathlib import Path

import pytest

from node_client.cua_handler import CuaHandler
from tools import node_computer_use as adapter
from tools.registry import registry


PNG = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aXioAAAAASUVORK5CYII=')


@pytest.mark.parametrize('nested', [False, True])
@pytest.mark.parametrize('kind', ['valid', 'encoded_limit', 'decoded_limit', 'invalid', 'not_png', 'wrong_type'])
def test_capture_does_not_put_image_data_in_tool_history(monkeypatch, kind, nested):
    encoded = {'valid': base64.b64encode(PNG).decode(), 'invalid': 'invalid-base64!',
               'not_png': base64.b64encode(b'not an image').decode(), 'wrong_type': 42}.get(kind)
    if kind == 'encoded_limit':
        encoded = 'A' * (7 * 1024 * 1024 + 1)
    if kind == 'decoded_limit':
        encoded = base64.b64encode(b'\x89PNG\r\n\x1a\n' + b'x' * (5 * 1024 * 1024)).decode()
    capture = {'success': True, 'screenshot_png_b64': encoded, 'elements': []}
    payload = {'success': True, 'action_result': {'success': True}, 'capture': capture} if nested else capture
    monkeypatch.setattr(adapter, 'node_invoke', lambda *a, **kw: json.dumps({'ok': True, 'payload': payload}))
    output = registry.dispatch('node_computer_use', {'action': 'capture', 'node_id': 'main', 'backend': 'cua',
                                                   'pid': 1, 'window_id': 2}, task_id='capture-test')
    result = json.loads(output)
    image = result.get('capture', result)
    assert result['success'] and 'screenshot_png_b64' not in image
    assert len(output) < 4096
    if kind == 'valid':
        assert Path(image['screenshot_path']).read_bytes() == PNG
    else:
        assert image['screenshot_error'] and 'screenshot_path' not in image
    if nested:
        assert result['action_result']['success']


def test_coordinate_scroll_is_not_silently_delivered():
    class Driver(CuaHandler):
        def __init__(self):
            super().__init__()
            self.calls = []
        async def _check(self, tool, required):
            return {'tree_format': {}}
        async def _call(self, tool, args):
            self.calls.append((tool, args))
            return {'success': True, 'screenshot_png_b64': 'image', 'elements': [{'element_token': 'snapshot:1'}]}
    async def run():
        driver = Driver()
        target = {'session': 'test', 'pid': 1, 'window_id': 2}
        assert (await driver({'action': 'capture', **target}))['success']
        for point in ([10, 20], [80, 90]):
            result = await driver({'action': 'scroll', 'direction': 'down', 'coordinate': point, **target})
            assert not result['success'] and 'Coordinate scrolling' in result['error']
        assert [tool for tool, args in driver.calls] == ['get_window_state']
        assert (await driver({'action': 'scroll', 'direction': 'down', 'element_token': 'snapshot:1', **target}))['success']
        assert driver.calls[1][0] == 'scroll' and driver.calls[1][1]['element_token'] == 'snapshot:1'
    asyncio.run(run())
