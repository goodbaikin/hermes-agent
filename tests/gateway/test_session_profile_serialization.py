"""API profile identity must survive the SessionDB profile_name storage field."""
from functools import partial

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from api_server.handlers.sessions import (
    _normalize_session_record, handle_get_session, handle_list_sessions,
)
from api_server.session_store import ApiSessionDB as SessionDB


@pytest.mark.parametrize('record,expected', [
    ({'profile_name': 'cogateway-eng'}, 'cogateway-eng'),
    ({'profile': None, 'profile_name': 'cogateway-eng'}, 'cogateway-eng'),
    ({'profile': 'legacy-profile', 'profile_name': 'store-owner'}, 'legacy-profile'),
    ({}, None),
])
def test_normalized_profile_supports_both_storage_fields(record, expected):
    normalized = _normalize_session_record(record)
    assert normalized is not None
    assert normalized['profile'] == expected


@pytest.mark.asyncio
async def test_profile_name_reaches_list_and_detail_through_real_database(tmp_path):
    db = SessionDB(tmp_path / 'state.db')
    try:
        session_id = db.create_session('terminal-profile', 'webui', profile_name='cogateway-eng')
        db.append_message(session_id, role='user', content='terminal routing check')
        stored = db.get_session(session_id)
        assert stored is not None
        assert stored['profile_name'] == 'cogateway-eng'
        app = web.Application()
        args = {'check_auth': lambda request: None, 'ensure_session_db': lambda: db}
        app.router.add_get('/api/sessions', partial(handle_list_sessions, **args))
        app.router.add_get('/api/sessions/{session_id}', partial(handle_get_session, **args))
        async with TestClient(TestServer(app)) as client:
            response = await client.get('/api/sessions/' + session_id)
            assert response.status == 200
            assert (await response.json())['session']['profile'] == 'cogateway-eng'
            response = await client.get('/api/sessions')
            assert response.status == 200
            items = (await response.json())['items']
            assert next(s for s in items if s['id'] == session_id)['profile'] == 'cogateway-eng'
    finally:
        db.close()
