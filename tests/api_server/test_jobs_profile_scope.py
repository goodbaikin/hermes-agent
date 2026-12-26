"""?profile= on the jobs API reads and changes the named profile's own cron store."""

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from api_server.handlers import jobs
from cron.jobs import create_job, get_job, use_cron_store


@pytest.mark.asyncio
async def test_jobs_are_listed_and_changed_in_their_own_profile(tmp_path, monkeypatch):
    homes = {"default": tmp_path, "work": tmp_path / "profiles" / "work"}
    homes["work"].mkdir(parents=True)
    monkeypatch.setattr("hermes_cli.profiles.profile_exists", lambda name: name in homes)
    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", homes.__getitem__)
    monkeypatch.setattr(
        "hermes_cli.profiles.profiles_to_serve", lambda *_a, **_k: list(homes.items())
    )
    ids = {}
    for name, home in homes.items():
        with use_cron_store(home):
            ids[name] = create_job(prompt="hi", schedule="every 1h", name=name)["id"]

    def wrap(handler):
        async def endpoint(request):
            return await handler(request, check_auth=lambda _: None)
        return endpoint

    app = web.Application()
    app.router.add_get("/api/jobs", wrap(jobs.handle_list_jobs))
    app.router.add_post("/api/jobs/{job_id}/pause", wrap(jobs.handle_pause_job))
    async with TestClient(TestServer(app)) as client:
        listed = await (await client.get("/api/jobs?profile=all")).json()
        assert {j["id"]: j["profile"] for j in listed["jobs"]} == {
            ids["default"]: "default", ids["work"]: "work",
        }
        pause = f"/api/jobs/{ids['work']}/pause"
        assert (await client.post(f"{pause}?profile=default")).status == 404
        assert (await client.post(f"{pause}?profile=work")).status == 200
        missing = await client.post(f"{pause}?profile=nope")
        assert "Profile not found" in (await missing.json())["error"]
        active = await (await client.get("/api/jobs?profile=all")).json()
        assert [j["id"] for j in active["jobs"]] == [ids["default"]]
    with use_cron_store(homes["work"]):
        assert get_job(ids["work"])["state"] == "paused"
