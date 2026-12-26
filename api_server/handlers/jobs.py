import contextlib
import re
from typing import Any, Optional
from aiohttp import web

try:
    from cron.jobs import (
        list_jobs as _cron_list,
        get_job as _cron_get,
        create_job as _cron_create,
        update_job as _cron_update,
        remove_job as _cron_remove,
        pause_job as _cron_pause,
        resume_job as _cron_resume,
        trigger_job as _cron_trigger,
    )
    _CRON_AVAILABLE = True
except ImportError:
    _CRON_AVAILABLE = False
    _cron_list = None
    _cron_get = None
    _cron_create = None
    _cron_update = None
    _cron_remove = None
    _cron_pause = None
    _cron_resume = None
    _cron_trigger = None

_MAX_NAME_LENGTH = 200
_MAX_PROMPT_LENGTH = 5000
_UPDATE_ALLOWED_FIELDS = {"name", "schedule", "prompt", "deliver", "skills", "skill", "repeat", "enabled"}
_JOB_ID_RE = re.compile(r"[a-f0-9]{12}")


def _check_jobs_available() -> Optional[web.Response]:
    if not _CRON_AVAILABLE:
        return web.json_response({"error": "Cron module not available"}, status=501)
    return None


def _check_job_id(request: web.Request) -> tuple:
    job_id = request.match_info["job_id"]
    if not _JOB_ID_RE.fullmatch(job_id):
        return job_id, web.json_response({"error": "Invalid job ID format"}, status=400)
    return job_id, None


@contextlib.contextmanager
def _job_scope(profile: Optional[str]):
    """Bind one profile's cron store; no name keeps the server's own profile."""
    if not profile:
        yield
        return
    from cron.scheduler_provider import _profile_cron_scope
    from hermes_cli.profiles import get_profile_dir, profile_exists

    if not profile_exists(profile):
        raise ValueError(f"Profile not found: {profile}")
    with _profile_cron_scope(get_profile_dir(profile)):
        yield


def _list_all_profiles(include_disabled: bool) -> list[dict[str, Any]]:
    """Every installed profile's jobs, each tagged with the profile that owns it."""
    from hermes_cli.profiles import profiles_to_serve

    jobs = []
    for name, _home in profiles_to_serve(
        True, include_standalone=True, include_parked=True,
    ):
        with _job_scope(name):
            jobs.extend(
                {**job, "profile": name}
                for job in _cron_list(include_disabled=include_disabled)
            )
    return jobs


async def handle_list_jobs(request: web.Request, *, check_auth) -> web.Response:
    auth_err = check_auth(request)
    if auth_err:
        return auth_err
    cron_err = _check_jobs_available()
    if cron_err:
        return cron_err
    try:
        include_disabled = request.query.get("include_disabled", "").lower() in ("true", "1")
        profile = request.query.get("profile")
        if profile == "all":
            return web.json_response({"jobs": _list_all_profiles(include_disabled)})
        with _job_scope(profile):
            jobs = _cron_list(include_disabled=include_disabled)
        return web.json_response({"jobs": jobs})
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


async def handle_create_job(request: web.Request, *, check_auth) -> web.Response:
    auth_err = check_auth(request)
    if auth_err:
        return auth_err
    cron_err = _check_jobs_available()
    if cron_err:
        return cron_err
    try:
        body = await request.json()
        name = (body.get("name") or "").strip()
        schedule = (body.get("schedule") or "").strip()
        prompt = body.get("prompt", "")
        deliver = body.get("deliver", "local")
        skills = body.get("skills")
        repeat = body.get("repeat")

        if not name:
            return web.json_response({"error": "Name is required"}, status=400)
        if len(name) > _MAX_NAME_LENGTH:
            return web.json_response(
                {"error": f"Name must be ≤ {_MAX_NAME_LENGTH} characters"}, status=400,
            )
        if not schedule:
            return web.json_response({"error": "Schedule is required"}, status=400)
        if len(prompt) > _MAX_PROMPT_LENGTH:
            return web.json_response(
                {"error": f"Prompt must be ≤ {_MAX_PROMPT_LENGTH} characters"}, status=400,
            )
        if repeat is not None and (not isinstance(repeat, int) or repeat < 1):
            return web.json_response({"error": "Repeat must be a positive integer"}, status=400)

        kwargs: dict[str, Any] = {
            "prompt": prompt,
            "schedule": schedule,
            "name": name,
            "deliver": deliver,
        }
        if skills:
            kwargs["skills"] = skills
        if repeat is not None:
            kwargs["repeat"] = repeat

        with _job_scope(request.query.get("profile")):
            job = _cron_create(**kwargs)
        return web.json_response({"job": job})
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


async def handle_get_job(request: web.Request, *, check_auth) -> web.Response:
    auth_err = check_auth(request)
    if auth_err:
        return auth_err
    cron_err = _check_jobs_available()
    if cron_err:
        return cron_err
    job_id, id_err = _check_job_id(request)
    if id_err:
        return id_err
    try:
        with _job_scope(request.query.get("profile")):
            job = _cron_get(job_id)
        if not job:
            return web.json_response({"error": "Job not found"}, status=404)
        return web.json_response({"job": job})
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


async def handle_update_job(request: web.Request, *, check_auth) -> web.Response:
    auth_err = check_auth(request)
    if auth_err:
        return auth_err
    cron_err = _check_jobs_available()
    if cron_err:
        return cron_err
    job_id, id_err = _check_job_id(request)
    if id_err:
        return id_err
    try:
        body = await request.json()
        sanitized = {k: v for k, v in body.items() if k in _UPDATE_ALLOWED_FIELDS}
        if not sanitized:
            return web.json_response({"error": "No valid fields to update"}, status=400)
        if "name" in sanitized and len(sanitized["name"]) > _MAX_NAME_LENGTH:
            return web.json_response(
                {"error": f"Name must be ≤ {_MAX_NAME_LENGTH} characters"}, status=400,
            )
        if "prompt" in sanitized and len(sanitized["prompt"]) > _MAX_PROMPT_LENGTH:
            return web.json_response(
                {"error": f"Prompt must be ≤ {_MAX_PROMPT_LENGTH} characters"}, status=400,
            )
        with _job_scope(request.query.get("profile")):
            job = _cron_update(job_id, sanitized)
        if not job:
            return web.json_response({"error": "Job not found"}, status=404)
        return web.json_response({"job": job})
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


async def handle_delete_job(request: web.Request, *, check_auth) -> web.Response:
    auth_err = check_auth(request)
    if auth_err:
        return auth_err
    cron_err = _check_jobs_available()
    if cron_err:
        return cron_err
    job_id, id_err = _check_job_id(request)
    if id_err:
        return id_err
    try:
        with _job_scope(request.query.get("profile")):
            success = _cron_remove(job_id)
        if not success:
            return web.json_response({"error": "Job not found"}, status=404)
        return web.json_response({"ok": True})
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


async def handle_pause_job(request: web.Request, *, check_auth) -> web.Response:
    auth_err = check_auth(request)
    if auth_err:
        return auth_err
    cron_err = _check_jobs_available()
    if cron_err:
        return cron_err
    job_id, id_err = _check_job_id(request)
    if id_err:
        return id_err
    try:
        with _job_scope(request.query.get("profile")):
            job = _cron_pause(job_id)
        if not job:
            return web.json_response({"error": "Job not found"}, status=404)
        return web.json_response({"job": job})
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


async def handle_resume_job(request: web.Request, *, check_auth) -> web.Response:
    auth_err = check_auth(request)
    if auth_err:
        return auth_err
    cron_err = _check_jobs_available()
    if cron_err:
        return cron_err
    job_id, id_err = _check_job_id(request)
    if id_err:
        return id_err
    try:
        with _job_scope(request.query.get("profile")):
            job = _cron_resume(job_id)
        if not job:
            return web.json_response({"error": "Job not found"}, status=404)
        return web.json_response({"job": job})
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


async def handle_run_job(request: web.Request, *, check_auth) -> web.Response:
    auth_err = check_auth(request)
    if auth_err:
        return auth_err
    cron_err = _check_jobs_available()
    if cron_err:
        return cron_err
    job_id, id_err = _check_job_id(request)
    if id_err:
        return id_err
    try:
        with _job_scope(request.query.get("profile")):
            job = _cron_trigger(job_id)
        if not job:
            return web.json_response({"error": "Job not found"}, status=404)
        return web.json_response({"job": job})
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)
