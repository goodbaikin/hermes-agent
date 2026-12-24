import json

from agent.tool_dispatch_helpers import _should_log_tool_failure_warning


def test_skill_manage_read_before_write_refusal_is_not_warning_noise():
    result = json.dumps(
        {
            "success": False,
            "error": "Refusing background curator patch for skill 'x'",
            "_read_before_write_required": True,
        }
    )

    assert _should_log_tool_failure_warning("skill_manage", result) is False


def test_skill_manage_real_error_still_warns():
    result = json.dumps({"success": False, "error": "boom"})

    assert _should_log_tool_failure_warning("skill_manage", result) is True
