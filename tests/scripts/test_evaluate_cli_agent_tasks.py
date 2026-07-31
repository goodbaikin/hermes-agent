import importlib.util
import json
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "evaluate_cli_agent_tasks.py"
sys.path.insert(0, str(SCRIPT.parent))
SPEC = importlib.util.spec_from_file_location("evaluate_cli_agent_tasks", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_summarize_output_for_supported_harnesses(tmp_path):
    usage_file = tmp_path / "usage.json"
    usage_file.write_text(
        json.dumps({"completed": True, "failed": False, "input_tokens": 10, "output_tokens": 2}),
        encoding="utf-8",
    )
    usage, tools, completed = MODULE.summarize_output("hermes", "answer", usage_file)
    assert (usage["input_tokens"], tools["count"], completed) == (10, None, True)

    codex = "\n".join([
        json.dumps({"type": "item.completed", "item": {"type": "command_execution", "status": "completed"}}),
        json.dumps({"type": "turn.completed", "usage": {"input_tokens": 20, "output_tokens": 3}}),
    ])
    usage, tools, completed = MODULE.summarize_output("codex", codex)
    assert (usage["input_tokens"], tools["count"], completed) == (20, 1, True)

    omp = "\n".join([
        json.dumps({"type": "turn_end", "message": {"usage": {"input": 30, "output": 4}},
                    "toolResults": [{"isError": False}]}),
        json.dumps({"type": "turn_end", "message": {"usage": {"input": 12, "output": 2}},
                    "toolResults": []}),
        json.dumps({"type": "agent_end"}),
    ])
    usage, tools, completed = MODULE.summarize_output("omp", omp)
    assert (usage["input"], usage["output"], tools["count"], completed) == (42, 6, 1, True)

    opencode = "\n".join([
        json.dumps({"type": "tool_use", "part": {"error": False}}),
        json.dumps({"type": "step_finish", "part": {"reason": "stop", "tokens": {
            "input": 40, "output": 5, "reasoning": 1, "cache": {"read": 6, "write": 0}
        }}}),
    ])
    usage, tools, completed = MODULE.summarize_output("opencode", opencode)
    assert (usage["input_tokens"], usage["cache_read_tokens"], tools["count"], completed) == (40, 6, 1, True)
