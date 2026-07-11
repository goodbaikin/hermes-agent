import argparse
import importlib.util
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "evaluate_context_compression.py"
SPEC = importlib.util.spec_from_file_location("evaluate_context_compression", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def _args():
    return argparse.Namespace(
        model="gpt-5.6-sol",
        provider="openai-codex",
        api_mode="codex_responses",
        summary_model="",
        context_length=100000,
        base_threshold=0.8,
        threshold=[0.7, 0.8, 0.9],
        target_ratio=[0.3],
        protect_first_n=3,
        protect_last_n=30,
        turns=28,
        filler_repetitions=2,
    )


def test_synthetic_transcript_contains_middle_and_tail_anchors():
    messages = MODULE.build_transcript(turns=28, filler_repetitions=2)
    text = MODULE._all_text(messages)

    assert len(messages) == 57
    assert all(value in text for value in MODULE.SENTINELS)
    assert MODULE.TAIL_SENTINEL in messages[-1]["content"]
    assert MODULE._role_violations(messages) == []


def test_evaluate_ratio_scores_retention_and_reduction(monkeypatch):
    class FakeCompressor:
        threshold_tokens = 80000
        tail_token_budget = 30000
        compression_count = 1
        _last_compress_aborted = False
        _last_summary_error = None
        _last_summary_fallback_used = False
        _last_summary_dropped_count = 0
        _last_aux_model_failure_error = None

        def compress(self, messages, **kwargs):
            summary = " ".join(MODULE.SENTINELS)
            return [
                {"role": "system", "content": "system"},
                {
                    "role": "user",
                    "content": summary,
                    MODULE.COMPRESSED_SUMMARY_METADATA_KEY: True,
                },
                {"role": "assistant", "content": "ack"},
                {"role": "user", "content": MODULE.TAIL_SENTINEL},
            ]

    monkeypatch.setattr(MODULE, "_compressor", lambda args, target_ratio: FakeCompressor())
    messages = MODULE.build_transcript(turns=12, filler_repetitions=4)
    result = MODULE.evaluate_ratio(_args(), messages, 0.3)

    assert result["passed"] is True
    assert all(result["summary_retention"].values())
    assert all(result["overall_retention"].values())
    assert result["after_tokens"] < result["before_tokens"]


def test_role_violations_detect_adjacent_same_roles():
    violations = MODULE._role_violations([
        {"role": "system", "content": "s"},
        {"role": "user", "content": "one"},
        {"role": "user", "content": "two"},
    ])

    assert violations == [{"index": 1, "role": "user"}]
