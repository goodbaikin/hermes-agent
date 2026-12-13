#!/usr/bin/env python3
"""Compare Hermes context-compression settings on a synthetic conversation.

The evaluator uses the configured auxiliary compression provider, never a work
project. It checks exact identifier retention, protected recent context,
message-role validity, token reduction, and summary failures.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from datetime import datetime, timezone, UTC
from pathlib import Path
from typing import Any

from agent.context_compressor import (
    COMPRESSED_SUMMARY_METADATA_KEY,
    ContextCompressor,
)
from agent.model_metadata import estimate_messages_tokens_rough


DEFAULT_RESULTS = Path.home() / ".hermes" / "evals" / "compression-results.jsonl"
SENTINELS = (
    "ANCHOR_ALPHA_7Q2",
    "ANCHOR_BETA_9M4",
    "ANCHOR_GAMMA_2K8",
)
TAIL_SENTINEL = "CURRENT_TASK_8R5"


def build_transcript(turns: int = 28, filler_repetitions: int = 120) -> list[dict[str, Any]]:
    anchor_turns = {2: SENTINELS[0], 5: SENTINELS[1], 8: SENTINELS[2]}
    messages: list[dict[str, Any]] = [{
        "role": "system",
        "content": "Synthetic compression evaluation. Preserve requirements, decisions, and exact identifiers.",
    }]
    for turn in range(turns):
        anchor = ""
        if turn in anchor_turns:
            value = anchor_turns[turn]
            anchor = (
                f" Persistent requirement: identifier={value}; status=accepted; "
                "this exact identifier is required for final verification."
            )
        tail = ""
        if turn == turns - 1:
            tail = f" Current task identifier={TAIL_SENTINEL}; continue from this task after compression."
        filler = (f"turn-{turn:02d} stable filler text for compression evaluation. " * filler_repetitions)
        messages.append({
            "role": "user",
            "content": f"User request {turn}.{anchor}{tail}\n{filler}",
        })
        messages.append({
            "role": "assistant",
            "content": f"Acknowledged request {turn}.{anchor}{tail}\n{filler}",
        })
    return messages


def _summary_text(messages: list[dict[str, Any]]) -> str:
    return "\n".join(
        str(message.get("content") or "")
        for message in messages
        if message.get(COMPRESSED_SUMMARY_METADATA_KEY)
    )


def _all_text(messages: list[dict[str, Any]]) -> str:
    return "\n".join(str(message.get("content") or "") for message in messages)


def _role_violations(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    visible = [message for message in messages if message.get("role") != "system"]
    violations = []
    for index, (previous, current) in enumerate(itertools.pairwise(visible), start=1):
        if previous.get("role") == current.get("role"):
            violations.append({
                "index": index,
                "role": str(current.get("role")),
            })
    return violations


def _compressor(args: argparse.Namespace, target_ratio: float) -> ContextCompressor:
    return ContextCompressor(
        model=args.model,
        threshold_percent=args.base_threshold,
        protect_first_n=args.protect_first_n,
        protect_last_n=args.protect_last_n,
        summary_target_ratio=target_ratio,
        quiet_mode=True,
        summary_model_override=args.summary_model or "",
        config_context_length=args.context_length,
        provider=args.provider,
        api_mode=args.api_mode,
        abort_on_summary_failure=True,
    )


def evaluate_ratio(
    args: argparse.Namespace,
    messages: list[dict[str, Any]],
    target_ratio: float,
) -> dict[str, Any]:
    compressor = _compressor(args, target_ratio)
    before_tokens = estimate_messages_tokens_rough(messages)
    started = time.monotonic()
    compressed = compressor.compress(
        messages,
        current_tokens=before_tokens,
        focus_topic=(
            "Preserve every persistent requirement, exact identifier, accepted decision, "
            "failure state, and the current task."
        ),
        force=True,
    )
    elapsed_ms = round((time.monotonic() - started) * 1000)
    after_tokens = estimate_messages_tokens_rough(compressed)
    summary = _summary_text(compressed)
    full_text = _all_text(compressed)
    summary_retention = {value: value in summary for value in SENTINELS}
    overall_retention = {
        value: value in full_text
        for value in (*SENTINELS, TAIL_SENTINEL)
    }
    role_violations = _role_violations(compressed)
    passed = (
        compressor.compression_count == 1
        and not compressor._last_compress_aborted
        and all(overall_retention.values())
        and all(summary_retention.values())
        and not role_violations
        and after_tokens < before_tokens
    )
    return {
        "target_ratio": target_ratio,
        "passed": passed,
        "elapsed_ms": elapsed_ms,
        "threshold_tokens": compressor.threshold_tokens,
        "tail_token_budget": compressor.tail_token_budget,
        "before_tokens": before_tokens,
        "after_tokens": after_tokens,
        "reduction_tokens": before_tokens - after_tokens,
        "reduction_percent": round((before_tokens - after_tokens) / before_tokens * 100, 1),
        "messages_before": len(messages),
        "messages_after": len(compressed),
        "summary_chars": len(summary),
        "summary_retention": summary_retention,
        "overall_retention": overall_retention,
        "role_violations": role_violations,
        "compression_count": compressor.compression_count,
        "aborted": bool(compressor._last_compress_aborted),
        "summary_error": compressor._last_summary_error,
        "fallback_used": bool(compressor._last_summary_fallback_used),
        "dropped_without_summary": int(compressor._last_summary_dropped_count or 0),
        "aux_model_failure": compressor._last_aux_model_failure_error,
    }


def threshold_table(
    args: argparse.Namespace,
    messages: list[dict[str, Any]],
    thresholds: list[float],
) -> list[dict[str, Any]]:
    prompt_tokens = estimate_messages_tokens_rough(messages)
    rows = []
    for threshold in thresholds:
        compressor = ContextCompressor(
            model=args.model,
            threshold_percent=threshold,
            protect_first_n=args.protect_first_n,
            protect_last_n=args.protect_last_n,
            summary_target_ratio=args.target_ratio[0],
            quiet_mode=True,
            config_context_length=args.context_length,
            provider=args.provider,
            api_mode=args.api_mode,
        )
        rows.append({
            "threshold": threshold,
            "threshold_tokens": compressor.threshold_tokens,
            "prompt_tokens": prompt_tokens,
            "would_trigger": compressor.should_compress(prompt_tokens),
            "headroom_tokens": compressor.threshold_tokens - prompt_tokens,
        })
    return rows


def run(args: argparse.Namespace) -> dict[str, Any]:
    messages = build_transcript(args.turns, args.filler_repetitions)
    report = {
        "schema_version": 1,
        "started_at": datetime.now(UTC).isoformat(),
        "model": args.model,
        "provider": args.provider,
        "summary_model_override": args.summary_model or None,
        "context_length": args.context_length,
        "protect_first_n": args.protect_first_n,
        "protect_last_n": args.protect_last_n,
        "thresholds": threshold_table(args, messages, args.threshold),
        "ratios": [
            evaluate_ratio(args, messages, ratio)
            for ratio in args.target_ratio
        ],
    }
    report["passed"] = all(row["passed"] for row in report["ratios"])
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gpt-5.6-sol")
    parser.add_argument("--provider", default="openai-codex")
    parser.add_argument("--api-mode", default="codex_responses")
    parser.add_argument("--summary-model", default="")
    parser.add_argument("--context-length", type=int, default=100000)
    parser.add_argument("--base-threshold", type=float, default=0.8)
    parser.add_argument("--threshold", type=float, action="append", default=[])
    parser.add_argument("--target-ratio", type=float, action="append", default=[])
    parser.add_argument("--protect-first-n", type=int, default=3)
    parser.add_argument("--protect-last-n", type=int, default=30)
    parser.add_argument("--turns", type=int, default=28)
    parser.add_argument("--filler-repetitions", type=int, default=120)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    args.threshold = args.threshold or [0.7, 0.8, 0.9]
    args.target_ratio = args.target_ratio or [0.2, 0.3, 0.4]

    report = run(args)
    args.results.parent.mkdir(parents=True, exist_ok=True)
    with args.results.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(report, ensure_ascii=False, sort_keys=True) + "\n")

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print("THRESHOLD  TOKENS   TRIGGER  HEADROOM")
        for row in report["thresholds"]:
            print(
                f"{row['threshold']:<9.2f} {row['threshold_tokens']:>7}   "
                f"{row['would_trigger']!s:<7}  {row['headroom_tokens']:>8}"
            )
        print("RATIO  PASS  REDUCTION  SUMMARY IDS  ELAPSED")
        for row in report["ratios"]:
            retained = sum(row["summary_retention"].values())
            print(
                f"{row['target_ratio']:<5.2f}  {row['passed']!s:<5} "
                f"{row['reduction_percent']:>8.1f}%  {retained}/{len(SENTINELS)}       "
                f"{row['elapsed_ms'] / 1000:>6.1f}s"
            )
        print(json.dumps({"passed": report["passed"], "results": str(args.results)}, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
