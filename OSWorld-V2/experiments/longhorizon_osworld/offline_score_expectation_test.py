#!/usr/bin/env python3
"""Blind offline probe of the task Manager's score-bearing outcome predictions.

The Manager receives only the task instruction. This tool records the raw
prediction and its input scope; it does not inspect evaluators or compare the
prediction with benchmark scores.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.longhorizon_osworld.codex_relay_backend import CodexRelayBackend
from experiments.longhorizon_osworld.score_expectation import (
    build_score_expectation_prompt,
    normalize_score_expectation,
    parse_json_object,
)


def _string_value(node: ast.AST) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _string_value(node.left) + _string_value(node.right)
    raise ValueError("Task instruction is not a literal string expression")


def load_task_instruction(task_id: str) -> tuple[str, Path]:
    task_path = REPO_ROOT / "evaluation_examples" / "task_class" / f"task_{task_id}.py"
    tree = ast.parse(task_path.read_text(encoding="utf-8"), filename=str(task_path))
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        for statement in node.body:
            if isinstance(statement, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "instruction"
                for target in statement.targets
            ):
                return _string_value(statement.value), task_path
    raise ValueError(f"Could not find task instruction in {task_path}")


async def run(args: argparse.Namespace) -> Path:
    task_id = str(args.task_id).zfill(3)
    instruction, task_path = load_task_instruction(task_id)
    output_dir = Path(args.output_dir).resolve() if args.output_dir else (
        REPO_ROOT / "reports" / f"task{task_id}_manager_score_expectation_offline_{args.date_tag}.json"
    )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    workspace = output_dir.parent / f"{output_dir.stem}_relay"
    backend = CodexRelayBackend(
        workspace=workspace,
        run_id=f"{task_id}_score_expectation_{args.date_tag}",
        role_timeout_seconds=args.timeout,
        max_role_turns=2,
        max_process_turns=2,
    )
    prompt = build_score_expectation_prompt(instruction)
    response = await backend.request(
        role="score_predictor",
        prompt=prompt,
        request_id=f"{task_id}_manager_score_expectation_{args.date_tag}",
        timeout_seconds=args.timeout,
    )
    raw = str(response.get("text") or "")
    parsed = parse_json_object(raw)
    profile = normalize_score_expectation(parsed)
    report = {
        "schema_version": 1,
        "test_type": "offline_task_manager_score_expectation_probe",
        "task_id": task_id,
        "environment_started": False,
        "input_scope": {
            "task_instruction_only": True,
            "task_instruction_source": str(task_path),
            "evaluator_source_sent_to_model": False,
            "benchmark_score_sent_to_model": False,
            "run_history_sent_to_model": False,
            "conversation_history_sent_to_model": False,
        },
        "manager_response": {
            "status": response.get("status"),
            "thread_reused": response.get("thread_reused"),
            "raw_text": raw,
            "parsed_json": parsed,
            "normalized_profile": profile,
        },
        "blind_prediction_only": True,
        "no_evaluator_or_score_comparison_performed": True,
    }
    output_dir.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", default="063")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--date-tag", default="20260928")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    output_path = asyncio.run(run(args))
    print(output_path)


if __name__ == "__main__":
    main()
