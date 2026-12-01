from __future__ import annotations

import json
import os

import lib_run_single


def run_single_example_outcome_feedback(
    agent,
    env,
    example,
    max_steps,
    instruction,
    args,
    example_result_dir,
    shared_scores,
):
    first_budget = max_steps // 2
    second_budget = max_steps - first_budget

    phase1_dir = os.path.join(example_result_dir, "outcome_attempt_1")
    phase2_dir = os.path.join(example_result_dir, "outcome_attempt_2")
    os.makedirs(phase1_dir, exist_ok=True)
    os.makedirs(phase2_dir, exist_ok=True)

    # 第一次：普通 M3
    phase1_scores = []

    lib_run_single.run_single_example(
        agent,
        env,
        example,
        first_budget,
        instruction,
        args,
        phase1_dir,
        phase1_scores,
    )

    phase1_score = float(phase1_scores[-1]) if phase1_scores else 0.0

    # 第二次只告诉它“上一次没完全成功 + 最终分数”
    feedback_instruction = f"""
{instruction}

OUTCOME FEEDBACK:

The evaluator judged the previous attempt as not fully successful.
Final task score: {phase1_score:.6f} / 1.0.

No information is provided about where the failure occurred or why.
No root cause, cell, correct value, or evaluator internals are available.

Retry the task from the initial state and diagnose any remaining problems
yourself using only the task instruction, GUI state, and task-provided files.
"""

    phase2_scores = []

    lib_run_single.run_single_example(
        agent,
        env,
        example,
        second_budget,
        feedback_instruction,
        args,
        phase2_dir,
        phase2_scores,
    )

    phase2_score = float(phase2_scores[-1]) if phase2_scores else 0.0

    report = {
        "method": "M3 + Outcome Feedback",
        "total_budget": max_steps,
        "attempt_1_budget": first_budget,
        "attempt_2_budget": second_budget,
        "attempt_1_score": phase1_score,
        "attempt_2_score": phase2_score,
        "final_score": phase2_score,
        "feedback_type": "outcome_level_failure_plus_scalar_score",
        "runtime_oracle_used": False,
        "perfect_workbook_used": False,
        "ground_truth_used": False,
    }

    with open(
        os.path.join(example_result_dir, "outcome_feedback_report.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(report, f, indent=2)

    with open(
        os.path.join(example_result_dir, "result.txt"),
        "w",
        encoding="utf-8",
    ) as f:
        f.write(f"{phase2_score}\n")

    shared_scores.append(phase2_score)
