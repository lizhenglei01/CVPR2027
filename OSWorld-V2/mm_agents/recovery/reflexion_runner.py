from __future__ import annotations

import json
import os
from typing import Any

import lib_run_single


def _compact_trajectory(path: str, max_chars: int = 16000) -> str:
    """Extract useful textual trajectory fields; exclude screenshots/base64."""
    rows = []

    if not os.path.exists(path):
        return "(trajectory file unavailable)"

    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            try:
                obj = json.loads(line)
            except Exception:
                continue

            parts = [f"STEP {idx}"]

            def visit(x, key=""):
                lk = str(key).lower()

                if any(bad in lk for bad in (
                    "screenshot", "base64", "image",
                    "observation", "accessibility_tree"
                )):
                    return

                if isinstance(x, dict):
                    for k, v in x.items():
                        visit(v, k)

                elif isinstance(x, list):
                    for v in x:
                        visit(v, key)

                elif isinstance(x, (str, int, float, bool)):
                    useful = (
                        "action" in lk
                        or "response" in lk
                        or "thought" in lk
                        or "reward" in lk
                        or "done" in lk
                        or "step" in lk
                    )
                    if useful:
                        text = str(x).strip()
                        if text:
                            parts.append(f"{key}: {text[:1200]}")

            visit(obj)

            if len(parts) > 1:
                rows.append("\n".join(parts))

    text = "\n\n".join(rows)
    return text[-max_chars:]


def _generate_reflection(agent, instruction: str, score: float, trajectory: str) -> str:
    prompt = f"""
You are performing Reflexion-style self-reflection on a failed GUI task attempt.

ORIGINAL TASK:
{instruction}

FINAL SCORE OF PREVIOUS ATTEMPT:
{score:.6f} / 1.0

PREVIOUS TRAJECTORY:
{trajectory}

Write a concise reflection for the next attempt.

Requirements:
- Identify likely execution mistakes or inefficient strategies visible in the trajectory.
- Explain what should be done differently on the retry.
- Do not assume access to evaluator internals.
- Do not invent a hidden correct cell, formula, value, or root cause.
- Use only the task instruction, trajectory, and final scalar score above.
- Return practical guidance, not GUI actions.
"""

    response_text, _ = agent._call_llm([
        {
            "role": "user",
            "content": prompt,
        }
    ])

    return (response_text or "").strip()


def run_single_example_reflexion(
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

    phase1_dir = os.path.join(example_result_dir, "reflexion_attempt_1")
    phase2_dir = os.path.join(example_result_dir, "reflexion_attempt_2")
    os.makedirs(phase1_dir, exist_ok=True)
    os.makedirs(phase2_dir, exist_ok=True)

    # Phase 1: ordinary M3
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

    # Generate verbal reflection from the actual first trajectory.
    trajectory_text = _compact_trajectory(
        os.path.join(phase1_dir, "traj.jsonl")
    )

    reflection = _generate_reflection(
        agent,
        instruction,
        phase1_score,
        trajectory_text,
    )

    with open(
        os.path.join(example_result_dir, "reflection.txt"),
        "w",
        encoding="utf-8",
    ) as f:
        f.write(reflection)
        f.write("\n")

    retry_instruction = f"""
{instruction}

REFLECTION FROM YOUR PREVIOUS ATTEMPT:

{reflection}

Retry the task from the initial state.
Use the reflection to improve your strategy, but independently verify
everything through the GUI and the task-provided materials.
"""

    # Phase 2: lib_run_single resets env + agent.
    phase2_scores = []

    lib_run_single.run_single_example(
        agent,
        env,
        example,
        second_budget,
        retry_instruction,
        args,
        phase2_dir,
        phase2_scores,
    )

    phase2_score = float(phase2_scores[-1]) if phase2_scores else 0.0

    report: dict[str, Any] = {
        "method": "M3 + Reflexion",
        "total_gui_budget": max_steps,
        "attempt_1_budget": first_budget,
        "attempt_2_budget": second_budget,
        "attempt_1_score": phase1_score,
        "attempt_2_score": phase2_score,
        "final_score": phase2_score,
        "reflection_model_calls": 1,
        "runtime_oracle_used": False,
        "perfect_workbook_used": False,
        "ground_truth_used": False,
        "reflection": reflection,
    }

    with open(
        os.path.join(example_result_dir, "reflexion_report.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    with open(
        os.path.join(example_result_dir, "result.txt"),
        "w",
        encoding="utf-8",
    ) as f:
        f.write(f"{phase2_score}\n")

    shared_scores.append(phase2_score)
