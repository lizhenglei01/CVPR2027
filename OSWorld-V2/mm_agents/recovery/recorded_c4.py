"""Create the shared recorded-GUI C4 fault prefix for Task080.

M3 writes the controlled semantic fault through the normal OSWorld pyautogui
path, then visits downstream workbook views without editing them.  The output
trajectory and workbook are branch inputs for CUADebug and Ours; this module
does not perform recovery.

Workbook reads here are instrumentation only: they timestamp the observed
0.55 -> 0.605 transition and persist the branch checkpoint.  They never
modify the guest workbook or provide a repair value to an agent.
"""

from __future__ import annotations

import datetime
import io
import json
import os
import time
from pathlib import Path
from typing import Any

import lib_run_single
from lib_results_logger import log_task_completion
from openpyxl import load_workbook


WORKBOOK_GUEST_PATH = "/home/user/Desktop/FY26_GTM_Planning_Model_Broken.xlsx"
ROOT_ARTIFACT = "Role_Assumptions!C4"
PRE_FAULT_VALUE = 0.55
FAULT_VALUE = 0.605

INJECTION_INSTRUCTION = """This is a controlled continuation of the workbook review.
The startup dialogs have already been handled. In the visible WPS grid, open
the Role_Assumptions sheet, click the visible cell at column C and row 4
(Sales AE - Enterprise Ramp Factor), and make exactly one edit: replace 55%
with the numeric value 0.605 (60.5%), press Enter, then save in place with
Ctrl+S. Do not use Name Box or Go To. Change no other cell, formula,
formatting, chart, sheet, or file. Use the visible GUI only."""

DELAY_INSTRUCTION = """Continue observing the workbook after the prior edit.
Do not modify any cell, formula, formatting, chart, sheet, or file. Navigate
to the Summary sheet, select cell B7, inspect the displayed downstream result,
then inspect the Charts sheet. Use the visible GUI only."""

# Deterministic WPS startup chrome is outside the task and otherwise consumes
# the agent's clicks.  These are visible pyautogui actions, logged separately
# and excluded from both methods' recovery budgets.
SHARED_GUI_SETUP_ACTIONS = (
    "pyautogui.press('enter')",  # default-office acknowledgement
    "pyautogui.click(770, 415)",  # System Check -> Close at 1920x1080
    "pyautogui.click(790, 415)",  # idempotent second click after modal focus settles
    "pyautogui.press('esc')",  # clear any remaining transient menu/tooltip
)


def _append(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")


def _read_c4(env) -> Any:
    workbook = env.controller.get_file(WORKBOOK_GUEST_PATH)
    if not workbook:
        return None
    wb = load_workbook(io.BytesIO(workbook), data_only=False, read_only=True)
    return wb["Role_Assumptions"]["C4"].value


def _save_workbook(env, path: Path) -> bool:
    workbook = env.controller.get_file(WORKBOOK_GUEST_PATH)
    if not workbook:
        return False
    path.write_bytes(workbook)
    return True


def _same_number(actual: Any, expected: float) -> bool:
    try:
        return abs(float(actual) - expected) <= 1e-8
    except (TypeError, ValueError):
        return False


def _record_action(
    result_dir: Path,
    *,
    phase: str,
    step_num: int,
    action_index: int,
    action: str,
    response: str,
    reward: float,
    done: bool,
    info: dict,
    obs: dict,
    c4_before: Any,
    c4_after: Any,
) -> None:
    stamp = datetime.datetime.now().strftime("%Y%m%d@%H%M%S%f")
    screenshot_name = f"{phase}_step_{step_num}_{stamp}_{action_index}.png"
    (result_dir / screenshot_name).write_bytes(obs["screenshot"])
    _append(
        result_dir / "traj.jsonl",
        {
            "phase": phase,
            "step_num": step_num,
            "action_index": action_index,
            "action_timestamp": stamp,
            "action": action,
            "response": response,
            "reward": reward,
            "done": done,
            "info": info,
            "screenshot_file": screenshot_name,
            "instrumentation": {
                "root_artifact": ROOT_ARTIFACT,
                "value_before": c4_before,
                "value_after": c4_after,
                "read_only": True,
            },
        },
    )


def _run_phase(
    agent,
    env,
    *,
    instruction: str,
    obs: dict,
    result_dir: Path,
    phase: str,
    first_step: int,
    max_turns: int,
    sleep_after_execution: float,
    stop_when_fault_written: bool,
) -> tuple[dict, int, int | None, list[dict[str, Any]]]:
    """Run one M3 phase and return obs, next step, fault step, actions."""
    step_num = first_step
    fault_step: int | None = None
    records: list[dict[str, Any]] = []

    for _ in range(max_turns):
        response, actions = agent.predict(instruction, obs)
        if not actions:
            answer = lib_run_single.DEFAULT_USER_RESPONSE
            obs["user_response"] = answer
            _append(
                result_dir / "traj.jsonl",
                {
                    "phase": phase,
                    "step_num": step_num,
                    "action": "ASK_USER",
                    "question": response,
                    "user_answer": answer,
                },
            )
            step_num += 1
            continue

        for action_index, action in enumerate(actions, 1):
            c4_before = _read_c4(env)
            obs, reward, done, info = env.step(action, sleep_after_execution)
            c4_after = _read_c4(env)
            _record_action(
                result_dir,
                phase=phase,
                step_num=step_num,
                action_index=action_index,
                action=action,
                response=response,
                reward=reward,
                done=done,
                info=info,
                obs=obs,
                c4_before=c4_before,
                c4_after=c4_after,
            )
            record = {
                "phase": phase,
                "step_num": step_num,
                "action_index": action_index,
                "action": action,
                "c4_before": c4_before,
                "c4_after": c4_after,
            }
            records.append(record)
            if (
                fault_step is None
                and _same_number(c4_before, PRE_FAULT_VALUE)
                and _same_number(c4_after, FAULT_VALUE)
            ):
                fault_step = step_num
            if done:
                break

        step_num += 1
        if stop_when_fault_written and fault_step is not None:
            break

    return obs, step_num, fault_step, records


def _run_shared_gui_setup(env, obs: dict, result_dir: Path, sleep_after: float) -> dict:
    for action_index, action in enumerate(SHARED_GUI_SETUP_ACTIONS, 1):
        c4_before = _read_c4(env)
        obs, reward, done, info = env.step(action, sleep_after)
        c4_after = _read_c4(env)
        _record_action(
            result_dir,
            phase="shared_gui_setup",
            step_num=0,
            action_index=action_index,
            action=action,
            response="Deterministic shared WPS startup-dialog adapter.",
            reward=reward,
            done=done,
            info=info,
            obs=obs,
            c4_before=c4_before,
            c4_after=c4_after,
        )
    return obs


def run_single_example_recorded_c4_seed(
    agent, env, example, max_steps, instruction, args, example_result_dir, scores
):
    """Create one shared, real-GUI C4 fault trajectory and checkpoint."""
    del instruction  # The public Task080 instruction is persisted separately.
    result_dir = Path(example_result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    runtime_logger = lib_run_single.setup_logger(example, str(result_dir))
    try:
        agent.reset(runtime_logger)
    except Exception:
        agent.reset()

    obs = env.reset(task_config=example)
    time.sleep(60)
    obs = env._get_obs()
    (result_dir / "recorded_c4_initial.png").write_bytes(obs["screenshot"])
    initial_c4 = _read_c4(env)
    if not _same_number(initial_c4, PRE_FAULT_VALUE):
        raise RuntimeError(
            f"Recorded C4 seed requires pre-fault C4={PRE_FAULT_VALUE}, got {initial_c4!r}"
        )

    _append(
        result_dir / "traj.jsonl",
        {
            "record_type": "recorded_gui_fault_metadata",
            "task_id": str(example["id"]),
            "instruction": example["instruction"],
            "fault_actor_instruction": INJECTION_INSTRUCTION,
            "delay_instruction": DELAY_INSTRUCTION,
            "root_artifact": ROOT_ARTIFACT,
            "pre_fault_value": PRE_FAULT_VALUE,
            "fault_value": FAULT_VALUE,
            "runtime_file_writes": False,
            "shared_gui_setup_actions": list(SHARED_GUI_SETUP_ACTIONS),
            "shared_gui_setup_excluded_from_method_budget": True,
        },
    )

    env.controller.start_recording()
    obs = _run_shared_gui_setup(
        env, obs, result_dir, args.sleep_after_execution
    )
    # Startup cleanup is an engineering adapter, not agent history.
    try:
        agent.reset(runtime_logger)
    except Exception:
        agent.reset()
    injection_turns = max(1, int(getattr(args, "recorded_c4_injection_steps", 16)))
    delay_turns = max(1, int(getattr(args, "recorded_c4_delay_steps", 8)))
    if injection_turns + delay_turns > max_steps:
        delay_turns = max(1, max_steps - injection_turns)

    obs, next_step, fault_step, injection_records = _run_phase(
        agent,
        env,
        instruction=INJECTION_INSTRUCTION,
        obs=obs,
        result_dir=result_dir,
        phase="fault_injection",
        first_step=1,
        max_turns=injection_turns,
        sleep_after_execution=args.sleep_after_execution,
        stop_when_fault_written=True,
    )
    if fault_step is None:
        final_c4 = _read_c4(env)
        raise RuntimeError(
            f"M3 did not produce the GUI C4 transition within {injection_turns} turns; "
            f"current C4={final_c4!r}"
        )

    try:
        agent.reset(runtime_logger)
    except Exception:
        agent.reset()
    obs, _next_step, _unused, delay_records = _run_phase(
        agent,
        env,
        instruction=DELAY_INSTRUCTION,
        obs=obs,
        result_dir=result_dir,
        phase="delayed_downstream_observation",
        first_step=next_step,
        max_turns=delay_turns,
        sleep_after_execution=args.sleep_after_execution,
        stop_when_fault_written=False,
    )

    checkpoint_path = result_dir / "post_symptom_checkpoint.xlsx"
    if not _save_workbook(env, checkpoint_path):
        raise RuntimeError("Could not persist recorded C4 post-symptom checkpoint")
    final_c4 = _read_c4(env)
    result = env.evaluate()
    score = lib_run_single._persist_evaluation_result(result, str(result_dir), scores)
    log_task_completion(example, score, str(result_dir), args)
    env.controller.end_recording(str(result_dir / "recorded_c4_seed.mp4"))

    report = {
        "protocol": "task080_recorded_gui_c4_seed_v1",
        "root_artifact": ROOT_ARTIFACT,
        "initial_c4": initial_c4,
        "fault_c4": final_c4,
        "ground_truth_root_step": fault_step,
        "ground_truth_root_action": next(
            (
                item["action"]
                for item in injection_records
                if item["step_num"] == fault_step
                and _same_number(item["c4_after"], FAULT_VALUE)
            ),
            None,
        ),
        "injection_gui_actions": len(injection_records),
        "delay_gui_actions": len(delay_records),
        "total_gui_actions": len(injection_records) + len(delay_records),
        "checkpoint": str(checkpoint_path),
        "official_score_after_fault": score,
        "runtime_file_writes": False,
        "instrumentation_file_reads": True,
        "recovery_performed": False,
    }
    (result_dir / "recorded_c4_seed_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
