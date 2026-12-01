"""Execution loop for the explicit M3 + Ours Task080 experiment."""

from __future__ import annotations

import datetime
import io
import json
import logging
import os
import time
from pathlib import Path

import lib_run_single
from lib_results_logger import log_task_completion
from openpyxl import load_workbook

from .generic_repair import (
    build_generic_spreadsheet_repair_instruction,
    build_generic_spreadsheet_retry_instruction,
)
from .task080 import (
    analyze_task080_artifact,
    analyze_task080_artifact_with_global_fallback,
    build_task080_global_recovery_instruction,
    build_task080_repair_instruction,
    build_task080_retry_instruction,
    build_formula_repair_instruction,
)
from .formula import analyze_formula_artifact

logger = logging.getLogger("desktopenv.recovery.runner")


def _append(path: Path, payload: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")


def _record_action(result_dir: Path, step: int, index: int, action: str,
                   response: str, reward: float, done: bool, info: dict,
                   obs: dict, phase: str) -> None:
    stamp = datetime.datetime.now().strftime("%Y%m%d@%H%M%S%f")
    name = f"{phase}_step_{step}_{stamp}_{index}.png"
    (result_dir / name).write_bytes(obs["screenshot"])
    _append(result_dir / "traj.jsonl", {
        "phase": phase,
        "step_num": step,
        "action_index": index,
        "action_timestamp": stamp,
        "action": action,
        "response": response,
        "reward": reward,
        "done": done,
        "info": info,
        "screenshot_file": name,
    })


def _predict_step(agent, env, instruction: str, obs: dict,
                  result_dir: Path, step: int, phase: str):
    response, actions = agent.predict(instruction, obs)
    if not actions:
        answer = lib_run_single.DEFAULT_USER_RESPONSE
        obs["user_response"] = answer
        _append(result_dir / "traj.jsonl", {
            "phase": phase, "step_num": step, "action": "ASK_USER",
            "question": response, "user_answer": answer,
        })
        return obs, False, 0

    done = False
    action_count = 0
    for index, action in enumerate(actions, 1):
        action_count += 1
        obs, reward, done, info = env.step(action, 1.5)
        _record_action(result_dir, step, index, action, response, reward, done, info, obs, phase)
        if done:
            break
    return obs, done, action_count


def _read_candidate_value(env, report: dict):
    workbook = env.controller.get_file("/home/user/Desktop/FY26_GTM_Planning_Model_Broken.xlsx")
    if not workbook:
        return None
    root = report["root_cause"]
    wb = load_workbook(io.BytesIO(workbook), data_only=False)
    return wb[root["sheet"]][root["cell"]].value


def _read_candidate_formula(env, report: dict):
    workbook = env.controller.get_file("/home/user/Desktop/FY26_GTM_Planning_Model_Broken.xlsx")
    if not workbook:
        return None
    sheet, cell = report["root_cause"]["artifact"].split("!", 1)
    wb = load_workbook(io.BytesIO(workbook), data_only=False)
    return wb[sheet][cell].value


def _save_final_workbook(env, result_dir: Path, filename: str = "final_workbook.xlsx") -> None:
    """Persist the evaluator-visible guest workbook as an experiment artifact."""
    workbook = env.controller.get_file("/home/user/Desktop/FY26_GTM_Planning_Model_Broken.xlsx")
    if workbook:
        (result_dir / filename).write_bytes(workbook)


def run_single_example_ours(agent, env, example, max_steps, instruction,
                            args, example_result_dir, scores):
    """Run baseline actions, analyze live artifacts, repair, then resume."""
    result_dir = Path(example_result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    runtime_logger = lib_run_single.setup_logger(example, str(result_dir))
    try:
        agent.reset(runtime_logger)
    except Exception:
        agent.reset()
    env.reset(task_config=example)
    time.sleep(60)
    obs = env._get_obs()
    (result_dir / "initial.png").write_bytes(obs["screenshot"])
    env.controller.start_recording()

    trigger = max(0, int(getattr(args, "recovery_trigger_step", 8)))
    recovery_budget = max(1, int(getattr(args, "recovery_steps", 20)))
    logical_steps = 0
    done = False
    total_actions = 0
    report = None

    # Normal M3 execution before the delayed check.
    while logical_steps < min(trigger, max_steps) and not done:
        logical_steps += 1
        obs, done, count = _predict_step(
            agent, env, instruction, obs, result_dir, logical_steps, "main_before_recovery"
        )
        total_actions += count

    if not done and logical_steps >= trigger:
        workbook = env.controller.get_file("/home/user/Desktop/FY26_GTM_Planning_Model_Broken.xlsx")
        if not workbook:
            raise RuntimeError("Could not read live Task080 workbook")
        if getattr(args, "recovery_mode", "task080") == "task080_formula":
            report = analyze_formula_artifact(workbook)
            if not report.get("root_cause"):
                raise RuntimeError("Formula recovery found no structural anomaly")
            repair_instruction = build_formula_repair_instruction(report)
            verification_kind = "formula"
        else:
            pdf = env.controller.get_file("/home/user/Desktop/GTM_Operating_Model_Change_Memo.pdf")
            if not pdf:
                raise RuntimeError("Could not read live Task080 memo")
            report = analyze_task080_artifact_with_global_fallback(
                workbook,
                pdf,
                api_key=args.api_key,
                base_url=args.base_url,
                model=args.model,
            )

            if report.get("root_cause"):
                repair_instruction = build_generic_spreadsheet_repair_instruction(report)
                verification_kind = "value"
            else:
                repair_instruction = build_task080_global_recovery_instruction(
                    report,
                    instruction,
                )
                verification_kind = "global"
        report["trigger_step"] = logical_steps
        (result_dir / "recovery_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        (result_dir / "recovery_instruction.txt").write_text(repair_instruction, encoding="utf-8")

        # The baseline commonly opens a terminal while inspecting the memo.
        # Focus the already-open WPS window through the guest's normal GUI
        # window manager before handing control back to M3.  The fallback
        # remains a pyautogui action so this adapter never edits the workbook.
        focus_action = "pyautogui.hotkey('alt', 'tab')"
        focus_result = None
        try:
            focus_result = env.controller.run_bash_script(
                "wid=$(xdotool search --name 'FY26_GTM_Planning_Model_Broken' 2>/dev/null | head -1); "
                "if [ -n \"$wid\" ]; then xdotool windowactivate --sync \"$wid\"; fi"
            )
        except Exception:
            focus_result = None
        # Clipboard paste is used only by the shared M3 literal-text adapter
        # to prevent WPS autocomplete from corrupting long formulas.  It is a
        # guest dependency setup, not a workbook operation.
        try:
            env.controller.run_bash_script(
                "command -v xclip >/dev/null 2>&1 || "
                "sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq xclip "
                ">/dev/null 2>&1 || true"
            )
        except Exception:
            pass
        if not focus_result or focus_result.get("returncode", 1) != 0:
            obs, reward, _, info = env.step(focus_action, 1.5)
        else:
            obs = env._get_obs()
            reward, info = 0.0, {"focus_adapter": "xdotool_windowactivate"}
        total_actions += 1
        _record_action(result_dir, logical_steps, 0,
                       focus_action,
                       "recovery focus adapter", reward, False, info, obs, "recovery")

        # A phase boundary must also clear M3's conversational grounding.  The
        # preceding main-task phase may have been exploring the PDF in a
        # terminal; retaining that history makes the model undo the focus
        # adapter and return to the terminal.  Resetting state does not alter
        # the guest or inject a target answer; the repair instruction below is
        # still produced only from the live artifact analysis.
        try:
            agent.reset(runtime_logger)
        except Exception:
            agent.reset()

        for recovery_step in range(1, recovery_budget + 1):
            logical_steps += 1
            obs, done, count = _predict_step(
                agent, env, repair_instruction, obs, result_dir,
                logical_steps, "recovery"
            )
            total_actions += count
            if verification_kind == "formula":
                value = _read_candidate_formula(env, report)
                report["latest_gui_value"] = value
                report["recovery_verified"] = (
                    value == report["root_cause"].get("expected_formula")
                )

            elif verification_kind == "value":
                value = _read_candidate_value(env, report)
                report["latest_gui_value"] = value
                try:
                    report["recovery_verified"] = (
                        abs(
                            float(value)
                            - float(report["root_cause"]["expected"])
                        )
                        <= 1e-8
                    )
                except (TypeError, ValueError):
                    report["recovery_verified"] = False

            else:
                # 全局恢复没有单一单元格可立即验证。
                value = None
                report["latest_gui_value"] = None
                report["recovery_verified"] = bool(done)
            report["repair_actions"] = total_actions
            (result_dir / "recovery_report.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
            )
            # M3 can fixate on tabs/menus or emit ASK_USER during recovery.
            # Give it one fresh conversational attempt after five no-progress
            # steps; the target still comes only from the live analysis and
            # the workbook is still changed only by returned GUI actions.
            if (
                verification_kind != "global"
                and recovery_step == 5
                and not report["recovery_verified"]
                and value == (
                    report["root_cause"].get("formula")
                    if verification_kind == "formula"
                    else report["root_cause"].get("actual")
                )
            ):
                repair_instruction = (
                    build_formula_repair_instruction(report)
                    if verification_kind == "formula"
                    else build_generic_spreadsheet_retry_instruction(report)
                )
                try:
                    agent.reset(runtime_logger)
                except Exception:
                    agent.reset()
            if (
                verification_kind == "global"
                and recovery_step in {20, 40}
                and not done
                and logical_steps < max_steps
            ):
                try:
                    agent.reset(runtime_logger)
                except Exception:
                    agent.reset()
                obs = env._get_obs()

            if report["recovery_verified"] or done or logical_steps >= max_steps:
                break

        # Start the resumed main task with a fresh M3 context as well.  This
        # keeps the recovery dialog from biasing the original task phase.
        if report.get("recovery_verified") and not done:
            try:
                agent.reset(runtime_logger)
            except Exception:
                agent.reset()

    # Resume the original main-task instruction for any remaining budget.
    while logical_steps < max_steps and not done:
        logical_steps += 1
        obs, done, count = _predict_step(
            agent, env, instruction, obs, result_dir, logical_steps, "main_after_recovery"
        )
        total_actions += count

    result = env.evaluate()
    _save_final_workbook(env, result_dir)
    score = lib_run_single._persist_evaluation_result(result, str(result_dir), scores)
    log_task_completion(example, score, str(result_dir), args)
    if report is not None:
        report.update({"official_score": score, "total_gui_actions": total_actions})
        (result_dir / "recovery_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
    env.controller.end_recording(os.path.join(str(result_dir), "recording.mp4"))
