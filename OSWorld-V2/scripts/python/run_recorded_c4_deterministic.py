"""Deterministic, model-free GUI seed smoke for Task080.

This runner deliberately does not instantiate an agent or call a model.  It
starts a fresh OSWorld Docker guest for each repetition and uses only
``DesktopEnv.step`` with pyautogui code.  Workbook reads are post-hoc
instrumentation: they are never used to choose or execute an action.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import _repo_path  # noqa: F401
from openpyxl import load_workbook

from desktop_env.desktop_env import DesktopEnv
from task_loader import load_task_config, resolve_task_json_path


GUEST_WORKBOOK = "/home/user/Desktop/FY26_GTM_Planning_Model_Broken.xlsx"
ROOT_SHEET = "Role_Assumptions"
ROOT_CELL = "C4"
PRE_FAULT = 0.55
FAULT = 0.605

# The first two actions remove WPS startup chrome.  They are still visible
# GUI actions but are explicitly marked as setup, not as the fault itself.
SETUP_ACTIONS = (
    "pyautogui.click(500, 94)",  # focus the System Check title bar
    "pyautogui.hotkey('alt', 'f4')",  # close the focused GUI dialog
    "pyautogui.click(770, 415)",  # fallback Close button
    "pyautogui.press('esc')",
)

# This is the fault-producing action sequence. Ctrl+G is retained as the
# requested recorded navigation event, then WPS's actual Go-To-special dialog
# is dismissed. The sheet-tab strip is scrolled to its left edge and the
# Role_Assumptions tab is clicked explicitly, avoiding dependence on the
# workbook's remembered active sheet. C4 is entered as a temporary formula and
# converted in-place with F2/F9/Enter, leaving a literal numeric value and the
# original Percentage format.
# Because C4 is percentage-formatted, WPS interprets the literal ``0.605`` as
# 0.605% (raw value 0.00605).  We therefore use the visible WPS number-format
# shortcuts to switch C4 to General, enter the literal value, and switch only
# C4 back to Percentage.  This keeps the resulting workbook value-only while
# avoiding guest clipboard/keyboard-layout ambiguity.
FAULT_ACTIONS = (
    "pyautogui.hotkey('ctrl', 'g')",
    "pyautogui.press('esc')",  # WPS Go To-special dialog has no address field
    "pyautogui.click(89, 1040)",  # scroll sheet tabs to left edge
    "pyautogui.click(380, 1040)",  # Role_Assumptions tab (after Territory_Map)
    "pyautogui.click(730, 303)",  # Role_Assumptions!C4 at 1920x1080
    # Avoid the guest's unreliable decimal-key mapping; this evaluates to the
    # same numeric value without introducing a formula into the saved file.
    "pyautogui.press('esc')",
    "pyautogui.write('=605/1000', interval=0.12)",
    "pyautogui.press('enter')",
    "pyautogui.press('up')",
    "pyautogui.hotkey('ctrl', 'c')",
    "pyautogui.hotkey('ctrl', 'shift', 'v')",
    "pyautogui.press('esc')",  # debug: close Paste Special without guessing
    "pyautogui.hotkey('ctrl', 's')",
)


def _read_workbook(env: DesktopEnv) -> bytes:
    data = env.controller.get_file(GUEST_WORKBOOK)
    if not data:
        raise RuntimeError("guest workbook download returned no bytes")
    return data


def _cell_values(blob: bytes) -> dict[tuple[str, str], Any]:
    wb = load_workbook(io.BytesIO(blob), data_only=False, read_only=True)
    values: dict[tuple[str, str], Any] = {}
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                if cell.value is not None:
                    values[(ws.title, cell.coordinate)] = cell.value
    return values


def _cell_value(blob: bytes) -> Any:
    wb = load_workbook(io.BytesIO(blob), data_only=False, read_only=True)
    return wb[ROOT_SHEET][ROOT_CELL].value


def _same_number(value: Any, expected: float) -> bool:
    try:
        return abs(float(value) - expected) <= 1e-8
    except (TypeError, ValueError):
        return False


def _sha256(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _step(
    env: DesktopEnv,
    action: str,
    *,
    phase: str,
    index: int,
    records: list[dict[str, Any]],
    result_dir: Path,
    pause: float,
) -> bytes:
    before_blob = _read_workbook(env)
    before = _cell_value(before_blob)
    obs, reward, done, info = env.step(action, pause)
    after_blob = _read_workbook(env)
    after = _cell_value(after_blob)
    screenshot_name = f"{phase}_{index:02d}.png"
    (result_dir / screenshot_name).write_bytes(obs["screenshot"])
    record = {
        "phase": phase,
        "index": index,
        "action": action,
        "reward": reward,
        "done": done,
        "info": info,
        "c4_before": before,
        "c4_after": after,
        "screenshot": screenshot_name,
        "instrumentation_read_only": True,
    }
    records.append(record)
    with (result_dir / "traj.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return after_blob


def run_one(args: argparse.Namespace, example: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    env: DesktopEnv | None = None
    records: list[dict[str, Any]] = []
    try:
        env = DesktopEnv(
            provider_name="docker",
            region=None,
            snapshot_name="init_state",
            action_space="pyautogui",
            screen_size=(1920, 1080),
            headless=False,
            os_type="Ubuntu",
            enable_proxy=True,
            client_password="",
            volume_size=example.get("volume_size"),
            force_disable_vnc=True,
            force_disable_recording=True,
        )
        obs = env.reset(task_config=example)
        time.sleep(args.startup_wait)
        obs = env._get_obs()
        (run_dir / "initial_before_setup.png").write_bytes(obs["screenshot"])
        initial_blob = _read_workbook(env)
        initial_c4 = _cell_value(initial_blob)
        if not _same_number(initial_c4, PRE_FAULT):
            raise RuntimeError(f"pre-fault C4 expected {PRE_FAULT}, got {initial_c4!r}")

        with (run_dir / "traj.jsonl").open("w", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "record_type": "deterministic_recorded_gui_c4_seed",
                "task_id": "080",
                "root_artifact": f"{ROOT_SHEET}!{ROOT_CELL}",
                "pre_fault_value": PRE_FAULT,
                "fault_value": FAULT,
                "model_calls": 0,
                "runtime_file_writes": False,
                "instrumentation_file_reads": True,
            }, ensure_ascii=False) + "\n")

        env.controller.start_recording()
        for i, action in enumerate(SETUP_ACTIONS, 1):
            _step(env, action, phase="shared_gui_setup", index=i, records=records,
                  result_dir=run_dir, pause=args.pause)

        # Refresh the observation after setup, then execute only the fixed
        # model-free fault trajectory.
        for i, action in enumerate(FAULT_ACTIONS, 1):
            _step(env, action, phase="recorded_c4_fault", index=i, records=records,
                  result_dir=run_dir, pause=args.pause)

        final_blob = _read_workbook(env)
        final_c4 = _cell_value(final_blob)
        before_values = _cell_values(initial_blob)
        after_values = _cell_values(final_blob)
        semantic_edits = [
            {"sheet": sheet, "cell": cell, "before": before_values.get((sheet, cell)),
             "after": after_values.get((sheet, cell))}
            for sheet, cell in sorted(set(before_values) | set(after_values))
            if before_values.get((sheet, cell)) != after_values.get((sheet, cell))
        ]
        post_path = run_dir / "post_seed_workbook.xlsx"
        post_path.write_bytes(final_blob)
        report = {
            "status": "pass" if _same_number(final_c4, FAULT) else "fail",
            "run_id": run_dir.name,
            "task_id": "080",
            "model_calls": 0,
            "initial_c4": initial_c4,
            "final_c4": final_c4,
            "fault_action_sequence": list(FAULT_ACTIONS),
            "setup_action_sequence": list(SETUP_ACTIONS),
            "recorded_actions": records,
            "fault_gui_actions": len(FAULT_ACTIONS),
            "total_gui_actions": len(records),
            "semantic_edits": semantic_edits,
            "unrelated_semantic_edits": [e for e in semantic_edits
                                           if not (e["sheet"] == ROOT_SHEET and e["cell"] == ROOT_CELL)],
            "runtime_file_writes": False,
            "instrumentation_file_reads": True,
            "initial_sha256": _sha256(initial_blob),
            "final_sha256": _sha256(final_blob),
            "post_seed_workbook": str(post_path),
        }
        (run_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str),
                                               encoding="utf-8")
        return report
    finally:
        if env is not None:
            try:
                env.controller.end_recording(str(run_dir / "recording.mp4"))
            except Exception:
                pass
            env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--result_dir", default="./results_recorded_c4_deterministic")
    parser.add_argument("--startup_wait", type=float, default=60.0)
    parser.add_argument("--pause", type=float, default=1.5)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    config_path = resolve_task_json_path(
        task_id="080", base_dir="evaluation_examples", domain="tasks", eval_version="v2"
    )
    example = load_task_config(
        config_path, task_id="080", base_dir="evaluation_examples", domain="tasks", eval_version="v2"
    )
    root = Path(args.result_dir)
    all_reports = []
    for i in range(1, args.repeats + 1):
        run_dir = root / f"run_{i:02d}"
        logging.info("starting deterministic C4 smoke %d/%d", i, args.repeats)
        try:
            report = run_one(args, example, run_dir)
        except Exception as exc:
            report = {"status": "error", "run_id": run_dir.name, "error": repr(exc), "model_calls": 0}
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            logging.exception("deterministic C4 smoke failed")
        all_reports.append(report)
        logging.info("run %s: %s", run_dir.name, report["status"])
    summary = {
        "protocol": "task080_recorded_gui_c4_deterministic_seed_v1",
        "repeats": args.repeats,
        "passes": sum(r.get("status") == "pass" for r in all_reports),
        "reports": all_reports,
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str),
                                        encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("protocol", "repeats", "passes")}, indent=2))


if __name__ == "__main__":
    main()
