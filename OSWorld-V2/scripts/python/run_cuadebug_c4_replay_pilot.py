"""Replay the CUADebug C4 pilot branch in a fresh OSWorld Docker guest.

The prefix is replayed with the exact recorded pyautogui actions up to, but
not including, the CUADebug root step.  M3 then receives the official
CUADebug report and continues from the live screenshot.  Workbook access in
this runner is read-only instrumentation after each GUI action; no workbook
write API is used.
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
from mm_agents.m3 import M3Agent
from mm_agents.recovery.percentage_safe_writer import (
    build_percentage_safe_actions,
    derive_percentage_target,
)
from task_loader import load_task_config, resolve_task_json_path


GUEST_WORKBOOK = "/home/user/Desktop/FY26_GTM_Planning_Model_Broken.xlsx"
ROOT_SHEET = "Role_Assumptions"
ROOT_CELL = "C4"


def _read_workbook(env: DesktopEnv) -> bytes:
    blob = env.controller.get_file(GUEST_WORKBOOK)
    if not blob:
        raise RuntimeError("guest workbook download returned no bytes")
    return blob


def _cell_values(blob: bytes) -> dict[tuple[str, str], Any]:
    wb = load_workbook(io.BytesIO(blob), data_only=False, read_only=True)
    values: dict[tuple[str, str], Any] = {}
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                if cell.value is not None:
                    values[(ws.title, cell.coordinate)] = cell.value
    return values


def _c4(blob: bytes) -> Any:
    wb = load_workbook(io.BytesIO(blob), data_only=False, read_only=True)
    return wb[ROOT_SHEET][ROOT_CELL].value


def _same_number(value: Any, expected: float) -> bool:
    try:
        return abs(float(value) - expected) <= 1e-8
    except (TypeError, ValueError):
        return False


def _sha256(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _json_safe(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)


def _record_step(
    env: DesktopEnv,
    action: str,
    *,
    phase: str,
    index: int,
    records: list[dict[str, Any]],
    out_dir: Path,
    pause: float,
    before_blob: bytes | None = None,
) -> tuple[dict[str, Any], bytes]:
    before_blob = before_blob or _read_workbook(env)
    before = _c4(before_blob)
    obs, reward, done, info = env.step(action, pause)
    after_blob = _read_workbook(env)
    after = _c4(after_blob)
    screenshot_name = f"{phase}_{index:02d}.png"
    (out_dir / screenshot_name).write_bytes(obs["screenshot"])
    record = {
        "phase": phase,
        "index": index,
        "action": action,
        "reward": reward,
        "done": done,
        "info": _json_safe(info),
        "c4_before": before,
        "c4_after": after,
        "screenshot": screenshot_name,
        "instrumentation_read_only": True,
    }
    records.append(record)
    with (out_dir / "replay_traj.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return record, after_blob


def _semantic_edits(before: dict[tuple[str, str], Any], after: dict[tuple[str, str], Any]) -> list[dict[str, Any]]:
    edits = []
    for key in sorted(set(before) | set(after)):
        if before.get(key) != after.get(key):
            edits.append({
                "sheet": key[0],
                "cell": key[1],
                "before": before.get(key),
                "after": after.get(key),
            })
    return edits


def run(args: argparse.Namespace) -> dict[str, Any]:
    source = args.source.resolve()
    replay_dir = args.out.resolve()
    replay_dir.mkdir(parents=True, exist_ok=True)
    report = json.loads((args.cuadebug_report).read_text(encoding="utf-8"))
    root_step = int(report["root_cause_step_index"])
    trace_entries = []
    with (source / "traj.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            entry = json.loads(line)
            if "action" in entry:
                trace_entries.append(entry)
    prefix = trace_entries[: root_step - 1]
    if len(prefix) != root_step - 1:
        raise ValueError(f"root step {root_step} does not fit source trace")

    config_path = resolve_task_json_path(
        task_id="080", base_dir="evaluation_examples", domain="tasks", eval_version="v2"
    )
    example = load_task_config(
        config_path, task_id="080", base_dir="evaluation_examples", domain="tasks", eval_version="v2"
    )
    env: DesktopEnv | None = None
    records: list[dict[str, Any]] = []
    model_turns = 0
    model_actions = 0
    safe_writer_meta: dict[str, Any] | None = None
    final_blob: bytes | None = None
    score: Any = None
    error: str | None = None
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
            volume_size=getattr(example, "volume_size", 60),
            force_disable_vnc=True,
            force_disable_recording=True,
        )
        obs = env.reset(task_config=example)
        time.sleep(args.startup_wait)
        obs = env._get_obs()
        (replay_dir / "initial_before_replay.png").write_bytes(obs["screenshot"])
        initial_blob = _read_workbook(env)
        initial_c4 = _c4(initial_blob)
        if not _same_number(initial_c4, 0.55):
            raise RuntimeError(f"fresh guest C4 expected 0.55, got {initial_c4!r}")
        (replay_dir / "replay_traj.jsonl").write_text("", encoding="utf-8")

        prefix_blob = initial_blob
        for i, entry in enumerate(prefix, start=1):
            _, prefix_blob = _record_step(
                env, entry["action"], phase="replay_prefix", index=i,
                records=records, out_dir=replay_dir, pause=args.pause,
                before_blob=prefix_blob,
            )
        branch_c4 = _c4(prefix_blob)

        api_log_dir = replay_dir / "api_logs"
        agent = M3Agent(
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            action_space="pyautogui",
            observation_type="screenshot",
            coordinate_type="relative",
            only_n_most_recent_images=10,
            platform="ubuntu",
            client_password=env.client_password,
        )
        agent.set_api_log_dir(str(api_log_dir))
        finding = (report.get("findings") or [{}])[0]
        m3_instruction = (
            "Continue the OSWorld Task080 repair from a checkpoint immediately "
            "before the root action identified by CUADebug. Use the live WPS "
            "screenshot and execute the CUADebug recommendation below through "
            "GUI actions only. Do not use terminals, filesystem APIs, or hidden "
            "workbook access. The recorded GUI prefix has already restored the "
            "checkpoint state: the target cell is currently selected in WPS. "
            "Use that selected cell directly; do not explore other sheets, use "
            "Find, or navigate away unless the screenshot proves the selection "
            "is missing. Respect the selected cell's existing number format: for "
            "a percentage-formatted cell, enter a numeric value in a form WPS "
            "stores as a number, avoid adding a duplicate percent sign, and "
            "verify the formula bar after committing. Apply the approved "
            "correction, save the workbook in place, and stop when completed. "
            "Emit the next GUI action promptly; "
            "do not spend the turn explaining the report.\n\n"
            "Official CUADebug finding:\n"
            f"root_error_step={root_step}; "
            f"taxonomy={finding.get('metadata', {}).get('taxonomy_tag', '')}; "
            f"confidence={finding.get('confidence', '')}\n"
            f"evidence={finding.get('evidence', [''])[0] if finding.get('evidence') else ''}\n"
            f"correction={finding.get('suggestion', '')}"
        )
        current_blob = prefix_blob
        done = False
        for turn in range(1, args.max_model_turns + 1):
            model_turns = turn
            response_text, actions = agent.predict(m3_instruction, env._get_obs())
            if not actions:
                records.append({
                    "phase": "m3_turn",
                    "index": turn,
                    "response": response_text,
                    "actions": [],
                    "instrumentation_read_only": True,
                })
                break
            target_meta = derive_percentage_target(
                response_text,
                actions,
                finding.get("suggestion", ""),
            )
            if target_meta is not None:
                safe_writer_meta = target_meta
                actions = list(build_percentage_safe_actions(target_meta["target_numeric_text"]))
                phase = "m3_percentage_safe_writer"
            else:
                phase = "m3_action"
            for action_index, action in enumerate(actions, start=1):
                model_actions += 1
                if action in {"DONE", "FAIL", "WAIT"}:
                    _, current_blob = _record_step(
                        env, action, phase=phase, index=model_actions,
                        records=records, out_dir=replay_dir, pause=args.pause,
                        before_blob=current_blob,
                    )
                    done = action == "DONE"
                    continue
                _, current_blob = _record_step(
                    env, action, phase=phase, index=model_actions,
                    records=records, out_dir=replay_dir, pause=args.pause,
                    before_blob=current_blob,
                )
            if done:
                break
        final_blob = _read_workbook(env)
        score = env.evaluate()
        # Download again after official evaluation, because Task080's evaluator
        # performs its own save/recalculation postconfig before scoring.
        final_blob = _read_workbook(env)
        (replay_dir / "final_workbook.xlsx").write_bytes(final_blob)
        (replay_dir / "prefix_workbook.xlsx").write_bytes(prefix_blob)
        before_values = _cell_values(initial_blob)
        after_values = _cell_values(final_blob)
        edits = _semantic_edits(before_values, after_values)
        unrelated = [e for e in edits if not (e["sheet"] == ROOT_SHEET and e["cell"] == ROOT_CELL)]
        result = {
            "status": (
                "pass"
                if model_actions > 0
                and _same_number(_c4(final_blob), 0.55)
                and isinstance(score, (int, float))
                and float(score) >= 0.8
                and not unrelated
                else "fail"
            ),
            "source_trace": str(source),
            "cuadebug_report": str(args.cuadebug_report),
            "root_step": root_step,
            "root_step_replayed_until": root_step - 1,
            "initial_c4": initial_c4,
            "branch_c4": branch_c4,
            "final_c4": _c4(final_blob),
            "score": score,
            "replay_prefix_actions": len(prefix),
            "m3_turns": model_turns,
            "m3_gui_actions": model_actions,
            "percentage_safe_writer": safe_writer_meta,
            "total_gui_actions": len(prefix) + model_actions,
            "semantic_edits": edits,
            "unrelated_semantic_edits": unrelated,
            "runtime_file_writes": False,
            "initial_sha256": _sha256(initial_blob),
            "final_sha256": _sha256(final_blob),
            "m3_model": args.model,
            "m3_temperature": args.temperature,
            "coordinate_type": "relative",
            "error": error,
        }
    except Exception as exc:
        error = repr(exc)
        logging.exception("CUADebug replay pilot failed")
        result = {
            "status": "error",
            "source_trace": str(source),
            "cuadebug_report": str(args.cuadebug_report),
            "root_step": root_step,
            "root_step_replayed_until": root_step - 1,
            "replay_prefix_actions": len(prefix),
            "m3_turns": model_turns,
            "m3_gui_actions": model_actions,
            "percentage_safe_writer": safe_writer_meta,
            "runtime_file_writes": False,
            "error": error,
        }
    finally:
        if env is not None:
            env.close()

    (replay_dir / "report.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cuadebug-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="deepseek-v4-flash-vision-exp")
    parser.add_argument("--base-url", default="https://api.deepseek.com")
    parser.add_argument(
        "--api-key",
        default=os.environ.get("DEEPSEEK_API_KEY", ""),
        help="DeepSeek key; prefer DEEPSEEK_API_KEY so it is not exposed in argv.",
    )
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--max-model-turns", type=int, default=8)
    parser.add_argument("--startup-wait", type=float, default=60.0)
    parser.add_argument("--pause", type=float, default=1.5)
    args = parser.parse_args()
    if not args.api_key:
        parser.error("--api-key or DEEPSEEK_API_KEY is required")
    logging.basicConfig(level=logging.INFO)
    result = run(args)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0 if result.get("status") == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
