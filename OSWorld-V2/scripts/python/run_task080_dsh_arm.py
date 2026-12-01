#!/usr/bin/env python3
"""Run one DeepSeek Harness experiment arm for a selected OSWorld task.

The original entry point was Task080-only.  It now keeps the same execution
path while accepting ``--task-id`` so the action-level semantic verifier can
be smoke-tested on another task without changing the formal generic runner.

The benchmark task setup/evaluator comes from the checked-in OSWorld-V2
Task080 class.  This file only owns experiment orchestration: it starts one
fresh Docker provider, starts the screenshot recorder, launches the existing
DeepSeek Harness SDK, and saves the evaluator/session artifacts.  AgentDebugX
is selected only by adding the official periodic patch; its RCA is never
reimplemented here.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DSH_ROOT = Path("/home/lzl/deepseek-harness")
DSH_PYTHON = DSH_ROOT / ".venv/bin/python"
# Keep large Harness sessions and mutable workspaces off the nearly-full root
# filesystem.  Callers may still override these paths explicitly.
TASK080_STORAGE = Path("/media/lzl/Windows-SSD/Windows/WINDOWS/image/task080_runs")
ASSET_CACHE_DEFAULT = TASK080_STORAGE / "cache" / "osworld_v2_assets"
DSH_HOME_DEFAULT = TASK080_STORAGE / "dsh_home"
WORKSPACE_DEFAULT = TASK080_STORAGE / "workspace"
RUNTIME_TMP_ROOT = TASK080_STORAGE / "_runtime_tmp"
CAPTURE = REPO_ROOT / "scripts/python/capture_harness_gui_trajectory.py"
OFFICIAL_PERIODIC_PATCH = REPO_ROOT / "scripts/dsh/agentdebugx-periodic.patch.yml"
OSWORLD_PLUGIN = DSH_ROOT / "osworld-plugin"
BASE_PATCH = OSWORLD_PLUGIN / "cordis.yml"
GUI_ONLY_PATCH = OSWORLD_PLUGIN / "gui-only.patch.yml"
SHARED_BUDGET_PATCH = REPO_ROOT / "scripts/dsh/osworld-step-budget.patch.yml"
COMPACTION_DISABLED_PATCH = REPO_ROOT / "scripts/dsh/compaction-disabled.patch.yml"
COMPACTION_EARLY_PATCH = REPO_ROOT / "scripts/dsh/compaction-early.patch.yml"
ACTION_VERIFICATION_PATCH = REPO_ROOT / "scripts/dsh/action-verification.patch.yml"
ACTION_VERIFICATION_V3_PATCH = REPO_ROOT / "scripts/dsh/action-verification-v3.patch.yml"
ACTION_LOOP_V1_PATCH = REPO_ROOT / "scripts/dsh/action-loop-v1.patch.yml"
ACTION_LOOP_V1_PROMPT_PATCH = REPO_ROOT / "scripts/dsh/action-loop-v1-prompt.patch.yml"
ACTION_SEMANTIC_VERIFIER_PATCH = REPO_ROOT / "scripts/dsh/action-semantic-verifier.patch.yml"
ACTION_SEMANTIC_VERIFIER_PROMPT_PATCH = REPO_ROOT / "scripts/dsh/action-semantic-verifier-prompt.patch.yml"
GOAL_STATE_AUDITOR_PATCH = REPO_ROOT / "scripts/dsh/goal-state-auditor.patch.yml"
RELIABLE_INPUT_PATCH = REPO_ROOT / "scripts/dsh/reliable-input-verification.patch.yml"
SOURCE_CAPTURE_PATCH = REPO_ROOT / "scripts/dsh/source-capture-completeness.patch.yml"
PRECLICK_PATCH = REPO_ROOT / "scripts/dsh/preclick-verification.patch.yml"
OURS_V1_PATCH = OSWORLD_PLUGIN / "cuadebug.patch.yml"
OURS_V2_PATCH = REPO_ROOT / "scripts/dsh/ours-v2-progress-gate.patch.yml"
PROGRESS_GATE_V1_ONLINE_PATCH = REPO_ROOT / "scripts/dsh/progress-gate-v1-online.patch.yml"
PROGRESS_GATE_JUDGE_V2_ONLINE_PATCH = REPO_ROOT / "scripts/dsh/progress-gate-judge-v2-online.patch.yml"
GUI_TOOL_HEALTH_PATCH = REPO_ROOT / "scripts/dsh/gui-tool-health-check.patch.yml"
GUI_PREP_GUIDANCE_PATCH = REPO_ROOT / "scripts/dsh/gui-preparation-guidance.patch.yml"
AGENTDEBUG_BIN = REPO_ROOT / ".venv-agentdebugx/bin/agentdebug"


def project_key(cwd: Path) -> str:
    """Match DSH session-persistence-jsonl's public projectKey encoding."""

    readable: list[str] = []
    separator_run = False
    for char in str(cwd):
        if char in "/\\:":
            if not separator_run:
                readable.append("-")
            separator_run = True
        elif char != "~" and (char.isascii() and (char.isalnum() or char in "._-")):
            readable.append(char)
            separator_run = False
        else:
            readable.append(f"~{ord(char):04X}")
            separator_run = False
    slug = "".join(readable).lstrip("-") or "root"
    return f"--{slug[:251]}--"


def session_log_path(dsh_home: Path, cwd: Path, session_id: str) -> Path:
    return dsh_home / "sessions" / project_key(cwd) / session_id / "session.jsonl.zstd"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_task(task_id: str) -> Any:
    sys.path.insert(0, str(REPO_ROOT))
    from task_loader import load_task_config

    return load_task_config(
        None,
        task_id=task_id,
        base_dir=str(REPO_ROOT / "evaluation_examples"),
        eval_version="v2",
        prefer_class=True,
    )


def arm_patches(arm: str) -> tuple[Path, ...]:
    patches = [BASE_PATCH, GUI_ONLY_PATCH, SHARED_BUDGET_PATCH]
    if arm == "raw":
        patches.append(COMPACTION_DISABLED_PATCH)
    elif arm in {"baseline", "compaction-default"}:
        # The sdk profile already mounts the official default backend.
        pass
    elif arm == "compaction-early":
        patches.append(COMPACTION_EARLY_PATCH)
    elif arm == "agentdebugx":
        patches.append(OFFICIAL_PERIODIC_PATCH)
    elif arm == "ours-v1":
        patches.append(OURS_V1_PATCH)
    elif arm == "ours-v2":
        patches.append(OURS_V2_PATCH)
    elif arm == "ours-v1-online":
        patches.append(PROGRESS_GATE_V1_ONLINE_PATCH)
    elif arm == "judge-v2-online":
        patches.append(PROGRESS_GATE_JUDGE_V2_ONLINE_PATCH)
    elif arm not in {"baseline", "raw", "compaction-default", "compaction-early", "judge-v2-online"}:
        raise ValueError(f"unsupported arm: {arm}")
    return tuple(patches)


def run_arm(args: argparse.Namespace) -> int:
    # Import the external SDK only after the repository path is available.
    sys.path.insert(0, str(REPO_ROOT))
    from desktop_env.desktop_env import DesktopEnv
    from deepseek_harness import DeepSeekHarness

    output_dir = args.out.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Keep all per-run temporary files on the same external experiment disk.
    # This prevents Python/Harness/VM helper temp files from silently filling
    # the system /tmp partition.  The directory is unique per run and is
    # intentionally retained with the run for post-mortem inspection.
    run_tmp = (RUNTIME_TMP_ROOT / output_dir.name).resolve()
    run_tmp.mkdir(parents=True, exist_ok=True)
    for variable in ("TMPDIR", "TEMP", "TMP"):
        os.environ[variable] = str(run_tmp)
    # Use the complete local gated snapshot; otherwise task setup falls back
    # to the obsolete public asset URL and fails with 404.
    asset_base = Path(os.environ.get("OSWORLD_FILE_BASE_URL", str(ASSET_CACHE_DEFAULT))).resolve()
    os.environ["OSWORLD_FILE_BASE_URL"] = str(asset_base)

    dsh_home = args.dsh_home.resolve()
    workspace = args.workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    session_id = args.session_id or (
        f"task{args.task_id}-{args.arm}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    )
    session_path = session_log_path(dsh_home, workspace, session_id)
    trace_dir = output_dir / "input_osworld"
    checkpoint_dir = output_dir / "checkpoints"
    stop_file = output_dir / "stop_recorder"
    recorder_log = output_dir / "recorder.log"
    task = load_task(args.task_id)
    patches = arm_patches(args.arm)
    if args.action_verification:
        patches = (*patches, ACTION_VERIFICATION_PATCH)
    if args.action_verification_v3:
        patches = (*patches, ACTION_VERIFICATION_V3_PATCH)
    if args.action_loop_v1:
        patches = (*patches, ACTION_LOOP_V1_PROMPT_PATCH)
        patches = (*patches, ACTION_LOOP_V1_PATCH)
    if args.action_semantic_verifier:
        patches = (*patches, ACTION_SEMANTIC_VERIFIER_PROMPT_PATCH)
        patches = (*patches, ACTION_SEMANTIC_VERIFIER_PATCH)
    if args.goal_state_auditor:
        patches = (*patches, GOAL_STATE_AUDITOR_PATCH)
    if args.reliable_input_verification:
        patches = (*patches, RELIABLE_INPUT_PATCH)
    if args.source_capture:
        patches = (*patches, SOURCE_CAPTURE_PATCH)
    if args.preclick_verification:
        patches = (*patches, PRECLICK_PATCH)
    if args.gui_tool_health_check:
        patches = (*patches, GUI_TOOL_HEALTH_PATCH)
    if args.gui_prep_guidance:
        patches = (*patches, GUI_PREP_GUIDANCE_PATCH)

    metadata = {
        "arm": args.arm,
        "task_id": args.task_id,
        "task_class": f"evaluation_examples/task_class/task_{args.task_id}.py",
        "model": args.model,
        "provider": "deepseek-official",
        "runtime": "DeepSeek Harness SDK profile sdk",
        "tools": ["computer", "read_image"],
        "coordinates": "independent 0-1000 normalized x/y -> actual screen size",
        "max_steps": args.max_steps,
        "checkpoint_interval": args.interval,
        "dsh_home": str(dsh_home),
        "workspace": str(workspace),
        "runtime_tmp": str(run_tmp),
        "storage_root": str(TASK080_STORAGE),
        "asset_base": str(asset_base),
        "session_id": session_id,
        "session_path_expected": str(session_path),
        "patches": [str(path.resolve()) for path in patches],
        "official_agentdebugx": args.arm == "agentdebugx",
        "gui_tool_health_check": args.gui_tool_health_check,
        "action_loop_v1": args.action_loop_v1,
        "action_semantic_verifier": args.action_semantic_verifier,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output_dir / "run_metadata.json", metadata)

    env = None
    recorder = None
    recorder_handle = None
    harness_error: str | None = None
    session_copy_error: str | None = None
    harness_result: Any = None
    try:
        env = DesktopEnv(
            provider_name="docker",
            region=None,
            action_space="pyautogui",
            cache_dir=str(TASK080_STORAGE / "cache"),
            screen_size=(1920, 1080),
            headless=True,
            require_a11y_tree=False,
            require_terminal=False,
            os_type="Ubuntu",
        )
        task_observation = env.reset(task)
        write_json(
            output_dir / "task_setup.json",
            {
                "status": "ok",
                "vm_base_url": f"http://{env.vm_ip}:{env.server_port}",
                "initial_screenshot_bytes": len(task_observation.get("screenshot") or b""),
                "instruction": task.instruction,
            },
        )

        recorder_handle = recorder_log.open("w", encoding="utf-8")
        recorder = subprocess.Popen(
            [
                str(Path("/home/lzl/OSWorld-V2/.venv-agentdebugx/bin/python")),
                str(CAPTURE),
                "--session", str(session_path),
                "--screenshot", str(workspace / "osworld_screen.png"),
                "--vm-url", f"http://{env.vm_ip}:{env.server_port}",
                "--stop-file", str(stop_file),
                "--poll-interval", "0.2",
                "--out", str(trace_dir),
            ],
            cwd=str(REPO_ROOT),
            stdout=recorder_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )

        child_env = {
            "DSH_HOME": str(dsh_home),
            "OSWORLD_VM_URL": f"http://{env.vm_ip}:{env.server_port}",
            "OSWORLD_WORKSPACE": str(workspace),
            "OSWORLD_SCREEN_W": "1920",
            "OSWORLD_SCREEN_H": "1080",
            "DSH_PERMISSION_MODE": "workspace-write",
            "DSH_TELEMETRY_DISABLED": "1",
            "TMPDIR": str(run_tmp),
            "TEMP": str(run_tmp),
            "TMP": str(run_tmp),
            "XDG_CACHE_HOME": str(run_tmp / "xdg-cache"),
            "OSWORLD_MAX_STEPS": str(args.max_steps),
            "AGENTDEBUGX_INTERVAL": str(args.interval),
            "AGENTDEBUGX_MAX_STEPS": str(args.max_steps),
            "AGENTDEBUGX_GUI_TRACE_DIR": str(trace_dir),
            "AGENTDEBUGX_CHECKPOINT_OUT": str(checkpoint_dir),
            "AGENTDEBUGX_CHECKPOINT_MODE": "gui-rca",
            "AGENTDEBUGX_PYTHON": str(REPO_ROOT / ".venv-agentdebugx/bin/python"),
            "AGENTDEBUGX_BIN": str(AGENTDEBUG_BIN),
            "AGENTDEBUGX_CHECKPOINT_RUNNER": str(REPO_ROOT / "scripts/python/run_agentdebugx_checkpoints.py"),
            "AGENTDEBUG_LLM_BASE_URL": os.environ.get("AGENTDEBUG_LLM_BASE_URL", "https://api.deepseek.com"),
            "AGENTDEBUG_LLM_MODEL": os.environ.get("AGENTDEBUG_LLM_MODEL", args.model),
        }
        if args.arm == "ours-v2":
            child_env.update({
                "OURS_INTERVAL": str(args.interval),
                "OURS_MAX_STEPS": str(args.max_steps),
                "OURS_TRACE_DIR": str(trace_dir),
                "OURS_EVIDENCE_DIR": str(output_dir / "ours_v2_evidence"),
            })
        if args.arm == "ours-v1-online":
            child_env.update({
                "PROGRESS_GATE_MAX_STEPS": str(args.max_steps),
                "PROGRESS_GATE_TRACE_DIR": str(trace_dir),
                "PROGRESS_GATE_EVIDENCE_DIR": str(output_dir / "progress_gate_v1_evidence"),
                "PROGRESS_GATE_INJECT_COOLDOWN": str(args.progress_gate_cooldown),
            })
        if args.gui_tool_health_check:
            child_env.update({
                "GUI_HEALTH_EVIDENCE_DIR": str(output_dir / "gui_health_evidence"),
            })
        if args.action_loop_v1:
            child_env.update({
                "ACTION_LOOP_EVIDENCE_DIR": str(output_dir / "action_loop_v1_evidence"),
                "ACTION_LOOP_REPEAT_LIMIT": "2",
                "ACTION_LOOP_REQUIRE_INTENT": "1",
            })
        if args.action_semantic_verifier:
            child_env.update({
                "ACTION_SEMANTIC_VERIFIER_EVIDENCE_DIR": str(output_dir / "action_semantic_verifier_evidence"),
                "ACTION_SEMANTIC_VERIFIER_MODEL": os.environ.get("ACTION_SEMANTIC_VERIFIER_MODEL", args.model),
                "ACTION_SEMANTIC_VERIFIER_BASE_URL": os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            })
        if args.preclick_verification:
            child_env.update({
                "PRECLICK_EVIDENCE_DIR": str(output_dir / "preclick_verification_evidence"),
            })
        if args.arm == "judge-v2-online":
            child_env.update({
                "PROGRESS_JUDGE_TRACE_DIR": str(trace_dir),
                "PROGRESS_JUDGE_EVIDENCE_DIR": str(output_dir / "progress_gate_judge_v2_evidence"),
                "PROGRESS_JUDGE_COOLDOWN": str(args.progress_gate_cooldown),
                "PROGRESS_JUDGE_TASK_INSTRUCTION": task.instruction,
                "PROGRESS_JUDGE_TASK_STATE_SUMMARY": "The task instruction is understood. The memo has been read and key business rules are known. WPS and the workbook are open. No business mutation has yet been confirmed.",
                "PROGRESS_JUDGE_MODEL": args.model,
                "PROGRESS_JUDGE_BASE_URL": os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            })
        if args.goal_state_auditor:
            child_env.update({
                "GOAL_STATE_AUDITOR_GOAL": args.goal_state_auditor_goal,
                "GOAL_STATE_AUDITOR_EVIDENCE_DIR": str(output_dir / "goal_state_auditor_evidence"),
            })
        if args.reliable_input_verification:
            child_env.update({
                "RELIABLE_INPUT_EVIDENCE_DIR": str(output_dir / "reliable_input_evidence"),
            })
        if args.source_capture:
            child_env["SOURCE_CAPTURE_EVIDENCE_DIR"] = str(output_dir / "source_capture_evidence")
        if os.environ.get("DEEPSEEK_API_KEY"):
            child_env["DEEPSEEK_API_KEY"] = os.environ["DEEPSEEK_API_KEY"]
            child_env["AGENTDEBUG_LLM_API_KEY"] = os.environ["DEEPSEEK_API_KEY"]

        with DeepSeekHarness(
            provider="deepseek-official",
            model=args.model,
            max_tokens=args.max_tokens,
            cwd=str(workspace),
            runtime_cwd=str(REPO_ROOT),
            dsh_home=str(dsh_home),
            profile="sdk",
            patches=tuple(str(path.resolve()) for path in patches),
            env=child_env,
            request_timeout_seconds=None,
            shutdown_timeout_seconds=5,
        ) as harness:
            harness_result = harness.run(task.instruction, session_id=session_id)
        write_json(
            output_dir / "harness_result.json",
            {
                "session_id": harness_result.session_id,
                "finish_reason": harness_result.finish_reason,
                "final_response": harness_result.final_response,
                "event_count": len(harness_result.events),
                "notification_count": len(harness_result.notifications),
            },
        )
    except Exception as exc:
        harness_error = f"{type(exc).__name__}: {exc}"
        write_json(output_dir / "harness_error.json", {"error": harness_error})
    finally:
        if recorder is not None:
            stop_file.touch()
            try:
                recorder.wait(timeout=20)
            except subprocess.TimeoutExpired:
                recorder.terminate()
                try:
                    recorder.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    recorder.kill()
        if recorder_handle is not None:
            recorder_handle.close()

        # Keep the raw compressed Harness session beside the derived GUI
        # trajectory so each arm is independently auditable.
        if session_path.is_file():
            try:
                shutil.copy2(session_path, output_dir / "session.jsonl.zstd")
            except Exception as exc:
                # A full host filesystem must not prevent the task evaluator
                # from running against the VM workbook.  The source session
                # remains at session_path and the copy failure is explicit in
                # the run metadata.
                session_copy_error = f"{type(exc).__name__}: {exc}"
                write_json(output_dir / "session_copy_error.json", {"error": session_copy_error})

        evaluator_result: dict[str, Any] = {
            "status": "not_run",
            "harness_error": harness_error,
        }
        if env is not None:
            try:
                score = float(env.evaluate())
                evaluator_result = {
                    "status": "ok",
                    "partial_score": score,
                    "binary_score": float(score >= 0.999999),
                    "harness_error": harness_error,
                }
            except Exception as exc:
                evaluator_result = {
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "harness_error": harness_error,
                }
            finally:
                env.close()

        metadata.update({
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "harness_error": harness_error,
            "session_path_exists": session_path.is_file(),
            "trace_path_exists": (trace_dir / "traj.jsonl").is_file(),
            "session_copy_exists": (output_dir / "session.jsonl.zstd").is_file(),
            "session_copy_error": session_copy_error,
        })
        write_json(output_dir / "run_metadata.json", metadata)
        write_json(output_dir / "evaluator_result.json", evaluator_result)

    return 0 if harness_error is None and evaluator_result.get("status") == "ok" else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm",
        choices=("baseline", "raw", "compaction-default", "compaction-early", "agentdebugx", "ours-v1", "ours-v2", "ours-v1-online", "judge-v2-online"),
        required=True,
    )
    parser.add_argument(
        "--task-id", default="080",
        help="OSWorld task id, for example 080 or 049.",
    )
    parser.add_argument(
        "--legacy-task080",
        action="store_true",
        help=(
            "Retained for compatibility with historical Task080 commands."
        ),
    )
    parser.add_argument(
        "--out", type=Path, default=TASK080_STORAGE / "results",
        help="Run output directory (defaults to external task storage).",
    )
    parser.add_argument("--dsh-home", type=Path, default=DSH_HOME_DEFAULT)
    parser.add_argument("--workspace", type=Path, default=WORKSPACE_DEFAULT)
    parser.add_argument("--session-id")
    parser.add_argument("--model", default="deepseek-v4-flash-vision-exp")
    parser.add_argument("--max-tokens", type=int, default=49152)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--interval", type=int, default=50)
    parser.add_argument(
        "--progress-gate-cooldown", type=int, default=8,
        help="Minimum Harness steps between online EXECUTE steering messages.",
    )
    parser.add_argument(
        "--action-verification",
        action="store_true",
        help="Enable opt-in high-risk/failed GUI action screenshot verification.",
    )
    parser.add_argument(
        "--action-verification-v3",
        action="store_true",
        help="Enable layered local-first action verification v3.",
    )
    parser.add_argument(
        "--action-loop-v1",
        action="store_true",
        help="Enable per-action local verification and repeated-failure blocking.",
    )
    parser.add_argument(
        "--action-semantic-verifier",
        action="store_true",
        help="Enable semantic verification of each action's expected effect.",
    )
    parser.add_argument(
        "--goal-state-auditor", action="store_true",
        help="Enable screenshot + goal semantic audit after selected actions.",
    )
    parser.add_argument(
        "--gui-tool-health-check", action="store_true",
        help="Enable read-only consecutive GUI input failure health checks.",
    )
    parser.add_argument(
        "--gui-prep-guidance", action="store_true",
        help="Enable isolated generic GUI preparation guidance ablation.",
    )
    parser.add_argument(
        "--goal-state-auditor-goal", default="",
        help="Concrete goal for the screenshot auditor.",
    )
    parser.add_argument(
        "--reliable-input-verification", action="store_true",
        help="Verify business input by screenshot read-back and classify corruption.",
    )
    parser.add_argument(
        "--source-capture", action="store_true",
        help="Record generic ordered source-document screenshots for completeness review.",
    )
    parser.add_argument(
        "--preclick-verification", action="store_true",
        help="Preview high-risk click coordinates before allowing the click.",
    )
    args = parser.parse_args()
    if args.task_id == "080" and not args.legacy_task080:
        parser.error(
            "Task080 reproduction requires --legacy-task080."
        )
    if sum(bool(x) for x in (args.action_verification, args.action_verification_v3, args.action_loop_v1)) > 1:
        parser.error("choose only one of --action-verification, --action-verification-v3, or --action-loop-v1")
    if not DSH_PYTHON.is_file():
        parser.error(f"DeepSeek Harness Python environment not found: {DSH_PYTHON}")
    try:
        return run_arm(args)
    except Exception as exc:
        print(f"Task {args.task_id} arm failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
