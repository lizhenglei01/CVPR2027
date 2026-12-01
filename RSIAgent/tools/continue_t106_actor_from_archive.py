#!/usr/bin/env python3
"""Continue T106 natively in a fresh task VM from the scored 0.3451 output files.

Only the two archived deliverables are restored. The old VM image and its
temporary files are not reconstructed. The official task evaluator must
confirm the same baseline before any MAM/Actor continuation is admitted.
"""

from __future__ import annotations

from dataclasses import fields
import hashlib
import json
import logging
import os
from pathlib import Path
import shlex
import shutil
import sys
import time
import re

ROOT = Path(__file__).resolve().parents[1]
OSWORLD = ROOT.parent / "OSWorld-V2"
sys.path[:0] = [str(ROOT), str(OSWORLD)]

SOURCE = ROOT / "results/task_106/seed1_t106_relay_3each_20261013_104955_task_106_repeat2"
SOURCE_OUTPUTS = (ROOT.parent / "OSWorld-V1/runtime_runs/"
                  "t106_relay_3each_20261013_104955/task_106_repeat2/cache/106")
ATTRIBUTION_INPUT = ROOT / "runtime_runs/t106_lowest_offline_attribution_20261019/input_events.json"
TAG = os.environ.get("RSIAGENT_CONTINUATION_TAG", "t106_native_continuation_from_03451")
OUTPUT = ROOT / "results/task_106" / ("seed1_" + TAG)
WORK = ROOT / "runtime_runs" / TAG
ACTOR_CONFIG = ROOT / "config/osworld/mam_codex_relay_online.yaml"
MAM_CONFIG = ROOT / "config/osworld/mam.direct_edit_online.json"
FROZEN_NATIVE_ANALYSIS = os.environ.get("RSIAGENT_FROZEN_NATIVE_ANALYSIS", "")
FROZEN_CONTINUE_AFTER_BATCH = os.environ.get(
    "RSIAGENT_FROZEN_CONTINUE_AFTER_BATCH", "") == "1"
CANDIDATE_IDS = tuple(value.strip() for value in
                      os.environ.get("RSIAGENT_CANDIDATE_IDS", "").split(",") if value.strip())
THIS_RUN_STOP_SCORE = float(os.environ.get("RSIAGENT_THIS_RUN_STOP_SCORE", "1.0"))
EXTERNAL_VM_STATE = os.environ.get("RSIAGENT_CONTINUATION_VM_STATE", "")

logging.basicConfig(level=logging.INFO, format="[%(levelname)s %(name)s] %(message)s")
log = logging.getLogger("rsiagent.t106_native_continuation")


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def score_of(report) -> float:
    return float(report.get("score", report) if isinstance(report, dict) else report)


def restore_outputs(vm) -> dict:
    from evaluation_examples.task_class.task_106 import REMOTE_OUTPUT_DIR

    if "[channel error:" in vm.run_command(
            f"mkdir -p {shlex.quote(REMOTE_OUTPUT_DIR)}", timeout=30):
        raise RuntimeError("Guest output directory could not be prepared")
    names = {
        "task_106_corrected_planning_segmentation.nii.gz":
            "corrected_planning_segmentation.nii.gz",
        "task_106_preoperative_imaging_measurement_report.docx":
            "preoperative_imaging_measurement_report.docx",
    }
    receipt = {}
    for archived_name, guest_name in names.items():
        local = SOURCE_OUTPUTS / archived_name
        remote = f"{REMOTE_OUTPUT_DIR}/{guest_name}"
        expected = sha256(local)
        ok, reason = vm.push_file(str(local), remote, timeout=120)
        if not ok:
            raise RuntimeError(f"Could not restore {guest_name}: {reason}")
        observed = vm.run_command(f"sha256sum {shlex.quote(remote)}", timeout=30)
        if expected not in observed or "[channel error:" in observed:
            raise RuntimeError(f"Restored {guest_name} failed guest SHA-256 check: {observed}")
        receipt[guest_name] = {"source": str(local), "guest": remote,
                               "sha256": expected, "bytes": local.stat().st_size}
    return receipt


def flatten_actor_turns(original_iters: int) -> tuple[int, int]:
    cursor = original_iters + 1
    actor_turns = 0
    for batch in sorted((OUTPUT / "candidate_batches").glob("batch_*")):
        analysis = batch / "analysis.json"
        if analysis.is_file():
            dst = OUTPUT / f"iter_{cursor:02d}"
            dst.mkdir(exist_ok=True)
            shutil.copy2(analysis, dst / "analysis.json")
            (dst / "turn.txt").write_text("MAM post-score attribution and candidate queue.\n")
            write_json(dst / "trace_meta.json", {"phase": "mam_attribution"})
            cursor += 1
        for trial in sorted(batch.glob("trial_*")):
            for phase_dir, phase in ((trial / "clarification", "task_user_clarification"),
                                     (trial / "post_score", "candidate_execution"),
                                     (trial / "inspection_actor", "existing_artifact_inspection"),
                                     (trial / "inspection_actor_retry", "existing_artifact_retry")):
                roots = ([phase_dir] if phase == "task_user_clarification"
                         else sorted(phase_dir.glob("repair_*"))
                         if phase == "candidate_execution" else [phase_dir])
                for root in roots:
                    for turn in sorted(root.glob("iter_*"),
                                       key=lambda p: int(p.name[5:])):
                        dst = OUTPUT / f"iter_{cursor:02d}"
                        if dst.exists():
                            raise FileExistsError(dst)
                        shutil.copytree(turn, dst)
                        write_json(dst / "continuation_trial.json",
                                   {"batch": batch.name, "trial": trial.name,
                                    "phase": phase, "stage_iter": turn.name})
                        cursor += 1
                        actor_turns += 1
    return cursor - 1, actor_turns


def main() -> None:
    if not 0 < THIS_RUN_STOP_SCORE <= 1:
        raise ValueError("This-run stop score must be greater than zero and at most one")
    if OUTPUT.exists() or WORK.exists():
        raise FileExistsError("Stable continuation output/work directory already exists")
    source_result = json.loads((SOURCE / "result.json").read_text())
    if (source_result.get("task"), source_result.get("status"),
            source_result.get("score"), source_result.get("iters")) != (
            "task_106", "done", 0.3451, 81):
        raise ValueError("Archived T106 run is not the selected scored checkpoint")
    events = json.loads(ATTRIBUTION_INPUT.read_text())
    if not isinstance(events, list) or len(events) != 36:
        raise ValueError("Expected the frozen 36 Actor-visible T106 events")

    shutil.copytree(SOURCE, OUTPUT)
    for name in ("result", "grading", "grading_checkpoint"):
        original = OUTPUT / f"{name}.json"
        if original.exists():
            original.rename(OUTPUT / f"original_{name}.json")
    WORK.mkdir(parents=True)
    from mam.historical_evidence import stage_historical_actor_observations
    historical_dir = WORK / "historical_actor_observations"
    historical_manifest = stage_historical_actor_observations(SOURCE, historical_dir)
    historical_zip = Path(shutil.make_archive(
        str(WORK / "historical_actor_observations"), "zip", root_dir=historical_dir))
    vm_state = WORK / "vm_state"
    if EXTERNAL_VM_STATE:
        external = Path(EXTERNAL_VM_STATE).expanduser().resolve()
        if external.exists() and any(external.iterdir()):
            raise FileExistsError("External VM state directory must be empty")
        external.mkdir(parents=True, exist_ok=True)
        vm_state.symlink_to(external, target_is_directory=True)
    write_json(WORK / "launch.json", {
        "task": "task_106", "source": str(SOURCE),
        "source_outputs": str(SOURCE_OUTPUTS), "output": str(OUTPUT),
        "actor_config": str(ACTOR_CONFIG), "mam_config": str(MAM_CONFIG),
        "input_events": str(ATTRIBUTION_INPUT),
        "historical_score": source_result["score"],
        "frozen_native_analysis": FROZEN_NATIVE_ANALYSIS or None,
        "frozen_continue_after_batch": FROZEN_CONTINUE_AFTER_BATCH,
        "candidate_ids": list(CANDIDATE_IDS),
        "this_run_stop_score": THIS_RUN_STOP_SCORE,
        "vm_state": str(vm_state.resolve()),
        "restores_old_vm_snapshot": False,
        "restores_only_scored_deliverables": True,
        "historical_actor_observation_files": len(historical_manifest["records"]),
        "historical_observations_exclude_grading_and_verifier": True,
    })
    # A stale external CODEX_API_KEY can override the local ChatGPT login.
    os.environ.pop("CODEX_API_KEY", None)
    os.environ.update({
        "OSWORLD_FILE_BASE_URL": str(ROOT.parent / "osworld_v2_assets"),
        "OSWORLD_DOCKER_VM_STATE_DIR": str(vm_state),
        "RSIAGENT_ONLINE_WORK": str(WORK),
        "RSIAGENT_OSWORLD_CACHE_DIR": str(WORK / "cache"),
        "RSIAGENT_CODEX_RELAY_WORKSPACE": str(WORK / "relay"),
        "RSIAGENT_RUN_ID": TAG,
        "RSIAGENT_LLM_BACKEND": "codex_relay",
        "RSIAGENT_CODEX_MODEL": "gpt-6-sol",
        "RSIAGENT_CODEX_REASONING_EFFORT": "high",
        "OSWORLD_USER_SIM_PROVIDER": "codex_relay",
        "OSWORLD_USER_SIM_MODEL": "gpt-6-sol",
        "OSWORLD_USER_SIM_REASONING_EFFORT": "high",
    })

    from benchmarks.osworld.runtime import _install_paths
    _install_paths()
    from benchmarks.osworld.provider import prepare_checkpointable_docker_provider
    from benchmarks.osworld.actor_boundary import quarantine_actor_visible_evaluators
    from config.settings import load as load_config
    from config.runtime_paths import normalize_verifier_config_paths
    from core.loop import LoopResult
    from core.run_budget import AgentBudget
    from core.trace import ArtifactSink
    from desktop_env.desktop_env import DesktopEnv
    from desktop_env.evaluators.model_client import evaluate_with_model_guard
    from env.vm import VM
    from mam.controller import Controller
    from mam.runtime import run_post_score_repairs
    from mam.types import MAMConfig
    from task_loader import load_task_config, resolve_task_json_path

    cfg = load_config(str(ACTOR_CONFIG))
    normalize_verifier_config_paths(cfg, ROOT)
    prepare_checkpointable_docker_provider(cfg.verifier_execution_mode)
    task_file = resolve_task_json_path(task_id="task_106", base_dir="evaluation_examples",
                                       eval_version="v2")
    task = load_task_config(task_file, task_id="task_106",
                            base_dir="evaluation_examples", eval_version="v2")
    instruction = str(getattr(task, "instruction", None) or task["instruction"])
    from mam.offline import instruction_from_run
    if instruction != instruction_from_run(SOURCE):
        raise ValueError("Live task instruction differs from archived Actor instruction")

    env = DesktopEnv(provider_name="docker", action_space="pyautogui", os_type="Ubuntu",
                     screen_size=(1920, 1080), headless=True, require_a11y_tree=False,
                     cache_dir=str(WORK / "cache"), volume_size=60)
    try:
        log.info("Booting fresh T106 VM and restoring two scored deliverables")
        env.reset(task_config=task)
        vm = VM(env)
        receipt = restore_outputs(vm)
        write_json(OUTPUT / "restored_outputs.json", receipt)
        report = evaluate_with_model_guard(env.evaluate)
        baseline = score_of(report)
        write_json(OUTPUT / "restored_baseline.json", {
            "score": baseline, "expected_score": source_result["score"],
            "official_report": report,
        })
        if abs(baseline - source_result["score"]) > 1e-12:
            raise RuntimeError(f"Restored T106 VM scored {baseline}, not {source_result['score']}")
        log.info("Restored T106 baseline independently graded: %.4f", baseline)

        quarantine_actor_visible_evaluators(vm)
        mam_config = MAMConfig.load(str(MAM_CONFIG))
        mam_config.post_score_threshold = THIS_RUN_STOP_SCORE
        controller = Controller(instruction, vm, cfg, OUTPUT / "mam", mam_config)
        controller.events.extend(events)
        controller.post_score_history = list(events)
        controller.last_iters = source_result["iters"]
        transcript = json.loads((SOURCE / "transcript.json").read_text())
        history = transcript["messages"]
        result = LoopResult(**{field.name: source_result[field.name]
                               for field in fields(LoopResult) if field.name in source_result})
        session = {
            "controller": controller, "config": cfg, "verifier_sessions": {},
            "runtime_state": {"active_history": history, "active_cfg": cfg},
            "candidate_checkpoint_scope": "guest_local",
            "candidate_host_state": env.user_simulator,
        }
        if FROZEN_NATIVE_ANALYSIS:
            frozen_path = Path(FROZEN_NATIVE_ANALYSIS).resolve()
            analysis = json.loads(frozen_path.read_text())
            if not isinstance(analysis.get("hypothesis_queue"), list):
                raise ValueError("Frozen native MAM analysis has no candidate queue")
            if CANDIDATE_IDS:
                by_id = {candidate["id"]: candidate
                         for candidate in analysis["hypothesis_queue"]}
                if len(set(CANDIDATE_IDS)) != len(CANDIDATE_IDS):
                    raise ValueError("Candidate selection contains duplicate IDs")
                missing = [candidate_id for candidate_id in CANDIDATE_IDS
                           if candidate_id not in by_id]
                if missing:
                    raise ValueError(f"Frozen native MAM analysis misses {missing}")
                analysis["hypothesis_queue"] = [by_id[candidate_id]
                                                for candidate_id in CANDIDATE_IDS]
            session["candidate_batch_analysis"] = analysis
            if not FROZEN_CONTINUE_AFTER_BATCH:
                session["candidate_batch_max_batches"] = 1
        budget = AgentBudget(time.time() + cfg.wall_clock_secs)
        sink = ArtifactSink(str(OUTPUT))

        def evaluate():
            return evaluate_with_model_guard(env.evaluate)

        historical_guest_dir = "/home/user/Desktop/liver_planning_task/work/historical_actor_observations"
        historical_guest_zip = historical_guest_dir + ".zip"
        historical_staged = False

        def prepare_actor():
            nonlocal historical_staged
            quarantine_actor_visible_evaluators(vm)
            if not historical_staged:
                remote_parent = str(Path(historical_guest_dir).parent)
                response = vm.run_command(
                    f"mkdir -p {shlex.quote(remote_parent)}", timeout=30)
                if "[channel error:" in response:
                    raise RuntimeError("Cannot prepare original Actor observation handoff")
                ok, reason = vm.push_file(
                    str(historical_zip), historical_guest_zip, timeout=120)
                if not ok:
                    raise RuntimeError(f"Cannot stage original Actor observations: {reason}")
                response = vm.run_command(
                    "python3 -m zipfile -e " + shlex.quote(historical_guest_zip)
                    + " " + shlex.quote(historical_guest_dir)
                    + " && test -f " + shlex.quote(historical_guest_dir + "/manifest.json")
                    + " && printf HISTORICAL_HANDOFF_OK",
                    timeout=120)
                if "[channel error:" in response or "HISTORICAL_HANDOFF_OK" not in response:
                    raise RuntimeError("Original Actor observations failed guest verification")
                session["historical_actor_observations"] = historical_guest_dir
                historical_staged = True

        def observe_candidate_target(candidate):
            """Hash only the selected mask, using a host-side copy of the submission."""
            from evaluation_examples.task_class.task_106 import (
                REMOTE_REQUIRED_OUTPUT, REMOTE_REPORT, _fetch_output_file, read_nifti)
            target = str(candidate.get("target_field", ""))
            match = re.search(
                r"\bcorrected_planning_segmentation\.nii\.gz\s*:?\s*label\s+([1-4])\b",
                target, re.IGNORECASE)
            if match is not None:
                path = _fetch_output_file(env, REMOTE_REQUIRED_OUTPUT,
                                          "t106_candidate_target_observer.nii.gz")
                if path is None:
                    raise RuntimeError("Saved segmentation is missing during candidate observation")
                data, _ = read_nifti(Path(path))
                return hashlib.sha256((data == int(match.group(1))).tobytes()).hexdigest()
            if re.search(r"(?:\.docx\b|\bDOCX\b)", target, re.IGNORECASE):
                path = _fetch_output_file(env, REMOTE_REPORT,
                                          "t106_candidate_report_observer.docx")
                if path is None:
                    raise RuntimeError("Saved report is missing during candidate observation")
                return sha256(Path(path))
            raise ValueError("Candidate does not select a known output label or report")

        session["candidate_artifact_observer"] = observe_candidate_target
        session["existing_artifact_trial_max_iters"] = int(
            os.environ.get("RSIAGENT_CANDIDATE_MAX_ITERS", "35"))
        session["existing_artifact_retry_max_iters"] = int(
            os.environ.get("RSIAGENT_CANDIDATE_RETRY_MAX_ITERS", "15"))
        session["candidate_noop_retry"] = True

        result, history, mam_summary, final_report, post_score = run_post_score_repairs(
            instruction, vm, cfg, sink, result, history, report, session, budget,
            evaluate=evaluate,
            ask_user=(env.user_simulator.respond if env.user_simulator is not None else None),
            prepare_actor=prepare_actor)
        last_iter, actor_turns = flatten_actor_turns(source_result["iters"])
        score = score_of(final_report)
        write_json(OUTPUT / "grading.json", {"status": "complete", "score": score,
                                              "restored_baseline_score": baseline})
        write_json(OUTPUT / "result.json", {
            "task": "task_106", "seed": source_result["seed"], "tag": TAG,
            "score": score, "status": result.status, "iters": last_iter,
            "this_run_stop_score": THIS_RUN_STOP_SCORE,
            "actor_iters": result.iters, "original_actor_iters": source_result["iters"],
            "post_score_repair": post_score, "mam": mam_summary,
            "actual_actor_continuation": actor_turns > 0,
            "actor_continuation_turns": actor_turns,
            "restored_old_vm_snapshot": False,
        })
        print("=== RESULT " + json.dumps({"score": score, "result": str(OUTPUT / "result.json"),
                                           "actor_continuation_turns": actor_turns,
                                           "post_score_repair": post_score}, ensure_ascii=False),
              flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
