#!/usr/bin/env python3
"""Test three frozen MAM leads with isolated file-based Actor trials.

This is an offline task-artifact experiment: no OSWorld VM, live MAM trigger,
or task user simulator. The model still uses the configured Codex service.
The official T106 scorer runs on the host only after each Actor process exits.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent
OSWORLD = DATA / "OSWorld-V2"
sys.path[:0] = [str(ROOT), str(OSWORLD)]

from mam.post_score_batch import existing_artifact_trial_prompt

TAG = "t106_three_anatomy_offline_generic_20261019"
RUN = ROOT / "runtime_runs" / TAG
WORKSPACES = DATA / TAG / "actor_workspaces"
SOURCE = (DATA / "OSWorld-V1/runtime_runs/"
          "t106_relay_3each_20261013_104955/task_106_repeat2/cache/106")
VISIBLE = DATA / "osworld_v2_assets/task_106/visible"
FROZEN_ANALYSIS = (ROOT / "results/task_106/"
                   "seed1_t106_native_inspection_route_20261019/"
                   "candidate_batches/batch_001/analysis.json")
TASK_MODULE = OSWORLD / "evaluation_examples/task_class/task_106.py"
IDS = ("C_TARGET_SELECTION", "C_OUTFLOW_BOUNDARY", "C_PORTAL_BOUNDARY")
SEG = "corrected_planning_segmentation.nii.gz"
REPORT = "preoperative_imaging_measurement_report.docx"
MAX_ACTOR_SECONDS = int(os.environ.get("RSIAGENT_OFFLINE_ACTOR_SECONDS", "1800"))


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_scorer():
    spec = importlib.util.spec_from_file_location("t106_offline_host_scorer", TASK_MODULE)
    if spec is None or spec.loader is None:
        raise RuntimeError("T106 scorer cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def official_score(scorer, output: Path):
    references = {key: str(SOURCE / name) for key, name in {
        "gt_labelmap": "task_106_gt_labelmap.nii.gz",
        "gt_stats": "task_106_gt_stats.json",
        "excluded_candidate_regions": "task_106_excluded_candidate_regions.npz",
    }.items()}
    return scorer.score_submission(output / SEG, output / REPORT, references)


def selected_label(candidate: dict) -> int:
    match = re.match(r"^corrected_planning_segmentation\.nii\.gz: label ([1-4])\b",
                     str(candidate.get("target_field", "")))
    if match is None:
        raise ValueError("The selected candidate must target a NIfTI label")
    return int(match.group(1))


def selected_fingerprint(scorer, output: Path, label: int) -> str:
    data, _ = scorer.read_nifti(output / SEG)
    return hashlib.sha256((data == label).tobytes()).hexdigest()


def stage_workspace(workspace: Path, retained: Path) -> None:
    input_dir, output_dir = workspace / "input", workspace / "outputs"
    input_dir.mkdir(parents=True)
    output_dir.mkdir()
    # Preserve the complete public task input set, including initial artifacts.
    # A handpicked subset can remove the evidence needed to map an attribution.
    for source in sorted(VISIBLE.iterdir()):
        if source.is_file():
            shutil.copy2(source, input_dir / source.name)
    for name in (SEG, REPORT):
        shutil.copy2(retained / name, output_dir / name)


def actor_prompt(scorer, candidate: dict) -> str:
    return "\n\n".join((
        "You are the Actor in an isolated offline candidate trial. The task files "
        "are in input/ and the current submission is in outputs/. Complete the "
        "original task as specified by its supplied documents.\n"
        "Original task instruction: " + scorer.DEFAULT_INSTRUCTION,
        existing_artifact_trial_prompt(candidate),
        "Work only inside this workspace. Do not inspect parent or sibling "
        "directories, earlier experiments, hidden references, grader code, "
        "or evaluator reports. Do not call a scorer. The only final deliverables "
        "are outputs/" + SEG + " and outputs/" + REPORT + ". "
        "You may make review images and scripts here. Inspect the input CT "
        "and protocol and independently locate a source-grounded alternative. "
        "Map each attribution observation to a source location when possible; "
        "if it is not possible, state why rather than treating a nearby region "
        "as the same candidate. Inspect the relevant span and surrounding context. "
        "An uncertain but concrete alternative may be tried because the host "
        "will rollback any non-improving trial. Record candidate_id, "
        "mapping_status, evidence_mapping, locations_inspected, decision, "
        "edit_summary, evidence_limit, and verification in candidate_review.json. "
        "Finish after reopening both deliverables. Do not claim a score."
    ))


def run_actor(workspace: Path, prompt: str, trial_dir: Path) -> dict:
    (workspace / "prompt.txt").write_text(prompt)
    command = ["codex", "exec", "-C", str(workspace), "--sandbox", "workspace-write",
               "--skip-git-repo-check", "--ephemeral", "-m", "gpt-6-sol",
               "-c", 'model_reasoning_effort="high"', "--json",
               "-o", str(trial_dir / "actor_last_message.txt"), "-"]
    env = os.environ.copy()
    env.pop("CODEX_API_KEY", None)
    began = time.time()
    try:
        with (trial_dir / "actor_events.jsonl").open("w") as stdout, \
                (trial_dir / "actor_stderr.log").open("w") as stderr:
            completed = subprocess.run(command, cwd=workspace, input=prompt,
                                       text=True, stdout=stdout, stderr=stderr,
                                       env=env, timeout=MAX_ACTOR_SECONDS)
        status = "complete" if completed.returncode == 0 else "failed"
        exit_code = completed.returncode
    except subprocess.TimeoutExpired:
        status, exit_code = "timeout", None
    return {"status": status, "exit_code": exit_code,
            "wall_seconds": round(time.time() - began, 1)}


def main() -> None:
    if RUN.exists() or WORKSPACES.exists():
        raise FileExistsError("Offline experiment directory already exists")
    RUN.mkdir(parents=True)
    WORKSPACES.mkdir(parents=True)
    scorer = load_scorer()
    queue = json.loads(FROZEN_ANALYSIS.read_text())["hypothesis_queue"]
    by_id = {row["id"]: row for row in queue}
    if any(candidate_id not in by_id for candidate_id in IDS):
        raise ValueError("Frozen native attribution lacks a selected candidate")
    source_output = RUN / "retained_outputs"
    source_output.mkdir()
    for source_name, name in (("task_106_" + SEG, SEG),
                              ("task_106_" + REPORT, REPORT)):
        shutil.copy2(SOURCE / source_name, source_output / name)
    initial_report = official_score(scorer, source_output)
    initial = float(initial_report["score"])
    if abs(initial - .3451) > 1e-12:
        raise RuntimeError(f"Archived local baseline differs: {initial}")
    write_json(RUN / "baseline_score.json", initial_report)
    write_json(RUN / "manifest.json", {
        "mode": "isolated_file_based_offline_actor_trial",
        "uses_osworld_vm": False, "uses_live_mam_trigger": False,
        "frozen_native_attribution": str(FROZEN_ANALYSIS),
        "candidate_ids": list(IDS), "baseline_score": initial,
        "source_deliverables": str(SOURCE), "visible_inputs": str(VISIBLE),
        "hidden_references_staged_for_actor": False,
        "item_scores_supplied_to_actor": False,
        "model_service_may_use_network": True,
    })
    retained = initial
    rows = []
    for index, candidate_id in enumerate(IDS, 1):
        candidate = by_id[candidate_id]
        label = selected_label(candidate)
        trial_dir = RUN / f"trial_{index:02d}_{candidate_id}"
        trial_dir.mkdir()
        workspace = WORKSPACES / f"trial_{index:02d}_{candidate_id}"
        stage_workspace(workspace, source_output)
        before = selected_fingerprint(scorer, workspace / "outputs", label)
        write_json(trial_dir / "candidate.json", candidate)
        prompt = actor_prompt(scorer, candidate)
        print(f"ACTOR_START {index} {candidate_id} score={retained:.4f}", flush=True)
        actor = run_actor(workspace, prompt, trial_dir)
        output = workspace / "outputs"
        after = selected_fingerprint(scorer, output, label)
        changed = after != before
        scored = official_score(scorer, output)
        observed = float(scored["score"])
        keep = actor["status"] == "complete" and changed and observed > retained
        trial_copy = trial_dir / "submitted_outputs"
        trial_copy.mkdir()
        for name in (SEG, REPORT):
            shutil.copy2(output / name, trial_copy / name)
        write_json(trial_dir / "host_score.json", scored)
        row = {"candidate_id": candidate_id, "actor": actor, "label": label,
               "selected_target_changed": changed,
               "selected_target_before": before, "selected_target_after": after,
               "score_before": retained, "score_after_trial": observed,
               "retained": keep, "score_after_decision": observed if keep else retained,
               "workspace": str(workspace), "trial_dir": str(trial_dir)}
        rows.append(row)
        if keep:
            for name in (SEG, REPORT):
                shutil.copy2(output / name, source_output / name)
            retained = observed
        write_json(RUN / "progress.json", {"baseline_score": initial,
                                           "retained_score": retained, "trials": rows})
        print(f"ACTOR_RESULT {candidate_id} observed={observed:.4f} "
              f"changed={changed} retained={keep} best={retained:.4f}", flush=True)
    write_json(RUN / "result.json", {"status": "complete", "baseline_score": initial,
                                     "final_score": retained, "trials": rows})


if __name__ == "__main__":
    main()
