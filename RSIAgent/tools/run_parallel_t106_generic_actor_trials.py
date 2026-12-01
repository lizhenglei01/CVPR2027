#!/usr/bin/env python3
"""Run four independent Actor trials with the shared unresolved-candidate prompt."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from run_offline_t106_anatomy_candidates import (  # noqa: E402
    REPORT,
    SEG,
    VISIBLE,
    WORKSPACES as _OLD_WORKSPACES,
    actor_prompt,
    load_scorer,
    official_score,
    run_actor,
    stage_workspace,
    write_json,
)

TAG = "t106_parallel_generic_actor_trials_20261020"
RUN = ROOT / "runtime_runs" / TAG
WORKSPACES = DATA / TAG / "actor_workspaces"
SOURCE = (DATA / "OSWorld-V1/runtime_runs/"
          "t106_relay_3each_20261013_104955/task_106_repeat2/cache/106")
ATTRIBUTIONS = [
    ("lesion_selection", ROOT / "results/task_106/seed1_t106_native_inspection_route_20261019/"
     "candidate_batches/batch_001/analysis.json", "C_TARGET_SELECTION"),
    ("portal_file_trial", ROOT / "results/task_106/seed1_t106_native_inspection_route_20261019/"
     "candidate_batches/batch_001/analysis.json", "C_PORTAL_BOUNDARY"),
    ("outflow_file_trial", ROOT / "results/task_106/seed1_t106_native_inspection_route_20261019/"
     "candidate_batches/batch_001/analysis.json", "C_OUTFLOW_BOUNDARY"),
    ("portal_native_vm_replay", ROOT / "results/task_106/seed1_t106_native_inspection_fixed_20261019/"
     "candidate_batches/batch_001/analysis.json", "C_PORTAL_BOUNDARY"),
]


def target_label(candidate: dict) -> int:
    match = re.search(r"label ([1-4])\b", str(candidate.get("target_field", "")))
    if not match:
        raise ValueError(f"Candidate does not identify a supported label: {candidate.get('id')}")
    return int(match.group(1))


def fingerprint(scorer, output: Path, label: int) -> str:
    data, _ = scorer.read_nifti(output / SEG)
    return hashlib.sha256((data == label).tobytes()).hexdigest()


def run_one(scorer, case_id: str, analysis_path: Path, candidate_id: str,
            baseline: Path) -> dict:
    analysis = json.loads(analysis_path.read_text())
    candidate = next(row for row in analysis["hypothesis_queue"]
                     if row["id"] == candidate_id)
    trial_dir = RUN / case_id
    workspace = WORKSPACES / case_id
    trial_dir.mkdir(parents=True)
    stage_workspace(workspace, baseline)
    write_json(trial_dir / "candidate.json", candidate)
    write_json(trial_dir / "attribution_source.json", {
        "source": str(analysis_path), "candidate_id": candidate_id})
    label = target_label(candidate)
    before = fingerprint(scorer, workspace / "outputs", label)
    actor = run_actor(workspace, actor_prompt(scorer, candidate), trial_dir)
    output = workspace / "outputs"
    after = fingerprint(scorer, output, label)
    changed = before != after
    score = official_score(scorer, output)
    for name in (SEG, REPORT):
        shutil.copy2(output / name, trial_dir / name)
    write_json(trial_dir / "host_score.json", score)
    review_path = workspace / "candidate_review.json"
    row = {
        "case_id": case_id,
        "attribution_candidate_id": candidate_id,
        "actor": actor,
        "selected_label": label,
        "selected_target_changed": changed,
        "score": float(score["score"]),
        "score_improved_over_independent_baseline": float(score["score"]) > .3451,
        "candidate_review_exists": review_path.exists(),
        "candidate_review": (json.loads(review_path.read_text())
                             if review_path.exists() else None),
        "trial_dir": str(trial_dir),
    }
    write_json(trial_dir / "result.json", row)
    return row


def main() -> None:
    if RUN.exists() or WORKSPACES.exists():
        raise FileExistsError(f"Trial output already exists: {RUN}")
    RUN.mkdir(parents=True)
    WORKSPACES.mkdir(parents=True)
    scorer = load_scorer()
    baseline = RUN / "baseline"
    baseline.mkdir()
    for name in ("task_106_" + SEG, "task_106_" + REPORT):
        shutil.copy2(SOURCE / name, baseline / name.removeprefix("task_106_"))
    baseline_report = official_score(scorer, baseline)
    if abs(float(baseline_report["score"]) - .3451) > 1e-12:
        raise RuntimeError(f"Unexpected baseline: {baseline_report['score']}")
    write_json(RUN / "baseline_score.json", baseline_report)
    write_json(RUN / "manifest.json", {
        "mode": "four_independent_parallel_actor_trials",
        "baseline_score": .3451,
        "all_trials_start_from_same_baseline": True,
        "uses_osworld_vm": False,
        "uses_live_mam_trigger": False,
        "uses_shared_generic_actor_prompt": True,
        "host_official_scorer_only": True,
        "hidden_references_staged_for_actor": False,
        "cases": [{"case_id": row[0], "analysis": str(row[1]),
                   "candidate_id": row[2]} for row in ATTRIBUTIONS],
    })
    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(run_one, scorer, *case, baseline): case[0]
                   for case in ATTRIBUTIONS}
        for future in as_completed(futures):
            row = future.result()
            results.append(row)
            write_json(RUN / "progress.json", {"completed": results,
                                                "pending": sorted(set(futures.values())
                                                                  - {r['case_id'] for r in results})})
            print(f"RESULT {row['case_id']} score={row['score']:.4f} "
                  f"changed={row['selected_target_changed']} "
                  f"review={row['candidate_review_exists']}", flush=True)
    results.sort(key=lambda row: row["case_id"])
    write_json(RUN / "result.json", {
        "status": "complete", "baseline_score": .3451,
        "independent_trials": results,
        "best_score": max([.3451] + [row["score"] for row in results]),
    })


if __name__ == "__main__":
    main()
