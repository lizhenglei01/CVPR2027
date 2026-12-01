#!/usr/bin/env python3
"""Audit and record the three independent T106 Actor trials from one checkpoint.

This is historical data intake, not a new intervention or a River training run.
The two portal trials are the same hypothesis; only the original file trial is
included so a repeated hypothesis does not masquerade as another alternative.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mam.counterfactual_learning import append_jsonl, make_trial_sample  # noqa: E402

RUN = ROOT / "runtime_runs/t106_parallel_generic_actor_trials_20261020"
OUT = ROOT / "runtime_runs/counterfactual_learning_real_log_pilot_20261023"
CASES = ("lesion_selection", "outflow_file_trial", "portal_file_trial")
FILES = ("corrected_planning_segmentation.nii.gz",
         "preoperative_imaging_measurement_report.docx")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    manifest = json.loads((RUN / "manifest.json").read_text())
    baseline_score = json.loads((RUN / "baseline_score.json").read_text())["score"]
    if not manifest.get("all_trials_start_from_same_baseline") or baseline_score != .3451:
        raise ValueError("same-checkpoint baseline was not established")
    baseline_hashes = {name: sha256(RUN / "baseline" / name) for name in FILES}
    checkpoint_id = "sha256:" + hashlib.sha256(json.dumps(
        baseline_hashes, sort_keys=True).encode()).hexdigest()
    rows = []
    for name in CASES:
        directory = RUN / name
        candidate = json.loads((directory / "candidate.json").read_text())
        result = json.loads((directory / "result.json").read_text())
        host_score = json.loads((directory / "host_score.json").read_text())["score"]
        if result["case_id"] != name or result["attribution_candidate_id"] != candidate["id"]:
            raise ValueError(f"candidate/result mismatch: {name}")
        if result["actor"].get("status") != "complete" or result["actor"].get("exit_code") != 0:
            raise ValueError(f"Actor did not complete: {name}")
        if result.get("candidate_review_exists") is not True or result["score"] != host_score:
            raise ValueError(f"review/official score missing or mismatched: {name}")
        if any(not (directory / file).is_file() for file in FILES):
            raise ValueError(f"submitted outputs missing: {name}")
        sample = make_trial_sample(
            task_id="task_106", run_id=RUN.name, candidate=candidate,
            trial={"trial_id": name, "validation_performed": True,
                   "intervention_applied": result.get("selected_target_changed") is True,
                   "score_before": baseline_score, "score_after_trial": host_score,
                   "candidate_count": 1},
            checkpoint_id=checkpoint_id,
            evaluator_id="OSWorld-V1 official evaluator task_106",
            evaluator_kind="official_task_evaluator", execution_mode="actor")
        sample["comparison_group_id"] = f"task_106|{RUN.name}|{checkpoint_id}"
        sample["baseline_artifact_hashes"] = baseline_hashes
        sample["trial_artifact_hashes"] = {
            file: sha256(directory / file) for file in FILES}
        sample["source_result"] = str(directory / "result.json")
        sample["actor_changed_selected_target"] = result.get("selected_target_changed")
        rows.append(sample)
    if len({row["candidate_id"] for row in rows}) != len(CASES):
        raise ValueError("duplicate candidate hypothesis")
    # Another historical execution tested the same portal hypothesis from the
    # same byte-identical checkpoint. Keep its loss visible as execution
    # variance, not as a fourth independent ranking alternative.
    variant = ROOT / "runtime_runs/t106_offline_component_continuation_20261020/portal_file_trial/variant_01"
    variant_result = json.loads((variant / "result.json").read_text())
    retained = variant.parent / "retained_outputs"
    if (any(sha256(retained / file) != baseline_hashes[file] for file in FILES)
            or variant_result["score_before"] != baseline_score
            or variant_result["candidate_review"]["candidate_id"] != "C_PORTAL_BOUNDARY"):
        raise ValueError("portal execution variant does not share the audited hypothesis/checkpoint")
    portal_variance = {
        "candidate_id": "C_PORTAL_BOUNDARY",
        "score_delta": variant_result["score"] - baseline_score,
        "selected_target_changed": variant_result.get("selected_target_changed"),
        "ranking_training_eligible": False,
        "reason": "repeat execution of the same hypothesis, not a distinct candidate",
        "source_result": str(variant / "result.json"),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "t106_same_checkpoint_observations.jsonl"
    added = append_jsonl(path, rows)
    audit = {
        "task_id": "task_106", "comparison_group_id": rows[0]["comparison_group_id"],
        "baseline_score": baseline_score, "baseline_artifact_hashes": baseline_hashes,
        "independent_candidate_count": len(rows),
        "positive": sum(row["outcome"]["label"] == "improved" for row in rows),
        "nonpositive": sum(row["outcome"]["label"] == "not_improved" for row in rows),
        "eligible_positive": sum(row["eligible_for_outcome_model"] and
                                 row["outcome"]["label"] == "improved" for row in rows),
        "eligible_negative": sum(row["eligible_for_outcome_model"] and
                                 row["outcome"]["label"] == "not_improved" for row in rows),
        "no_edit_control_delta": 0.0,
        "uses_osworld_vm": False, "host_official_scorer_only": True,
        "all_three_have_complete_v3_causal_contrast": all(
            row["causal_contrast"]["complete"] for row in rows),
        "same_hypothesis_execution_variance": portal_variance,
        "scope": "historical same-checkpoint data intake; T029 excluded; no new Actor runs",
        "records": [{"candidate_id": row["candidate_id"],
                     "score_delta": row["outcome"]["score_delta"],
                     "outcome": row["outcome"]["label"],
                     "causal_contrast_complete": row["causal_contrast"]["complete"],
                     "eligible_for_outcome_model": row["eligible_for_outcome_model"],
                     "actor_changed_selected_target": row["actor_changed_selected_target"]}
                    for row in rows],
    }
    (OUT / "t106_same_checkpoint_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"added": added, "dataset": str(path), **audit}, ensure_ascii=False))


if __name__ == "__main__":
    main()
