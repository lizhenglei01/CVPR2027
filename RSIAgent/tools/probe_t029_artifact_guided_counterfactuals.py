#!/usr/bin/env python3
"""Score frozen T029 development hypotheses, one checklist mark at a time."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "OSWorld-V2"))

from desktop_env.evaluators.metrics.general import compare_checklist_files
from mam.counterfactual_learning import append_jsonl, make_trial_sample

TRIAL = ROOT / "runtime_runs/counterfactual_learning_real_log_pilot_20261023/t029_development_probe_20261023"
# The task's original call passes these hard-item indices. This list is copied
# for exact local invocation of the unchanged official metric.
HARD_ITEMS = {1, 2, 5, 6, 8, 19, 21, 25, 29, 43, 45, 46, 47, 48, 49, 50, 51, 56, 57}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    plan_path = TRIAL / "development_artifact_guided_plan.json"
    plan = json.loads(plan_path.read_text())
    source = Path(plan["source_artifact"])
    if sha(source) != plan["source_sha256"]:
        raise RuntimeError("Frozen checklist changed")
    evaluator = ROOT.parent / "OSWorld-V2/evaluation_examples/task_class/task_029.py"
    if sha(evaluator) != plan["evaluator_sha256"]:
        raise RuntimeError("Official task wrapper changed")
    result_path = TRIAL / "development_artifact_guided_results.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    reference = source.parent / "gt_QA_CHECKLIST.md"
    baseline = compare_checklist_files(str(source), str(reference), hard_items=HARD_ITEMS)
    if abs(baseline - plan["baseline_score_replayed"]) > 1e-9:
        raise RuntimeError(f"Baseline mismatch: {baseline}")
    frozen = {row["id"]: row for row in plan["frozen_causal_data"]}
    results, samples = [], []
    for candidate in plan["candidates"]:
        before, after = candidate["original_mark"], candidate["proposed_mark"]
        original_line = f"- [{before}] {candidate['target_field']}"
        revised_line = f"- [{after}] {candidate['target_field']}"
        contents = source.read_text()
        if contents.count(original_line) != 1:
            raise RuntimeError(f"Candidate's original line is not unique: {candidate['id']}")
        output = TRIAL / f"{candidate['id']}_checklist.md"
        output.write_text(contents.replace(original_line, revised_line, 1))
        score = compare_checklist_files(str(output), str(reference), hard_items=HARD_ITEMS)
        sample = make_trial_sample(
            task_id="T029", run_id="t029_artifact_guided_four_marks_20261023",
            candidate=candidate,
            trial={"trial_id": candidate["id"], "candidate_id": candidate["id"],
                   "candidate_count": 1, "validation_performed": True,
                   "intervention_applied": True,
                   "score_before": baseline, "score_after_trial": score},
            checkpoint_id=plan["source_sha256"],
            evaluator_id=plan["evaluator_id"], evaluator_kind="official_task_evaluator",
            execution_mode="host_direct_edit")
        if (sample["causal_contrast"] != frozen[candidate["id"]]["contrast"]
                or sample["causal_model_features"] != frozen[candidate["id"]]["features"]):
            raise RuntimeError("Pre-trial causal data changed")
        sample["candidate_provenance"] = {
            "origin": plan["origin"], "not_blind_attribution": True,
            "task_previously_used_in_development": True,
            "hidden_reference_used_only_by_evaluator": True,
        }
        samples.append(sample)
        results.append({"candidate_id": candidate["id"], "before": baseline,
                        "after": score, "delta": score - baseline,
                        "artifact": str(output.resolve()), "artifact_sha256": sha(output)})
    result_path.write_text(json.dumps({"plan_sha256": sha(plan_path),
                                       "results": results}, indent=2) + "\n")
    append_jsonl(TRIAL / "development_artifact_guided_samples.jsonl", samples)
    print(json.dumps({"baseline": baseline, "results": results}, ensure_ascii=False))


if __name__ == "__main__":
    main()
