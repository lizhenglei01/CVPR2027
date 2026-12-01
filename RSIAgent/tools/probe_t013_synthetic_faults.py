#!/usr/bin/env python3
"""Freeze and score two one-answer faults in an archived correct T013 form."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "OSWorld-V2"))
os.environ.setdefault("WEBSITE_HOST_SUFFIX", "localhost")

from evaluation_examples.task_class import task_013
from mam.counterfactual_learning import (
    CAUSAL_MODEL_FEATURE_SCHEMA, append_jsonl, candidate_causal_contrast,
    candidate_model_features, make_trial_sample,
)

TRIAL = ROOT / "runtime_runs/counterfactual_learning_real_log_pilot_20261023/t013_synthetic_fault_pilot_20261023"
CACHE = ROOT.parent / "OSWorld-V1/runtime_runs/rsi_user_rerun_20261009_165443/task_013/cache/013"
SOURCE = CACHE / "state_fetched.json"
REFERENCE = CACHE / "state_gt.json"
EVALUATOR = ROOT.parent / "OSWorld-V2/evaluation_examples/task_class/task_013.py"
TASK_REQUIREMENT = "Refer to Desktop/prize-items.pdf and fill in the FormCraft prize distribution form."
VALUES = {
    "first_prize_amount": {"correct": "126", "fault": "125"},
    "second_prize_amount": {"correct": "125", "fault": "126"},
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def answers(record: dict) -> dict:
    return record["data"]["form_response"]["answers"]


def change_field(record: dict, field: str, old: str, new: str) -> dict:
    edited = deepcopy(record)
    if answers(edited)[field] != old:
        raise RuntimeError(f"Unexpected {field} value")
    answers(edited)[field] = new
    return edited


def candidate(fault: str, target: str, current: str, proposed: str) -> dict:
    line = f'"{target}": "{current}"'
    intervention = f"On a reversible copy, change only {target} from {current} to {proposed}."
    return {
        "id": f"synthetic_t013_{fault}_try_{target}",
        "statement": f"The saved {target} amount may conflict with the prize distribution materials.",
        "target_field": target,
        "requirement_quote": TASK_REQUIREMENT,
        "hypothesis_status": "UNRESOLVED",
        "evidence": [line],
        "contrary_evidence": [],
        "quote_provenance_verified": True,
        "expected_decision_change": f"Only {target} changes to {proposed}.",
        "validation_plan": {
            "action": intervention,
            "supports_if": "The unchanged official score increases.",
            "refutes_if": "The score does not increase.",
        },
        "trial_priority": {
            "trial_mode": "single_value_edit",
            "fact_dependency": "existing_artifact",
            "evidence_basis": "observed_conflict",
            "intervention": intervention,
            "goal_impact": {"kind": "required_result", "requirement_quote": TASK_REQUIREMENT},
            "source_quotes": [
                {"source_kind": "task_requirement", "quote": TASK_REQUIREMENT},
                {"source_kind": "observed_source", "quote": line},
            ],
        },
        "causal_contrast": {
            "current_judgment_quote": line,
            "original_premise": f"The amount {current} is appropriate for {target}.",
            "premise_origin": "expert_inference",
            "premise_quote": "",
            "opposite_premise": f"The prize materials instead support {proposed} for {target}.",
            "expected_result_change": f"Only {target} changes to {proposed}.",
        },
        "original_value": current,
        "proposed_value": proposed,
    }


def score(path: Path) -> float:
    """Use Task013.evaluate unchanged, replacing only its file getters."""
    env = SimpleNamespace(
        setup_controller=SimpleNamespace(setup=lambda *_: None),
        enable_proxy=False,
        is_environment_used=False,
    )
    with (
        patch.object(task_013.getters, "get_cloud_file", return_value=str(REFERENCE)),
        patch.object(task_013.getters, "get_state_with_cookie", return_value=str(path)),
        patch.object(task_013, "build_website_url", return_value="http://localhost"),
    ):
        return task_013.Task013().evaluate(env)


def prepare() -> None:
    TRIAL.mkdir(parents=True, exist_ok=True)
    plan_path = TRIAL / "frozen_plan.json"
    if plan_path.exists():
        raise FileExistsError(plan_path)
    correct = json.loads(SOURCE.read_text())
    faults = []
    for fault, spec in VALUES.items():
        if answers(correct)[fault] != spec["correct"]:
            raise RuntimeError(f"Correct source changed at {fault}")
        fault_path = TRIAL / f"fault_{fault}.json"
        write_json(fault_path, change_field(correct, fault, spec["correct"], spec["fault"]))
        faulted = json.loads(fault_path.read_text())
        candidates = []
        for target, target_spec in VALUES.items():
            current = answers(faulted)[target]
            proposed = target_spec["correct"] if target == fault else target_spec["fault"]
            candidates.append(candidate(fault, target, current, proposed))
        faults.append({
            "name": fault,
            "path": str(fault_path.resolve()),
            "sha256": sha(fault_path),
            "injected_field": fault,
            "candidates": candidates,
            "frozen_causal_data": [{
                "id": row["id"],
                "contrast": candidate_causal_contrast(row),
                "features": candidate_model_features(
                    row, execution_mode="host_direct_edit",
                    feature_schema=CAUSAL_MODEL_FEATURE_SCHEMA),
            } for row in candidates],
        })
    write_json(plan_path, {
        "task_id": "T013",
        "origin": "known_synthetic_single_field_fault",
        "development_only": True,
        "not_natural_agent_failure": True,
        "source_correct": str(SOURCE.resolve()),
        "source_correct_sha256": sha(SOURCE),
        "evaluator_sha256": sha(EVALUATOR),
        "faults": faults,
    })
    print(json.dumps({"prepared": list(VALUES), "plan": str(plan_path)}))


def run() -> None:
    plan_path = TRIAL / "frozen_plan.json"
    plan = json.loads(plan_path.read_text())
    if sha(SOURCE) != plan["source_correct_sha256"] or sha(EVALUATOR) != plan["evaluator_sha256"]:
        raise RuntimeError("Source or evaluator changed")
    result_path = TRIAL / "scored_results.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    correct_score = score(SOURCE)
    if abs(correct_score - 1.0) > 1e-9:
        raise RuntimeError(f"Correct source does not score 1.0: {correct_score}")
    samples, results = [], []
    for fault in plan["faults"]:
        path = Path(fault["path"])
        if sha(path) != fault["sha256"]:
            raise RuntimeError("Injected artifact changed")
        baseline = score(path)
        frozen = {row["id"]: row for row in fault["frozen_causal_data"]}
        record = json.loads(path.read_text())
        for row in fault["candidates"]:
            output = TRIAL / f"{row['id']}.json"
            write_json(output, change_field(
                record, row["target_field"], row["original_value"], row["proposed_value"]))
            after = score(output)
            sample = make_trial_sample(
                task_id="T013",
                run_id="t013_synthetic_two_faults_20261023",
                candidate=row,
                trial={
                    "trial_id": row["id"],
                    "candidate_id": row["id"],
                    "candidate_count": 1,
                    "validation_performed": True,
                    "intervention_applied": True,
                    "score_before": baseline,
                    "score_after_trial": after,
                },
                checkpoint_id=fault["sha256"],
                evaluator_id="OSWorld-V2.Task013.evaluate",
                evaluator_kind="official_task_evaluator",
                execution_mode="host_direct_edit",
                attribution_assessment={
                    "label": "SUPPORTED" if row["target_field"] == fault["injected_field"] else "NOT_APPLICABLE",
                    "source": "known_synthetic_injection_record",
                    "note": "Known injected answer, not a natural Agent root-cause label.",
                },
            )
            if (sample["causal_contrast"] != frozen[row["id"]]["contrast"]
                    or sample["causal_model_features"] != frozen[row["id"]]["features"]):
                raise RuntimeError("Pre-trial causal data changed")
            sample["candidate_provenance"] = {
                "origin": plan["origin"],
                "not_natural_agent_failure": True,
                "development_only": True,
                "hidden_reference_used_only_by_evaluator": True,
            }
            samples.append(sample)
            results.append({
                "fault": fault["name"],
                "candidate": row["id"],
                "before": baseline,
                "after": after,
                "delta": after - baseline,
                "artifact_sha256": sha(output),
            })
    write_json(result_path, {
        "plan_sha256": sha(plan_path),
        "correct_source_score": correct_score,
        "results": results,
    })
    append_jsonl(TRIAL / "samples.jsonl", samples)
    print(json.dumps({"correct_source_score": correct_score, "results": results}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "run"))
    args = parser.parse_args()
    (prepare if args.phase == "prepare" else run)()
