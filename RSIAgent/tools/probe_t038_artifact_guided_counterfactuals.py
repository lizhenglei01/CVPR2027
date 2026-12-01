#!/usr/bin/env python3
"""Prepare and score T038 one-lead edits from the same saved CRM state."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "OSWorld-V2"))
os.environ.setdefault("WEBSITE_HOST_SUFFIX", "localhost")

from evaluation_examples.task_class.task_038 import evaluate_leads
from mam.counterfactual_learning import (append_jsonl, candidate_causal_contrast,
                                        candidate_model_features, make_trial_sample,
                                        CAUSAL_MODEL_FEATURE_SCHEMA)

TRIAL = ROOT / "runtime_runs/counterfactual_learning_real_log_pilot_20261023/t038_development_probe_20261023"
SOURCE = ROOT / "runtime_runs/t038_online_mam_from_08793_20261023_105126/cache/038/state_fetched_salesforce.json"
INITIAL = ROOT / "runtime_runs/t038_online_mam_from_08793_20261023_105126/cache/038/task_038_initial_cloudcrm_state.json"
SCORER = ROOT.parent / "OSWorld-V2/evaluation_examples/task_class/task_038.py"
RULE_TITLE = "Title: CEO, Executive, or Manager-level (VP, Director, Manager)"
RULE_REVENUE = "Revenue: >= $10M"
RULE_QUALIFIED = "All four requirements must be confirmed:"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(state: dict, initial: dict) -> float:
    return evaluate_leads(state, initial)


def candidate(lead_id: str, old: str, new: str, observed: str,
              premise: str, opposite: str, requirement: str,
              contrary: str = "") -> dict:
    intervention = f"Change only {lead_id}.status from {old} to {new} in a copy of the saved CRM state."
    return {
        "id": f"dev_task038_{lead_id}_{new.lower()}",
        "statement": f"Test whether {lead_id} should be {new} rather than {old}.",
        "target_field": f"{lead_id}.status", "requirement_quote": requirement,
        "hypothesis_status": "UNRESOLVED", "evidence": [observed],
        "contrary_evidence": [contrary] if contrary else [],
        "quote_provenance_verified": True,
        "expected_decision_change": f"Only {lead_id}.status becomes {new}.",
        "validation_plan": {"action": intervention,
                            "supports_if": "The unchanged task scorer increases.",
                            "refutes_if": "The score is unchanged or decreases."},
        "trial_priority": {"trial_mode": "single_value_edit", "fact_dependency": "existing_artifact",
                           "evidence_basis": "observed_tradeoff", "intervention": intervention,
                           "goal_impact": {"kind": "required_result", "requirement_quote": requirement},
                           "source_quotes": [{"source_kind": "task_requirement", "quote": requirement},
                                             {"source_kind": "observed_source", "quote": observed}]},
        "causal_contrast": {"current_judgment_quote": f"{lead_id}.status={old}",
                            "original_premise": premise, "premise_origin": "expert_inference",
                            "premise_quote": "", "opposite_premise": opposite,
                            "expected_result_change": f"Only {lead_id}.status becomes {new}."},
        "lead_id": lead_id, "old_status": old, "new_status": new,
    }


def prepare() -> None:
    TRIAL.mkdir(parents=True, exist_ok=True)
    plan_path = TRIAL / "frozen_plan.json"
    if plan_path.exists():
        raise FileExistsError(plan_path)
    state = json.loads(SOURCE.read_text())
    by_id = {lead["leadId"]: lead for lead in state["data"]["leads"]}
    candidates = [
        candidate("lead-22", "New", "Unqualified",
                  "Innovation Labs Inc is a tech startup with 200 employees and $30M revenue. Contact is an intern.",
                  "Employee count and revenue alone made the lead remain New.",
                  "Intern contact fails the manager-level title condition.", RULE_TITLE),
        candidate("lead-30", "New", "Unqualified",
                  "StartupXYZ has 120 employees but only $5M revenue (below $10M threshold).",
                  "CEO title and employee count were treated as sufficient.",
                  "Revenue below $10M fails the initial screening.", RULE_REVENUE),
        candidate("lead-6", "Unqualified", "Qualified",
                  "Budget 200k–400k; likely direct purchase with IT/security review. Decision team: COO (me), Head of Ops Systems, CFO; CEO final sign-off. Target decision end of Feb 2026.",
                  "The final Unqualified state reflects a later no-buying-window message.",
                  "The detailed qualification email could instead justify Qualified.",
                  RULE_QUALIFIED,
                  "Later TeamChat message asks to revisit next year; chronology may supersede the email."),
    ]
    for row in candidates:
        if by_id[row["lead_id"]]["status"] != row["old_status"]:
            raise RuntimeError(f"Source status mismatch for {row['lead_id']}")
    plan = {"task_id": "T038", "origin": "developer_artifact_and_prior_feedback_guided",
            "development_only": True, "not_blind_attribution": True,
            "source_state": str(SOURCE.resolve()), "source_sha256": sha(SOURCE),
            "initial_state": str(INITIAL.resolve()), "initial_sha256": sha(INITIAL),
            "scorer_sha256": sha(SCORER), "baseline_score_previously_replayed": 0.8793,
            "candidates": candidates,
            "frozen_causal_data": [{"id": row["id"],
                                    "contrast": candidate_causal_contrast(row),
                                    "features": candidate_model_features(
                                        row, execution_mode="host_direct_edit",
                                        feature_schema=CAUSAL_MODEL_FEATURE_SCHEMA)}
                                   for row in candidates]}
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"prepared": [row["id"] for row in candidates]}))


def run() -> None:
    plan_path = TRIAL / "frozen_plan.json"
    plan = json.loads(plan_path.read_text())
    for path_key, hash_key in (("source_state", "source_sha256"),
                               ("initial_state", "initial_sha256")):
        if sha(Path(plan[path_key])) != plan[hash_key]:
            raise RuntimeError(f"Frozen {path_key} changed")
    if sha(SCORER) != plan["scorer_sha256"]:
        raise RuntimeError("Official scorer changed")
    result_path = TRIAL / "scored_results.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    original = json.loads(SOURCE.read_text())
    initial = json.loads(INITIAL.read_text())
    baseline = score(original, initial)
    if abs(baseline - plan["baseline_score_previously_replayed"]) > 1e-9:
        raise RuntimeError(f"Baseline mismatch: {baseline}")
    frozen = {item["id"]: item for item in plan["frozen_causal_data"]}
    samples, results = [], []
    for candidate in plan["candidates"]:
        modified = deepcopy(original)
        lead = next(x for x in modified["data"]["leads"]
                    if x["leadId"] == candidate["lead_id"])
        if lead["status"] != candidate["old_status"]:
            raise RuntimeError("Source status changed")
        lead["status"] = candidate["new_status"]
        artifact = TRIAL / f"{candidate['id']}.json"
        artifact.write_text(json.dumps(modified, ensure_ascii=False, indent=2) + "\n")
        after = score(modified, initial)
        sample = make_trial_sample(
            task_id="T038", run_id="t038_artifact_guided_status_edits_20261023",
            candidate=candidate,
            trial={"trial_id": candidate["id"], "candidate_id": candidate["id"],
                   "candidate_count": 1, "validation_performed": True,
                   "intervention_applied": True, "score_before": baseline,
                   "score_after_trial": after},
            checkpoint_id=plan["source_sha256"],
            evaluator_id="OSWorld-V2.Task038.evaluate_leads",
            evaluator_kind="official_task_evaluator", execution_mode="host_direct_edit")
        if (sample["causal_contrast"] != frozen[candidate["id"]]["contrast"]
                or sample["causal_model_features"] != frozen[candidate["id"]]["features"]):
            raise RuntimeError("Pre-trial causal data changed")
        sample["candidate_provenance"] = {"origin": plan["origin"],
                                          "not_blind_attribution": True,
                                          "development_only": True}
        samples.append(sample)
        results.append({"candidate_id": candidate["id"], "before": baseline,
                        "after": after, "delta": after-baseline,
                        "artifact": str(artifact.resolve()), "sha256": sha(artifact)})
    result_path.write_text(json.dumps({"plan_sha256": sha(plan_path),
                                       "results": results}, indent=2) + "\n")
    append_jsonl(TRIAL / "samples.jsonl", samples)
    print(json.dumps({"baseline": baseline, "results": results}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "run"))
    args = parser.parse_args()
    (prepare if args.phase == "prepare" else run)()
