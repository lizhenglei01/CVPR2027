#!/usr/bin/env python3
"""Archive synthetic faults as expert-origin diagnostics and outcome feedback.

Hand-designed counterfactual edits provide outcome labels only. Attribution
diagnostics are emitted solely for an archived blind expert queue, never from
the fault-aware candidate plans. Expert origins are observational diagnostics,
not causal labels for which diagnostic method to select.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mam.counterfactual_learning import CAUSAL_MODEL_FEATURE_SCHEMA, candidate_model_features

PILOT = ROOT / "runtime_runs/counterfactual_learning_real_log_pilot_20261023"
SOURCES = {
    "T013": PILOT / "t013_synthetic_fault_pilot_20261023",
    "T029": PILOT / "t029_synthetic_fault_pilot_20261023",
    "T034": PILOT / "t034_synthetic_fault_pilot_20261023",
}
BLIND_T029_RED = PILOT / "t029_synthetic_fault_pilot_20261023/blind_red_attribution"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                            for row in rows))


def main() -> None:
    checkpoints: list[dict] = []
    outcome_links: list[dict] = []
    for task_id, folder in SOURCES.items():
        plan_path = folder / "frozen_plan.json"
        result_path = folder / "scored_results.json"
        plan = json.loads(plan_path.read_text())
        result = json.loads(result_path.read_text())
        if plan["task_id"] != task_id or result["plan_sha256"] != sha(plan_path):
            raise RuntimeError(f"Frozen plan mismatch: {task_id}")
        if not plan["origin"].startswith("known_synthetic_"):
            raise RuntimeError(f"Unexpected candidate origin: {task_id}")
        by_fault: dict[str, list[dict]] = {}
        for row in result["results"]:
            by_fault.setdefault(row["fault"], []).append(row)
        for fault in plan["faults"]:
            name = fault["name"]
            rows = by_fault.get(name, [])
            if len(rows) != 2 or sha(Path(fault["path"])) != fault["sha256"]:
                raise RuntimeError(f"Incomplete frozen checkpoint: {task_id}/{name}")
            injected = fault.get("injected_item") or fault.get("injected_field")
            if not injected:
                raise RuntimeError(f"Missing injection label: {task_id}/{name}")
            repair_candidate = next((candidate for candidate in fault["candidates"]
                                     if candidate.get("target_field") == injected), None)
            repair_id = repair_candidate["id"] if repair_candidate else None
            repair = next((row for row in rows if row["candidate"] == repair_id), None)
            if repair is None or not (repair["before"] < result["correct_source_score"]
                                      and repair["after"] == result["correct_source_score"]):
                raise RuntimeError(f"Fault has no confirmed restoration: {task_id}/{name}")
            if any(row["before"] != repair["before"] for row in rows):
                raise RuntimeError(f"Different baselines in one checkpoint: {task_id}/{name}")
            checkpoint_id = f"{task_id}:{fault['sha256']}"
            checkpoints.append({
                "task_id": task_id,
                "checkpoint_id": checkpoint_id,
                "fault_kind": "single_mark_flip" if "injected_item" in fault else "single_field_value_change",
                "hidden_injected_location": injected,
                "hidden_label_source": "known_synthetic_injection_record",
                "artifact_path": fault["path"],
                "artifact_sha256": fault["sha256"],
                "fault_score": repair["before"],
                "restored_score": repair["after"],
                "valid_fault_and_restoration": True,
                "blind_candidate_source": "archived_blind_experts" if task_id == "T029" and name == "red" else None,
                "attribution_training_status": (
                    "blind_candidates_available" if task_id == "T029" and name == "red"
                    else "fault_aware_candidates_only_do_not_train_attribution"),
            })
            for row in rows:
                outcome_links.append({
                    "task_id": task_id,
                    "checkpoint_id": checkpoint_id,
                    "candidate_id": row["candidate"],
                    "score_before": row["before"],
                    "score_after": row["after"],
                    "delta": row["delta"],
                    "candidate_origin": plan["origin"],
                    "outcome_training_eligible": True,
                    "attribution_training_eligible": False,
                })

    manifest = json.loads((BLIND_T029_RED / "manifest.json").read_text())
    input_path = Path(manifest["source"])
    queue_path = BLIND_T029_RED / "parallel_experts/queue.json"
    if not (manifest["ground_truth_supplied"] is False
            and manifest["official_evaluator_calls"] == 0
            and sha(input_path) == manifest["source_sha256"]):
        raise RuntimeError("Blind T029 input provenance changed")
    packet = json.loads(input_path.read_text())
    if any(key in packet for key in ("injected_item", "injected_field", "source_correct", "ground_truth")):
        raise RuntimeError("Blind packet contains a prohibited label field")
    queue = json.loads(queue_path.read_text())
    red_checkpoint = next(row for row in checkpoints
                          if row["task_id"] == "T029" and row["hidden_injected_location"] == "Error states display in red")
    features, labels = [], []
    expert_counts: dict[str, dict[str, int | None]] = {}
    for rank, candidate in enumerate(queue, 1):
        sample_id = hashlib.sha256(f"{red_checkpoint['checkpoint_id']}\0{candidate['id']}".encode()).hexdigest()
        target = candidate.get("target_field", "")
        location_match = red_checkpoint["hidden_injected_location"].lower() in target.lower()
        features.append({
            "sample_id": sample_id,
            "task_id": "T029",
            "checkpoint_id": red_checkpoint["checkpoint_id"],
            "candidate_id": candidate["id"],
            "original_blind_rank": rank,
            "feature_schema": CAUSAL_MODEL_FEATURE_SCHEMA,
            "features": candidate_model_features(
                candidate, execution_mode="host_direct_edit",
                feature_schema=CAUSAL_MODEL_FEATURE_SCHEMA),
            "candidate_queue_sha256": sha(queue_path),
            "blind_input_sha256": sha(input_path),
        })
        labels.append({
            "sample_id": sample_id,
            "task_id": "T029",
            "checkpoint_id": red_checkpoint["checkpoint_id"],
            "candidate_id": candidate["id"],
            "injected_location_identified": location_match,
            "label_source": "known_synthetic_injection_record",
            "does_not_label_cognitive_premise": True,
        })
        for origin in candidate.get("origins", []):
            expert = origin.get("expert_id")
            if not isinstance(expert, str) or not expert:
                continue
            counts = expert_counts.setdefault(expert, {
                "candidate_count": 0, "location_hits": 0, "first_location_rank": None})
            counts["candidate_count"] += 1
            if location_match:
                counts["location_hits"] += 1
                if counts["first_location_rank"] is None:
                    counts["first_location_rank"] = rank
    if not any(row["injected_location_identified"] for row in labels):
        raise RuntimeError("Blind queue failed to identify the injected location")
    out = PILOT / "dual_label_synthetic_20261023"
    out.mkdir(exist_ok=True)
    write_jsonl(out / "checkpoint_labels.jsonl", checkpoints)
    write_jsonl(out / "outcome_links.jsonl", outcome_links)
    write_jsonl(out / "blind_candidate_features.jsonl", features)
    write_jsonl(out / "blind_candidate_labels.jsonl", labels)
    expert_feedback = [{
        "task_id": "T029",
        "checkpoint_id": red_checkpoint["checkpoint_id"],
        "blind_input_path": str(input_path),
        "blind_input_sha256": sha(input_path),
        "expert_id": expert_id,
        "candidate_count": counts["candidate_count"],
        "injected_location_hits": counts["location_hits"],
        "first_location_rank": counts["first_location_rank"],
        "feedback_source": "known_synthetic_injection_record_after_blind_expert_run",
        "feedback_role": "observed_expert_origin_audit",
        "diagnostic_method_intervention_tested": False,
        "usable_as_method_effectiveness_label": False,
    } for expert_id, counts in sorted(expert_counts.items())]
    write_jsonl(out / "expert_origin_feedback.jsonl", expert_feedback)
    (out / "report.json").write_text(json.dumps({
        "checkpoint_count": len(checkpoints),
        "outcome_trial_count": len(outcome_links),
        "blind_attribution_candidate_count": len(features),
        "blind_attribution_location_hits": sum(row["injected_location_identified"] for row in labels),
        "blind_attribution_checkpoint_count": 1,
        "expert_origin_feedback_count": len(expert_feedback),
        "controlled_method_comparison_count": 0,
        "trained_guidance_model": False,
        "trained_outcome_model": False,
        "note": "The four experts remain candidate generators. Expert-origin observations are not controlled method-effectiveness labels. Fault-aware edits train outcome ranking only.",
    }, ensure_ascii=False, indent=2) + "\n")
    print((out / "report.json").read_text())


if __name__ == "__main__":
    main()
