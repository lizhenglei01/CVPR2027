#!/usr/bin/env python3
"""Convert one saved candidate batch into auditable JSONL learning samples."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mam.counterfactual_learning import append_jsonl, make_trial_sample
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True, type=Path,
                        help="Directory containing queue.json and result.json")
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--checkpoint-id", required=True,
                        help="Stable ID/hash for this candidate's starting state")
    parser.add_argument("--evaluator-id", required=True)
    parser.add_argument("--evaluator-kind", required=True,
                        choices=("official_task_evaluator", "model_based_proxy", "unknown"))
    parser.add_argument("--execution-mode", required=True,
                        choices=("actor", "host_direct_edit", "scripted_intervention"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--improvement-epsilon", type=float, default=0.0)
    args = parser.parse_args()

    queue = json.loads((args.batch_dir / "queue.json").read_text(encoding="utf-8"))
    result = json.loads((args.batch_dir / "result.json").read_text(encoding="utf-8"))
    if not isinstance(queue, list) or not isinstance(result.get("trials"), list):
        parser.error("batch queue/result has an unexpected structure")
    by_id = {row.get("id"): row for row in queue if isinstance(row, dict)}
    samples = []
    for trial in result["trials"]:
        if not isinstance(trial, dict):
            continue
        candidate = by_id.get(trial.get("candidate_id"))
        if candidate is None:
            raise SystemExit(f"No queued candidate for trial {trial.get('trial_id')!r}")
        samples.append(make_trial_sample(
            task_id=args.task_id, run_id=args.run_id,
            candidate=candidate, trial={**trial, "candidate_count": 1},
            checkpoint_id=args.checkpoint_id, evaluator_id=args.evaluator_id,
            evaluator_kind=args.evaluator_kind, execution_mode=args.execution_mode,
            improvement_epsilon=args.improvement_epsilon))
    added = append_jsonl(args.output, samples)
    print(json.dumps({"samples_in_batch": len(samples), "new_samples": added,
                      "dataset": str(args.output),
                      "outcome_model_eligible": sum(s["eligible_for_outcome_model"]
                                                     for s in samples),
                      "attribution_truth_labels_added": 0}, ensure_ascii=False))


if __name__ == "__main__":
    main()
