#!/usr/bin/env python3
"""Train/evaluate the optional River score-improvement ranker."""
import argparse
import json
from pathlib import Path
import pickle
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mam.counterfactual_learning import (
    FEATURE_SCHEMA, CAUSAL_MODEL_FEATURE_SCHEMA, read_jsonl,
    train_river_improvement_model,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--model-output", required=True, type=Path)
    parser.add_argument("--report-output", required=True, type=Path)
    parser.add_argument("--holdout-task", action="append", default=[],
                        help="Hold out a whole task ID; may be repeated")
    parser.add_argument("--min-examples", type=int, default=12)
    parser.add_argument("--min-tasks", type=int, default=5)
    parser.add_argument("--min-per-class", type=int, default=2)
    parser.add_argument("--feature-schema", choices=(FEATURE_SCHEMA, CAUSAL_MODEL_FEATURE_SCHEMA),
                        default=FEATURE_SCHEMA,
                        help="v3 is for shadow experiments; existing ranking remains on v2")
    args = parser.parse_args()

    samples = read_jsonl(args.dataset)
    result = train_river_improvement_model(
        samples, holdout_tasks=args.holdout_task,
        min_examples=args.min_examples, min_tasks=args.min_tasks,
        min_per_class=args.min_per_class, feature_schema=args.feature_schema)
    report = {key: value for key, value in result.items() if key != "model"}
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
    if result["status"] == "trained":
        args.model_output.parent.mkdir(parents=True, exist_ok=True)
        with args.model_output.open("wb") as stream:
            pickle.dump({"feature_schema": result["feature_schema"],
                         "target": result["target"],
                         "trained_task_ids": result["trained_task_ids"],
                         "holdout_task_ids": result["holdout_task_ids"],
                         "model": result["model"]}, stream)
    print(json.dumps({"status": result["status"],
                      "readiness": result["readiness"],
                      "report": str(args.report_output),
                      "model_saved": result["status"] == "trained",
                      "model_path": str(args.model_output) if result["status"] == "trained" else None},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
