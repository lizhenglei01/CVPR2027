#!/usr/bin/env python3
"""Assemble auditable, task-split counterfactual outcome samples.

Historical task scores are not candidate trials. This script only accepts
separately scored, applied interventions with complete frozen causal features.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re


def task_number(value: str) -> int:
    match = re.fullmatch(r"(?:T|task_)(\d{3})", value)
    if not match:
        raise ValueError(f"Unsupported task ID: {value!r}")
    return int(match.group(1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--primary-output", type=Path,
                        help="Optional outcome dataset excluding guided and synthetic candidates")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text())
    partitions = {task_number(r["task_id"]): r["partition"]
                  for r in inventory["rows"]}
    accepted, excluded = [], []
    seen = set()
    for source in args.source:
        for line_number, line in enumerate(source.read_text().splitlines(), 1):
            if not line.strip():
                continue
            sample = json.loads(line)
            identity = sample.get("sample_id")
            if identity in seen:
                excluded.append({"source": str(source), "line": line_number,
                                 "reason": "duplicate_sample_id"})
                continue
            seen.add(identity)
            try:
                number = task_number(sample["task_id"])
            except (KeyError, ValueError) as error:
                excluded.append({"source": str(source), "line": line_number,
                                 "reason": str(error)})
                continue
            outcome = sample.get("outcome", {})
            contrast = sample.get("causal_contrast", {})
            if not (sample.get("eligible_for_outcome_model") is True
                    and outcome.get("evaluator_kind") == "official_task_evaluator"
                    and outcome.get("applied") is True
                    and outcome.get("intervention_applied") is True
                    and outcome.get("label") in {"improved", "not_improved"}
                    and contrast.get("complete") is True
                    and sample.get("causal_model_feature_schema")
                    == "counterfactual_outcome_causal_features_v3"
                    and isinstance(sample.get("causal_model_features"), dict)):
                excluded.append({"source": str(source), "line": line_number,
                                 "reason": "unscored_unapplied_or_incomplete_v3"})
                continue
            row = dict(sample)
            row["task_id"] = f"task_{number:03d}"
            row["source_sample_path"] = str(source.resolve())
            row["cohort_partition"] = partitions[number]
            provenance = row.get("candidate_provenance") or {}
            origin = provenance.get("origin", "origin_not_recorded")
            row["candidate_origin"] = origin
            # An absent provenance tag is unknown, not evidence of blind discovery.
            row["primary_training_eligible"] = origin == "blind_attribution"
            accepted.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True)
                                   + "\n" for row in accepted))
    if args.primary_output:
        args.primary_output.parent.mkdir(parents=True, exist_ok=True)
        args.primary_output.write_text("".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in accepted if row["primary_training_eligible"]))
    by_partition: dict[str, list[dict]] = defaultdict(list)
    for row in accepted:
        by_partition[row["cohort_partition"]].append(row)
    report = {
        "accepted_samples": len(accepted),
        "accepted_task_count": len({r["task_id"] for r in accepted}),
        "partition_counts": {key: len(value) for key, value in by_partition.items()},
        "task_counts": dict(Counter(r["task_id"] for r in accepted)),
        "label_counts": dict(Counter(r["outcome"]["label"] for r in accepted)),
        "candidate_origin_counts": dict(Counter(r["candidate_origin"] for r in accepted)),
        "primary_training_samples": sum(r["primary_training_eligible"] for r in accepted),
        "excluded_count": len(excluded),
        "excluded": excluded,
        "ready_for_held_out_test": bool(
            any(r["cohort_partition"] == "held_out_reserved" for r in accepted)
            and len({r["task_id"] for r in accepted
                     if r["cohort_partition"] != "held_out_reserved"}) >= 5),
        "training_policy": "Only development samples train; held-out task IDs never train.",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("accepted_samples", "accepted_task_count",
                                               "partition_counts", "label_counts",
                                               "excluded_count", "ready_for_held_out_test")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
