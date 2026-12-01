#!/usr/bin/env python3
"""Two frozen, isolated T034 form-text trials using the unchanged evaluator."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "OSWorld-V2"))

from evaluation_examples.task_class.task_034 import compare_json_file_partial_score_task034_weighted
from mam.counterfactual_learning import append_jsonl, make_trial_sample

TRIAL = ROOT / "runtime_runs/counterfactual_learning_real_log_pilot_20261023/t034_development_probe_20261023"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(form: Path, reference: Path) -> float:
    # The reference is read only by the official evaluator. Its fields are not
    # consulted when choosing or constructing a candidate intervention.
    return compare_json_file_partial_score_task034_weighted(str(form), str(reference))


def main() -> None:
    plan_path = TRIAL / "frozen_direct_trial_plan.json"
    plan = json.loads(plan_path.read_text())
    queue_path = TRIAL / "parallel_experts/parallel_experts/queue.json"
    if sha(queue_path) != plan["queue_sha256"]:
        raise RuntimeError("Frozen candidate queue changed")
    original_path = Path(plan["source_form"])
    if sha(original_path) != plan["source_form_sha256"]:
        raise RuntimeError("Frozen form changed")
    grader = ROOT.parent / "OSWorld-V2/evaluation_examples/task_class/task_034.py"
    if sha(grader) != plan["evaluator_sha256"]:
        raise RuntimeError("Official evaluator changed")
    result_path = TRIAL / "direct_trial_results.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    reference = Path(plan["ground_truth_path_for_evaluator_only"])
    baseline = score(original_path, reference)
    if abs(baseline - plan["baseline_score_reproduced_previously"]) > 1e-9:
        raise RuntimeError(f"Baseline mismatch: {baseline}")
    queue = {row["id"]: row for row in json.loads(queue_path.read_text())}
    original = json.loads(original_path.read_text())
    changes = [
        ("justification_claim", "justifications",
         " The HKD 46,000 stated in Guidelines.docx is a typo, as confirmed by the applicant.", ""),
        ("undertaking_in_reasons", "reasons",
         "\n\nAdditional Undertaking: No further undertakings beyond standard compliance requirements.", ""),
    ]
    samples, results = [], []
    for frozen, (label, field, old, new) in zip(plan["candidates"], changes):
        record = deepcopy(original)
        form = record["proposal-forms"][0]
        if form[field].count(old) != 1:
            raise RuntimeError(f"Expected one {label} text span")
        form[field] = form[field].replace(old, new)
        target = TRIAL / f"{label}_form.json"
        target.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        candidate = queue[frozen["id"]]
        after = score(target, reference)
        sample = make_trial_sample(
            task_id="T034", run_id="t034_two_single_text_edits_20261023",
            candidate=candidate,
            trial={"trial_id": f"t034_{label}", "candidate_id": candidate["id"],
                   "candidate_count": 1, "validation_performed": True,
                   "intervention_applied": True, "score_before": baseline,
                   "score_after_trial": after},
            checkpoint_id=plan["source_form_sha256"],
            evaluator_id=plan["evaluator_id"],
            evaluator_kind="official_task_evaluator", execution_mode="host_direct_edit")
        if (sample["causal_contrast"] != frozen["frozen_causal_contrast"]
                or sample["causal_model_features"] != frozen["frozen_model_features"]):
            raise RuntimeError("Pre-trial causal data changed")
        samples.append(sample)
        results.append({"candidate_id": candidate["id"], "kind": label,
                        "before": baseline, "after": after, "delta": after-baseline,
                        "artifact": str(target.resolve()), "sha256": sha(target)})
    result_path.write_text(json.dumps({"plan_sha256": sha(plan_path),
                                      "results": results}, ensure_ascii=False, indent=2) + "\n")
    append_jsonl(TRIAL / "direct_trial_samples.jsonl", samples)
    print(json.dumps({"baseline": baseline, "results": results}, ensure_ascii=False))


if __name__ == "__main__":
    main()
