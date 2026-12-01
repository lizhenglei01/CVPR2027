#!/usr/bin/env python3
"""Validate the generic MAM Actor inventory procedure on the T106 archive.

The Actor receives no task-specific search hint, item score, hidden reference,
or answer mask. The host scores only after the Actor process exits.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_offline_t106_anatomy_candidates import (
    ROOT, REPORT, SEG, SOURCE, actor_prompt, load_scorer,
    official_score, run_actor, selected_fingerprint, stage_workspace, write_json,
)
from run_t106_lesion_global_source_trial import raw_dice


TAG = os.environ.get("RSIAGENT_GENERIC_INVENTORY_TAG",
                     "t106_generic_inventory_validation_20261020")
RUN = ROOT / "runtime_runs" / TAG
WORKSPACE = ROOT / "runtime_actor_workspaces" / TAG
FROZEN = ROOT / "results/task_106/seed1_t106_native_inspection_route_20261019/candidate_batches/batch_001/analysis.json"


def main() -> None:
    if RUN.exists() or WORKSPACE.exists():
        raise FileExistsError("Validation trial already exists")
    RUN.mkdir(parents=True)
    baseline_output = RUN / "baseline_outputs"
    baseline_output.mkdir()
    for name in (SEG, REPORT):
        shutil.copy2(SOURCE / ("task_106_" + name), baseline_output / name)
    scorer = load_scorer()
    baseline = official_score(scorer, baseline_output)
    if abs(float(baseline["score"]) - .3451) > 1e-12:
        raise RuntimeError("Archived baseline is not 0.3451")
    candidate = next(
        row for row in json.loads(FROZEN.read_text())["hypothesis_queue"]
        if row["id"] == "C_TARGET_SELECTION"
    )
    stage_workspace(WORKSPACE, baseline_output)
    write_json(WORKSPACE / "selected_attribution.json", candidate)
    staged = {str(path.relative_to(WORKSPACE)) for path in WORKSPACE.rglob("*")
              if path.is_file()}
    allowed = {"selected_attribution.json"}
    allowed.update("input/" + path.name for path in (WORKSPACE / "input").iterdir()
                   if path.is_file())
    allowed.update({"outputs/" + SEG, "outputs/" + REPORT})
    if staged != allowed:
        raise RuntimeError(f"Unexpected Actor material: {sorted(staged ^ allowed)}")
    write_json(RUN / "baseline_score.json", baseline)
    write_json(RUN / "manifest.json", {
        "mode": "offline_clean_generic_prompt_validation",
        "source_score": baseline["score"],
        "generic_prompt_module": str(ROOT / "mam/post_score_batch.py"),
        "frozen_attribution": str(FROZEN),
        "public_inputs": str(WORKSPACE / "input"),
        "hidden_references_staged_for_actor": False,
        "item_scores_supplied_to_actor": False,
        "task_specific_search_hint": False,
        "historical_evidence_packet_staged": False,
        "generated_skill_staged": False,
        "public_source_inventory_staged": False,
        "previous_actor_review_staged": False,
        "uses_osworld_vm": False,
    })
    before = selected_fingerprint(scorer, WORKSPACE / "outputs", 2)
    prompt = actor_prompt(scorer, candidate)
    print("ACTOR_START generic_inventory_validation", flush=True)
    actor = run_actor(WORKSPACE, prompt, RUN)
    output = WORKSPACE / "outputs"
    after = selected_fingerprint(scorer, output, 2)
    scored = official_score(scorer, output)
    write_json(RUN / "host_score.json", scored)
    submitted = RUN / "submitted_outputs"
    submitted.mkdir()
    for name in (SEG, REPORT):
        shutil.copy2(output / name, submitted / name)
    review = WORKSPACE / "candidate_review.json"
    if review.exists():
        shutil.copy2(review, RUN / "candidate_review.json")
    result = {
        "actor": actor,
        "target_changed": before != after,
        "score_before": baseline["score"],
        "score_after": scored["score"],
        "raw_lesion_dice_before": raw_dice(baseline),
        "raw_lesion_dice_after": raw_dice(scored),
        "lesion_dice_item_before": baseline["partial_scores"]["primary_lesion_dice"]["score"],
        "lesion_dice_item_after": scored["partial_scores"]["primary_lesion_dice"]["score"],
    }
    result["target_success"] = (
        actor["status"] == "complete" and result["target_changed"]
        and result["score_after"] > result["score_before"]
        and result["raw_lesion_dice_after"] > result["raw_lesion_dice_before"]
    )
    write_json(RUN / "result.json", result)
    print("ACTOR_RESULT", json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
