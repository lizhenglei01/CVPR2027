#!/usr/bin/env python3
"""Offline test of a frozen outflow attribution with the shared Actor prompt.

Only public task inputs, the retained Actor submission, and the unresolved
attribution enter the Actor workspace. The host scores after Actor exits.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_offline_t106_anatomy_candidates import (
    ROOT, REPORT, SEG, actor_prompt, load_scorer, official_score,
    run_actor, selected_fingerprint, stage_workspace, write_json,
)


TAG = os.environ.get("RSIAGENT_OUTFLOW_TRIAL_TAG",
                     "t106_outflow_generic_trial_20261020")
RUN = ROOT / "runtime_runs" / TAG
WORKSPACE = ROOT / "runtime_actor_workspaces" / TAG
SOURCE = Path(os.environ.get(
    "RSIAGENT_OUTFLOW_SOURCE",
    str(ROOT / "runtime_runs/t106_generic_inventory_validation_v2_20261020/"
        "submitted_outputs"),
))
EXPECTED_BASELINE = float(os.environ.get("RSIAGENT_OUTFLOW_BASELINE", "0.6834"))
FROZEN = (ROOT / "results/task_106/"
          "seed1_t106_native_inspection_route_20261019/"
          "candidate_batches/batch_001/analysis.json")
ITEM = "venoussystem_quality"


def raw_dice(score: dict) -> float:
    description = score["partial_scores"][ITEM]["description"]
    match = re.search(r"Dice is ([0-9]+(?:\.[0-9]+)?)", description)
    if match is None:
        raise ValueError("Cannot read outflow Dice from host score")
    return float(match.group(1))


def main() -> None:
    if RUN.exists() or WORKSPACE.exists():
        raise FileExistsError("Trial already exists")
    RUN.mkdir(parents=True)
    scorer = load_scorer()
    baseline = official_score(scorer, SOURCE)
    if abs(float(baseline["score"]) - EXPECTED_BASELINE) > 1e-12:
        raise RuntimeError("Retained Actor submission score differs from expected baseline")
    candidate = next(
        row for row in json.loads(FROZEN.read_text())["hypothesis_queue"]
        if row["id"] == "C_OUTFLOW_BOUNDARY"
    )
    stage_workspace(WORKSPACE, SOURCE)
    write_json(WORKSPACE / "selected_attribution.json", candidate)
    write_json(RUN / "baseline_score.json", baseline)
    prompt = actor_prompt(scorer, candidate)
    staged = {str(path.relative_to(WORKSPACE)) for path in WORKSPACE.rglob("*")
              if path.is_file()}
    allowed = {"selected_attribution.json"}
    allowed.update("input/" + path.name for path in (WORKSPACE / "input").iterdir()
                   if path.is_file())
    allowed.update({"outputs/" + SEG, "outputs/" + REPORT})
    if staged != allowed:
        raise RuntimeError(f"Unexpected Actor material: {sorted(staged ^ allowed)}")
    write_json(RUN / "manifest.json", {
        "mode": "offline_file_actor_generic_prompt",
        "baseline_score": baseline["score"],
        "baseline_outputs": str(SOURCE),
        "public_inputs": str(WORKSPACE / "input"),
        "frozen_unresolved_attribution": str(FROZEN),
        "generic_prompt_module": str(ROOT / "mam/post_score_batch.py"),
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "specialized_skill_staged": False,
        "historical_evidence_packet_staged": False,
        "public_source_inventory_staged": False,
        "previous_actor_review_staged": False,
        "hidden_references_staged_for_actor": False,
        "item_scores_supplied_to_actor": False,
        "task_specific_search_hint_added_by_runner": False,
        "uses_osworld_vm": False,
    })
    before = selected_fingerprint(scorer, WORKSPACE / "outputs", 4)
    print("ACTOR_START outflow_generic_trial", flush=True)
    actor = run_actor(WORKSPACE, prompt, RUN)
    output = WORKSPACE / "outputs"
    if not (output / SEG).is_file() or not (output / REPORT).is_file():
        result = {"actor": actor, "status": "environment_failed",
                  "reason": "Actor workspace or scored deliverable disappeared",
                  "score_before": baseline["score"], "score_after": None,
                  "target_success": False}
        write_json(RUN / "result.json", result)
        print("ACTOR_RESULT", json.dumps(result, ensure_ascii=False), flush=True)
        return
    after = selected_fingerprint(scorer, output, 4)
    scored = official_score(scorer, output)
    write_json(RUN / "host_score.json", scored)
    submitted = RUN / "submitted_outputs"
    submitted.mkdir()
    for name in (SEG, REPORT):
        shutil.copy2(output / name, submitted / name)
    review = WORKSPACE / "candidate_review.json"
    if review.exists():
        shutil.copy2(review, RUN / "candidate_review.json")
    before_item = baseline["partial_scores"][ITEM]["score"]
    after_item = scored["partial_scores"][ITEM]["score"]
    result = {
        "actor": actor,
        "target_changed": before != after,
        "score_before": baseline["score"],
        "score_after": scored["score"],
        "outflow_item_before": before_item,
        "outflow_item_after": after_item,
        "raw_outflow_dice_before": raw_dice(baseline),
        "raw_outflow_dice_after": raw_dice(scored),
        "report_item_before": baseline["partial_scores"]["report_consistency"]["score"],
        "report_item_after": scored["partial_scores"]["report_consistency"]["score"],
    }
    result["target_success"] = (
        actor["status"] == "complete" and result["target_changed"]
        and after_item > before_item
        and result["raw_outflow_dice_after"] > result["raw_outflow_dice_before"]
    )
    write_json(RUN / "result.json", result)
    print("ACTOR_RESULT", json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
