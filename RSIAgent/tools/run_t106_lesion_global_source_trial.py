#!/usr/bin/env python3
"""Offline, source-only lesion search after the bounded T106 candidate trials.

The Actor sees public inputs, the current deliverables, frozen attribution, and
the accepted procedure skill. The host alone loads the grader after it exits.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil

from run_offline_t106_anatomy_candidates import (
    DATA, ROOT, REPORT, SEG, actor_prompt, load_scorer, official_score,
    run_actor, selected_fingerprint, stage_workspace, write_json,
)


TAG = "t106_lesion_global_source_trial_20261020"
RUN = ROOT / "runtime_runs" / TAG
WORKSPACE = DATA / TAG / "actor_workspace"
PREVIOUS = ROOT / "runtime_runs/t106_lesion_evidence_contract_retest_20261020h/lesion_selection"
FROZEN = ROOT / "results/task_106/seed1_t106_native_inspection_route_20261019/candidate_batches/batch_001/analysis.json"


def raw_dice(score: dict) -> float:
    description = score["partial_scores"]["primary_lesion_dice"]["description"]
    match = re.search(r"Dice is ([0-9]+(?:\.[0-9]+)?)", description)
    if match is None:
        raise ValueError("Cannot read raw lesion Dice from host score")
    return float(match.group(1))


def main() -> None:
    if RUN.exists() or WORKSPACE.exists():
        raise FileExistsError("Trial already exists")
    RUN.mkdir(parents=True)
    candidate = next(
        row for row in json.loads(FROZEN.read_text())["hypothesis_queue"]
        if row["id"] == "C_TARGET_SELECTION"
    )
    source = PREVIOUS / "retained_outputs"
    scorer = load_scorer()
    baseline = official_score(scorer, source)
    if abs(float(baseline["score"]) - .4261) > 1e-12:
        raise RuntimeError("Retained trial is not the expected 0.4261 baseline")
    stage_workspace(WORKSPACE, source)
    evidence = PREVIOUS / "component/actor_evidence_packet.json"
    shutil.copy2(evidence, WORKSPACE / "historical_evidence.json")
    skill = DATA / "t106_lesion_evidence_contract_retest_20261020h/actor_workspaces/lesion_selection/components/lesion-target-validation/SKILL.md"
    component = WORKSPACE / "components/lesion-target-validation/SKILL.md"
    component.parent.mkdir(parents=True)
    shutil.copy2(skill, component)
    write_json(WORKSPACE / "selected_attribution.json", candidate)
    before = selected_fingerprint(scorer, WORKSPACE / "outputs", 2)
    write_json(RUN / "manifest.json", {
        "mode": "offline_file_based_source_only_actor_trial",
        "source_score": baseline["score"],
        "source_outputs": str(source),
        "public_inputs": str(WORKSPACE / "input"),
        "frozen_attribution": str(FROZEN),
        "hidden_references_staged_for_actor": False,
        "item_scores_supplied_to_actor": False,
        "uses_osworld_vm": False,
    })
    write_json(RUN / "baseline_score.json", baseline)
    prompt = actor_prompt(scorer, candidate) + "\n\n" + (
        "Read historical_evidence.json, selected_attribution.json, and "
        "components/lesion-target-validation/SKILL.md. The selected hypothesis "
        "remains unresolved. Your task is to investigate the full supplied "
        "image and every public initial-segmentation label 2 component, plus "
        "plausible regions omitted by that initial label. Do not limit the "
        "search to the two historical superior candidates. Enumerate candidate "
        "components, compare native CT appearance across their entire axial, "
        "coronal, and sagittal spans, surrounding parenchyma, containment, "
        "size, and the protocol's exclusion rules. Historical candidates are "
        "observations, not a closed candidate list. If a different whole-target "
        "choice is supported by the public sources, make one bounded reversible "
        "edit to the exact scored files, update dependent report fields, and "
        "reopen both files to verify. Do not use hidden references, grader code, "
        "item scores, other experiments, or files outside this workspace. "
        "Record the considered candidates and source observations in "
        "candidate_review.json. Do not claim a score."
    )
    print("ACTOR_START lesion_global_source_search", flush=True)
    actor = run_actor(WORKSPACE, prompt, RUN)
    output = WORKSPACE / "outputs"
    after = selected_fingerprint(scorer, output, 2)
    scored = official_score(scorer, output)
    write_json(RUN / "host_score.json", scored)
    for name in (SEG, REPORT):
        dest = RUN / "submitted_outputs" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output / name, dest)
    new_dice = raw_dice(scored)
    old_dice = raw_dice(baseline)
    result = {
        "actor": actor,
        "target_changed": after != before,
        "score_before": baseline["score"],
        "score_after": scored["score"],
        "raw_lesion_dice_before": old_dice,
        "raw_lesion_dice_after": new_dice,
        "lesion_dice_item_before": baseline["partial_scores"]["primary_lesion_dice"]["score"],
        "lesion_dice_item_after": scored["partial_scores"]["primary_lesion_dice"]["score"],
        "target_success": actor["status"] == "complete" and after != before
                          and scored["score"] > baseline["score"] and new_dice > old_dice,
    }
    write_json(RUN / "result.json", result)
    print("ACTOR_RESULT", json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
