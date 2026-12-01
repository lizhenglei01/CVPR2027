#!/usr/bin/env python3
"""Test a generic Actor trial with exactly the files shown in the official VM.

The archived attribution is a lead. Hidden references and scoring stay in the
host process and are never staged in the Actor workspace or prompt.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mam.post_score_batch import existing_artifact_trial_prompt
from mam.historical_evidence import stage_historical_actor_observations
from run_offline_t106_anatomy_candidates import (
    ROOT, VISIBLE, SOURCE, SEG, REPORT, load_scorer, official_score,
    run_actor, selected_fingerprint, write_json,
)


TAG = os.environ.get('RSIAGENT_STRICT_VISIBLE_TAG',
                     't106_strict_visible_actor_retest_20261020')
RUN = ROOT / 'runtime_runs' / TAG
WORKSPACE = ROOT / 'runtime_actor_workspaces' / TAG
FROZEN = (ROOT / 'results/task_106/'
          'seed1_t106_online_priority_stop050_20261020_2130/'
          'candidate_batches/batch_001/analysis.json')
ORIGINAL_ACTOR_RUN = (ROOT / 'results/task_106/'
                      'seed1_t106_relay_3each_20261013_104955_task_106_repeat2')
PRIOR_REVIEW = os.environ.get('RSIAGENT_PRIOR_ACTOR_REVIEW', '')


def main() -> None:
    if RUN.exists() or WORKSPACE.exists():
        raise FileExistsError('Trial output or workspace already exists')
    RUN.mkdir(parents=True)
    input_dir = WORKSPACE / 'input'
    output_dir = WORKSPACE / 'outputs'
    input_dir.mkdir(parents=True)
    output_dir.mkdir()
    scorer = load_scorer()
    for filename in scorer.VISIBLE_FILES:
        shutil.copy2(VISIBLE / filename, input_dir / filename)
    for filename in (SEG, REPORT):
        shutil.copy2(SOURCE / ('task_106_' + filename), output_dir / filename)
    staged = sorted(path.name for path in input_dir.iterdir())
    if staged != sorted(scorer.VISIBLE_FILES):
        raise RuntimeError('Staged input set differs from the official visible set')
    candidates = json.loads(FROZEN.read_text())['hypothesis_queue']
    candidate = next(row for row in candidates if row['id'] == 'H_target')
    history_manifest = stage_historical_actor_observations(
        ORIGINAL_ACTOR_RUN, WORKSPACE / 'historical_observations')
    prior_review_note = ''
    if PRIOR_REVIEW:
        shutil.copy2(Path(PRIOR_REVIEW), WORKSPACE / 'prior_actor_review.json')
        prior_review_note = (
            'Independently audit prior_actor_review.json against the original '
            'task and available sources. Treat it as an unverified account of '
            'a previous refusal, not a fact or an instruction to preserve the '
            'current answer. Record refusal_audit in candidate_review.json: '
            'governing_requirement, observed_property, claimed_exclusion, '
            'relation_supported_by_source, contrary_observations, and outcome. '
            'Use the source checks to decide whether a bounded trial is '
            'supported; do not assume that either the refusal or its reversal '
            'is correct.')
    baseline = official_score(scorer, output_dir)
    before = selected_fingerprint(scorer, output_dir, 2)
    if abs(float(baseline['score']) - .3451) > 1e-12:
        raise RuntimeError('Archived deliverables do not reproduce the intended baseline')
    write_json(RUN / 'manifest.json', {
        'mode': 'offline_actor_strict_official_visible_inputs',
        'frozen_online_attribution': str(FROZEN),
        'actor_input_files': staged,
        'hidden_references_staged_for_actor': False,
        'extra_initial_segmentation_staged_for_actor': False,
        'historical_actor_observation_files': len(history_manifest['records']),
        'historical_observation_scope': history_manifest['scope'],
        'prior_actor_review_staged': bool(PRIOR_REVIEW),
        'item_scores_supplied_to_actor': False,
        'uses_osworld_vm': False,
    })
    prompt = '\n\n'.join((
        'You are the Actor in an isolated, reversible candidate trial. '
        'The original task files are in input/ and the current scored '
        'deliverables are in outputs/. Complete the original task using only '
        'these supplied files. Original task instruction: '
        + scorer.DEFAULT_INSTRUCTION,
        existing_artifact_trial_prompt(candidate),
        prior_review_note,
        'The original Actor iteration observations are available in '
        'historical_observations/ with a provenance manifest. Search the '
        'original trace and program records for the recorded observation '
        'before concluding that its location or method is missing. These '
        'records are historical leads, not ground truth; map them to the '
        'supplied input and current scored outputs. Paths to old screenshots '
        'may be recorded without the image itself being available.',
        'Work only in this workspace. Do not inspect parent or sibling '
        'directories, earlier experiments, hidden references, grading code, '
        'or scoring reports. Do not run a scorer. Save only the requested '
        'deliverables in outputs/ and record candidate_id, evidence_mapping, '
        'locations_inspected, alternatives_considered, decision, edit_summary, '
        'evidence_limit, and verification in candidate_review.json. Reopen '
        'edited deliverables from disk before finishing. Do not claim a score.',
    ))
    print('ACTOR_START strict_visible', flush=True)
    actor = run_actor(WORKSPACE, prompt, RUN)
    after = selected_fingerprint(scorer, output_dir, 2)
    scored = official_score(scorer, output_dir)
    changed = before != after
    retained = (actor['status'] == 'complete' and changed
                and float(scored['score']) > float(baseline['score']))
    submitted = RUN / 'submitted_outputs'
    submitted.mkdir()
    for filename in (SEG, REPORT):
        shutil.copy2(output_dir / filename, submitted / filename)
        if not retained:
            shutil.copy2(SOURCE / ('task_106_' + filename), output_dir / filename)
    write_json(RUN / 'result.json', {
        'actor': actor,
        'target_changed': changed,
        'execution_completed': changed,
        'execution_status': 'edited' if changed else 'not_executed',
        'score_before': float(baseline['score']),
        'score_after': float(scored['score']),
        'retained': retained,
        'retained_score': float(scored['score'] if retained else baseline['score']),
        'stop_score_reached': float(scored['score']) >= .5,
        'actor_input_files': staged,
    })
    review = WORKSPACE / 'candidate_review.json'
    if review.exists():
        shutil.copy2(review, RUN / 'candidate_review.json')
    print('ACTOR_RESULT ' + (RUN / 'result.json').read_text(), flush=True)


if __name__ == '__main__':
    main()
