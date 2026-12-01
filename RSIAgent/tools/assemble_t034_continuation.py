#!/usr/bin/env python3
"""Package the archived T034 run and its verified offline continuation.

This creates one stable results directory with consecutive iteration numbers.
Iterations after the archived Actor run are attribution and saved-form trials;
they are not represented as new Actor turns or a live VM run.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / 'OSWorld-V2'))
from evaluation_examples.task_class.task_034 import (  # noqa: E402
    compare_json_file_partial_score_task034_weighted as grade,
)

SOURCE_RUN = ROOT / 'results/task_034/seed0_rsi_scope82_relay_20261011_restart_task_034'
SOURCE_FORM = (ROOT.parent / 'OSWorld-V1/runtime_runs/'
               'rsi_scope82_relay_20261011_restart/task_034/cache/034/form.json')
ANALYSIS = ROOT / 'runtime_runs/t034_whole_field_v2_20261019'
BATCH = ROOT / 'runtime_runs/t034_four_candidate_batch_20261019'
REPLIES = ROOT / 'runtime_runs/t034_application_skill_probe_20261018/with_skill_v2/calls.json'
EXPECTED = ROOT.parent / 'osworld_v2_assets/task_034/form_gt.json'
OUTPUT = ROOT / 'results/task_034/seed0_t034_continuation_0_to_1'


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def require_score(path: Path, expected: float) -> float:
    observed = float(grade(str(path), str(EXPECTED)))
    if abs(observed - expected) > 1e-12:
        raise ValueError(f'{path}: expected {expected}, observed {observed}')
    return observed


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f'Results directory already exists: {OUTPUT}')
    original = json.loads((SOURCE_RUN / 'result.json').read_text())
    attribution = json.loads((ANALYSIS / 'attribution.json').read_text())
    classification = json.loads((ANALYSIS / 'classification.json').read_text())
    batch = json.loads((BATCH / 'result.json').read_text())
    packet = json.loads((ANALYSIS / 'input.json').read_text())
    queue = classification['hypothesis_queue']
    trials = batch['trials']
    if [row['id'] for row in queue] != [row['candidate_id'] for row in trials]:
        raise ValueError('Attribution queue does not match scored trial order')
    if original['task'] != 'task_034' or original['score'] != batch['initial_score']:
        raise ValueError('The archived result is not the scored batch baseline')
    if len(list(SOURCE_RUN.glob('iter_*'))) != original['iters']:
        raise ValueError('Archived iteration directory count differs from result')

    reply = next(call['raw'] for call in json.loads(REPLIES.read_text())
                 if call['kind'] == 'applicant')
    email = re.search(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b', reply)
    cap = re.search(r'budget cap is HKD ([\d,]+\.\d{2})', reply)
    if email is None or cap is None:
        raise ValueError('Recorded applicant reply lacks the required confirmed values')
    source_stdout = next(event['stdout'] for event in packet['events']
                         if '=== Guidelines.docx ===' in event.get('stdout', ''))
    section6 = source_stdout.split('P 6. Justifications for Funding\nP ', 1)[1]
    section6 = section6.split('\nP 7. Undertaking and Compliance', 1)[0]
    if '\nP ' in section6:
        raise ValueError('Section 6 extraction crossed a source paragraph boundary')
    edits = {
        'reasons_section_only': ('reasons', classification['direct_edit_plan']['alternative_value']),
        'justifications_section_only': ('justifications', section6),
        'pi_email_confirmation': ('principalInvestigators[0].email', email.group()),
        'budget_cap_requires_confirmation': ('budgetCap', cap.group(1).replace(',', '')),
    }
    if list(edits) != [row['id'] for row in queue]:
        raise ValueError('Unexpected candidate order')

    temp = Path(tempfile.mkdtemp(prefix=f'.{OUTPUT.name}.', dir=OUTPUT.parent))
    try:
        shutil.copytree(SOURCE_RUN, temp, dirs_exist_ok=True)
        (temp / 'result.json').rename(temp / 'original_result.json')
        (temp / 'grading.json').rename(temp / 'original_grading.json')
        (temp / 'grading_checkpoint.json').rename(temp / 'original_grading_checkpoint.json')
        blank = temp / 'state_00_empty.json'
        write_json(blank, {'research-forms': {}, 'proposal-forms': []})
        zero_score = require_score(blank, 0.0)
        initial = temp / 'state_18_first_scored.json'
        shutil.copy2(SOURCE_FORM, initial)
        first_score = require_score(initial, float(original['score']))
        write_json(temp / f"iter_{original['iters']:02d}" / 'score.json',
                   {'score': first_score, 'source': 'original_completed_run'})

        attr_iter = original['iters'] + 1
        attr_dir = temp / f'iter_{attr_iter:02d}'
        attr_dir.mkdir()
        for name in ('attribution.json', 'classification.json', 'input.json', 'manifest.json'):
            shutil.copy2(ANALYSIS / name, attr_dir / name)
        write_json(attr_dir / 'trace_meta.json',
                   {'phase': 'offline_attribution', 'model': json.loads(
                       (ANALYSIS / 'manifest.json').read_text()).get('model')})
        (attr_dir / 'turn.txt').write_text(attribution['attribution_result'] + '\n')
        (attr_dir / 'trace.txt').write_text(
            'Attribution generated a ranked queue of ' + str(len(queue)) +
            ' hypotheses. Full evidence and classification are in this directory.\n')

        state = json.loads(initial.read_text())
        history = [
            {'step': 0, 'score': zero_score, 'state': blank.name},
            {'step': original['iters'], 'score': first_score, 'state': initial.name},
        ]
        for index, (candidate, trial) in enumerate(zip(queue, trials), 1):
            step = attr_iter + index
            folder = temp / f'iter_{step:02d}'
            folder.mkdir()
            field, value = edits[candidate['id']]
            before = float(grade(str(initial if index == 1 else previous_state),
                                 str(EXPECTED)))
            if abs(before - float(trial['score_before'])) > 1e-12:
                raise ValueError(f'{candidate["id"]}: trial starting score mismatch')
            row = state['proposal-forms'][0]
            if field == 'principalInvestigators[0].email':
                row['principalInvestigators'][0]['email'] = value
            else:
                row[field] = value
            current_state = folder / 'form.json'
            write_json(current_state, state)
            after = require_score(current_state, float(trial['score_after_trial']))
            if after != float(trial['score_after_decision']) or not trial['retained']:
                raise ValueError(f'{candidate["id"]}: archived trial was not retained')
            write_json(folder / 'candidate.json', candidate)
            write_json(folder / 'trial.json', trial)
            write_json(folder / 'score.json', {'before': before, 'after': after})
            write_json(folder / 'trace_meta.json',
                       {'phase': 'offline_saved_form_trial', 'candidate_id': candidate['id'],
                        'field': field})
            (folder / 'turn.txt').write_text(candidate['statement'] + '\n')
            (folder / 'trace.txt').write_text(
                f"Changed {field} in the saved form; official task JSON scorer: "
                f"{before} -> {after}.\n")
            history.append({'step': step, 'score': after, 'state':
                            str(current_state.relative_to(temp)),
                            'candidate_id': candidate['id']})
            previous_state = current_state

        final = temp / 'final_form.json'
        shutil.copy2(previous_state, final)
        if hashlib.sha256(final.read_bytes()).digest() != hashlib.sha256(
                (BATCH / 'working_form.json').read_bytes()).digest():
            # Formatting can differ; require the same actual JSON state.
            if json.loads(final.read_text()) != json.loads(
                    (BATCH / 'working_form.json').read_text()):
                raise ValueError('Replayed final form differs from archived batch output')
        final_score = require_score(final, float(batch['final_score']))
        write_json(temp / 'score_history.json', history)
        write_json(temp / 'candidate_batch.json', batch)
        write_json(temp / 'grading.json', {
            'status': 'complete', 'score': final_score,
            'method': 'official_task_json_scorer_on_saved_form',
        })
        write_json(temp / 'result.json', {
            'task': 'task_034', 'seed': 0, 'tag': OUTPUT.name.removeprefix('seed0_'),
            'score': final_score, 'status': 'offline_continuation_complete',
            'iters': attr_iter + len(trials), 'original_actor_iters': original['iters'],
            'attribution_iters': 1, 'saved_form_trial_iters': len(trials),
            'score_history': history,
            'actor_executed_continuation': False,
            'form_state_sha256': hashlib.sha256(final.read_bytes()).hexdigest(),
        })
        os.replace(temp, OUTPUT)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    print(OUTPUT)
    print(' -> '.join(str(row['score']) for row in history))


if __name__ == '__main__':
    main()
