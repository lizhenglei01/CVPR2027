#!/usr/bin/env python3
"""Build a source-only T076 attribution packet from isolated movement tests."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'runtime_runs/t076_scale_followup_attribution_20261026/input_after_actor_trial2.json'
SUMMARY = ROOT / 'runtime_runs/t076_movement_only_gap_test_20261026/summary.json'
RENDER = ROOT / 'runtime_runs/t076_movement_only_gap_test_20261026/renders'
OUT = ROOT / 'runtime_runs/t076_movement_only_gap_test_20261026/attribution_input.json'

packet = json.loads(BASE.read_text())
summary = json.loads(SUMMARY.read_text())
cases = summary['cases']
rows = []
for name, case in cases.items():
    trial = {
        'trial': name,
        'checkpoint': 'Restored T076 artifact with official aggregate score 0.95',
        'intervention': {
            'upper_text_box_delta_y_emu': case['upper_delta_y'],
            'lower_text_box_delta_y_emu': case['lower_delta_y'],
        },
        'measured_gap_emu': case['measured_gap_emu'],
        'upper_bounds': case['bounds']['upper'],
        'lower_bounds': case['bounds']['lower'],
        'official_aggregate_score_after_trial': case['weighted_score'],
        'render_path': str(RENDER / name / 'slide2.png'),
    }
    rows.append(trial)
    packet['events'].append({
        'kind': 'program', 'iters': 100 + len(rows),
        'code': 'Read back the saved PPTX geometry for the selected isolated movement trial; '
                'the unchanged host evaluator separately returned the recorded aggregate score.',
        'stdout': json.dumps(trial, ensure_ascii=False, separators=(',', ':')),
        'exit_code': 0, 'infra_fail': False,
    })
    packet['events'].append({
        'kind': 'look', 'iters': 100 + len(rows),
        'path': str(RENDER / name / 'slide2.png'),
        'question': 'Inspect the rendered slide after this isolated movement-only trial. Check text clipping, overlap with the title, and whether either text block extends beyond the slide.',
        'image_paths': [str(RENDER / name / 'slide2.png')],
        'source_observation': 'Rendered from the exact saved trial PPTX; the image is direct visual evidence, not a correctness verdict.',
    })
    packet['candidate_validation_history'].append({
        'trial_id': 't076_movement_only_' + name,
        'candidate_id': 'movement_only_probe_' + name,
        'statement': 'Test whether a movement-only change can create clearer separation between the two slide 2 text boxes.',
        'validation_performed': True, 'execution_started': True,
        'status': 'completed', 'score_effect_status': 'positive_aggregate_change',
        'score_before': 0.95, 'score_after': case['weighted_score'],
        'target_field': 'Slide 2 body text-box vertical positions',
        'intervention': json.dumps(trial['intervention'], ensure_ascii=False),
    })

packet['external_aggregate_feedback'] = {
    'score': 0.95, 'previous_score': 0.95,
    'candidate_trial_result': 'Three isolated movement-only branches were scored from the same restored 0.95 checkpoint. Each branch received aggregate 1.0, but none was retained because their saved geometries and rendered appearances differ. No grader source or numeric criterion is included.'}
packet['trigger'] = (
    'The retained T076 artifact remains at 0.95. Review all isolated movement-only branches '
    'and determine whether any measured movement is both supported by the task requirement '
    'and acceptable in the rendered slide; propose that bounded movement candidate or state '
    'that no safe movement-only candidate is established.')
packet['evidence_boundary'] = (
    'Use the complete source-filtered task history plus all three isolated movement-only trials. '
    'The official grader source, internal numeric criteria, hand-built successful paired edits, '
    'and task-specific answer recommendations are withheld. Compare each observed saved geometry, '
    'render and aggregate score; distinguish evaluator acceptance from visible layout quality.')
OUT.write_text(json.dumps(packet, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'output': str(OUT), 'events': len(packet['events']),
                  'trials': rows}, ensure_ascii=False))
