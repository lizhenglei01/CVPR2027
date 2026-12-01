#!/usr/bin/env python3
"""Append a completed isolated T076 trial to its source-only attribution packet."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'runtime_runs/t076_scale_followup_attribution_20261026/input_with_post_trial_render.json'
RUN = ROOT / 'results/task_076/seed0_t076_offline_attrib_actor_trial2_retry4_20261026'
REPAIR = RUN / 'post_score/repair_001'
TRANSCRIPT = json.loads((REPAIR / 'transcript.json').read_text())['messages']
OUT = ROOT / 'runtime_runs/t076_scale_followup_attribution_20261026/input_after_actor_trial2.json'
RENDER = ROOT / 'runtime_runs/t076_scale_followup_attribution_20261026/post_actor_trial2_render'

packet = json.loads(BASE.read_text())
events = packet['events']
start_iter = 29
messages = TRANSCRIPT[57:]
for offset in range(0, len(messages) - 1, 2):
    request, response = messages[offset:offset + 2]
    iteration = start_iter + offset // 2
    content = request.get('content', '')
    if isinstance(content, str):
        try:
            body = json.loads(content)
        except (TypeError, json.JSONDecodeError):
            body = None
    else:
        body = content
    if not isinstance(body, dict):
        continue
    if isinstance(body.get('program'), dict):
        program = body['program']
        reply = response.get('content', '')
        match = re.match(r'PROGRAM OUTPUT \(exit (-?\d+), [^)]*\):\n([\s\S]*)', reply)
        if not match:
            continue
        events.append({'kind': 'program', 'iters': iteration,
                       'code': program.get('code', ''), 'stdout': match.group(2),
                       'exit_code': int(match.group(1)), 'infra_fail': False})
    elif isinstance(body.get('look'), dict):
        look = body['look']
        events.append({'kind': 'look', 'iters': iteration,
                       'path': str(RENDER), 'question': look.get('question', ''),
                       'image_paths': [str(RENDER / 'all_slides_contact_sheet.png'),
                                       str(RENDER / 'slide_2_full.png')],
                       'source_observation': 'Host-rendered images from the exact persisted post-trial deck.'})

packet['events'] = events
packet['external_aggregate_feedback'] = {
    'score': 0.95, 'previous_score': 0.95,
    'candidate_trial_result': 'The selected isolated edit was saved and officially scored; aggregate score remained 0.95. No item-level feedback is supplied.'}
packet.setdefault('candidate_validation_history', []).append({
    'trial_id': 't076_post_score_rank1_trial_02',
    'candidate_id': 'expert_bcd42d80c6021c75554ad4be',
    'statement': 'Slide 2’s remaining box clearance warrants one materially larger comparison, although the latest rendered text appears clearly separated.',
    'validation_performed': True, 'execution_started': True, 'status': 'completed',
    'score_effect_status': 'no_detectable_aggregate_change',
    'score_before': 0.95, 'score_after': 0.95,
    'target_field': 'Slide 2 TextBox 3 vertical position',
    'intervention': 'Move only slide 2 TextBox 3 down 274,320 EMU, from y=4,846,320 to 5,120,640 EMU; Actor persisted the change and the official aggregate score remained 0.95.'})
packet['evidence_boundary'] = (
    'Use the complete original source-filtered event history plus the complete subsequent Actor trial. '
    'The aggregate score is feedback only; no item-level score, evaluator code, hidden threshold, '
    'paired host edit, or known successful repair is included. Derive any next intervention from '
    'the task sources and observed artifact, not from the score alone.')
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(packet, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'output': str(OUT), 'events': len(events),
                  'appended_actor_events': len(events) - len(json.loads(BASE.read_text())['events']),
                  'new_trial_turns': len(messages) // 2}, ensure_ascii=False))
