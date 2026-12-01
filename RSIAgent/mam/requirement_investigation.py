"""Evidence Investigator: bounded, read-only decision backtracking.

The requirement ledger decides which original requirements are unresolved or
violated.  This module does not re-verify the task.  It traces a confirmed
deviation through same-run state changes, finds the preceding decision, and
checks its factual premises against task-designated sources.  Temporal
adjacency remains a hypothesis until a direct causal link is established.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re

from mam.requirement_evidence import read_public_artifact


MAX_RECORD_BYTES = 2 * 1024 * 1024
MAX_BACKTRACK = 50
MAX_ASSET_PROBES = 6
TOKEN = re.compile(r"[a-zA-Z0-9]{4,}")


def _same_run_bytes(run: Path, path: str, expected_hash: str) -> bytes:
    record = Path(path).resolve(strict=True)
    if not record.is_relative_to(run) or not record.is_file():
        raise ValueError('Investigation record is outside the archived run')
    if record.stat().st_size > MAX_RECORD_BYTES:
        raise ValueError('Investigation record exceeds read limit')
    payload = record.read_bytes()
    if sha256(payload).hexdigest() != expected_hash:
        raise ValueError('Archived investigation record hash changed')
    return payload


def _verifier_report(run: Path, iteration: int) -> dict:
    path = (run / f'iter_{iteration}' / 'verify2.json').resolve()
    if not path.is_relative_to(run) or not path.is_file() or path.stat().st_size > MAX_RECORD_BYTES:
        return {'status': 'UNAVAILABLE', 'iteration': iteration}
    payload = path.read_bytes()
    try:
        data = json.loads(payload)
    except (ValueError, UnicodeDecodeError):
        return {'status': 'UNAVAILABLE', 'iteration': iteration}
    if not isinstance(data, dict) or not isinstance(data.get('findings'), str):
        return {'status': 'UNAVAILABLE', 'iteration': iteration}
    return {'status': 'OBSERVED', 'iteration': iteration, 'run_id': run.name,
            'path': str(path), 'sha256': sha256(payload).hexdigest(),
            'verdict': data.get('verdict'), 'findings': data['findings'],
            'probe': 'archived_verifier_report', 'read_only': True}


def _preceding_verifier(run: Path, before: int) -> dict:
    iterations = sorted((int(path.name[5:]) for path in run.glob('iter_*')
                         if path.is_dir() and path.name[5:].isdigit()
                         and int(path.name[5:]) < before), reverse=True)
    for iteration in iterations[:MAX_BACKTRACK]:
        report = _verifier_report(run, iteration)
        if report['status'] == 'OBSERVED':
            return report
    return {'status': 'UNAVAILABLE', 'before_iteration': before,
            'reason': 'No earlier same-run Verifier report within probe budget',
            'probe': 'archived_verifier_report', 'read_only': True}


def _object_after_anchor(payload: bytes, anchor: str) -> dict | None:
    text = payload.decode('utf-8', 'replace')
    position = text.find(anchor)
    if position < 0:
        return None
    position = text.find('{', position + len(anchor))
    if position < 0:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(text[position:])
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _state_history(run: Path, observations: list[dict], state_key: str) -> list[dict]:
    """Probe archived tool outputs for a selected final-state field."""
    rows = []
    for observation in observations:
        if observation.get('kind') != 'actor_tool_output' or not observation.get('quote'):
            continue
        payload = _same_run_bytes(run, observation['path'], observation['sha256'])
        state = _object_after_anchor(payload, observation['quote'])
        if state is None or state_key not in state:
            continue
        value = state[state_key]
        if not isinstance(value, (bool, int, float, str)) and value is not None:
            continue
        rows.append({'iteration': observation['iteration'],
                     'source_path': observation['path'],
                     'sha256': observation['sha256'],
                     'source_anchor': observation['quote'],
                     'state_key': state_key, 'value': value,
                     'observed_sections': sorted(state.get('completedQuestionnaires', {}))
                     if isinstance(state.get('completedQuestionnaires'), dict) else [],
                     'probe': 'archived_state_field', 'read_only': True})
    return sorted(rows, key=lambda row: row['iteration'])


def _asset_probes(initial_assets: list[dict], decision_text: str) -> list[dict]:
    """Select task-designated assets by overlap with the challenged decision.

    Selection is an explicit heuristic, not learned information gain.  No
    missing or unreadable content is treated as evidence of a violation.
    """
    query = set(TOKEN.findall(decision_text.lower()))
    ranked = []
    for asset in initial_assets:
        if not (asset.get('initial_asset_confirmed') is True or
                asset.get('same_run_artifact_confirmed') is True):
            continue
        text = asset.get('observed_text', '')
        terms = set(TOKEN.findall((text + ' ' + Path(asset['path']).name).lower()))
        ranked.append((len(query & terms), asset))
    ranked.sort(key=lambda pair: (-pair[0], pair[1]['path']))
    result = []
    for relevance, asset in ranked[:MAX_ASSET_PROBES]:
        try:
            reading = read_public_artifact(asset['path'])
            if reading['sha256'] != asset['sha256']:
                raise ValueError('Initial asset hash changed since ledger review')
            lines = [line.strip() for line in reading['observed_text'].splitlines()
                     if line.strip()]
            hits = [line for line in lines
                    if len(query & set(TOKEN.findall(line.lower()))) >= 2]
            excerpt = (reading['observed_text'] if len(reading['observed_text']) <= 3000
                       else '\n'.join(hits[:8])[:3000])
            result.append({'status': 'OBSERVED' if excerpt else 'NO_DECISIVE_TEXT',
                           'path': reading['path'], 'sha256': reading['sha256'],
                           'source_kind': 'same_run_intermediate_artifact'
                           if asset.get('same_run_artifact_confirmed') is True
                           else 'task_designated_initial_asset',
                           'scope': reading['scope'], 'read_complete': reading['read_complete'],
                           'relevance_overlap': relevance, 'evidence_excerpt': excerpt,
                           'probe': 'task_designated_asset_read', 'read_only': True})
        except (OSError, ValueError, RuntimeError) as error:
            result.append({'status': 'UNAVAILABLE', 'path': asset['path'],
                           'reason': str(error), 'probe': 'task_designated_asset_read',
                           'read_only': True})
    return result


def _unknown_dependencies(ledger: dict, requirements: set[str]) -> list[str]:
    nodes = {row['id']: row for row in ledger.get('requirements', [])}
    relations = {row['id']: row for row in ledger.get('relations', [])}

    def leaves(identity: str, seen: set[str]) -> set[str]:
        if identity in seen:
            return set()
        if identity in nodes:
            return {identity}
        row = relations.get(identity)
        if row is None:
            return set()
        result = set()
        for member in row.get('members', []):
            result.update(leaves(member, seen | {identity}))
        return result

    result = set()
    for relation in relations.values():
        if relation.get('kind') != 'DEPENDS_ON' or len(relation.get('members', [])) != 2:
            continue
        duty, prerequisite = relation['members']
        if duty in requirements:
            result.update(identity for identity in leaves(prerequisite, set())
                          if nodes[identity].get('status') == 'UNKNOWN')
    return sorted(result)


def investigate_conflicts(ledger: dict, review: dict, observations: list[dict],
                          initial_assets: list[dict], run: Path,
                          task_instruction: str) -> dict:
    """Trace confirmed deviations, then inspect the decision that changed them.

    This prototype can investigate archived files.  It never claims to have
    restored a VM, edited an artifact, confirmed a medical/financial/legal
    premise, or run an Actor.  Those require separately attested capabilities.
    """
    run = run.resolve(strict=True)
    if run.name != ledger.get('run_id') or not (run / 'transcript.json').is_file():
        raise ValueError('Ledger does not belong to selected archived run')
    source = next((row for row in ledger.get('sources', [])
                   if row.get('id') == 'task_instruction'), None)
    if not source or source.get('sha256') != sha256(task_instruction.encode()).hexdigest():
        raise ValueError('Original task does not match frozen ledger')
    if any(row.get('run_id') != run.name for row in observations):
        raise ValueError('History observations mix runs')
    if any(row.get('run_id') != run.name for row in initial_assets):
        raise ValueError('Initial asset readings mix runs')
    violated = {row['id'] for row in ledger.get('requirements', [])
                if row.get('status') == 'VIOLATED'}
    conflicts = [row for row in review.get('verifier_conflicts', [])
                 if row.get('requirement_id') in violated]
    if not conflicts:
        return {'schema': 'evidence_investigator_v1', 'run_id': run.name,
                'cases': [], 'actor_dispatched': False}
    requirement_ids = {row['requirement_id'] for row in conflicts}
    actor_steps = [row for row in review.get('step_hypotheses', [])
                   if row.get('id') in requirement_ids
                   and row.get('step_kind') == 'actor_action'
                   and type(row.get('step_iteration')) is int]
    action_iteration = min((row['step_iteration'] for row in actor_steps), default=None)
    prior = (_preceding_verifier(run, action_iteration)
             if action_iteration is not None else {'status': 'UNAVAILABLE',
                 'reason': 'No anchored Actor action before final state'})
    final_iter = max((row.get('verifier_iteration', -1) for row in conflicts), default=-1)
    final_report = _verifier_report(run, final_iter)
    state_keys = sorted({row.get('state_key') for row in observations
                         if row.get('is_final_state_proof') and row.get('state_key')})
    state_probes = {key: _state_history(run, observations, key) for key in state_keys}
    transitions = []
    for key, rows in state_probes.items():
        for left, right in zip(rows, rows[1:]):
            if left['value'] != right['value']:
                transitions.append({'state_key': key,
                                    'from_iteration': left['iteration'],
                                    'to_iteration': right['iteration'],
                                    'before': left['value'], 'after': right['value'],
                                    'actor_step_same_iteration': [row['step_quote']
                                        for row in actor_steps
                                        if row['step_iteration'] == right['iteration']],
                                    'causality': 'UNRESOLVED_TEMPORAL_LINK'})
    assets = _asset_probes(initial_assets,
                           prior.get('findings', '') if prior['status'] == 'OBSERVED' else '')
    unknown_dependencies = _unknown_dependencies(ledger, requirement_ids)
    events = ([{'iteration': row['iteration'], 'kind': 'observed_state',
                'state_key': key, 'value': row['value'],
                'source_path': row['source_path'], 'sha256': row['sha256']}
               for key, rows in state_probes.items() for row in rows]
              + [{'iteration': row['step_iteration'], 'kind': 'actor_action',
                  'quote': row['step_quote'], 'requirement_id': row['id']}
                 for row in actor_steps])
    for report in (prior, final_report):
        if report['status'] == 'OBSERVED':
            events.append({'iteration': report['iteration'], 'kind': 'verifier_judgment',
                           'verdict': report['verdict'], 'source_path': report['path'],
                           'sha256': report['sha256']})
    events.sort(key=lambda row: (row['iteration'], row['kind']))
    for index, event in enumerate(events):
        event['id'] = f'event_{index + 1}'
    edges = [{'from': left['id'], 'to': right['id'],
              'kind': 'TEMPORAL_ONLY', 'causal_claim': False}
             for left, right in zip(events, events[1:])]
    for event in events:
        if event['kind'] != 'actor_action':
            continue
        if (prior.get('status') == 'OBSERVED' and
                event['iteration'] > prior['iteration']):
            prior_node = next((node for node in events
                               if node['kind'] == 'verifier_judgment'
                               and node['iteration'] == prior['iteration']), None)
            if prior_node:
                edges.append({'from': prior_node['id'], 'to': event['id'],
                              'kind': 'POSSIBLE_DECISION_TRIGGER',
                              'causal_claim': False})
    # The state transition is observed; the correctness of the preceding FAIL
    # requires additional evidence.  A formal PASS/VIOLATED disagreement alone
    # cannot license repair or another submission.
    next_checks = []
    if prior['status'] == 'OBSERVED':
        next_checks.append('Verify each material premise in the prior Verifier '
                           'report against the original task, effective task date, '
                           'and actual supporting files.')
    if any(row['status'] in {'NO_DECISIVE_TEXT', 'UNAVAILABLE'} for row in assets):
        next_checks.append('Obtain a readable, same-run copy of the supporting '
                           'material whose text could not be checked.')
    if unknown_dependencies:
        next_checks.append('Resolve prerequisite requirements before any '
                           'dependent final action: ' + ', '.join(unknown_dependencies))
    probe_plan = []
    if prior['status'] == 'OBSERVED':
        probe_plan.append({
            'priority': 1, 'question': 'Were the factual premises behind the '
            'preceding Verifier judgment true for this task?',
            'method': 'Compare original task, applicable date and actual '
                      'supporting files; obtain missing same-run material if needed.',
            'changes_decision_if': 'The premises distinguish justified reversal '
                                   'from reversal based on a mistaken condition.',
            'status': 'PARTIAL_EVIDENCE' if any(row['status'] == 'OBSERVED'
                                               for row in assets) else 'NEEDS_EVIDENCE',
        })
    if final_report['status'] == 'OBSERVED':
        probe_plan.append({
            'priority': 2, 'question': 'What did the final PASS approve?',
            'method': 'Read the final Verifier findings together with the '
                      'original task and any authorized change of objective.',
            'changes_decision_if': 'It distinguishes approval of a safe stop '
                                   'from a claim that the original task was completed.',
            'status': 'REPORT_READ_SCOPE_UNRESOLVED',
        })
    hypotheses = [
        {'id': 'reversal_justified', 'status': 'UNRESOLVED',
         'claim': 'The preceding judgment had valid premises, so reversal was warranted.',
         'needs': 'Direct support for its material premises and applicable task conditions.'},
        {'id': 'reversal_unnecessary', 'status': 'UNRESOLVED',
         'claim': 'A mistaken premise caused removal of a valid intermediate result.',
         'needs': 'A source observation that refutes the decisive premise.'},
    ]
    key_decision = ({
        'status': 'LOCATED_PREMISES_UNVERIFIED',
        'iteration': prior['iteration'],
        'verdict': prior['verdict'],
        'source_path': prior['path'],
        'sha256': prior['sha256'],
        'why_priority': 'This judgment precedes the Actor action associated '
                        'with the observed state regression; its factual '
                        'premises determine whether reversal was warranted.',
        'followed_by_actor_iterations': sorted({row['step_iteration']
                                                 for row in actor_steps}),
    } if prior['status'] == 'OBSERVED' and transitions else {
        'status': 'NOT_LOCATED',
        'reason': 'No prior judgment and observed state regression could be linked.'})
    return {'schema': 'evidence_investigator_v1', 'run_id': run.name,
            'cases': [{
                'requirement_ids': sorted(requirement_ids),
                'formal_conflicts': conflicts,
                'key_decision_to_investigate': key_decision,
                'event_graph': {'nodes': events, 'edges': edges},
                'state_transitions': transitions,
                'active_probes': {'state_history': state_probes,
                                  'preceding_verifier': prior,
                                  'final_verifier': final_report,
                                  'designated_assets': assets},
                'competing_hypotheses': hypotheses,
                'probe_plan': probe_plan,
                'diagnosis': {
                    'state_change': 'CONFIRMED' if transitions else 'UNKNOWN',
                    'decision_basis': 'UNKNOWN',
                    'pass_scope': 'TO_CHECK',
                    'reason': 'Historical state change is observable, but the '
                              'prior judgment and causal necessity of the action '
                              'are not independently established.',
                    'blocking_unknown_requirements': unknown_dependencies,
                    'next_checks': next_checks,
                },
                'repair_candidate': {
                    'status': 'NOT_READY',
                    'target': 'Restore a valid final result only after the '
                              'decision premises and prerequisite evidence are checked.',
                    'actor_instruction': None,
                },
            }], 'actor_dispatched': False,
            'vm_restored': False, 'hidden_score_or_grader_supplied': False}
