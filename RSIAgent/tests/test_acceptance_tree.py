"""Task-only goal planning and branch isolation, not memorized task outcomes."""
from copy import deepcopy

import pytest

from mam.acceptance_tree import decompose_acceptance_tree, validate_checkpoints
from mam.acceptance_decomposition import validate_acceptance_candidates
from mam.requirement_ledger import Source


TASK = 'Fill the form. Upload evidence and submit the application.'


def _plan(grouped=False):
    a = {'id': 'prepare', 'title': 'Complete the request', 'target': 'Application',
         'predicate': 'Complete the required preparation and delivery.',
         'kind': 'OBLIGATION', 'task_scope_quote': TASK,
         'outcomes': [{'id': 'fill', 'description': 'Fill form', 'task_quote': 'Fill the form.'}]}
    delivery = [{'id': 'upload', 'description': 'Upload evidence', 'task_quote': 'Upload evidence'},
                {'id': 'submit', 'description': 'Submit application', 'task_quote': 'submit the application'}]
    if grouped:
        a['outcomes'].extend(delivery)
        checkpoints = [a]
    else:
        b = {'id': 'deliver', 'title': 'Deliver the application', 'target': 'Application',
             'predicate': 'Upload evidence and submit the application.',
             'kind': 'OBLIGATION', 'task_scope_quote': 'Upload evidence and submit the application.',
             'outcomes': delivery}
        checkpoints = [a, b]
    for c in checkpoints:
        c['grouping_reason'] = 'These actions serve the application outcome.'
        for o in c['outcomes']:
            o.update(action=o['description'], target_scope='Application', expected_result=o['description'])
    return {'checkpoints': checkpoints, 'relations': [], 'limitations': []}


def _leaf(identity, outcome, *, role='PRIMARY'):
    return {'id': identity, 'kind': 'OBLIGATION', 'basis_type': 'EXPLICIT',
            'target': 'Application', 'predicate': outcome['description'],
            'task_scope_quote': outcome['task_quote'], 'evidence_needed': 'Read final state',
            'source_refs': [{'source_id': 'task_instruction', 'quote': outcome['task_quote']}],
            'outcome_ids': [outcome['id']], 'item_role': role}


def test_goal_grouping_can_be_single_or_multiple_branches_without_losing_delivery():
    for grouped in [False, True]:
        p = validate_checkpoints('t', 'run', TASK, _plan(grouped))
        assert len(p['checkpoints']) == (1 if grouped else 2)
        assert {o['id'] for c in p['checkpoints'] for o in c['outcomes']} == {'fill', 'upload', 'submit'}


@pytest.mark.parametrize('error', ['no_target', 'no_grouping_reason', 'fabricated_quote', 'duplicate_outcome'])
def test_checkpoint_plan_requires_locatable_task_basis_and_explicit_grouping(error):
    raw = _plan()
    if error == 'no_target': del raw['checkpoints'][0]['outcomes'][0]['target_scope']
    if error == 'no_grouping_reason': raw['checkpoints'][0]['grouping_reason'] = ''
    if error == 'fabricated_quote': raw['checkpoints'][0]['task_scope_quote'] = 'Invented instruction'
    if error == 'duplicate_outcome': raw['checkpoints'][1]['outcomes'][0]['id'] = 'fill'
    with pytest.raises(ValueError):
        validate_checkpoints('t', 'run', TASK, raw)


def test_planner_only_sees_task_and_each_branch_is_expanded_separately():
    calls = []
    assets = {'initial': {'role': 'initial_asset', 'path': '/initial.txt',
                         'sha256': 'a' * 64, 'observed_text': 'Source content'},
              'final': {'role': 'final_artifact', 'path': '/final.txt',
                        'sha256': 'b' * 64, 'observed_text': 'Output content'}}

    def model(prompt, packet, role):
        calls.append((role, packet))
        if role == 'mam_acceptance_checkpoints':
            assert set(packet) == {'task_id', 'run_id', 'task_instruction'}
            return _plan()
        if role.startswith('mam_atomic_acceptance_decomposition:'):
            checkpoint = packet['checkpoint']
            assert 'previous' not in packet and 'branches' not in packet
            assert packet['artifact_sources'][0]['observed_text'] == 'Source content'
            return {'requirements': [_leaf(str(i), o) for i, o in enumerate(checkpoint['outcomes'])],
                    'relations': [], 'limitations': []}
        assert role == 'mam_acceptance_tree_coverage'
        assert 'artifact_sources' not in packet
        return {'coverage_state': 'PROVISIONAL_COVERED', 'issues': [], 'limitations': []}

    result, raw, _ = decompose_acceptance_tree('t', 'run', TASK, assets, model)
    assert len(calls) == 4  # plan, two expansions, compact coverage audit
    assert [x['id'] for x in result['root']['children']] == ['prepare', 'deliver']
    assert {i['id'] for i in result['items']} == {'prepare/0', 'deliver/0', 'deliver/1'}
    assert result['root']['children'][1]['outcome_coverage']['submit'] == ['deliver/1']
    assert result['completion_claim_allowed'] is False
    assert result['coverage']['independently_verified'] is False


@pytest.mark.parametrize('error', ['other_branch', 'guardrail_only', 'missing_submit'])
def test_leaves_cannot_drift_to_other_branch_or_replace_primary_outcome_with_guardrail(error):
    checkpoint = validate_checkpoints('t', 'run', TASK, _plan())['checkpoints'][1]
    rows = [_leaf(str(i), o) for i, o in enumerate(checkpoint['outcomes'])]
    if error == 'other_branch': rows[0]['outcome_ids'] = ['fill']
    if error == 'guardrail_only': rows[-1]['item_role'] = 'GUARDRAIL'
    if error == 'missing_submit': rows = rows[:1]
    with pytest.raises(ValueError, match='outcome'):
        validate_acceptance_candidates('t', 'run', [Source('task_instruction', TASK)], {},
                                       {'requirements': rows, 'relations': []}, checkpoint=checkpoint)


def test_alternatives_and_conditions_between_checkpoints_remain_explicit():
    task = 'Use email or SMS. If registered, verify address.'
    cps = []
    for identity, quote, kind in [('email', 'email', 'OBLIGATION'), ('sms', 'SMS', 'OBLIGATION'),
                                  ('guard', 'registered', 'CONDITION'), ('verify', 'verify address', 'OBLIGATION')]:
        cps.append({'id': identity, 'title': quote, 'target': quote, 'predicate': quote,
                    'kind': kind, 'task_scope_quote': quote,
                    'grouping_reason': 'Independent channel or guard.',
                    'outcomes': [{'id': 'o_' + identity, 'description': quote, 'task_quote': quote,
                                  'action': quote, 'target_scope': quote, 'expected_result': quote}]})
    raw = {'checkpoints': cps, 'relations': [
        {'id': 'choice', 'kind': 'OR', 'members': ['email', 'sms'],
         'source_refs': [{'source_id': 'task_instruction', 'quote': 'email or SMS'}]},
        {'id': 'condition', 'kind': 'IF', 'members': ['guard', 'verify'],
         'source_refs': [{'source_id': 'task_instruction', 'quote': 'If registered, verify address'}]}]}
    result = validate_checkpoints('t', 'run', task, raw)
    assert [r['kind'] for r in result['relations']] == ['OR', 'IF']
    bad = deepcopy(raw)
    bad['relations'][0]['members'] = ['choice', 'sms']
    with pytest.raises(ValueError, match='Cyclic'):
        validate_checkpoints('t', 'run', task, bad)


def test_coverage_gaps_are_reported_without_claiming_full_completion():
    def model(prompt, packet, role):
        if role == 'mam_acceptance_checkpoints': return _plan(grouped=True)
        if role.startswith('mam_atomic_acceptance_decomposition'):
            return {'requirements': [_leaf(str(i), o) for i, o in enumerate(packet['checkpoint']['outcomes'])],
                    'relations': []}
        return {'coverage_state': 'UNKNOWN', 'issues': [
            {'kind': 'MISSING_OUTCOME', 'task_quote': 'submit the application',
             'checkpoint_id': 'prepare', 'item_id': None, 'reason': 'Submission needs more specific checking.'}],
             'limitations': []}

    result, _, _ = decompose_acceptance_tree('t', 'run', TASK, {}, model)
    assert result['coverage']['state'] == 'UNKNOWN'
    assert result['coverage']['issues'][0]['kind'] == 'MISSING_OUTCOME'
    assert result['completion_claim_allowed'] is False
