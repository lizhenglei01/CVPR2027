"""Uncertain directions in notes survive applicability review as candidates."""
from copy import deepcopy

import pytest

from mam.acceptance_decomposition import validate_acceptance_candidates
from mam.acceptance_review import apply_candidate_review, review_acceptance_candidates
from mam.requirement_ledger import Source


TASK = 'Match the new panel to the reference panel.'


def fixture():
    assets = {'initial': {'role': 'initial_asset', 'observed_text': '[object:1] interactive true',
                          'elements': [{'location': 'object:1', 'text': 'interactive true'}]}}
    raw = {'requirements': [{'id': 'r1', 'kind': 'OBLIGATION', 'basis_type': 'INFERRED',
        'target': 'New panel', 'predicate': 'Match panel appearance',
        'evidence_needed': 'Read panel properties', 'task_scope_quote': TASK,
        'source_refs': [{'source_id': 'initial', 'location': 'object:1', 'quote': 'interactive true'}],
        'derivation': 'Task asks to match a reference panel.',
        'applicability_questions': ['Is matching broader than appearance?'],
        'alternative_interpretations': ['Interaction behavior is not necessarily required.']}],
        'relations': [], 'limitations': []}
    sources = [Source('task_instruction', TASK), Source('initial', assets['initial']['observed_text'], 'initial_asset')]
    result = validate_acceptance_candidates('t', 'run', sources, assets, raw)
    return result, assets, raw['requirements'][0]


def decision(identity, value='UNCERTAIN'):
    return {'candidate_id': identity, 'decision': value,
            'reason': 'The task and reference provide context, but the scope needs review.',
            'source_refs': [{'source_id': 'task_instruction', 'quote': TASK}]}


@pytest.mark.parametrize('value,retained', [('CONFIRMED', 1), ('UNCERTAIN', 1), ('EXCLUDED', 0)])
def test_retention_is_separate_from_completion(value, retained):
    result, assets, _ = fixture()
    original = deepcopy(result)
    revised = apply_candidate_review(result, TASK, assets, {'decisions': [decision('r1', value)]})
    assert len(revised['items']) == retained
    assert len(revised['excluded_items']) == 1 - retained
    row = (revised['items'] + revised['excluded_items'])[0]
    assert row['status'] == row['applicability'] == 'UNKNOWN'
    assert row['candidate_review']['semantic_correctness_independently_verified'] is False
    assert revised['coverage']['state'] == 'UNKNOWN'
    assert revised['completion_claim_allowed'] is False
    assert result == original


@pytest.mark.parametrize('mode', ['missing', 'duplicate', 'bad_quote', 'wrong_state'])
def test_invalid_review_cannot_remove_candidate(mode):
    result, assets, _ = fixture()
    d = decision('r1', 'EXCLUDED')
    replies = [d]
    if mode == 'missing': replies = []
    if mode == 'duplicate': replies.append(deepcopy(d))
    if mode == 'bad_quote': d['source_refs'][0]['quote'] = 'Invented instruction'
    if mode == 'wrong_state': d['decision'] = 'VIOLATED'
    revised = apply_candidate_review(result, TASK, assets, {'decisions': replies})
    assert len(revised['items']) == 1
    assert revised['items'][0]['candidate_review']['decision'] == 'UNCERTAIN'
    assert revised['candidate_review']['validation_errors']


def test_uncertain_note_can_become_independent_source_grounded_candidate():
    result, assets, row = fixture()
    new = {**row, 'id': 'r2', 'parent_candidate_id': 'r1',
           'predicate': 'Consider matching interaction behavior',
           'note_quote': 'Interaction behavior is not necessarily required.'}
    revised = apply_candidate_review(result, TASK, assets,
        {'additional_candidates': [new], 'decisions': [decision('r1', 'CONFIRMED'), decision('r2')]})
    assert len(revised['items']) == 2
    assert revised['items'][1]['origin'] == 'recovered_from_candidate_note'
    assert revised['items'][1]['candidate_review']['decision'] == 'UNCERTAIN'
    assert revised['candidate_review']['added_count'] == 1
    assert revised['candidate_review']['validation_errors'] == []


@pytest.mark.parametrize('mode', ['invented_note', 'final_only', 'forged_status'])
def test_recovery_does_not_allow_invented_or_unanchored_requirements(mode):
    result, assets, row = fixture()
    new = {**row, 'id': 'r2', 'parent_candidate_id': 'r1',
           'note_quote': row['alternative_interpretations'][0]}
    if mode == 'invented_note': new['note_quote'] = 'A nonexistent unresolved direction'
    if mode == 'final_only': new['source_refs'] = [{'source_id': 'task_instruction', 'quote': TASK}]
    if mode == 'forged_status': new['status'] = 'VIOLATED'
    revised = apply_candidate_review(result, TASK, assets,
        {'additional_candidates': [new], 'decisions': [decision('r1')]})
    assert len(revised['items']) == 1
    assert revised['candidate_review']['added_count'] == 0
    assert revised['candidate_review']['validation_errors']


def test_single_review_sees_full_saved_notes_without_redecomposing():
    result, assets, _ = fixture()
    calls = []

    def model(prompt, packet, role):
        calls.append(role)
        assert packet['candidates'][0]['alternative_interpretations']
        assert packet['artifact_sources'][0]['observed_text'] == '[object:1] interactive true'
        assert 'not necessarily required' in prompt
        return {'decisions': [decision('r1')]}

    revised, _, _ = review_acceptance_candidates(result, TASK, assets, model)
    assert calls == ['mam_acceptance_candidate_review']
    assert revised['candidate_review']['retained_count'] == 1


def test_additions_must_trace_to_original_notes_not_newly_invented_notes():
    result, assets, row = fixture()
    first = {**row, 'id': 'r2', 'parent_candidate_id': 'r1',
             'note_quote': row['alternative_interpretations'][0],
             'alternative_interpretations': ['A new note absent from the original extraction.']}
    chained = {**row, 'id': 'r3', 'parent_candidate_id': 'r2',
               'note_quote': first['alternative_interpretations'][0]}
    revised = apply_candidate_review(result, TASK, assets,
        {'additional_candidates': [first, chained],
         'decisions': [decision('r1'), decision('r2')]})
    assert revised['candidate_review']['added_count'] == 1
    assert {x['id'] for x in revised['items']} == {'r1', 'r2'}
    assert revised['candidate_review']['validation_errors']
