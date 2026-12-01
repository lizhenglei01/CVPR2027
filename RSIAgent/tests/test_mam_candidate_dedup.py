from copy import deepcopy

import pytest

from mam.candidate_dedup import (apply_duplicate_groups, history_with_duplicate_aliases,
                                 explicit_edit_groups, possible_duplicates, target_scopes)
from mam.attribution import candidate_validation_queue


def row(identity, target='form.email', value='new@example.test'):
    return {'id': identity, 'statement': 'A possible record correction.',
            'mechanism': identity + ' phrasing of the cause.', 'target_field': target,
            'alternative_value': value, 'hypothesis_status': 'UNRESOLVED',
            'evidence': ['Observed record value.'], 'contrary_evidence': [],
            'unresolved_facts': ['Whether the trial improves the result.'],
            'expected_decision_change': identity + ' phrasing of the same edit.',
            'validation_plan': {'action': 'Edit one field.', 'supports_if': 'Improved.',
                                'refutes_if': 'No improvement.'},
            'origins': [{'expert_id': identity}]}


def group(*ids, representative=None, **overrides):
    return {'member_ids': list(ids), 'representative_id': representative or ids[0],
            'same_action': True, 'same_preconditions': True, 'same_invariants': True,
            'reason': 'The same field receives the same value under the same conditions.',
            **overrides}


def test_paraphrased_causes_share_one_trial_without_losing_evidence_or_originals():
    a, b = row('a'), row('b')
    b['evidence'] = ['Another observed fact.']
    original = deepcopy([a, b])
    rows, audit = apply_duplicate_groups([a, b], {'groups': [group('a', 'b', representative='b')]})
    assert [a, b] == original
    assert len(rows) == 1 and audit['output_count'] == 1
    assert rows[0]['statement'] == b['statement']
    assert rows[0]['equivalent_candidates'] == original
    assert rows[0]['dedup_member_ids'] == ['a', 'b']
    assert set(rows[0]['evidence']) == {'Observed record value.', 'Another observed fact.'}
    assert rows[0]['deduplication']['semantic_equivalence_proven'] is False


@pytest.mark.parametrize('values', [(1, 2), (1, '1'), (None, ''),
                                  ({'x': 1}, {'x': 2}), ([1, 2], [2, 1])])
def test_model_cannot_collapse_different_or_differently_typed_values(values):
    rows, audit = apply_duplicate_groups([row('a', value=values[0]), row('b', value=values[1])],
                                         {'groups': [group('a', 'b')]})
    assert len(rows) == 2
    assert audit['rejected_groups'][0]['reason'] == 'different_or_unspecified_replacement_values'


def test_missing_value_cannot_be_merged_with_explicit_clear():
    a, b = row('a', value=None), row('b', value=None)
    del b['alternative_value']
    rows, audit = apply_duplicate_groups([a, b], {'groups': [group('a', 'b')]})
    assert len(rows) == 2 and audit['rejected_groups']


@pytest.mark.parametrize('targets', [
    ('form.email', 'form.name'),
    ('/a/report.xlsx!Main!D2', '/b/report.xlsx!Main!D2'),
    ('report.xlsx!Main!D2', 'report.xlsx!Other!D2'),
    ('report.xlsx!D2:D4', 'report.xlsx!D2:D5'),
])
def test_different_objects_sheets_and_target_extents_cannot_merge(targets):
    rows, audit = apply_duplicate_groups([row('a', targets[0]), row('b', targets[1])],
                                         {'groups': [group('a', 'b')]})
    assert len(rows) == 2
    assert audit['rejected_groups'][0]['reason'] == 'different_or_ambiguous_targets'


def test_cell_order_range_and_unambiguous_sheet_qualification_normalize():
    a = row('a', 'report.xlsx!Main.D2,D3,D4')
    b = row('b', 'Delivered report.xlsx: D2:D4')
    assert possible_duplicates([a, b])
    scopes = target_scopes([a, b])
    assert scopes['a'] == scopes['b']
    rows, _ = apply_duplicate_groups([a, b], {'groups': [group('a', 'b')]})
    assert len(rows) == 1


def test_ambiguous_missing_sheet_is_not_assumed_to_be_default_sheet():
    rows = [row('a', 'report.xlsx!D2'), row('b', 'report.xlsx!Main!D2'),
            row('c', 'report.xlsx!Other!D2')]
    out, audit = apply_duplicate_groups(rows, {'groups': [group('a', 'b')]})
    assert len(out) == 3 and audit['rejected_groups']


@pytest.mark.parametrize('override', [{'same_action': False}, {'same_preconditions': False},
                                     {'same_invariants': False}, {'representative_id': 'invented'}])
def test_different_tests_and_unverified_equivalence_stay_separate(override):
    rows, audit = apply_duplicate_groups([row('a'), row('b')],
                                         {'groups': [group('a', 'b', **override)]})
    assert len(rows) == 2 and audit['rejected_groups']


def test_invalid_and_overlapping_proposals_do_not_drop_candidates():
    rows, audit = apply_duplicate_groups([row('a'), row('b'), row('c')], {'groups': [
        group('a', 'missing'), group('a', 'b'), group('b', 'c')]})
    assert len(rows) == 2
    covered = {identity for r in rows for identity in r.get('dedup_member_ids', [r['id']])}
    assert covered == {'a', 'b', 'c'}
    assert len(audit['rejected_groups']) == 2


def test_original_member_history_excludes_shared_trial_without_mutating_history():
    rows, _ = apply_duplicate_groups([row('a'), row('b')], {'groups': [group('a', 'b')]})
    history = [{'candidate_id': 'b', 'validation_performed': True, 'trial_id': 'performed'}]
    saved = deepcopy(history)
    expanded = history_with_duplicate_aliases(rows, history)
    assert history == saved
    assert not candidate_validation_queue({'candidate_hypotheses': rows}, expanded)


def test_conflicting_status_and_contrary_evidence_never_use_majority():
    a, b = row('a'), row('b')
    a['hypothesis_status'] = 'SUPPORTED'
    b['contrary_evidence'] = ['An opposing observation.']
    out, _ = apply_duplicate_groups([a, b], {'groups': [group('a', 'b')]})
    assert out[0]['hypothesis_status'] == 'UNRESOLVED'
    assert out[0]['contrary_evidence'] == b['contrary_evidence']


def test_shared_trial_ids_are_stable_for_frozen_members_across_order_changes():
    first, _ = apply_duplicate_groups([row('a'), row('b')], {'groups': [group('a', 'b')]})
    second, _ = apply_duplicate_groups([row('b'), row('a')], {'groups': [group('b', 'a')]})
    assert first[0]['id'] == second[0]['id']


def test_two_independent_conditions_do_not_receive_colliding_trial_ids():
    rows = [row('a'), row('b'), row('c'), row('d')]
    out, _ = apply_duplicate_groups(rows, {'groups': [group('a', 'b'), group('c', 'd')]})
    assert len(out) == 2 and out[0]['id'] != out[1]['id']


def test_same_isolated_single_value_edit_groups_without_model_despite_later_review_wording():
    a, b, c = row('a'), row('b'), row('c', value='other@example.test')
    for item in (a, b, c):
        item['trial_priority'] = {'trial_mode': 'single_value_edit',
                                  'fact_dependency': 'test_outcome', 'current_target': True}
    b['validation_plan']['action'] += ' Then obtain an independent review.'
    proposal = explicit_edit_groups([a, b, c], isolated_execution_trial=True)
    out, _ = apply_duplicate_groups([a, b, c], proposal)
    assert len(out) == 2
    assert len(out[0]['equivalent_candidates']) == 2
    assert out[0]['deduplication']['semantic_equivalence_model_proposed'] is False
    assert out[1]['alternative_value'] == c['alternative_value']
    assert not explicit_edit_groups([a, b], isolated_execution_trial=False)['groups']


@pytest.mark.parametrize('change', [
    {'fact_dependency': 'external_state'}, {'fact_dependency': 'existing_artifact'},
    {'current_target': False}, {'trial_mode': 'inspect_existing'}])
def test_automatic_edit_groups_require_ready_single_value_trial(change):
    a, b = row('a'), row('b')
    for item in (a, b):
        item['trial_priority'] = {'trial_mode': 'single_value_edit',
                                  'fact_dependency': 'test_outcome', 'current_target': True}
    b['trial_priority'].update(change)
    assert not explicit_edit_groups([a, b], isolated_execution_trial=True)['groups']
