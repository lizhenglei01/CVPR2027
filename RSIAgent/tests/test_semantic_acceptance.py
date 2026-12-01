"""Ambiguity gating and lossless unions never turn agreement into truth."""
from copy import deepcopy

import pytest

from mam.semantic_acceptance import (expand_semantic_checkpoint, union_candidates,
                                      validate_ambiguity)
from mam.acceptance_tree import _audit, decompose_acceptance_tree


TASK = 'Make the report suitable.'
CP = {'id': 'cp', 'title': 'Suitable report', 'target': 'Report', 'predicate': TASK,
      'kind': 'OBLIGATION', 'task_scope_quote': TASK,
      'outcomes': [{'id': 'o', 'description': TASK, 'task_quote': TASK,
                    'action': 'Make suitable', 'target_scope': 'Report', 'expected_result': 'Suitable'}]}


def _analysis(state='AMBIGUOUS'):
    return {'state': state, 'task_quote': TASK, 'reason': 'Acceptance boundary needs interpretation.',
            'hypotheses': ([] if state != 'AMBIGUOUS' else [
                {'id': 'h1', 'interpretation': 'Suitability concerns one property.',
                 'acceptance_boundary': 'Property A only', 'task_quote': TASK},
                {'id': 'h2', 'interpretation': 'Suitability additionally concerns another sourced property.',
                 'acceptance_boundary': 'Properties A and B', 'task_quote': TASK}]),
            'limitations': []}


def _candidate(identity, hypothesis):
    return {'id': identity, 'target': 'Report', 'predicate': 'A property',
            'outcome_ids': ['o'], 'item_role': 'PRIMARY', 'basis_type': 'INFERRED',
            'source_refs': [{'source_id': 'task_instruction', 'start': 0, 'end': len(TASK), 'quote': TASK}],
            'task_scope_ref': {'source_id': 'task_instruction', 'start': 0, 'end': len(TASK), 'quote': TASK},
            'derivation': 'Source-supported candidate', 'evidence_needed': 'Read artifact',
            'status': 'UNKNOWN', 'applicability': 'UNKNOWN', 'evidence_ids': [],
            'applicability_questions': ['Does it apply?'], 'alternative_interpretations': ['It may not apply.'],
            'hypothesis_ids': [hypothesis]}


@pytest.mark.parametrize('state', ['CLEAR', 'UNKNOWN'])
def test_clear_and_unknown_cannot_sneak_in_multiple_interpretations(state):
    raw = _analysis()
    raw['state'] = state
    with pytest.raises(ValueError, match='Only ambiguous'):
        validate_ambiguity(TASK, raw)
    assert validate_ambiguity(TASK, _analysis(state))['hypotheses'] == []


def test_duplicate_or_unquoted_interpretations_are_rejected():
    raw = _analysis()
    raw['hypotheses'][1]['interpretation'] = raw['hypotheses'][0]['interpretation']
    with pytest.raises(ValueError, match='duplicate'):
        validate_ambiguity(TASK, raw)
    raw = _analysis()
    raw['hypotheses'][0]['task_quote'] = 'This was never requested.'
    with pytest.raises(ValueError, match='Source quote'):
        validate_ambiguity(TASK, raw)


def test_omitted_candidates_survive_merge_and_consensus_never_confirms_applicability():
    variants = [_candidate('h1/a', 'h1'), _candidate('h2/a', 'h2'), _candidate('h2/b', 'h2')]
    groups = {'groups': [{'id': 'same', 'target': 'Report', 'label': 'Shared property',
                          'member_ids': ['h1/a', 'h2/a'], 'reason': 'Same property'}]}
    merged, errors = union_candidates(variants, ['h1', 'h2'], groups)
    assert len(merged) == 2
    assert {v['id'] for x in merged for v in x['variants']} == {x['id'] for x in variants}
    shared = next(x for x in merged if x['shared_by_all_hypotheses'])
    assert shared['support_count'] == 2
    assert shared['status'] == shared['applicability'] == 'UNKNOWN'
    assert any('h2/b' in x for x in errors)


def test_bad_merge_falls_back_to_originals_instead_of_dropping_evidence():
    variants = [_candidate('h1/a', 'h1'), _candidate('h2/a', 'h2')]
    groups = {'groups': [{'id': 'invalid', 'target': 'Report', 'label': 'Wrong',
                          'member_ids': ['made_up_id'], 'reason': 'Unsupported'}]}
    merged, errors = union_candidates(variants, ['h1', 'h2'], groups)
    assert len(merged) == len(variants) and errors
    assert [x['variants'][0]['id'] for x in merged] == ['h1/a', 'h2/a']


def test_clear_branch_uses_one_direct_expansion_and_never_calls_merge():
    calls = []

    def model(prompt, packet, role):
        calls.append(role)
        if role.startswith('mam_acceptance_ambiguity'):
            assert set(packet) == {'task_instruction', 'checkpoint', 'initial_sources'}
            return _analysis('CLEAR')
        assert role == 'mam_atomic_acceptance_decomposition'
        return {'requirements': [_leaf('r1')], 'relations': []}

    result, _, _ = expand_semantic_checkpoint('t', 'run', TASK, {}, CP, model)
    assert len(calls) == 2
    assert result['semantic_analysis']['state'] == 'CLEAR'


def test_ambiguity_detector_sees_initial_references_but_not_final_outcomes():
    assets = {'initial': {'role': 'initial_asset', 'sha256': 'a' * 64,
                           'path': '/initial.txt', 'observed_text': 'Reference properties'},
              'final': {'role': 'final_artifact', 'sha256': 'b' * 64,
                        'path': '/final.txt', 'observed_text': 'Outcome must not shape interpretations'}}

    def model(prompt, packet, role):
        if role.startswith('mam_acceptance_ambiguity'):
            assert len(packet['initial_sources']) == 1
            assert packet['initial_sources'][0]['observed_text'] == 'Reference properties'
            assert 'Outcome must not shape interpretations' not in str(packet)
            return _analysis('CLEAR')
        return {'requirements': [_leaf('r1')], 'relations': []}

    result, _, _ = expand_semantic_checkpoint('t', 'run', TASK, assets, CP, model)
    assert result['semantic_analysis']['state'] == 'CLEAR'


def _leaf(identity):
    return {'id': identity, 'kind': 'OBLIGATION', 'basis_type': 'EXPLICIT',
            'target': 'Report', 'predicate': TASK, 'task_scope_quote': TASK,
            'source_refs': [{'source_id': 'task_instruction', 'quote': TASK}],
            'evidence_needed': 'Read final report', 'item_role': 'PRIMARY', 'outcome_ids': ['o']}


def test_interpretations_expand_separately_and_union_has_no_cross_hypothesis_and():
    calls = []

    def model(prompt, packet, role):
        calls.append(role)
        if role.startswith('mam_acceptance_ambiguity'): return _analysis()
        if role.startswith('mam_atomic_acceptance_decomposition'):
            h = packet['checkpoint']['interpretation_hypothesis']
            assert 'previous' not in packet and 'other_candidates' not in packet
            assert h['id'] in {'h1', 'h2'}
            return {'requirements': [_leaf('r')], 'relations': []}
        assert role.startswith('mam_acceptance_union')
        return {'groups': [{'id': 'g', 'label': TASK, 'target': 'Report',
                            'member_ids': ['h1/r', 'h2/r'], 'reason': 'Equivalent tests'}]}

    result, _, _ = expand_semantic_checkpoint('t', 'run', TASK, {}, CP, model)
    assert len(calls) == 4
    assert len(result['items']) == 1 and result['original_variant_count'] == 2
    assert result['relations'] == []
    assert result['items'][0]['applicability'] == 'UNKNOWN'
    assert result['completion_claim_allowed'] is False


def test_coverage_audit_can_point_to_relation_without_losing_the_issue():
    branches = [{'id': 'cp', 'items': [{'id': 'cp/r1'}],
                 'relations': [{'id': 'cp/rel', 'kind': 'AND', 'members': ['x', 'y']}]}]
    reply = {'coverage_state': 'UNKNOWN', 'issues': [{'kind': 'RELATION_ISSUE',
              'task_quote': TASK, 'checkpoint_id': 'cp', 'item_id': 'cp/rel',
              'reason': 'An inferred candidate relation needs applicability review.'}]}
    result = _audit(TASK, branches, [], reply)
    assert result['state'] == 'UNKNOWN' and result['audit_errors'] == []
    assert result['issues'][0]['relation_id'] == 'cp/rel'
    assert result['issues'][0]['item_id'] is None


def test_semantic_tree_keeps_interpretations_and_union_provenance():
    def model(prompt, packet, role):
        if role == 'mam_acceptance_checkpoints':
            return {'checkpoints': [{**CP, 'grouping_reason': 'One target and purpose.'}],
                    'relations': [], 'limitations': []}
        if role.startswith('mam_acceptance_ambiguity:'): return _analysis()
        if role.startswith('mam_atomic_acceptance_decomposition'):
            return {'requirements': [_leaf('r')], 'relations': []}
        if role.startswith('mam_acceptance_union:'):
            return {'groups': [{'id': 'g', 'label': TASK, 'target': 'Report',
                                'member_ids': ['h1/r', 'h2/r'], 'reason': 'Same property'}]}
        assert role == 'mam_acceptance_tree_coverage'
        assert 'Union of hypotheses' in packet['candidate_set_semantics']
        return {'coverage_state': 'PROVISIONAL_COVERED', 'issues': [], 'limitations': []}

    result, _, _ = decompose_acceptance_tree('t', 'run', TASK, {}, model, semantic=True)
    branch = result['root']['children'][0]
    assert result['schema'] == 'semantic_atomic_acceptance_tree_v1'
    assert branch['semantic_analysis']['state'] == 'AMBIGUOUS'
    assert branch['items'][0]['id'] == 'cp/u1'
    assert branch['items'][0]['hypothesis_ids'] == ['h1', 'h2']
    assert len(branch['items'][0]['variants']) == 2
    assert branch['items'][0]['applicability'] == 'UNKNOWN'
    assert result['relations'] == [] and result['completion_claim_allowed'] is False
