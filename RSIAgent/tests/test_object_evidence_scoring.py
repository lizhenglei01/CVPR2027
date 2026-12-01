from copy import deepcopy
from hashlib import sha256

import pytest

from mam.contextual_evidence_graph import make_source_bundle
from mam.object_evidence_scoring import calculate_object_support, fingerprint, validate_object_analysis


def fixture(shared_source=False):
    assets = {}
    for identity in ['source_a', 'source_b']:
        text = 'One source fact' if shared_source else identity + ' fact'
        assets[identity] = {'role': 'initial_asset', 'sha256': sha256(text.encode()).hexdigest(),
            'observed_text': '[record] ' + text, 'elements': [{'location': 'record', 'text': text}]}
    bundle = make_source_bundle('t', 'run', 'Apply the policy.', assets)
    ref = {'source_id': 'task_instruction', 'quote': 'Apply the policy.'}
    graph = {'run_id': 'run', 'source_bundle_sha256': fingerprint(bundle),
        'nodes': [{'id': 'a', 'type': 'ENTITY'}, {'id': 'b', 'type': 'ENTITY'},
                  {'id': 'context', 'type': 'EVENT'}, {'id': 'report', 'type': 'ENTITY'}],
        'edges': [{'id': 'a_context', 'from': 'a', 'to': 'context', 'relation': 'ASSOCIATED_WITH',
                    'source_refs': [ref]},
                  {'id': 'b_context', 'from': 'b', 'to': 'context', 'relation': 'ASSOCIATED_WITH',
                    'source_refs': [ref]}]}
    objects = []
    for identity in ['a', 'b']:
        objects.append({'id': identity, 'target_node_id': identity, 'judgment_group': 'policy_choice',
            'question': 'Which policy alternative applies?',
            'hypotheses': [{'id': 'yes', 'statement': 'Alternative applies'},
                           {'id': 'no', 'statement': 'Alternative does not apply'}],
            'evidence': [{'id': 'e', 'source_ref': {'source_id': 'source_' + identity, 'location': 'record',
                'quote': assets['source_' + identity]['elements'][0]['text']},
                'strengths': [{'hypothesis_id': 'yes', 'strength': 1 if identity == 'a' else .5,
                               'reason': 'A conditional source assessment'},
                              {'hypothesis_id': 'no', 'strength': .5,
                               'reason': 'The alternative interpretation also has support'}]}],
            'related_objects': [], 'missing_evidence': []})
    for obj, peer in [(objects[0], 'b'), (objects[1], 'a')]:
        obj['related_objects'] = [{'object_id': peer, 'relation_type': 'SHARED_EVENT',
            'context_node_id': 'context', 'relation_edge_ids': ['a_context', 'b_context'],
            'hypothesis_map': [{'own_hypothesis_id': 'yes', 'related_hypothesis_id': 'yes'},
                               {'own_hypothesis_id': 'no', 'related_hypothesis_id': 'no'}],
            'reason': 'Both objects participate in this concrete context.'}]
    return bundle, graph, {'objects': objects, 'limitations': []}


def rows(result): return {o['id']: o for o in result['objects']}


def test_separate_sources_add_and_both_hypotheses_receive_their_own_scores():
    bundle, graph, raw = fixture()
    result = calculate_object_support(validate_object_analysis(bundle, graph, raw))
    a, b = rows(result)['a'], rows(result)['b']
    assert a['scores']['yes']['total'] == 1.25
    assert b['scores']['yes']['total'] == 1.0
    assert a['scores']['no']['total'] == b['scores']['no']['total'] == .75
    assert a['fact_confirmed'] is False and a['status'] == 'PREFERRED_HYPOTHESIS'


def test_same_original_source_cannot_be_counted_twice_via_peers():
    bundle, graph, raw = fixture(shared_source=True)
    result = rows(calculate_object_support(validate_object_analysis(bundle, graph, raw)))
    assert result['a']['scores']['yes']['total'] == 1
    assert result['b']['scores']['yes']['total'] == .5
    assert result['b']['scores']['yes']['dedup_audit']


def test_mutual_relations_transfer_only_self_scores_without_loop_amplification():
    bundle, graph, raw = fixture()
    analysis = validate_object_analysis(bundle, graph, raw)
    result = rows(calculate_object_support(analysis))
    # a receives half of b's .5 SELF, not half of b's final 1.0.
    assert result['a']['scores']['yes']['transfer_score_after_dedup'] == .25
    assert calculate_object_support(analysis) == calculate_object_support(analysis)


def test_external_origin_is_half_weight_and_unknown_origin_is_not_invented():
    bundle, graph, raw = fixture()
    bundle['sources']['source_a']['origin'] = 'OTHER'
    bundle['sources']['source_b']['origin'] = 'UNKNOWN'
    graph['source_bundle_sha256'] = fingerprint(bundle)
    analysis = validate_object_analysis(bundle, graph, raw)
    result = rows(calculate_object_support(analysis, coefficient=0))
    assert result['a']['scores']['yes']['self_score'] == .5
    assert result['b']['scores']['yes']['self_score'] == 0
    assert result['b']['status'] == 'UNKNOWN'


@pytest.mark.parametrize('mode', ['report', 'task', 'temporal', 'wrong_group', 'opposite_hypothesis'])
def test_unrelated_or_misaligned_peers_are_blocked_without_losing_self_evidence(mode):
    bundle, graph, raw = fixture()
    if mode in {'report', 'task'}:
        graph['nodes'][2]['type'] = 'ENTITY' if mode == 'report' else 'TASK_CONTEXT'
    if mode == 'temporal': graph['edges'][0]['relation'] = 'TEMPORALLY_ASSOCIATED'
    if mode == 'wrong_group': raw['objects'][1]['judgment_group'] = 'a_different_question'
    if mode == 'opposite_hypothesis':
        for o in raw['objects']:
            o['related_objects'][0]['hypothesis_map'][0]['related_hypothesis_id'] = 'no'
    graph['source_bundle_sha256'] = fingerprint(bundle)
    analysis = validate_object_analysis(bundle, graph, raw)
    assert analysis['validation_errors']
    result = rows(calculate_object_support(analysis))
    assert result['a']['scores']['yes']['total'] == 1
    assert result['b']['scores']['yes']['total'] == .5


def test_bad_quote_does_not_discard_the_other_objects_or_create_negative_proof():
    bundle, graph, raw = fixture()
    raw['objects'][0]['evidence'][0]['source_ref']['quote'] = 'Invented source content'
    analysis = validate_object_analysis(bundle, graph, raw)
    assert len(analysis['objects']) == 2 and len(analysis['validation_errors']) == 1
    result = rows(calculate_object_support(analysis, coefficient=0))
    assert result['a']['status'] == 'UNKNOWN' and result['a']['selected'] is None
    assert result['b']['scores']['yes']['self_score'] == .5


@pytest.mark.parametrize('strength', [.3, 2, True])
def test_model_strength_is_restricted_to_the_three_agreed_values(strength):
    bundle, graph, raw = fixture()
    raw['objects'][0]['evidence'][0]['strengths'][0]['strength'] = strength
    analysis = validate_object_analysis(bundle, graph, raw)
    assert analysis['validation_errors'] and analysis['objects']['a']['evidence'] == []


def test_document_bridge_to_a_real_event_cannot_launder_task_co_membership():
    bundle, graph, raw = fixture()
    for e in graph['edges']: e['to'] = 'report'
    graph['edges'].append({'id': 'bridge', 'from': 'report', 'to': 'context',
                           'relation': 'ASSOCIATED_WITH', 'source_refs': graph['edges'][0]['source_refs']})
    for o in raw['objects']:o['related_objects'][0]['relation_edge_ids'].append('bridge')
    analysis = validate_object_analysis(bundle, graph, raw)
    assert all(not o['relations'] for o in analysis['objects'].values())


def test_missing_requested_object_and_changed_snapshot_are_explicit_errors():
    bundle, graph, raw = fixture()
    with pytest.raises(ValueError, match='omitted'):
        validate_object_analysis(bundle, graph, raw, requested_ids=['missing'])
    bundle['sources']['source_a']['observed_text'] += 'changed'
    with pytest.raises(ValueError, match='snapshot differ'):
        validate_object_analysis(bundle, graph, raw)
