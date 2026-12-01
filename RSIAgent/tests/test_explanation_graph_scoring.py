from copy import deepcopy

import pytest

from mam.explanation_graph_scoring import DEFAULT_POLICY, compare_explanation_graphs


def fixture():
    ref = {'source_id': 's', 'start': 0, 'end': 4, 'quote': 'text'}
    graph = {'run_id': 'run', 'nodes': [
        {'id': n, 'type': 'EVENT', 'basis': 'DIRECT_OBSERVATION', 'state': 'UNKNOWN',
         'source_refs': [deepcopy(ref)], 'semantic_relation_verified': False} for n in ['a', 'b', 'c']],
        'edges': [{'id': 'ab', 'from': 'a', 'to': 'b', 'relation': 'PART_OF',
                   'basis': 'MODEL_INFERENCE', 'proposed_state': 'SUPPORTED',
                   'source_refs': [deepcopy(ref)], 'semantic_relation_verified': False},
                  {'id': 'bc', 'from': 'b', 'to': 'c', 'relation': 'PART_OF',
                   'basis': 'DIRECT_OBSERVATION', 'proposed_state': 'SUPPORTED',
                   'source_refs': [deepcopy(ref)], 'semantic_relation_verified': False}],
        'sources': [{'source_id': 's', 'run_id': 'run', 'content_sha256': 'a'*64,
                     'fragments': [deepcopy(ref)]}]}
    target = {'dimension': 'NORMATIVE_CLASSIFICATION', 'predicate': 'required_category', 'subject_ids': ['c']}
    candidates = [{'id': 'h', 'paths': [{'id': 'p', 'seed_node_id': 'a', 'target_node_id': 'c',
                    'steps': [{'edge_id': 'ab'}, {'edge_id': 'bc'}]}]}]
    return graph, target, candidates


def test_context_support_does_not_become_classification_and_product_is_traceable():
    graph, target, candidates = fixture(); original = deepcopy(graph)
    result = compare_explanation_graphs(graph, target, candidates)
    h = result['explanations'][0]; p = h['paths'][0]
    assert h['context_support'] == pytest.approx(.8 * .35 * .8 * .9 * .8)
    assert h['conclusion_support'] == 0 and result['status'] == 'UNKNOWN'
    assert p['steps'][0]['edge_kind'] == 'HYPOTHETICAL'
    assert p['steps'][1]['edge_kind'] == 'DIRECT'
    assert graph == original


def test_duplicate_paths_same_source_and_extra_unrelated_nodes_cannot_raise_support():
    graph, target, candidates = fixture()
    before = compare_explanation_graphs(graph, target, candidates)['explanations'][0]['context_support']
    duplicate = deepcopy(candidates[0]['paths'][0]);duplicate['id'] = 'duplicate'
    candidates[0]['paths'].append(duplicate)
    graph['nodes'].append({**graph['nodes'][0], 'id': 'unrelated'})
    after = compare_explanation_graphs(graph, target, candidates)['explanations'][0]
    assert after['context_support'] == before
    assert after['paths'][0]['source_origins'] == after['paths'][1]['source_origins']


def test_derived_shortcut_uses_its_premise_factors_instead_of_laundering_uncertainty():
    graph, target, candidates = fixture()
    before = compare_explanation_graphs(graph, target, candidates)['explanations'][0]['context_support']
    shortcut = {**graph['edges'][0], 'id': 'ac', 'to': 'c', 'edge_kind': 'DERIVED',
                'derivation': {'rule': 'TRANSITIVE_PART_OF', 'premise_edge_ids': ['ab', 'bc']}}
    graph['edges'].append(shortcut)
    candidates[0]['paths'][0]['steps'] = [{'edge_id': 'ac'}]
    after = compare_explanation_graphs(graph, target, candidates)['explanations'][0]
    assert after['context_support'] == pytest.approx(before)
    assert after['paths'][0]['steps'][0]['edge_kind'] == 'DERIVED'
    assert len(after['paths'][0]['steps'][0]['primitive_factors']) == 2


@pytest.mark.parametrize('mode', ['unknown_edge', 'cycle', 'reverse_implication', 'unanchored', 'wrong_target'])
def test_invalid_paths_receive_no_support(mode):
    graph, target, candidates = fixture()
    path = candidates[0]['paths'][0]
    if mode == 'unknown_edge': path['steps'][0]['edge_id'] = 'missing'
    if mode == 'cycle': path['steps'] += [{'edge_id': 'bc', 'direction': 'reverse'}]
    if mode == 'reverse_implication':
        graph['edges'][0]['relation'] = 'SUPPORTS'
        path['seed_node_id'] = 'b';path['steps'] = [{'edge_id': 'ab', 'direction': 'reverse'}]
    if mode == 'unanchored': graph['nodes'][0]['source_refs'][0]['quote'] = 'fake'
    if mode == 'wrong_target': target['subject_ids'] = ['a']
    result = compare_explanation_graphs(graph, target, candidates)
    assert result['explanations'][0]['context_support'] == 0
    assert result['status'] == 'UNKNOWN'


def test_unverified_scope_and_actual_artifact_labels_do_not_prove_required_labels():
    graph, target, candidates = fixture()
    graph['nodes'][0]['type'] = 'RULE'
    graph['nodes'][0]['scope'] = {'independently_verified': False}
    graph['edges'][0]['relation'] = 'APPLIES_TO'
    graph['nodes'][1]['verified_observation'] = {'value': 'Existing category'}
    assert compare_explanation_graphs(graph, target, candidates)['explanations'][0]['conclusion_support'] == 0


def test_context_preference_is_not_confirmed_and_ties_stay_unknown():
    graph, target, candidates = fixture()
    target['dimension'] = 'CONTEXT_SELECTION'
    result = compare_explanation_graphs(graph, target, candidates)
    assert result['status'] == 'PREFERRED_HYPOTHESIS'
    other = deepcopy(candidates[0]);other['id'] = 'equal'
    assert compare_explanation_graphs(graph, target, candidates + [other])['status'] == 'UNKNOWN'


def test_source_echo_lineage_is_preserved_without_independence_credit():
    graph, target, candidates = fixture()
    graph['sources'].append({'source_id': 'echo', 'run_id': 'run', 'content_sha256': 'b'*64,
                            'parent_source_ids': ['s'], 'fragments': deepcopy(graph['sources'][0]['fragments'])})
    ref = deepcopy(graph['sources'][0]['fragments'][0]);ref['source_id'] = 'echo'
    graph['nodes'][0]['source_refs'] = [ref]
    result = compare_explanation_graphs(graph, target, candidates)
    assert result['explanations'][0]['paths'][0]['source_origins'] == ['a'*64]


def test_weights_are_bounded_and_not_model_supplied():
    graph, target, candidates = fixture()
    policy = deepcopy(DEFAULT_POLICY);policy['transfer']['PART_OF'] = float('nan')
    with pytest.raises(ValueError): compare_explanation_graphs(graph, target, candidates, policy)


def test_verified_entailment_certificate_is_subject_predicate_and_value_specific():
    graph, target, candidates = fixture()
    graph['nodes'][0].update(type='RULE', semantic_relation_verified=True,
                             scope={'independently_verified': True})
    for edge in graph['edges']: edge['semantic_relation_verified'] = True
    graph['edges'][0].update(relation='APPLIES_TO', basis='DIRECT_OBSERVATION',
        verified_entailment={'predicate': 'required_category', 'value': 'A', 'subject_ids': ['c']})
    candidates[0]['value'] = 'A'
    result = compare_explanation_graphs(graph, target, candidates)
    assert result['status'] == 'CONFIRMED_HYPOTHESIS'
    candidates[0]['value'] = 'B'
    assert compare_explanation_graphs(graph, target, candidates)['status'] == 'UNKNOWN'


def test_rule_text_support_does_not_settle_its_scope_or_raise_conclusion_support():
    graph, target, candidates = fixture()
    graph['nodes'][0]['type'] = 'RULE'
    candidates[0]['rule_ids'] = ['a']
    result = compare_explanation_graphs(graph, target, candidates)
    h = result['explanations'][0]
    assert h['rule_statement_support'] == .8
    assert h['conclusion_support'] == 0
