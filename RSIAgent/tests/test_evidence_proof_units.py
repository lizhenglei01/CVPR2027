from copy import deepcopy
from hashlib import sha256

import pytest

from mam.contextual_evidence_graph import make_source_bundle
from mam.object_evidence_scoring import fingerprint, validate_object_analysis
from mam.evidence_proof_units import validate_proof_graph, analyze_proof_units, preview_proof_transfers


def fixture():
    assets = {}
    for name in ('r', 'a', 'b', 'c', 'd'):
        text = f'Literal fact {name}'
        assets[name] = {'role': 'initial_asset', 'sha256': sha256(text.encode()).hexdigest(),
            'observed_text': '[record] ' + text,
            'elements': [{'location': 'record', 'text': text}]}
    bundle = make_source_bundle('generic', 'run', 'Use the provided policy.', assets)
    graph = {'run_id': 'run', 'source_bundle_sha256': fingerprint(bundle),
             'nodes': [{'id': 'obj', 'type': 'ENTITY'}], 'edges': []}
    raw = {'objects': [{'id': 'o', 'target_node_id': 'obj', 'judgment_group': 'policy',
        'question': 'Which alternative applies?', 'hypotheses': [
            {'id': 'yes', 'statement': 'The policy applies'},
            {'id': 'no', 'statement': 'The policy does not apply'}],
        'evidence': [{'id': name, 'source_ref': {'source_id': name, 'location': 'record',
            'quote': f'Literal fact {name}'}, 'strengths': [
                {'hypothesis_id': h, 'strength': 0, 'reason': 'Frozen initial assessment'}
                for h in ('yes', 'no')]} for name in assets], 'related_objects': []}]}
    analysis = validate_object_analysis(bundle, graph, raw)
    facts = [{'id': name, 'subject': 'subject', 'predicate': 'has_' + name,
        'value': 'true', 'scope': 'specified object', 'kind': 'RULE' if name == 'r' else 'FACT',
        'state': 'OBSERVED', 'evidence_keys': ['o/' + name], 'upstream_fact_ids': []}
        for name in assets]
    nodes = [{'id': 'n_' + name, 'kind': 'FACT', 'fact_id': name} for name in assets]
    nodes.append({'id': 'joint', 'kind': 'AND', 'inputs': ['n_r', 'n_a', 'n_b']})
    proof = {'id': 'p', 'object_id': 'o', 'hypothesis_id': 'yes', 'root': 'joint',
             'strength': 1, 'reason': 'The supplied premises jointly entail the conclusion.',
             'missing_premises': []}
    raw_proof = {'facts': facts, 'nodes': nodes, 'proofs': [proof],
                 'coverage': [{'object_id': 'o', 'hypothesis_id': h,
                    'reason': 'Explicit coverage, with or without a complete proof.'} for h in ('yes', 'no')]}
    return bundle, analysis, raw_proof


def audit(bundle, analysis, raw):
    return analyze_proof_units(validate_proof_graph(bundle, analysis, raw))


def test_three_joint_materials_form_one_minimal_proof_not_three_points():
    b, a, raw = fixture()
    result = audit(b, a, raw)
    assert len(result['units']) == 1
    unit = result['units'][0]
    assert unit['support'] == 1 and len(unit['fact_keys']) == 3
    assert unit['minimal'] and len(unit['necessity_tests']) == 3
    assert all(not n['proof_survives_removal'] for n in unit['necessity_tests'])
    assert result['incremental_rewards_applied'] is False


def test_or_preserves_joint_proof_and_independent_direct_authority_as_alternatives():
    b, a, raw = fixture()
    raw['nodes'].append({'id': 'either', 'kind': 'OR', 'inputs': ['joint', 'n_c']})
    raw['proofs'][0]['root'] = 'either'
    result = audit(b, a, raw)
    assert len(result['units']) == 2
    pair = result['dependency_comparisons'][0]
    assert pair['classification'] == 'DISTINCT_BASIS_CANDIDATE'
    assert pair['b_survives_removing_all_a_facts'] and pair['a_survives_removing_all_b_facts']
    assert pair['independence_established'] is False
    assert all(u['minimal'] for u in result['units'])


def test_new_file_repeating_same_fact_does_not_create_new_proof():
    b, a, raw = fixture()
    repeat = deepcopy(raw['facts'][1]); repeat['id'] = 'repeat_a'; repeat['evidence_keys'] = ['o/d']
    raw['facts'].append(repeat)
    raw['nodes'] += [{'id': 'n_repeat', 'kind': 'FACT', 'fact_id': 'repeat_a'},
        {'id': 'joint_repeat', 'kind': 'AND', 'inputs': ['n_r', 'n_repeat', 'n_b']},
        {'id': 'either', 'kind': 'OR', 'inputs': ['joint', 'joint_repeat']}]
    raw['proofs'][0]['root'] = 'either'
    result = audit(b, a, raw)
    assert len(result['units']) == 1 and result['units'][0]['support'] == 1


def test_relabeling_same_joint_proof_does_not_add_support():
    b, a, raw = fixture()
    extra = deepcopy(raw['proofs'][0]); extra['id'] = 'another_id'
    raw['proofs'].append(extra)
    result = audit(b, a, raw)
    assert len(result['units']) == len(result['duplicates']) == 1


@pytest.mark.parametrize('mode', ['unknown', 'refuted', 'gap', 'missing'])
def test_unestablished_necessary_premise_cannot_complete_proof(mode):
    b, a, raw = fixture()
    if mode in {'unknown', 'refuted'}: raw['facts'][1]['state'] = mode.upper()
    elif mode == 'gap':
        raw['nodes'].append({'id': 'gap', 'kind': 'GAP', 'statement': 'Applicability not established'})
        raw['nodes'][-2]['inputs'].append('gap')
    else: raw['proofs'][0]['missing_premises'] = ['Applicability unknown']
    result = audit(b, a, raw)
    assert not result['units'] and len(result['incomplete_proofs']) == 1


def test_shared_rule_does_not_merge_distinct_supporting_fact_sets():
    b, a, raw = fixture()
    raw['nodes'].append({'id': 'other_joint', 'kind': 'AND', 'inputs': ['n_r', 'n_c']})
    extra = deepcopy(raw['proofs'][0]); extra.update(id='p2', root='other_joint')
    raw['proofs'].append(extra)
    result = audit(b, a, raw)
    assert len(result['units']) == 2
    pair = result['dependency_comparisons'][0]
    assert pair['shared_fact_keys'] and not pair['shared_nonrule_fact_keys']
    assert pair['classification'] == 'DISTINCT_BASIS_CANDIDATE'
    assert not pair['b_survives_removing_all_a_facts']
    assert pair['b_survives_removing_a_nonrule_facts']


def test_upstream_repetition_is_not_an_independent_basis():
    b, a, raw = fixture()
    raw['facts'][3]['upstream_fact_ids'] = ['a']
    raw['proofs'][0]['root'] = 'n_a'
    extra = deepcopy(raw['proofs'][0]); extra.update(id='p2', root='n_c')
    raw['proofs'].append(extra)
    pair = audit(b, a, raw)['dependency_comparisons'][0]
    assert pair['shared_upstream_nonrule_fact_keys']
    assert pair['classification'] == 'SHARED_FACT_DEPENDENCY'


def test_superset_not_mistaken_for_an_additional_minimal_support():
    b, a, raw = fixture()
    raw['nodes'] += [{'id': 'larger', 'kind': 'AND', 'inputs': ['joint', 'n_c']},
                     {'id': 'either', 'kind': 'OR', 'inputs': ['joint', 'larger']}]
    raw['proofs'][0]['root'] = 'either'
    assert len(audit(b, a, raw)['units']) == 1


@pytest.mark.parametrize('mode', ['unknown_evidence', 'dangling_node', 'cycle', 'upstream_cycle', 'coverage'])
def test_malformed_dependency_graph_is_rejected(mode):
    b, a, raw = fixture()
    if mode == 'unknown_evidence': raw['facts'][0]['evidence_keys'] = ['made_up']
    elif mode == 'dangling_node': raw['nodes'][-1]['inputs'] = ['not_a_node']
    elif mode == 'cycle': raw['nodes'][-1]['inputs'].append('joint')
    elif mode == 'upstream_cycle':
        raw['facts'][0]['upstream_fact_ids'] = ['a']; raw['facts'][1]['upstream_fact_ids'] = ['r']
    else: raw['coverage'].pop()
    with pytest.raises(ValueError): validate_proof_graph(b, a, raw)


def test_citation_and_run_checks_cannot_be_bypassed_by_valid_model_graph():
    b, a, raw = fixture()
    a['objects']['o']['evidence'][0]['source_ref']['quote'] = 'This was never observed'
    with pytest.raises(ValueError): validate_proof_graph(b, a, raw)
    b, a, raw = fixture(); a['run_id'] = 'other_run'
    with pytest.raises(ValueError): validate_proof_graph(b, a, raw)


def test_and_unit_uses_weakest_required_origin_not_sum_or_strongest():
    b, a, raw = fixture()
    b['sources']['a']['origin'] = 'OTHER'
    e = next(e for e in a['objects']['o']['evidence'] if e['id'] == 'a')
    e.update(origin='OTHER', weight=.5)
    unit = audit(b, a, raw)['units'][0]
    assert unit['source_weight'] == unit['support'] == .5


def test_conflicting_states_for_same_canonical_fact_block_proof():
    b, a, raw = fixture()
    repeat = deepcopy(raw['facts'][1]); repeat.update(id='denied_a', state='REFUTED')
    raw['facts'].append(repeat)
    result = audit(b, a, raw)
    assert result['conflicting_fact_keys'] and not result['units']


def test_enumeration_limit_fails_explicitly_instead_of_claiming_completeness():
    b, a, raw = fixture()
    graph = validate_proof_graph(b, a, raw)
    with pytest.raises(ValueError, match='budget'): analyze_proof_units(graph, max_work=1)


def test_sufficiency_is_only_relative_to_supplied_graph_not_language_completeness():
    b, a, raw = fixture()
    raw['proofs'][0]['root'] = 'n_a'  # A mistaken model might omit a real premise.
    result = audit(b, a, raw)
    assert result['units'] and result['graph_complete_for_language'] is False
    assert result['units'][0]['semantic_completeness_independently_verified'] is False


def transfer_fixture():
    b, a, raw = fixture()
    receiver = deepcopy(a['objects']['o'])
    receiver.update(id='receiver', target_node_id='target2', evidence=[], relations=[])
    a['objects']['receiver'] = receiver
    raw['coverage'] += [{'object_id': 'receiver', 'hypothesis_id': h, 'reason': 'No own proof yet'}
                        for h in ('yes', 'no')]
    ref = {'source_id': 'task_instruction', 'quote': 'Use the provided policy.'}
    g = {'run_id': b['run_id'], 'source_bundle_sha256': fingerprint(b),
        'nodes': [{'id': 'obj', 'type': 'ENTITY'}, {'id': 'target2', 'type': 'ENTITY'},
                  {'id': 'context', 'type': 'EVENT'}],
        'edges': [{'id': oid + '_context', 'from': oid, 'to': 'context',
                   'relation': 'ASSOCIATED_WITH', 'source_refs': [ref]}
                  for oid in ('obj', 'target2')]}
    return b, a, raw, g


def test_joint_proof_transfers_half_point_once_not_per_material():
    b, a, raw, g = transfer_fixture()
    result = preview_proof_transfers(audit(b, a, raw), a, g, b)
    assert len(result['transfers']) == 1
    t = result['transfers'][0]
    assert t['receiver'] == 'receiver' and t['contribution'] == .5
    assert len(t['fact_keys']) == 3
    assert result['recursive_transfer'] is False
    assert result['final_incremental_scores_calculated'] is False


def test_receiver_with_certain_opposite_proof_blocks_transfer():
    b, a, raw, g = transfer_fixture()
    proof = deepcopy(raw['proofs'][0]); proof.update(id='opp', object_id='receiver', hypothesis_id='no', root='n_c')
    raw['proofs'].append(proof)
    result = preview_proof_transfers(audit(b, a, raw), a, g, b)
    assert not result['transfers']
    assert any('Receiver has' in s['reason'] for s in result['skips'])


def test_indirect_unit_and_weak_origin_cannot_send_certain_support():
    b, a, raw, g = transfer_fixture()
    raw['proofs'][0]['strength'] = .5
    assert not preview_proof_transfers(audit(b, a, raw), a, g, b)['transfers']
    raw['proofs'][0]['strength'] = 1
    b['sources']['a']['origin'] = 'OTHER'
    e = next(e for e in a['objects']['o']['evidence'] if e['id'] == 'a')
    e.update(origin='OTHER', weight=.5); g['source_bundle_sha256'] = fingerprint(b)
    assert not preview_proof_transfers(audit(b, a, raw), a, g, b)['transfers']
