from copy import deepcopy
from hashlib import sha256
import json

import pytest

from mam.contextual_evidence_graph import make_source_bundle, validate_contextual_graph
from mam.relational_evidence_reasoning import complete_and_check


TASK = 'Check the records under the applicable grouping policy.'
REF = [{'source_id': 'task_instruction', 'quote': TASK}]


def node(identity, kind='ENTITY'):
    return {'id': identity, 'type': kind, 'label': identity, 'description': identity,
            'basis': 'MODEL_INFERENCE', 'proposed_state': 'SUPPORTED', 'source_refs': REF}


def edge(identity, start, end, relation='PART_OF'):
    return {'id': identity, 'from': start, 'to': end, 'relation': relation,
            'basis': 'MODEL_INFERENCE', 'proposed_state': 'SUPPORTED',
            'reason': 'Proposed relationship', 'source_refs': REF}


def fixture():
    text = json.dumps({'items': [{'kind': 'A'}, {'kind': 'B'}]})
    assets = {'final': {'role': 'final_artifact', 'sha256': sha256(text.encode()).hexdigest(),
        'observed_text': '[entire_file] ' + text, 'elements': [{'location': 'entire_file', 'text': text}]}}
    bundle = make_source_bundle('t', 'run', TASK, assets)
    base = validate_contextual_graph(bundle, {'nodes': [node('group'), node('policy', 'RULE')],
                                             'edges': [], 'open_questions': [], 'limitations': []})
    additions, links = [], []
    for i in range(2):
        additions.append(node('item' + str(i)))
        obs = node('value' + str(i), 'OBSERVATION')
        obs['source_refs'] = [{'source_id': 'final', 'location': 'entire_file', 'quote': '"kind": "' + 'AB'[i] + '"'}]
        obs['extraction'] = {'source_id': 'final', 'location': 'entire_file', 'json_pointer': f'/items/{i}/kind'}
        additions.append(obs)
        links += [edge('member' + str(i), 'item' + str(i), 'group'),
                  edge('value_link' + str(i), 'value' + str(i), 'item' + str(i), 'EXTRACTED_FROM')]
    plans = []
    for identity, expected_values in [('uniform', ['A', 'A']), ('separate', ['A', 'B'])]:
        plans.append({'id': identity, 'label': identity, 'assumptions': ['Assume this rule scope applies.'],
            'source_refs': REF, 'checks': [{'id': str(i), 'subject_id': 'item' + str(i),
                'observation_id': 'value' + str(i), 'scope_node_id': 'group', 'rule_ids': ['policy'],
                'operator': 'eq', 'expected': value, 'source_refs': REF}
                for i, value in enumerate(expected_values)]})
    return bundle, base, {'add_nodes': additions, 'add_edges': links, 'interpretations': plans,
                          'open_questions': [], 'limitations': []}


def test_different_interpretations_use_identical_facts_without_policy_selection():
    bundle, base, raw = fixture()
    before = deepcopy(base)
    graph, report = complete_and_check(bundle, base, raw)
    first, second = report['interpretations']
    assert first['conflict_count'] == 1 and second['conflict_count'] == 0
    assert [c['actual'] for c in first['checks']] == [c['actual'] for c in second['checks']] == ['A', 'B']
    assert first['graph_fingerprint'] == second['graph_fingerprint']
    assert report['selected_interpretation'] is None and report['conclusion'] == 'UNKNOWN'
    assert base == before
    assert len(graph['nodes']) == len(base['nodes']) + 4


@pytest.mark.parametrize('mode', ['overwrite_node', 'change_actual', 'change_snapshot', 'no_membership'])
def test_bad_additions_and_unbound_checks_cannot_become_confirmed_violations(mode):
    bundle, base, raw = fixture()
    if mode == 'overwrite_node':
        raw['add_nodes'][0]['id'] = 'group'
    if mode == 'change_actual':
        raw['interpretations'][0]['checks'][1]['actual'] = 'A'
    if mode == 'change_snapshot':
        bundle['sources']['task_instruction']['observed_text'] += 'Changed'
    if mode == 'no_membership':
        raw['add_edges'] = [e for e in raw['add_edges'] if e['relation'] != 'PART_OF']
        _, report = complete_and_check(bundle, base, raw)
        assert all(c['state'] == 'UNKNOWN' for p in report['interpretations'] for c in p['checks'])
        return
    with pytest.raises(ValueError): complete_and_check(bundle, base, raw)


def test_temporal_proximity_does_not_substitute_for_membership():
    bundle, base, raw = fixture()
    for e in raw['add_edges']:
        if e['relation'] == 'PART_OF': e['relation'] = 'TEMPORALLY_ASSOCIATED'
    _, report = complete_and_check(bundle, base, raw)
    assert all(p['unknown_count'] == 2 for p in report['interpretations'])


def test_association_scope_paths_are_conditional_without_becoming_membership_facts():
    bundle, base, raw = fixture()
    for e in raw['add_edges']:
        if e['relation'] == 'PART_OF': e['relation'] = 'ASSOCIATED_WITH'
    _, report = complete_and_check(bundle, base, raw)
    assert report['interpretations'][0]['conflict_count'] == 1
    for p in report['interpretations']:
        for check in p['checks']:
            assert check['association_bridge_used'] is True
            assert check['membership_path'] is None
            assert check['membership_independently_verified'] is False
    assert report['conclusion'] == 'UNKNOWN'


def test_agent_declaration_cannot_resolve_literal_values_in_conditional_checks():
    bundle, base, raw = fixture()
    bundle['sources']['final']['kind'] = 'actor_statement'
    base = validate_contextual_graph(bundle, {'nodes': [node('group'), node('policy', 'RULE')],
                                             'edges': [], 'open_questions': [], 'limitations': []})
    _, report = complete_and_check(bundle, base, raw)
    assert all(p['unknown_count'] == 2 for p in report['interpretations'])
