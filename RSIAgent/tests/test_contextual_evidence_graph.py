"""Graph topology/citations cannot certify inferred scope or echoed claims."""
from copy import deepcopy
from hashlib import sha256
import json

import pytest

from mam.contextual_evidence_graph import (build_contextual_graph, make_source_bundle,
                                         validate_contextual_graph)


TASK = 'Prepare the report using the reference.'


def fixture():
    text = '{"record":{"category":"A","clock":"day-one"}}'
    assets = {'final': {'role': 'final_artifact', 'sha256': sha256(text.encode()).hexdigest(),
        'observed_text': '[entire_file] ' + text, 'path': '/final.json',
        'elements': [{'location': 'entire_file', 'text': text}], 'scope': 'entire_text_file'}}
    bundle = make_source_bundle('t', 'run', TASK, assets)
    refs = [{'source_id': 'task_instruction', 'quote': TASK}]
    nodes = []
    for identity, kind in [('context', 'TASK_CONTEXT'), ('event', 'EVENT'),
                           ('item', 'ENTITY'), ('rule', 'RULE'), ('claim', 'CLAIM')]:
        nodes.append({'id': identity, 'type': kind, 'label': identity, 'description': identity,
                      'basis': 'MODEL_INFERENCE', 'proposed_state': 'SUPPORTED', 'source_refs': refs})
    edges = [{'id': 'e1', 'from': 'item', 'to': 'event', 'relation': 'PART_OF',
              'basis': 'MODEL_INFERENCE', 'proposed_state': 'SUPPORTED',
              'reason': 'Proposed membership', 'source_refs': refs},
             {'id': 'e2', 'from': 'event', 'to': 'context', 'relation': 'PART_OF',
              'basis': 'MODEL_INFERENCE', 'proposed_state': 'SUPPORTED',
              'reason': 'Proposed enclosing context', 'source_refs': refs}]
    return bundle, {'nodes': nodes, 'edges': edges, 'open_questions': [], 'limitations': []}


def test_saved_graph_retains_proposed_relations_and_raw_fragments_without_promoting_them():
    bundle, raw = fixture()
    graph = validate_contextual_graph(bundle, raw)
    assert graph['schema'] == 'contextual_evidence_graph_v1'
    assert {e['from'] for e in graph['edges']} == {'item', 'event'}
    assert all(e['state'] == 'UNKNOWN' and e['proposed_state'] == 'SUPPORTED' for e in graph['edges'])
    assert graph['sources'][0]['fragments'][0]['quote'] == TASK
    assert graph['validation']['semantic_graph_independently_verified'] is False
    assert graph['validation']['task_completion_claim_allowed'] is False


def test_unknown_placeholders_do_not_assign_verified_states():
    bundle, raw = fixture()
    for row in raw['nodes'] + raw['edges']:
        row['state'] = 'UNKNOWN'
    graph = validate_contextual_graph(bundle, raw)
    assert all(row['state'] == 'UNKNOWN' for row in graph['nodes'] + graph['edges'])
    raw['nodes'][0]['state'] = 'SUPPORTED'
    with pytest.raises(ValueError): validate_contextual_graph(bundle, raw)


@pytest.mark.parametrize('mode', ['duplicate', 'dangling', 'cycle', 'bad_quote', 'forged_state', 'bad_scope'])
def test_invalid_graph_structure_and_sources_are_rejected(mode):
    bundle, raw = fixture()
    if mode == 'duplicate': raw['nodes'].append(deepcopy(raw['nodes'][0]))
    if mode == 'dangling': raw['edges'][0]['to'] = 'missing'
    if mode == 'cycle': raw['edges'][1].update(to='item')
    if mode == 'bad_quote': raw['edges'][0]['source_refs'] = [{'source_id': 'task_instruction', 'quote': 'Invented'}]
    if mode == 'forged_state': raw['edges'][0]['state'] = 'SUPPORTED'
    if mode == 'bad_scope':
        raw['nodes'][3]['scope'] = {'proposed_state': 'EXPLICIT',
            'alternatives': [{'id': 'a', 'target_ids': ['missing'], 'interpretation': 'One scope',
                               'source_refs': [{'source_id': 'task_instruction', 'quote': TASK}]}]}
    with pytest.raises(ValueError): validate_contextual_graph(bundle, raw)


def test_two_scope_interpretations_remain_separate_and_unresolved():
    bundle, raw = fixture()
    raw['nodes'][3]['scope'] = {'proposed_state': 'EXPLICIT', 'missing_evidence': ['Applicable scope'],
        'alternatives': [{'id': identity, 'target_ids': [target], 'interpretation': identity,
                         'source_refs': [{'source_id': 'task_instruction', 'quote': TASK}]}
                         for identity, target in [('whole', 'context'), ('part', 'event')]]}
    graph = validate_contextual_graph(bundle, raw)
    scope = graph['nodes'][3]['scope']
    assert len(scope['alternatives']) == 2
    assert scope['state'] == 'UNKNOWN' and scope['independently_verified'] is False


def observation():
    return {'id': 'value', 'type': 'OBSERVATION', 'label': 'Model description',
            'description': 'A proposed interpretation of the value',
            'basis': 'DIRECT_OBSERVATION', 'proposed_state': 'SUPPORTED',
            'source_refs': [{'source_id': 'final', 'location': 'entire_file', 'quote': '"category":"A"'}],
            'extraction': {'source_id': 'final', 'location': 'entire_file', 'json_pointer': '/record/category'}}


def test_literal_extraction_uses_actual_value_and_does_not_confirm_scope_or_label():
    bundle, raw = fixture()
    raw['nodes'].append(observation())
    graph = validate_contextual_graph(bundle, raw)
    node = graph['nodes'][-1]
    assert node['state'] == 'SUPPORTED'
    assert node['verified_observation']['value'] == 'A'
    assert node['verified_observation']['task_applicability_verified'] is False
    assert node['state_scope'] == 'literal_value_only_not_label_or_applicability'


@pytest.mark.parametrize('mode', ['missing_pointer', 'agent_json', 'unreadable_json'])
def test_extraction_failures_and_agent_echoes_do_not_become_fact_negations(mode):
    bundle, raw = fixture()
    node = observation()
    if mode == 'missing_pointer': node['extraction']['json_pointer'] = '/missing'
    if mode == 'agent_json': bundle['sources']['final']['kind'] = 'actor_statement'
    if mode == 'unreadable_json':
        bundle['sources']['final']['elements'][0]['text'] = 'not json'
        bundle['sources']['final']['observed_text'] = '[entire_file] not json'
        bundle['sources']['final']['content_sha256'] = sha256(b'[entire_file] not json').hexdigest()
        node['source_refs'][0]['quote'] = 'not json'
    raw['nodes'].append(node)
    graph = validate_contextual_graph(bundle, raw)
    assert graph['nodes'][-1]['state'] == 'UNKNOWN'
    assert graph['operation_errors']
    assert graph['validation']['source_independence_proven'] is False


def test_cross_run_and_changed_source_are_rejected():
    bundle, raw = fixture()
    bundle['sources']['final']['run_id'] = 'other'
    with pytest.raises(ValueError, match='Cross-run'): validate_contextual_graph(bundle, raw)
    bundle, raw = fixture()
    bundle['sources']['final']['observed_text'] += 'changed'
    with pytest.raises(ValueError, match='content changed'): validate_contextual_graph(bundle, raw)


@pytest.mark.parametrize('location', ['entire_file /record/category', 'entire_file, category field'])
def test_display_location_hints_do_not_prove_fields_or_block_literal_citations(location):
    bundle, raw = fixture()
    node = observation()
    node['source_refs'][0]['location'] = location
    raw['nodes'].append(node)
    graph = validate_contextual_graph(bundle, raw)
    assert graph['nodes'][-1]['source_refs'][0]['unverified_location_hint'] == location
    assert graph['nodes'][-1]['verified_observation']['value'] == 'A'
    node['source_refs'][0]['quote'] = 'a fabricated literal value'
    with pytest.raises(ValueError): validate_contextual_graph(bundle, raw)


def test_original_task_and_sources_are_the_only_model_inputs():
    bundle, raw = fixture()
    calls = []

    def model(prompt, packet, role):
        calls.append(role)
        assert set(packet) == {'task_id', 'run_id', 'task_instruction', 'sources'}
        assert 'rule' not in packet
        assert not any('score' in source for source in packet['sources'])
        return raw

    graph, _, _ = build_contextual_graph(bundle, model)
    assert calls == ['mam_contextual_evidence_graph']
    assert graph['run_id'] == 'run'


def test_decoded_json_string_quotes_bind_exact_escaped_source_bytes():
    bundle, raw = fixture()
    text = json.dumps({'body': 'First line\nSecond line'}, ensure_ascii=False)
    source = bundle['sources']['final']
    source.update(observed_text='[entire_file] ' + text,
                  elements=[{'location': 'entire_file', 'text': text}])
    source['content_sha256'] = sha256(source['observed_text'].encode()).hexdigest()
    node = observation()
    node.pop('extraction')
    node['source_refs'] = [{'source_id': 'final', 'location': 'entire_file /body',
                            'quote': 'First line\nSecond line'}]
    raw['nodes'].append(node)
    graph = validate_contextual_graph(bundle, raw)
    ref = graph['nodes'][-1]['source_refs'][0]
    assert ref['decoded_quote'] == 'First line\nSecond line'
    assert source['observed_text'][ref['start']:ref['end']] == ref['quote']
    assert ref['quote'] == 'First line\\nSecond line'
    node['source_refs'][0]['quote'] = 'First line\nA fabricated line'
    with pytest.raises(ValueError): validate_contextual_graph(bundle, raw)


def test_repeated_json_keys_are_disambiguated_by_verified_pointer_not_first_match():
    bundle, raw = fixture()
    source = bundle['sources']['final']
    text = '{"items":[{"kind":"A"},{"kind":"B"}]}'
    source.update(observed_text='[entire_file] ' + text,
                  elements=[{'location': 'entire_file', 'text': text}])
    source['content_sha256'] = sha256(source['observed_text'].encode()).hexdigest()
    n = observation();n.pop('extraction')
    n['source_refs'] = [{'source_id': 'final', 'quote': '"kind"',
                         'unverified_location_hint': '/items/1/kind'}]
    raw['nodes'].append(n)
    g = validate_contextual_graph(bundle, raw)
    ref = g['nodes'][-1]['source_refs'][0]
    assert ref['start'] == source['observed_text'].rindex('"kind"')
    assert ref['validated_json_pointer'] == '/items/1/kind'
    n['source_refs'][0]['unverified_location_hint'] = '/items/1/kind; descriptive record label'
    assert validate_contextual_graph(bundle, raw)['nodes'][-1]['source_refs'][0]['validated_json_pointer'] == '/items/1/kind'
    n['source_refs'][0]['quote'] = '"kind":"A"'
    with pytest.raises(ValueError): validate_contextual_graph(bundle, raw)


@pytest.mark.parametrize('location', ['/record/category', '/record/category, field description'])
def test_json_pointer_in_location_is_resolved_before_quote_validation(location):
    bundle, raw = fixture()
    n = observation();n.pop('extraction')
    n['source_refs'] = [{'source_id': 'final', 'quote': 'A', 'location': location}]
    raw['nodes'].append(n)
    graph = validate_contextual_graph(bundle, raw)
    assert graph['nodes'][-1]['source_refs'][0]['validated_json_pointer'] == '/record/category'
    n['source_refs'][0]['quote'] = 'A forged value'
    with pytest.raises(ValueError): validate_contextual_graph(bundle, raw)
    n['source_refs'][0]['unverified_location_hint'] = '/items/9/kind'
    with pytest.raises(ValueError): validate_contextual_graph(bundle, raw)
