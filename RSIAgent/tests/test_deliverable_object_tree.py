from copy import deepcopy
from hashlib import sha256
import json

import pytest

from mam.contextual_evidence_graph import make_source_bundle
from mam.deliverable_object_tree import build_deliverable_tree, can_reuse_content_check
from mam.action_scoped_discovery import validate_action_scope


def fixture():
    task = 'Fill each record, create and upload the evidence file, then submit the form.'
    data = {'reports': [{'header': {'name': 'Example'},
        'items': [None, {'id': 'a', 'amount': 10}, {'id': 'b', 'amount': 20}],
        'allowances': [{'id': 'c', 'nights': 1}, {'id': 'd', 'nights': 2}, {'id': 'e', 'nights': 3}]}]}
    text = json.dumps(data)
    assets = {'final': {'role': 'final_artifact', 'sha256': sha256(text.encode()).hexdigest(),
        'observed_text': '[entire_file] ' + text, 'elements': [{'location': 'entire_file', 'text': text}]},
        'file': {'role': 'final_artifact', 'sha256': sha256(b'file').hexdigest(),
        'observed_text': '[body] evidence contents', 'elements': [{'location': 'body', 'text': 'evidence contents'}]}}
    b = make_source_bundle('generic', 'run', task, assets)
    ref = {'source_id': 'task_instruction', 'quote': task}
    def op(action): return {'type': action, 'source_refs': [ref]}
    raw = {'deliverables': [
        {'id': 'form', 'label': 'Form', 'anchor': {'source_id': 'final', 'location': 'entire_file', 'pointer': '/reports/0'},
         'source_refs': [ref], 'operations': [op('CREATE'), op('FILL'), op('SUBMIT')],
         'regions': [{'id': 'items', 'anchor': {'source_id': 'final', 'location': 'entire_file', 'pointer': '/reports/0/items'}, 'operations': [op('FILL')]},
                     {'id': 'allowances', 'anchor': {'source_id': 'final', 'location': 'entire_file', 'pointer': '/reports/0/allowances'}, 'operations': [op('FILL')]}]},
        {'id': 'file', 'label': 'Evidence file', 'anchor': {'source_id': 'file', 'location': '*'},
         'source_refs': [ref], 'operations': [op('CREATE'), op('UPLOAD')], 'regions': []}],
        'references': [], 'open_questions': [], 'limitations': []}
    return b, raw


def test_program_enumerates_actual_five_records_not_model_item_names():
    b, raw = fixture(); tree = build_deliverable_tree(b, raw)
    assert not tree['validation_errors']
    assert len(tree['deliverable_roots']) == 2
    rows = [n for n in tree['nodes'].values() if n.get('inherited_operations')
            and n['kind'] == 'RECORD' and n['anchor']['pointer'].startswith(('/reports/0/items/', '/reports/0/allowances/'))]
    assert len(rows) == 5
    assert len({n['id'] for n in rows}) == 5
    # The null array placeholder remains an observation, not a sixth fillable fee.
    placeholder = next(n for n in tree['nodes'].values() if n.get('anchor',{}).get('pointer') == '/reports/0/items/0')
    assert not placeholder.get('inherited_operations')
    assert tree['questions_generated'] is False


def test_same_artifact_with_multiple_actions_is_one_root_not_one_root_per_action():
    b, raw = fixture(); alias = deepcopy(raw['deliverables'][1])
    alias['id'] = 'upload_copy'; alias['anchor']['location'] = 'body'
    alias['operations'] = [alias['operations'][1]]
    raw['deliverables'].append(alias)
    tree = build_deliverable_tree(b, raw)
    assert len(tree['deliverable_roots']) == 2
    file_root = next(tree['nodes'][r] for r in tree['deliverable_roots'] if tree['nodes'][r]['anchor']['source_id']=='file')
    assert [o['type'] for o in file_root['operations']] == ['CREATE', 'UPLOAD']


def test_bad_role_citation_keeps_identified_root_and_real_children_pending():
    b, raw = fixture(); raw['deliverables'][0]['operations'][0]['source_refs'] = [{'source_id':'task_instruction','quote':'Invented role authority'}]
    tree = build_deliverable_tree(b, raw)
    assert len(tree['deliverable_roots']) == 2 and tree['pending']
    assert any(n.get('anchor',{}).get('pointer') == '/reports/0/items/1/amount' for n in tree['nodes'].values())
    assert any(p['stage']=='operation' for p in tree['pending'])


def test_bad_region_does_not_delete_other_regions_or_root():
    b, raw = fixture(); raw['deliverables'][0]['regions'][0]['anchor']['pointer'] = '/missing'
    tree = build_deliverable_tree(b, raw)
    assert len(tree['deliverable_roots']) == 2
    assert any(p['stage']=='region' for p in tree['pending'])
    assert any(n.get('inherited_operations') and '/allowances/' in n['anchor']['pointer'] for n in tree['nodes'].values())


def test_bad_root_pointer_is_retained_as_pending_not_a_fabricated_object():
    b, raw = fixture(); raw['deliverables'][0]['anchor']['pointer']='/absent'
    tree = build_deliverable_tree(b, raw)
    assert len(tree['deliverable_roots']) == 1
    assert tree['pending'][0]['proposal']['id'] == 'form'
    assert tree['pending'][0]['state'] == 'UNKNOWN'


def test_reference_properties_expand_without_becoming_delivery_requirements():
    b, raw = fixture()
    records = [{'location':'page:1', 'text':'{"object_count":1}'},
               {'location':'page:1/object:1','text':json.dumps({'text':'citation', 'explicit_hyperlinks':[{'relationship':{'target':'https://example.test'}}]})}]
    s = deepcopy(b['sources']['file']); s['elements']=records
    s['observed_text']='\n'.join('['+e['location']+'] '+e['text'] for e in records)
    s['source_id']='reference';s['content_sha256']=sha256(s['observed_text'].encode()).hexdigest();s['kind']='initial_asset'
    b['sources']['reference']=s
    raw['references']=[{'id':'ref', 'label':'Reference document',
                        'anchor':{'source_id':'reference','location':'*'},
                        'source_refs':raw['deliverables'][0]['source_refs']}]
    tree=build_deliverable_tree(b,raw)
    link=next(n for n in tree['nodes'].values() if n.get('value')=='https://example.test')
    assert link['structural_observation_only'] and not link['operations']
    assert tree['reference_roots'] and tree['questions_generated'] is False


def test_version_or_filename_equality_does_not_prove_uploaded_identity():
    checked={'run_id':'run','logical_object_id':'file','file_sha256':'abc','content_check_completed':True}
    uploaded={'run_id':'run','logical_object_id':'file','file_sha256':'abc','bytes_hash_directly_observed':True}
    assert can_reuse_content_check(checked,uploaded)
    for key in ('run_id','logical_object_id','file_sha256'):
        other=dict(uploaded);other[key]='different'
        assert not can_reuse_content_check(checked,other)
    assert not can_reuse_content_check(checked,{'name':'same.docx','size':42})
    assert not can_reuse_content_check(checked,{**uploaded,'bytes_hash_directly_observed':False})


def test_tree_inventory_does_not_automatically_turn_every_field_into_a_check():
    b, raw=fixture(); tree=build_deliverable_tree(b,raw)
    fields=[n for n in tree['nodes'].values() if n['kind']=='PROPERTY' and n['id'] not in tree['deliverable_roots']]
    assert fields and all(not n['operations'] for n in fields)
    assert tree['acceptance_coverage_proved'] is False


def test_parent_fill_role_does_not_authorize_every_child_record_as_fillable():
    b, raw=fixture();raw['deliverables'][0]['regions']=[]
    tree=build_deliverable_tree(b,raw)
    assert not any(n.get('inherited_operations') for n in tree['nodes'].values())


def test_node_limit_is_explicit_instead_of_silently_dropping_actual_records():
    b, raw=fixture()
    with pytest.raises(ValueError,match='budget'):build_deliverable_tree(b,raw,max_nodes=1)


def test_bad_check_quote_preserves_sibling_checks_in_existing_scope_validator():
    # Uses public test fixture only to exercise existing stage-boundary behavior.
    from test_action_scoped_discovery import fixture as scope_fixture
    b, raw, _, _=scope_fixture()
    raw['targets'][0]['operations'][0]['checks'][0]['source_refs']=[{'source_id':'policy','quote':'not in any source'}]
    result=validate_action_scope(b,raw)
    assert 'form' in result['targets'] and 'fill' in result['operations']
    assert 'code' not in result['checks'] and 'choice' in result['checks']
    assert result['pending_checks'][0]['proposal']['id']=='code'
