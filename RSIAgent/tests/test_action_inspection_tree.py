from copy import deepcopy
from hashlib import sha256
import json

from mam.action_inspection_tree import build_action_inspection_tree, TERMINAL_ACTIONS
from mam.deliverable_object_tree import build_deliverable_tree
from mam.action_scoped_discovery import validate_action_scope
from test_deliverable_object_tree import fixture
from test_action_scoped_discovery import fixture as scope_fixture


def inspection(b,raw):
    return build_action_inspection_tree(b,build_deliverable_tree(b,raw),raw)


def test_create_upload_submit_actions_never_expand_internal_fields():
    b,raw=fixture();t=inspection(b,raw)
    terminals=[n for n in t['nodes'].values() if n.get('action') in TERMINAL_ACTIONS]
    assert len(terminals)==4
    assert all(n['terminal'] for n in terminals)
    assert all(not any(e['from']==n['id'] for e in t['edges']) for n in terminals)


def test_fill_expands_actual_records_and_keeps_field_candidates_unapproved():
    b,raw=fixture();t=inspection(b,raw)
    rows=[n for n in t['nodes'].values() if n['kind']=='FILL_RECORD']
    assert len(rows)==5
    fields=[n for n in t['nodes'].values() if n['kind']=='FIELD_CANDIDATE']
    assert fields and all(f['requires_task_requirement_binding'] for f in fields)
    assert all(not f['acceptance_requirement_verified'] for f in fields)


def test_explicit_scalar_fill_region_is_not_lost_by_record_only_expansion():
    b,raw=fixture();root=raw['deliverables'][0]
    root['regions']=[{'id':'single_field','anchor':{'source_id':'final','location':'entire_file',
        'pointer':'/reports/0/header/name'},'operations':[{'type':'FILL','source_refs':root['source_refs']}]}]
    tree=inspection(b,raw)
    assert any(n['kind']=='FIELD_CANDIDATE' and n['anchor']['pointer']=='/reports/0/header/name'
               for n in tree['nodes'].values())


def test_insert_expands_required_materials_not_source_fields():
    b,raw=fixture();file=raw['deliverables'][1];ref=file['source_refs']
    file['operations'].append({'type':'INSERT','source_refs':ref})
    file['material_groups']=[{'id':'g','label':'Required evidence group','source_refs':ref,
        'items':[{'id':'m1','label':'Evidence A','source_refs':ref},
                 {'id':'m2','label':'Evidence B','source_refs':ref}]}]
    t=inspection(b,raw)
    material=[n for n in t['nodes'].values() if n['kind']=='MATERIAL_REQUIREMENT']
    assert len(material)==2
    assert all(not n['presence_verified'] and not n['source_fields_editable'] for n in material)
    assert all(n['state']=='UNKNOWN' for n in material)


def test_repeated_same_material_in_same_group_is_not_another_check():
    b,raw=fixture();file=raw['deliverables'][1];ref=file['source_refs']
    file['operations'].append({'type':'INSERT','source_refs':ref})
    item={'id':'m','label':'Evidence A','source_refs':ref}
    file['material_groups']=[{'id':'g','label':'Group','source_refs':ref,'items':[item,dict(item,id='alias')]}]
    t=inspection(b,raw)
    assert len([n for n in t['nodes'].values() if n['kind']=='MATERIAL_REQUIREMENT'])==1


def test_material_tree_children_are_not_silently_treated_as_all_mandatory():
    b,raw=fixture();file=raw['deliverables'][1];ref=file['source_refs']
    file['operations'].append({'type':'INSERT','source_refs':ref})
    file['material_groups']=[{'id':'g','label':'Alternative evidence','source_refs':ref,
        'items':[{'id':'a','label':'A','source_refs':ref},{'id':'b','label':'B','source_refs':ref}]}]
    t=inspection(b,raw)
    group=next(n for n in t['nodes'].values() if n['kind']=='MATERIAL_GROUP')
    assert group['requires_combination_resolution'] and not group['require_all_members']
    file['material_groups'][0]['combination']='ANY'
    group=next(n for n in inspection(b,raw)['nodes'].values() if n['kind']=='MATERIAL_GROUP')
    assert group['combination']=='ANY' and not group['require_all_members']


def test_missing_insert_requirements_remain_pending_instead_of_passing():
    b,raw=fixture();file=raw['deliverables'][1]
    file['operations'].append({'type':'INSERT','source_refs':file['source_refs']})
    t=inspection(b,raw)
    assert any(p['stage']=='INSERT' for p in t['pending'])
    assert t['questions_generated'] is False


def test_child_cannot_add_fill_permission_to_create_upload_file_even_by_root_alias():
    b,raw=fixture();file=raw['deliverables'][1]
    file['regions']=[{'id':'wrong','anchor':deepcopy(file['anchor']),
                     'operations':[{'type':'FILL','source_refs':file['source_refs']}]}]
    t=inspection(b,raw)
    assert any(p.get('action')=='FILL' for p in t['pending'])
    fileid=next(n['id'] for n in t['nodes'].values() if n['kind']=='DELIVERABLE' and n['label']=='Evidence file')
    childids={e['to'] for e in t['edges'] if e['from']==fileid}
    assert not any(t['nodes'][cid].get('action')=='FILL' for cid in childids)


def test_create_no_longer_accepts_content_or_field_checks_but_insert_accepts_material_content():
    b,raw,_,_=scope_fixture();op=raw['targets'][1]['operations'][0]
    op['type']='CREATE';op['checks'][0]['dimension']='CONTENT'
    assert 'upload' not in validate_action_scope(b,raw)['operations']
    op['checks'][0]['dimension']='OBJECT_EXISTENCE'
    assert 'upload' in validate_action_scope(b,raw)['operations']
    op['type']='INSERT';op['checks'][0]['dimension']='CONTENT'
    assert 'upload' in validate_action_scope(b,raw)['operations']
    op['checks'][0]['dimension']='FIELD_VALUE'
    assert 'upload' not in validate_action_scope(b,raw)['operations']


def test_empty_container_property_remains_visible_in_edit_candidate_attributes():
    b,raw=fixture();source=b['sources']['file']
    records=[{'location':'page:1','text':'{"object_count":1}'},
             {'location':'page:1/object:1','text':json.dumps({'text':'citation','explicit_hyperlinks':[]})}]
    source['elements']=records
    source['observed_text']='\n'.join('['+e['location']+'] '+e['text'] for e in records)
    source['content_sha256']=sha256(source['observed_text'].encode()).hexdigest()
    file=raw['deliverables'][1];ref=file['source_refs']
    file['operations']=[{'type':'EDIT','source_refs':ref}]
    file['regions']=[{'id':'page','anchor':{'source_id':'file','location':'page:1'},
                     'operations':[{'type':'EDIT','source_refs':ref}]}]
    t=inspection(b,raw)
    properties=[n for n in t['nodes'].values() if n['kind']=='PROPERTY_CANDIDATE']
    assert any(n['label']=='explicit_hyperlinks' for n in properties)
    assert all(not n['acceptance_requirement_verified'] for n in properties)
