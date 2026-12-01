from copy import deepcopy
from hashlib import sha256

from mam.contextual_evidence_graph import make_source_bundle
from tools.continue_joint_check_items import make_jobs,merge,paired_categories,bind_generation_ref
import pytest


def fixture():
    text='Initial content and a matching reference.'
    bundle=make_source_bundle('generic','run','Modify target, preserve reference.',{
        'asset':{'role':'initial_asset','sha256':sha256(text.encode()).hexdigest(),
                 'observed_text':text,'elements':[]}})
    task={'source_id':'task_instruction','quote':'Modify target, preserve reference.'}
    ref={'source_id':'asset','quote':text}
    groups=[{'id':g,'label':g,'operation':op,'scope':g,'requirement_refs':[task],
             'subgroups':[{'id':g+'_s','category_key':'shared','label':'同类对象','scope':g,'source_refs':[ref]}]}
            for g,op in [('a','EDIT'),('b','PRESERVE')]]
    context={'task':{'source_id':'task_instruction','text':task['quote']},
             'materials':[{'source_id':'asset','role':'initial_asset','observed_text':text}]}
    item={'id':'x','label':'候选属性','expected_condition':'目标应匹配参照属性','scope':'object',
          'requirement_kind':'DERIVED','applicability':'UNCERTAIN','applicability_note':'范围待确认',
          'requirement_refs':[task],'generation_refs':[ref],'missing_evidence':[]}
    return bundle,{'groups':groups},context,item


def test_saved_subgroups_are_not_renamed_and_all_items_remain_unscored(tmp_path):
    bundle,joint,context,item=fixture();before=deepcopy(joint)
    jobs=make_jobs(joint,context,tmp_path)
    assert len(jobs)==2 and [j['packet']['assigned_subgroup']['label'] for j in jobs]==['同类对象']*2
    responses={j['packet']['batch_id']:{'raw':{'items':[deepcopy(item)]}} for j in jobs}
    raw,tree=merge(joint,responses,bundle)
    assert joint==before and tree['retained_candidates']==tree['leaves']==2
    assert all(not i['scoring_performed'] for g in tree['groups'] for s in g['subgroups'] for i in s['items'])
    pair=paired_categories(tree)[0]
    assert pair['same_name'] and pair['shared_asset_source_ids']==['asset']


def test_failed_subgroup_is_retained_as_unknown_instead_of_disappearing():
    bundle,joint,_,item=fixture()
    responses={'a_s':{'raw':{'items':[item]}},'b_s':{'error':'transport error'}}
    raw,tree=merge(joint,responses,bundle)
    assert tree['leaves']==2 and tree['groups'][1]['subgroups'][0]['items'][0]['applicability']=='UNCERTAIN'
    assert tree['generation_errors']


def test_json_field_location_normalization_checks_the_field_and_keeps_literal_quote():
    value='{"font":"FaceA","colors":["red","red"]}'
    text='[object:1] '+value
    bundle=make_source_bundle('generic','run','Match reference.',{'asset':{
        'role':'initial_asset','sha256':sha256(text.encode()).hexdigest(),'observed_text':text,
        'elements':[{'location':'object:1','text':value}]}})
    refs,audit=bind_generation_ref({'source_id':'asset','location':'object:1/font','quote':'FaceA'},bundle)
    assert refs[0]['quote']=='FaceA' and audit['quote_changed'] is False
    with pytest.raises(ValueError):bind_generation_ref({'source_id':'asset','location':'object:1/colors','quote':'FaceA'},bundle)
    with pytest.raises(ValueError):bind_generation_ref({'source_id':'asset','location':'object:1/colors','quote':'red'},bundle)


def test_exact_child_record_is_not_misread_as_a_json_field_of_its_parent():
    elements=[{'location':'section','text':'{"count":1}'},
              {'location':'section/object:1','text':'{"value":"marker"}'}]
    text='\n'.join('['+e['location']+'] '+e['text'] for e in elements)
    bundle=make_source_bundle('generic','run','Match reference.',{'asset':{
        'role':'initial_asset','sha256':sha256(text.encode()).hexdigest(),
        'observed_text':text,'elements':elements}})
    refs,_=bind_generation_ref({'source_id':'asset','location':'section/object:1','quote':'marker'},bundle)
    assert refs[0]['quote']=='marker'
