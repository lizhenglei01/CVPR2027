from copy import deepcopy
from hashlib import sha256

from mam.contextual_evidence_graph import make_source_bundle
from mam.edit_scope_evidence import resolve_edit_scope_policy,restrict_to_reference_regions,allowed_score_ref
from mam.filled_field_batch import _batch_refs
from mam.check_tree_scoring import score_generated_checks
from tools.run_summary_check_pipeline import validate_candidates


def fixture():
    elements=[{'location':'region:reference','text':'Reference uses blue.'},
              {'location':'region:target','text':'TARGET_SECRET: original target lacks a color.'},
              {'location':'region:target/value','text':'Value is absent.'},
              {'location':'region:target_other','text':'Independent blue reference.'}]
    text='\n'.join('['+e['location']+'] '+e['text'] for e in elements)
    task='Modify the target to match the reference.'
    bundle=make_source_bundle('generic','run',task,{'asset':{'role':'initial_asset',
        'sha256':sha256(text.encode()).hexdigest(),'observed_text':text,'elements':elements}})
    refs=[{'source_id':'task_instruction','quote':task},
          {'source_id':'asset','quote':'Reference uses blue.','location':'region:reference'}]
    proposal={'source_id':'asset','role':'MIXED','edit_location_prefixes':['region:target'],
              'reason':'Task designates target for edits.','source_refs':refs}
    packet={'task':{'source_id':'task_instruction','text':task},'materials':[{
        'source_id':'asset','role':'initial_asset','observed_text':text,
        'record_locations':[e['location'] for e in elements],
        'summary':{'summary':'TARGET_SECRET: target originally has no color.'}}]}
    return bundle,packet,proposal


def test_mixed_file_masks_edit_region_and_children_but_not_similar_prefix():
    bundle,packet,proposal=fixture();policy=resolve_edit_scope_policy(bundle,[proposal])
    filtered=restrict_to_reference_regions(packet,bundle,policy)
    assert not policy['errors']
    material=filtered['materials'][0]
    assert material['record_locations']==['region:reference','region:target_other']
    assert 'TARGET_SECRET' not in str(filtered) and 'Value is absent.' not in str(filtered)
    assert 'summary' not in material
    ref=_batch_refs([{'source_id':'asset','location':'region:target/value','quote':'Value is absent.'}],bundle)[0]
    assert not allowed_score_ref(ref,bundle,policy)[0]
    reference=_batch_refs([{'source_id':'asset','location':'region:reference','quote':'Reference uses blue.'}],bundle)[0]
    assert allowed_score_ref(reference,bundle,policy)[0]


def test_unknown_or_ungrounded_edit_selector_blocks_normative_evidence():
    bundle,packet,proposal=fixture()
    for bad in [[],[dict(deepcopy(proposal),edit_location_prefixes=['not-an-existing-record'])]]:
        policy=resolve_edit_scope_policy(bundle,bad)
        assert policy['sources']['asset']['role']=='UNKNOWN' and policy['errors']
        assert not restrict_to_reference_regions(packet,bundle,policy)['materials']


def test_initial_target_evidence_cannot_score_even_if_source_kind_is_initial_asset():
    bundle,packet,proposal=fixture();policy=resolve_edit_scope_policy(bundle,[proposal])
    req=proposal['source_refs'][0]
    evidence=[{'id':'ref','source_ref':proposal['source_refs'][1]},
              {'id':'target','source_ref':{'source_id':'asset','quote':'Value is absent.',
                                          'location':'region:target/value'}}]
    item={'id':'c','label':'目标应该省略颜色','scope':'region:target',
        'expected_condition':'目标不应该有颜色','requirement_kind':'DERIVED',
        'applicability':'CONFIRMED','applicability_note':'Model proposal',
        'requirement_refs':[req],'evidence_ids':['ref','target'],'missing_evidence':[],
        'review':{'axis':'CHECK_REQUIREDNESS','units':[{'direction':'SUPPORT','strength':1,
            'evidence_ids':['ref','target'],'missing_conditions':[]}],
            'reason':'Incorrectly tries to use missing baseline value as a norm.','missing_conditions':[]}}
    raw={'score_axis':'CHECK_REQUIREDNESS','source_role_policy':policy,'evidence':evidence,
        'groups':[{'id':'g','label':'编辑目标','operation':'EDIT','requirement_refs':[req],
                   'subgroups':[{'id':'s','label':'颜色','items':[item]}]}]}
    tree=validate_candidates(bundle,raw);result=score_generated_checks(bundle,packet,tree,raw)
    scored=tree['groups'][0]['subgroups'][0]['items'][0]
    assert scored['retained_for_checking']
    assert scored['assessment']['required_support_score']==0
    assert scored['assessment']['requiredness_state']=='UNKNOWN'
    assert any('task-edit region' in e['error'] for e in result['evidence_policy_errors'])
