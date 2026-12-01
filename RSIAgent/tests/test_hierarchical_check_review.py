from copy import deepcopy
from hashlib import sha256

from mam.check_tree_scoring import score_generated_checks,attach_final_observations
from mam.contextual_evidence_graph import make_source_bundle
from mam.hierarchical_check_review import prefix_leaf_output, run_hierarchy,requiredness_context
from mam.edit_scope_evidence import resolve_edit_scope_policy
from tools.run_summary_check_pipeline import validate_candidates,render_tree


def fixture():
    reference='Reference value is blue. Use this standard for new objects.';final='Saved value is red.'
    bundle=make_source_bundle('generic','run','Match the reference.',{
        'initial':{'role':'initial_asset','sha256':sha256(reference.encode()).hexdigest(),
                   'observed_text':reference,'elements':[]},
        'final':{'role':'final_artifact','sha256':sha256(final.encode()).hexdigest(),
                 'observed_text':final,'elements':[]}})
    packet={'task':{'source_id':'task_instruction','text':'Match the reference.'},
        'materials':[{'source_id':sid,'role':s['kind'],'observed_text':s['observed_text']} for sid,s in bundle['sources'].items()
                     if sid!='task_instruction'],'history_steps':[]}
    req={'source_id':'task_instruction','quote':'Match the reference.'}
    evidence=[{'id':'e1','source_ref':{'source_id':'initial','quote':'Use this standard for new objects.'}},
        {'id':'e2','source_ref':{'source_id':'initial','quote':'Reference value is blue.'}}]
    item={'id':'c1','label':'新对象应该使用参照颜色','expected_condition':'新对象应该为蓝色','scope':'目标对象',
        'requirement_kind':'DERIVED','applicability':'CONFIRMED','applicability_note':'原题要求匹配',
        'requirement_refs':[req],'evidence_ids':['e1','e2'],'missing_evidence':[],
        'review':{'axis':'CHECK_REQUIREDNESS','units':[{'direction':'SUPPORT','strength':1,
            'evidence_ids':['e1','e2'],'missing_conditions':[]}],
            'missing_conditions':[],'reason':'初始材料提供参照颜色及使用规则'}}
    raw={'groups':[{'id':'g','label':'修改目标','operation':'EDIT','requirement_refs':[req],
        'subgroups':[{'id':'s','label':'颜色','items':[item]}]}],'evidence':evidence,
        'score_axis':'CHECK_REQUIREDNESS'}
    raw['source_role_policy']=resolve_edit_scope_policy(bundle,[{
        'source_id':'initial','role':'REFERENCE_ONLY','edit_location_prefixes':[],
        'reason':'The supplied standard is a reference, not the output being edited.',
        'source_refs':[req,{'source_id':'initial','quote':reference}]}])
    return bundle,packet,raw


def test_initial_joint_proof_supports_requiredness_without_scoring_final_conformance():
    bundle,packet,raw=fixture();tree=validate_candidates(bundle,raw)
    scored=score_generated_checks(bundle,packet,tree,raw)
    item=tree['groups'][0]['subgroups'][0]['items'][0]
    assert item['assessment']['own_support']==1
    assert item['verdict']=='NOT_COMPARED' and scored['coverage_metrics']['retained']==1
    assert item['assessment']['requiredness_state']=='SUPPORTED'
    assert '应当要求：' in ' '.join(item['assessment']['hypotheses'].values())
    assert item['expected_condition'] in ' '.join(item['assessment']['hypotheses'].values())
    assert '成品对照=NOT_RUN' in render_tree(tree)
    assert scored['support_scores']['transfers']==[]


def test_model_exclusion_does_not_filter_evidence_or_candidate():
    bundle,packet,raw=fixture();raw['groups'][0]['subgroups'][0]['items'][0]['applicability']='EXCLUDED'
    tree=validate_candidates(bundle,raw);score_generated_checks(bundle,packet,tree,raw)
    item=tree['groups'][0]['subgroups'][0]['items'][0]
    assert item['retained_for_checking'] and item['assessment']['own_support']==1
    assert item['assessment']['requiredness_state']=='SUPPORTED' and item['verdict']=='NOT_COMPARED'


def test_unbound_unit_or_essential_gap_cannot_support_a_verdict():
    for kind in ['bad_quote','gap']:
        bundle,packet,raw=fixture()
        if kind=='bad_quote':raw['evidence'][1]['source_ref']['quote']='fabricated'
        else:raw['groups'][0]['subgroups'][0]['items'][0]['review']['units'][0]['missing_conditions']=['scope unproved']
        tree=validate_candidates(bundle,raw);score_generated_checks(bundle,packet,tree,raw)
        item=tree['groups'][0]['subgroups'][0]['items'][0]
        assert item['assessment']['own_support']==0 and item['assessment']['requiredness_state']=='UNKNOWN'


def test_forbidden_final_premise_invalidates_the_whole_joint_unit():
    for source in ['final']:
        bundle,packet,raw=fixture()
        raw['evidence'].append({'id':'forbidden','source_ref':{
            'source_id':source,'quote':bundle['sources'][source]['observed_text']}})
        raw['groups'][0]['subgroups'][0]['items'][0]['review']['units'][0]['evidence_ids'].append('forbidden')
        tree=validate_candidates(bundle,raw);result=score_generated_checks(bundle,packet,tree,raw)
        item=tree['groups'][0]['subgroups'][0]['items'][0]
        assert item['assessment']['own_support']==0
        assert item['assessment']['requiredness_state']=='UNKNOWN' and result['evidence_policy_errors']
        assert all(e['source_ref']['source_id']=='initial' for e in item['bound_scoring_evidence'])


def test_task_instruction_is_valid_rule_evidence_not_a_forbidden_final_state():
    bundle,packet,raw=fixture();item=raw['groups'][0]['subgroups'][0]['items'][0]
    item['expected_condition']='新对象应该与参照一致'
    raw['evidence'].append({'id':'task_rule','source_ref':{
        'source_id':'task_instruction','quote':'Match the reference.'}})
    item['review']['units']=[{'direction':'SUPPORT','strength':1,
                              'evidence_ids':['task_rule'],'missing_conditions':[]}]
    tree=validate_candidates(bundle,raw);result=score_generated_checks(bundle,packet,tree,raw)
    assert tree['groups'][0]['subgroups'][0]['items'][0]['assessment']['required_support_score']==1
    assert not result['evidence_policy_errors']


def test_final_mismatch_is_recorded_without_changing_requiredness_scores():
    bundle,packet,raw=fixture();tree=validate_candidates(bundle,raw)
    score_generated_checks(bundle,packet,tree,raw)
    item=tree['groups'][0]['subgroups'][0]['items'][0];before=deepcopy(item['assessment'])
    errors=attach_final_observations(bundle,tree,[{'id':'c1','state':'MISMATCH',
        'observation':'成品为红色','refs':[{'source_id':'final','quote':'Saved value is red.'}]}])
    assert not errors and item['comparison']['state']=='MISMATCH'
    assert item['assessment']==before and item['assessment']['required_support_score']==1


def test_legacy_conformance_units_are_not_relabelled_as_requiredness_evidence():
    bundle,packet,raw=fixture();raw.pop('score_axis')
    tree=validate_candidates(bundle,raw);result=score_generated_checks(bundle,packet,tree,raw)
    assert result['evidence_policy_errors']
    assert tree['groups'][0]['subgroups'][0]['items'][0]['assessment']['required_support_score']==0


def test_namespace_only_changes_ids_not_quotations_or_strengths():
    _,_,raw=fixture();item=raw['groups'][0]['subgroups'][0]['items'][0]
    value=prefix_leaf_output({'items':[item],'evidence':raw['evidence']},'group_small')
    assert value['evidence'][0]['id']=='group_small_e1'
    assert value['evidence'][0]['source_ref']==raw['evidence'][0]['source_ref']
    assert value['items'][0]['review']['units'][0]['strength']==1
    assert item['id']=='c1'


def test_every_level_fans_out_to_its_actual_job_count_and_failure_keeps_branch(tmp_path):
    bundle,packet,raw=fixture();counts=[]
    def execute(jobs,parallel_models):
        counts.append((len(jobs),parallel_models));result={}
        for job in jobs:
            p=job['packet'];bid=p['batch_id']
            assert all(s['role']=='initial_asset' for s in p['materials'])
            assert 'history_steps' not in p and 'Saved value is red.' not in str(p)
            if bid=='major_goals':
                value={'groups':[{'label':f'goal{i}','scope':'target','operation':'EDIT',
                    'requirement_refs':raw['groups'][0]['requirement_refs']} for i in range(2)],
                    'asset_roles':[{'source_id':'initial','role':'REFERENCE_ONLY',
                        'edit_location_prefixes':[], 'source_refs':[
                            {'source_id':'task_instruction','quote':'Match the reference.'},
                            {'source_id':'initial','quote':'Reference value is blue.'}]}]}
            elif job['role']=='subgroups':
                value={'subgroups':[{'label':f'small{i}','scope':'target'} for i in range(2)]}
            elif bid=='g02_s02' and job['role']=='generate_checks_only':
                result[bid]={'error':'tool failure'};continue
            elif job['role']=='score_frozen_checks':
                value={'results':[{'id':i['id'],'review':deepcopy(raw['groups'][0]['subgroups'][0]['items'][0]['review'])}
                                  for i in p['assigned_items']], 'evidence':deepcopy(raw['evidence'])}
            else:
                value={'items':deepcopy(raw['groups'][0]['subgroups'][0]['items']),
                       'evidence':deepcopy(raw['evidence'])}
            result[bid]={'raw':value,'metrics':{'seconds':.01}}
        return result
    merged,metrics=run_hierarchy(packet,tmp_path,execute,bundle)
    assert counts==[(1,1),(2,2),(4,4),(3,3)]
    assert metrics['configured_concurrency_cap'] is None and metrics['model_calls']==10
    assert sum(len(s['items']) for g in merged['groups'] for s in g['subgroups'])==4
    assert merged['groups'][1]['subgroups'][1]['items'][0]['applicability']=='UNCERTAIN'


def test_requiredness_context_whitelists_keys_instead_of_copying_hidden_final_data():
    _,packet,_=fixture()
    packet['history_steps']=[{'sentence':'Actor changed final to red','evidence':[]}]
    packet['other_final_dump']='Saved value is red.'
    context=requiredness_context(packet)
    assert [m['source_id'] for m in context['materials']]==['initial']
    assert 'Saved value is red.' not in str(context) and 'Actor changed final' not in str(context)


def test_generation_only_preserves_candidates_without_any_scoring_call(tmp_path):
    bundle, packet, template = fixture()
    seen = []
    def execute(jobs, parallel_models):
        replies = {}
        for job in jobs:
            role = job['role']; seen.append(role)
            assert role != 'score_frozen_checks'
            if role == 'major_goals':
                value = dict(groups=[dict(label='目标', operation='EDIT', scope='目标',
                    requirement_refs=template['groups'][0]['requirement_refs'])],
                    asset_roles=[dict(source_id='initial', role='REFERENCE_ONLY',
                        edit_location_prefixes=[], source_refs=[
                            {'source_id':'task_instruction','quote':'Match the reference.'},
                            {'source_id':'initial','quote':'Reference value is blue.'}])])
            elif role == 'subgroups':
                value = dict(subgroups=[dict(label='颜色', scope='目标颜色')])
            else:
                value = dict(items=deepcopy(template['groups'][0]['subgroups'][0]['items']))
            replies[job['packet']['batch_id']] = dict(raw=value, metrics={'seconds': 0})
        return replies
    raw, metrics = run_hierarchy(packet, tmp_path, execute, bundle, generation_only=True)
    assert seen == ['major_goals', 'subgroups', 'generate_checks_only']
    assert metrics['model_calls'] == 3 and raw['scoring_performed'] is False
    result = validate_candidates(bundle, raw)
    assert result['retained_candidates'] == 1
    assert 'assessment' not in result['groups'][0]['subgroups'][0]['items'][0]


def test_generation_sees_target_but_independent_scoring_request_cannot_see_it(tmp_path):
    task='Edit the target to match the reference.'
    elements=[{'location':'reference','text':'Use blue.'},
              {'location':'target','text':'TARGET_SECRET: currently missing.'}]
    text='\n'.join('['+e['location']+'] '+e['text'] for e in elements)
    bundle=make_source_bundle('generic','run',task,{'asset':{'role':'initial_asset',
        'sha256':sha256(text.encode()).hexdigest(),'observed_text':text,'elements':elements}})
    packet={'task':{'source_id':'task_instruction','text':task},'materials':[{
        'source_id':'asset','role':'initial_asset','observed_text':text,
        'record_locations':['reference','target'],
        'summary':{'summary':'TARGET_SECRET: currently missing.'}}],'history_steps':[]}
    taskref={'source_id':'task_instruction','quote':task}
    ref={'source_id':'asset','quote':'Use blue.','location':'reference'}
    seen=[]
    def execute(jobs,parallel_models):
        result={}
        for job in jobs:
            p=job['packet'];role=job['role'];seen.append(role)
            if role=='major_goals':
                value={'groups':[{'label':'编辑目标','scope':'target','operation':'EDIT','requirement_refs':[taskref]}],
                    'asset_roles':[{'source_id':'asset','role':'MIXED','edit_location_prefixes':['target'],
                                   'source_refs':[taskref,ref],'reason':'Original task identifies the target.'}]}
            elif role=='subgroups':value={'subgroups':[{'label':'颜色','scope':'target'}]}
            elif role=='generate_checks_only':
                assert 'TARGET_SECRET' in p['materials'][0]['observed_text']
                value={'items':[{'id':'c','label':'目标应使用蓝色','expected_condition':'目标应使用蓝色',
                    'scope':'target','requirement_kind':'DERIVED','applicability':'UNCERTAIN',
                    'applicability_note':'Check proposal','requirement_refs':[taskref],
                    'generation_refs':[{'source_id':'asset','quote':elements[1]['text'],'location':'target'}],
                    'missing_evidence':[]}]}
            else:
                assert role=='score_frozen_checks'
                assert 'TARGET_SECRET' not in str(p)
                assert p['materials'][0]['record_locations']==['reference']
                value={'evidence':[{'id':'r','source_ref':ref}],
                    'results':[{'id':i['id'],'review':{'axis':'CHECK_REQUIREDNESS',
                        'units':[{'direction':'SUPPORT','strength':.5,'evidence_ids':['r'],
                                  'missing_conditions':[]}],'missing_conditions':[],'reason':'Reference support.'}}
                               for i in p['assigned_items']]}
            result[p['batch_id']]={'raw':value,'metrics':{'seconds':.01}}
        return result
    raw,_=run_hierarchy(packet,tmp_path,execute,bundle)
    assert seen==['major_goals','subgroups','generate_checks_only','score_frozen_checks']
    assert 'TARGET_SECRET' in raw['groups'][0]['subgroups'][0]['items'][0]['generation_refs'][0]['quote']
    assert raw['evidence'][0]['source_ref']==ref
