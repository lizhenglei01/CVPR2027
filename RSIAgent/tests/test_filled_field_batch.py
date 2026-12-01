from copy import deepcopy
from hashlib import sha256
import pytest
from mam.contextual_evidence_graph import make_source_bundle
from mam.object_evidence_scoring import fingerprint
from mam.filled_field_batch import validate_hypotheses,score_batch,field_packet


def fixture(count=2):
    text='Policy permits Alpha and Beta; this item is Alpha.'
    b=make_source_bundle('generic','run','Use the supplied policy.',{'policy':{
        'role':'initial_asset','sha256':sha256(text.encode()).hexdigest(),
        'observed_text':'[record] '+text,'elements':[{'location':'record','text':text}]}})
    g={'run_id':'run','source_bundle_sha256':fingerprint(b),
       'nodes':[{'id':'record','type':'ENTITY'}],'edges':[]}
    s={'run_id':'run','fields':[{'id':'f'+str(i),'target_node_id':'record','control_id':'input'+str(i),
        'judgment_group':'choice','latest_attempted_value':'Alpha','runtime_success_verified':False,
        'writes':[]} for i in range(count)]}
    raw={'fields':[{'id':f['id'],'question':'选择哪一项？','requiredness':'EXPLICIT',
        'requiredness_reason':'Task asks to apply policy.','hypotheses':[
            {'id':'a','statement':'Alpha','source_refs':[{'source_id':'policy','quote':'Alpha and Beta'}]},
            {'id':'b','statement':'Beta','source_refs':[{'source_id':'policy','quote':'Beta'}]}]}
        for f in s['fields']],'open_fields':[]}
    frozen=validate_hypotheses(b,g,s,raw)
    h=frozen['objects'][0]['hypotheses'][0]['id']
    e={'evidence':[{'id':'e','source_ref':{'source_id':'policy','quote':text,'location':'record'}}],
       'facts':[{'id':'fact','subject':'record','predicate':'choice','value':'Alpha','scope':'this record',
          'kind':'FACT','state':'OBSERVED','evidence_ids':['e'],'upstream_fact_ids':[]}],
       'assessments':[{'field_id':'f0','hypothesis_id':h,'evidence_id':'e','strength':1,'reason':'Direct rule and fact.'}],
       'proofs':[{'id':'p','field_id':'f0','hypothesis_id':h,'all_of':['fact'],'strength':1,
          'missing_premises':[],'reason':'Complete support.'}],
       'coverage':[{'field_id':o['id'],'hypothesis_id':h['id'],'reason':'Evidence checked; no affirmative support if no proof.'}
           for o in frozen['objects'] for h in o['hypotheses']]}
    return b,g,s,raw,frozen,e


def test_all_fields_generated_once_then_all_pairs_scored():
    b,g,s,raw,f,e=fixture(55)
    r=score_batch(b,g,f,e)
    assert r['coverage']=={'input_fields':55,'judged_fields':55,'open_fields':0,'hypotheses':110}
    assert len(r['proof_unit_audit']['units'])==1
    assert r['proof_unit_audit']['units'][0]['support']==1
    assert len(r['support_scores']['summaries'])==55


def test_frozen_hypotheses_cannot_change_between_batches():
    b,g,s,raw,f,e=fixture();f['objects'][0]['hypotheses'][0]['statement']='Other'
    with pytest.raises(ValueError,match='changed'):score_batch(b,g,f,e)


def test_missing_pair_cannot_disappear_silently():
    b,g,s,raw,f,e=fixture();e['coverage'].pop()
    with pytest.raises(ValueError,match='coverage'):score_batch(b,g,f,e)


def test_unbound_evidence_blocks_proof_instead_of_giving_score():
    b,g,s,raw,f,e=fixture();e['evidence'][0]['source_ref']['quote']='Not in the source'
    r=score_batch(b,g,f,e)
    assert not r['proof_unit_audit']['units']
    assert len(r['proof_unit_audit']['incomplete_proofs'])==1
    assert r['validation_errors']
    assert all(row['status']=='UNKNOWN' for row in r['support_scores']['summaries'])


def test_joint_proof_can_exist_without_individual_material_points():
    b,g,s,raw,f,e=fixture();e['assessments']=[]
    r=score_batch(b,g,f,e)
    assert r['proof_unit_audit']['units'][0]['support']==1
    assert all(v['strength']==0 for ev in r['analysis']['objects']['f0']['evidence'] for v in ev['strengths'].values())


def test_requiredness_stays_separate_from_actor_assignment():
    b,g,s,raw,f,e=fixture();raw['fields'][0]['requiredness']='SYSTEM_ASSIGNED'
    frozen=validate_hypotheses(b,g,s,raw)
    assert len(frozen['objects'])==2 and frozen['objects'][0]['requiredness']=='SYSTEM_ASSIGNED'


def test_stage_one_missing_field_is_error_but_bad_reference_retains_open_field():
    b,g,s,raw,f,e=fixture();raw['fields'].pop()
    with pytest.raises(ValueError,match='omitted'):validate_hypotheses(b,g,s,raw)
    b,g,s,raw,f,e=fixture();raw['fields'][0]['hypotheses'][0]['source_refs'][0]['quote']='fabricated'
    frozen=validate_hypotheses(b,g,s,raw)
    assert len(frozen['objects'])==1 and frozen['open_fields'][0]['id']=='f0'


def test_bool_is_not_a_numeric_strength():
    b,g,s,raw,f,e=fixture();e['assessments'][0]['strength']=True
    with pytest.raises(ValueError,match='strength'):score_batch(b,g,f,e)


def test_runner_makes_exactly_two_batches_and_scores_without_more_calls(tmp_path):
    import json
    from tools.run_filled_field_batch import run
    b,g,s,raw,f,e=fixture()
    archive=tmp_path/'run';archive.mkdir()
    paths=[]
    for name,data in [('scope',s),('bundle',b),('graph',g)]:
        p=tmp_path/(name+'.json');p.write_text(json.dumps(data));paths.append(p)
    calls=[]
    def model(prompt,packet):
        calls.append(packet)
        return deepcopy(raw if len(calls)==1 else e)
    out=tmp_path/'output'
    result=run(*paths,archive,out,model=model)
    assert len(calls)==2
    assert len(calls[0]['fields'])==2 and len(calls[1]['frozen_hypotheses'])==2
    assert result['coverage']['hypotheses']==4
    execution=json.loads((out/'execution.json').read_text())
    assert execution['status']=='COMPLETE' and execution['model_calls']==2
    assert execution['actor_executed'] is False and execution['grader_read'] is False
