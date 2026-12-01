from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import pytest

from mam.contextual_evidence_graph import make_source_bundle
from mam.offline_step_ledger import build_step_ledger
from mam.object_evidence_scoring import fingerprint
from mam.history_guided_field_scoring import prepare_history_packet,assess_history_batch


def fixture(tmp_path):
    run=tmp_path/'attempt';run.mkdir()
    (run/'transcript.json').write_text(json.dumps({'messages':[{'role':'user','content':'TASK:\nFill the required value.\n\nYou are at a fresh shell.'}]}))
    for i in (1,2):
        p=run/f'iter_{i:02d}';p.mkdir()
        (p/'program.py').write_text('print("an agent assertion")')
        (p/'trace.txt').write_text('an agent assertion\n')
        (p/'trace_meta.json').write_text(json.dumps({'exit_code':0}))
    (run/'grading.json').write_text('DO NOT READ')
    ledger=build_step_ledger(run)
    text='The authorized record specifies Alpha.'
    b=make_source_bundle('generic','attempt','Fill the required value.',{'record':{
        'role':'initial_asset','sha256':sha256(text.encode()).hexdigest(),
        'observed_text':'[record] '+text,'elements':[{'location':'record','text':text}]}})
    s={'run_id':'attempt','fields':[{'id':'f','target_node_id':'obj','control_id':'choice',
        'judgment_group':'choice','latest_attempted_value':'Alpha','writes':[{
            'iteration':1,'program_line':1,'attempted_value':'Alpha','source_ref':{
                'run_id':'attempt','relative_path':'iter_01/program.py',
                'sha256':sha256((run/'iter_01/program.py').read_bytes()).hexdigest()}}]}]}
    prepared,frozen,packet=prepare_history_packet(b,s,ledger)
    graph={'run_id':'attempt','source_bundle_sha256':fingerprint(b),'nodes':[{'id':'obj','type':'ENTITY'}],'edges':[]}
    raw={'evidence':[{'id':'e','source_ref':{'source_id':'record','quote':text,'location':'record'}}],
      'facts':[{'id':'fact','subject':'obj','predicate':'required_value','value':'Alpha','scope':'this field',
          'kind':'FACT','state':'OBSERVED','evidence_ids':['e'],'upstream_fact_ids':[]}],
      'assessments':[{'field_id':'f','hypothesis_id':'supported','evidence_id':'e','strength':1,'reason':'直接记录该值'}],
      'proofs':[{'id':'p','field_id':'f','hypothesis_id':'supported','all_of':['fact'],'strength':1,
          'reason':'适用原始记录直接支持','missing_premises':[]}],
      'coverage':[{'field_id':'f','hypothesis_id':h,'reason':'已检查'} for h in ['supported','refuted']],
      'field_notes':[{'field_id':'f','evidence_route':'第1步写入，对照授权记录','route_status':'INFERRED','missing_evidence':[]}]}
    return prepared,frozen,packet,graph,raw,run,s,ledger


def test_prior_history_bound_and_future_and_grader_excluded(tmp_path):
    b,f,p,g,raw,run,s,ledger=fixture(tmp_path)
    assert len(p['historical_records'])==2
    assert all(r['iteration']==1 for r in p['historical_records'])
    assert not any('grading' in r['path'] for r in p['historical_records'])
    trace=next(r for r in p['historical_records'] if r['kind']=='tool_observation')
    assert trace['producer_source_id']
    assert p['hypotheses_for_each_field']['supported'] and 'frozen_hypotheses' not in p


def test_certain_own_unit_confirms_value_but_not_execution(tmp_path):
    b,f,p,g,raw,*_=fixture(tmp_path);result=assess_history_batch(b,g,f,raw)
    row=result['field_results'][0]
    assert row['state']=='EVIDENCE_SUFFICIENT' and row['own_support']==1
    assert not row['runtime_success_or_final_task_completion_confirmed']
    assert not result['cross_field_transfer_applied']


@pytest.mark.parametrize('change',['weak','gap','agent_claim'])
def test_partial_unknown_or_agent_assertion_cannot_confirm(tmp_path,change):
    b,f,p,g,raw,*_=fixture(tmp_path)
    if change=='weak':raw['proofs'][0]['strength']=.5
    elif change=='gap':raw['proofs'][0]['missing_premises']=['适用性未知']
    else:raw['facts'][0]['kind']='AGENT_CLAIM'
    row=assess_history_batch(b,g,f,raw)['field_results'][0]
    assert row['state']=='UNKNOWN'


def test_opposing_support_keeps_conflict_open(tmp_path):
    b,f,p,g,raw,*_=fixture(tmp_path)
    other=deepcopy(raw['proofs'][0]);other.update(id='p2',hypothesis_id='refuted',strength=.5)
    raw['proofs'].append(other)
    assert assess_history_batch(b,g,f,raw)['field_results'][0]['state']=='CONFLICT'


def test_changed_source_and_cross_run_are_rejected(tmp_path):
    b,f,p,g,raw,run,s,l=fixture(tmp_path)
    (run/'iter_01/program.py').write_text('changed')
    with pytest.raises(ValueError,match='changed'):prepare_history_packet(b,s,l)
    s['run_id']='other'
    with pytest.raises(ValueError,match='Cross-run'):prepare_history_packet(b,s,l)


def test_raw_history_quote_location_binds_actual_bytes_without_display_prefix(tmp_path):
    from mam.filled_field_batch import _batch_refs
    b,f,p,g,raw,*_=fixture(tmp_path)
    record=next(r for r in p['historical_records'] if r['kind']=='tool_observation')
    ref=_batch_refs([{'source_id':record['source_id'],'location':'entire_file',
        'quote':'an agent assertion'}],b)[0]
    assert b['sources'][record['source_id']]['observed_text'][ref['start']:ref['end']]=='an agent assertion'
