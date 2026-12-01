from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import os
import time
import pytest
from mam.contextual_evidence_graph import make_source_bundle
from mam.object_evidence_scoring import fingerprint
from mam.parallel_field_review import split_packets,aggregate
from tools.run_parallel_field_review import execute


def fixture(count=55):
    text='Original record establishes Alpha.'
    b=make_source_bundle('generic','run','Use the record.',{'record':{
        'role':'initial_asset','sha256':sha256(text.encode()).hexdigest(),
        'observed_text':'[record] '+text,'elements':[{'location':'record','text':text}]}})
    fs=[{'id':'f'+str(i),'target_node_id':'obj','control_id':'value','judgment_group':'choice',
         'latest_attempted_value':'Alpha','writes':[]} for i in range(count)]
    s={'run_id':'run','fields':fs}
    packet={'run_id':'run','fields':fs,'sources':[{'source_id':'record','observed_text':b['sources']['record']['observed_text']}],
        'historical_records':[],'limitations':['Original snapshot limitations retained.']}
    g={'run_id':'run','source_bundle_sha256':fingerprint(b),'nodes':[{'id':'obj','type':'ENTITY'}],'edges':[]}
    jobs=split_packets(packet)
    responses={j['batch_id']:{'raw':{'evidence':[{'id':'e','source_ref':{
        'source_id':'record','location':'record','quote':text}}],
        'results':[{'id':f['id'],'units':[{'direction':'SUPPORT','strength':1,'evidence_ids':['e'],
        'missing_conditions':[]}],'missing_conditions':[],'reason':'原始记录直接支持。'} for f in j['assigned_fields']]}} for j in jobs}
    return s,b,g,jobs,responses


def test_default_ten_balanced_batches_cover_every_one_of_55_without_material_filtering():
    s,b,g,jobs,responses=fixture()
    assert [len(j['assigned_fields']) for j in jobs]==[6]*5+[5]*5
    assert len({j['material_fingerprint'] for j in jobs})==1
    assert all(j['materials']==jobs[0]['materials'] for j in jobs)
    r=aggregate(s,b,g,jobs,responses)
    assert r['coverage_metrics']=={'expected':55,'retained':55,'model_returned':55,'valid_result_rows':55,'omitted':0}
    assert all(f['state']=='EVIDENCE_SUFFICIENT' for f in r['field_results'])
    assert len(r['compact_proposal']['evidence'])==1


def test_omitted_item_and_failed_batch_are_unknown_not_deleted():
    s,b,g,jobs,responses=fixture()
    lost=responses['batch_01']['raw']['results'].pop()['id']
    responses['batch_02']={'error':'model unavailable'}
    r=aggregate(s,b,g,jobs,responses)
    fields={f['id']:f for f in r['field_results']}
    assert len(fields)==55 and fields[lost]['state']=='UNKNOWN'
    assert all(fields[f['id']]['state']=='UNKNOWN' for f in jobs[1]['assigned_fields'])
    assert r['coverage_metrics']['omitted']==7


def test_unbound_or_unseen_quote_never_gives_positive_unit():
    for unseen in [False,True]:
        s,b,g,jobs,responses=fixture(1)
        if unseen:jobs[0]['materials']['sources']=[]
        else:responses['batch_01']['raw']['evidence'][0]['source_ref']['quote']='fabricated'
        r=aggregate(s,b,g,jobs,responses)
        assert r['field_results'][0]['state']=='UNKNOWN'
        assert r['field_results'][0]['own_support']==0
        assert r['evidence_metrics']['citation_errors']==1
        assert r['field_results'][0]['review_status']=='CITATION_LOCALIZATION_ERROR'
        assert r['batch_errors'][0]['evidence_absence_proven'] is False


def test_duplicate_or_malformed_rows_do_not_become_certain():
    for malformed in ['duplicate','malformed']:
        s,b,g,jobs,responses=fixture(1);rows=responses['batch_01']['raw']['results']
        if malformed=='duplicate':rows.append(deepcopy(rows[0]))
        else:rows[0]['units'].append({'direction':'REFUTE','strength':True,'evidence_ids':['e'],'missing_conditions':[]})
        r=aggregate(s,b,g,jobs,responses)
        assert r['field_results'][0]['state']=='UNKNOWN'
        assert not r['proof_unit_audit']['units']


def test_missing_condition_blocks_confirmation_and_joint_materials_not_summed():
    s,b,g,jobs,responses=fixture(1)
    raw=responses['batch_01']['raw'];raw['evidence'].append({'id':'another','source_ref':raw['evidence'][0]['source_ref']})
    raw['results'][0]['units'][0]['evidence_ids']=['e','another']
    r=aggregate(s,b,g,jobs,responses)
    assert r['field_results'][0]['own_support']==1
    assert len(r['proof_unit_audit']['units'])==1
    raw['results'][0]['missing_conditions']=['适用范围未证实']
    assert aggregate(s,b,g,jobs,responses)['field_results'][0]['state']=='UNKNOWN'


def test_each_item_has_its_own_strength_even_for_identical_evidence():
    s,b,g,jobs,responses=fixture(2)
    responses['batch_02']['raw']['results'][0]['units'][0]['strength']=.5
    r=aggregate(s,b,g,jobs,responses)
    assert sorted(f['own_support'] for f in r['field_results'])==[.5,1]


def test_invalid_parallelism_and_bad_coverage_rejected():
    for n in [0,True,129]:
        with pytest.raises(ValueError):split_packets({'fields':[{'id':'a'}]},n)
    s,b,g,jobs,responses=fixture(2);jobs.pop()
    with pytest.raises(ValueError,match='coverage'):aggregate(s,b,g,jobs,responses)


def test_disjoint_fields_cannot_share_a_batch_response_id():
    s,b,g,jobs,responses=fixture(2)
    jobs[1]['batch_id']=jobs[0]['batch_id']
    with pytest.raises(ValueError,match='Duplicate batch IDs'):aggregate(s,b,g,jobs,responses)


def overlap_worker(job):
    root=Path(job['output']);root.mkdir(exist_ok=True)
    (root/str(os.getpid())).write_text('started')
    until=time.monotonic()+5
    while len(list(root.iterdir()))<2 and time.monotonic()<until:time.sleep(.01)
    return {'pid':os.getpid(),'simultaneous_processes_seen':len(list(root.iterdir()))}


def test_worker_processes_are_independent_and_overlap(tmp_path):
    jobs=[{'packet':{'batch_id':str(i)},'output':str(tmp_path/'markers')} for i in range(2)]
    r=execute(jobs,parallel_models=2,worker_fn=overlap_worker)
    assert len({x['pid'] for x in r.values()})==2
    assert all(x['simultaneous_processes_seen']==2 for x in r.values())
