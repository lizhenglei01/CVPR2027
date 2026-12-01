from copy import deepcopy
import pytest

from test_evidence_proof_units import transfer_fixture
from mam.evidence_proof_units import validate_proof_graph,analyze_proof_units
from tools.compute_saved_check_support import compute


def fixture():
    bundle,analysis,raw,graph=transfer_fixture()
    for obj in analysis['objects'].values():
        obj['hypotheses']={'yes':'应当要求：适用同一规则','no':'不应当要求：适用同一规则'}
    proof=validate_proof_graph(bundle,analysis,raw)
    tree={'groups':[{'label':'交付物','subgroups':[{'label':'类别','items':[
        {'id':oid,'label':oid,'expected_condition':'适用同一规则','assessment':{
            'required_support_score':1 if oid=='o' else 0,'not_required_support_score':0,
            'requiredness_state':'SUPPORTED' if oid=='o' else 'UNKNOWN'}}
        for oid in analysis['objects']]}]}]}
    return bundle,analysis,proof,tree,graph


def test_absent_graph_is_explicit_and_does_not_create_peer_transfers():
    b,a,p,t,_=fixture();before=deepcopy([b,a,p,t])
    rows,status,_,transfer,graph=compute(b,a,p,t)
    assert len(rows)==2 and status['sendable_1_1_units']==1
    assert not graph['edges'] and not transfer['transfers']
    assert status['relation_graph_supplied'] is False
    assert rows[1]['combined_positive']==0 and rows[1]['preferred_hypothesis']=='UNKNOWN'
    assert before==[b,a,p,t]


def test_reuses_existing_joint_proof_once_and_half_point_transfer():
    b,a,p,t,g=fixture();rows,status,audit,transfer,_=compute(b,a,p,t,g)
    assert len(audit['units'])==1 and len(audit['units'][0]['fact_keys'])==3
    assert len(transfer['transfers'])==1
    assert rows[0]['own_positive']==rows[0]['combined_positive']==1
    assert rows[1]['own_positive']==0 and rows[1]['combined_positive']==.5
    assert rows[1]['requiredness_state']=='UNKNOWN'
    assert rows[1]['preferred_hypothesis']=='应当要求'
    assert not status['recursive_transfer'] and status['model_calls']==0


def test_different_judgment_groups_block_even_shared_context():
    b,a,p,t,g=fixture();a['objects']['receiver']['judgment_group']='other'
    rows,status,_,transfer,_=compute(b,a,p,t,g)
    assert not transfer['transfers'] and rows[1]['combined_positive']==0
    assert status['pair_blocker_counts']['different_judgment_groups']==1


def test_cross_run_graph_or_changed_frozen_score_rejected():
    b,a,p,t,g=fixture();g['run_id']='other'
    with pytest.raises(ValueError,match='Cross-run'):compute(b,a,p,t,g)
    b,a,p,t,g=fixture();t['groups'][0]['subgroups'][0]['items'][0]['assessment']['required_support_score']=3
    with pytest.raises(ValueError,match='frozen score'):compute(b,a,p,t,g)
