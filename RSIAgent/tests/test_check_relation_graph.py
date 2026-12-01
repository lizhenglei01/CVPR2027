from copy import deepcopy
import pytest

from test_compute_saved_check_support import fixture
from mam.check_relation_graph import bind_relations,apply_citation_repairs
from mam.edit_scope_evidence import resolve_edit_scope_policy
from mam.automatic_evidence_transfer import _hypothesis_pairs
from tools.compute_saved_check_support import compute
from tools.build_saved_check_relations import make_packet


def relation_fixture():
    b,a,p,t,_=fixture()
    # Object-specific hypotheses retain separate IDs and literal statements.
    for oid,obj in a['objects'].items():
        mapping={old:oid+'_'+old for old in obj['hypotheses']}
        obj['hypotheses']={mapping[h]:text+'；对象='+oid for h,text in obj['hypotheses'].items()}
        obj['judgment_group']='separate_'+oid
        for e in obj['evidence']:e['strengths']={mapping[h]:v for h,v in e['strengths'].items()}
        for proof in p['proofs']:
            if proof['object_id']==oid:proof['hypothesis_id']=mapping[proof['hypothesis_id']]
        for c in p['coverage']:
            if c['object_id']==oid:c['hypothesis_id']=mapping[c['hypothesis_id']]
    task={'source_id':'task_instruction','quote':b['sources']['task_instruction']['observed_text']}
    ref={'source_id':'a','location':'record','quote':'Literal fact a'}
    policy=resolve_edit_scope_policy(b,[{'source_id':sid,'role':'REFERENCE_ONLY','edit_location_prefixes':[],
        'reason':'Original reference','source_refs':[task,{'source_id':sid,'quote':'Literal fact '+sid,'location':'record'}]}
        for sid,s in b['sources'].items() if s['kind']=='initial_asset'])
    raw={'contexts':[{'id':'reference','label':'共同参照','reference_anchor':{'source_id':'a','location':'record'},
        'source_refs':[ref],'reason':'A concrete reference, independent of current results.'}],
        'judgment_groups':[{'id':'dimension','label':'同类属性规范','decision_dimension':'同一参照属性的规范适用',
        'support_meaning':'参照属性应适用','refute_meaning':'参照属性不应适用','mapping_kind':'CONTEXTUAL_ANALOGY',
        'member_check_ids':['o','receiver'],'context_ids':['reference'],'source_refs':[task,ref],
        'reason':'Explicit analogy proposal, not independently verified equivalence.'}]}
    return b,a,p,t,policy,raw


def test_relation_view_preserves_proofs_strengths_and_original_hypothesis_ids():
    b,a,p,t,policy,raw=relation_fixture();original=deepcopy(a)
    graph,view,audit=bind_relations(raw,b,policy,t,a)
    assert not audit['errors'] and len(graph['edges'])==2
    assert a==original
    for oid in a['objects']:
        assert view['objects'][oid]['hypotheses']==a['objects'][oid]['hypotheses']
        assert view['objects'][oid]['evidence']==a['objects'][oid]['evidence']
    rows,status,_,transfer,_=compute(b,view,p,t,graph)
    assert rows[1]['combined_positive']==.5 and rows[1]['requiredness_state']=='UNKNOWN'
    assert len(transfer['transfers'])==1
    assert transfer['transfers'][0]['hypothesis_mapping_basis']=='explicit_source_bound_contextual_analogy'
    assert not transfer['transfers'][0]['semantic_context_transfer_independently_verified']


def test_unknown_reference_or_ambiguous_member_does_not_create_edges():
    for mode in ['unknown_context','duplicate_member','wrong_source_quote']:
        b,a,p,t,policy,raw=relation_fixture()
        if mode=='unknown_context':raw['judgment_groups'][0]['context_ids']=['missing']
        elif mode=='duplicate_member':raw['judgment_groups'][0]['member_check_ids'].append('o')
        else:raw['contexts'][0]['source_refs'][0]['quote']='invented'
        graph,view,audit=bind_relations(raw,b,policy,t,a)
        assert not graph['edges'] and audit['errors'] and view==a


def test_excluded_reference_region_cannot_ground_context():
    b,a,p,t,policy,raw=relation_fixture()
    policy['sources']['a']['allowed_records']=[]
    graph,view,audit=bind_relations(raw,b,policy,t,a)
    assert not graph['edges'] and audit['errors']


def test_relation_input_contains_no_scores_prior_opinions_or_generation_evidence():
    b,a,p,t,policy,raw=relation_fixture()
    t['groups'][0]['subgroups'][0]['items'][0]['generation_refs']=[{'quote':'HIDDEN_TARGET'}]
    t['groups'][0]['subgroups'][0]['items'][0]['assessment']['reason']='HIDDEN_SCORE_REASON'
    context={'task':{'source_id':'task_instruction','text':b['sources']['task_instruction']['observed_text']},
        'materials':[{'source_id':sid,'role':s['kind'],'observed_text':s['observed_text']}
                     for sid,s in b['sources'].items() if s['kind']=='initial_asset'],
        'history_steps':[{'sentence':'HIDDEN_HISTORY'}]}
    packet=make_packet(t,context,b,policy);text=str(packet)
    assert all(x not in text for x in ['HIDDEN_TARGET','HIDDEN_SCORE_REASON','HIDDEN_HISTORY','required_support_score'])


def test_citation_repair_cannot_rewrite_a_valid_group_or_add_unrequested_links():
    _,_,_,_,_,raw=relation_fixture();valid=deepcopy(raw['judgment_groups'][0])
    raw['contexts'].append({'id':'bad','label':'broken'})
    corrected=deepcopy(raw);corrected['contexts'][-1]['label']='fixed'
    corrected['judgment_groups'][0]['member_check_ids']=['invented','other']
    corrected['judgment_groups'].append({'id':'new','member_check_ids':['x','y']})
    audit={'errors':[{'stage':'context','proposal':{'id':'bad'},'error':'citation'}]}
    result,scope=apply_citation_repairs(raw,corrected,audit)
    assert result['judgment_groups']==[valid]
    assert result['contexts'][-1]['label']=='fixed'
    assert scope['valid_proposals_frozen'] and not scope['unrequested_new_ids_accepted']


def test_explanatory_gloss_cannot_redefine_frozen_requiredness_or_flip_direction():
    b,a,p,t,policy,raw=relation_fixture()
    raw['judgment_groups'][0]['refute_meaning']='An unverified explanatory gloss, not a new hypothesis.'
    graph,view,audit=bind_relations(raw,b,policy,t,a)
    assert not audit['errors']
    compute(b,view,p,t,graph)
    mapping=graph['hypothesis_alignment_groups'][0]
    assert mapping['model_meaning_usage']=='ANNOTATION_ONLY_NOT_A_FROZEN_HYPOTHESIS_DEFINITION'
    member=mapping['members']['receiver'];member['SUPPORT'],member['REFUTE']=member['REFUTE'],member['SUPPORT']
    with pytest.raises(ValueError,match='requiredness direction'):
        _hypothesis_pairs(view['objects']['o'],view['objects']['receiver'],graph,b)
