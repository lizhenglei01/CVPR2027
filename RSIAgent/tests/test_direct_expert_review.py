from hashlib import sha256
from mam.contextual_evidence_graph import make_source_bundle
from mam.direct_expert_review import build_packet,score_response


def fixture():
    rule='Use the corresponding clickable reference link.'
    final='Final reference link list is empty.'
    bundle=make_source_bundle('task','run',rule,{'final':{
        'role':'final_artifact','sha256':sha256(final.encode()).hexdigest(),
        'observed_text':final,'elements':[]}})
    expert={'id':'expert1','statement':'The final reference is missing its required clickable link.',
            'old_rank':2,'target_field':'reference hyperlink','unresolved_facts':[]}
    packet,scope=build_packet([expert],bundle,[]);packet['batch_id']='batch'
    raw={'evidence':[{'id':'rule','source_ref':{'source_id':'task_instruction','quote':rule}},
                     {'id':'observed','source_ref':{'source_id':'final','quote':final}}],
         'results':[{'id':'expert1','units':[{'direction':'SUPPORT','strength':1,
            'evidence_ids':['rule','observed'],'missing_conditions':[]}],
            'missing_conditions':[],'reason':'Rule and observed absence jointly establish missing required link.'}]}
    return packet,scope,bundle,raw


def test_expert_claim_is_scored_directly_with_rules_and_observed_state():
    p,s,b,raw=fixture();r=score_response(s,b,p,{'raw':raw})
    row=r['field_results'][0]
    assert row['own_support']==1 and row['own_refutation']==0
    assert row['state']=='EVIDENCE_SUFFICIENT'
    hypotheses=r['analysis']['objects']['expert1']['hypotheses']
    assert all('专家假设' in h for h in hypotheses.values())
    assert not any('应当要求' in h for h in hypotheses.values())


def test_missing_applicability_keeps_the_joint_proof_unscored():
    p,s,b,raw=fixture();raw['results'][0]['units'][0]['missing_conditions']=['unknown applicability']
    r=score_response(s,b,p,{'raw':raw})
    assert r['field_results'][0]['own_support']==0
    assert r['field_results'][0]['state']=='UNKNOWN'


def test_bad_citation_cannot_be_accepted_as_proven_fact():
    p,s,b,raw=fixture();raw['evidence'][1]['source_ref']['quote']='not actually observed'
    r=score_response(s,b,p,{'raw':raw})
    assert r['field_results'][0]['own_support']==0
    assert r['batch_errors']


def test_old_rank_and_inspection_scores_are_not_in_model_input():
    p,_,_,_=fixture()
    assert all('old_rank' not in f for f in p['assigned_fields'])
    assert 'required_support_score' not in str(p)
    assert p['input_truncated'] is False
    assert 'final' in [s['source_id'] for s in p['sources']]
