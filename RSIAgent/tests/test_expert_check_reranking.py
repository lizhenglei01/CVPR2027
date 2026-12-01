import pytest
from mam.expert_check_reranking import rerank


def fixture():
    experts=[{'id':'e1','old_rank':1},{'id':'e2','old_rank':2}]
    checks=[{'id':'c1','label':'specific target','hypotheses':{
        'SUPPORT':'require x','REFUTE':'do not require x'},
        'scores':{'SUPPORT':1.0,'REFUTE':0.5}}]
    return experts,checks


def link(**kwargs):
    return dict(check_id='c1',check_direction='SUPPORT',relation='CHECK_IMPLIES_EXPERT',
                same_object=True,conclusion_aligned=True,missing_conditions=[],reason='bound',**kwargs)


def test_no_matches_keep_all_candidates_and_prior_order():
    e,c=fixture();r=rerank(e,c,{'results':[{'expert_id':x['id'],'matches':[]} for x in e]})
    assert [x['id'] for x in r['ranked_experts']]==['e1','e2']
    assert all(x['rank_score']==0 and x['status']=='NO_USABLE_SUPPORT' for x in r['ranked_experts'])


def test_admitted_specific_support_can_promote_old_second():
    e,c=fixture();r=rerank(e,c,{'results':[{'expert_id':'e1','matches':[]},
        {'expert_id':'e2','matches':[link()]}]})
    assert r['ranked_experts'][0]['id']=='e2'
    assert r['ranked_experts'][0]['support']==1


@pytest.mark.parametrize('change',[
    {'relation':'EXPERT_IMPLIES_CHECK'}, {'relation':'RELATED'},
    {'missing_conditions':['needs actual state']}, {'same_object':False},
    {'conclusion_aligned':False}])
def test_generic_requirements_or_unproved_conditions_never_supply_score(change):
    e,c=fixture();m=link();m.update(change)
    r=rerank(e,c,{'results':[{'expert_id':'e1','matches':[]},
        {'expert_id':'e2','matches':[m]}]})
    assert [x['id'] for x in r['ranked_experts']]==['e1','e2']
    assert r['ranked_experts'][1]['rank_score']==0


def test_duplicate_and_multiple_supports_use_max_not_material_count():
    e,c=fixture();c.append(dict(c[0],id='c2'))
    m=link();m2=link();m2['check_id']='c2'
    r=rerank(e,c,{'results':[{'expert_id':'e1','matches':[m,m,m2]},
        {'expert_id':'e2','matches':[]}]})
    assert r['ranked_experts'][0]['support']==1
    assert r['validation_errors'][0]['error']=='Duplicate match ignored'


def test_negative_check_hypothesis_is_not_automatically_negative_for_expert():
    e,c=fixture();m=link();m['check_direction']='REFUTE'
    r=rerank(e,c,{'results':[{'expert_id':'e1','matches':[]},
        {'expert_id':'e2','matches':[m]}]})
    assert r['ranked_experts'][0]['id']=='e2'
    assert r['ranked_experts'][0]['support']==0.5


def test_contradicting_check_score_lowers_rank_without_deleting_expert():
    e,c=fixture();m=link();m['relation']='CHECK_CONTRADICTS_EXPERT'
    r=rerank(e,c,{'results':[{'expert_id':'e1','matches':[m]},
        {'expert_id':'e2','matches':[]}]})
    assert r['ranked_experts'][1]['id']=='e1'
    assert r['ranked_experts'][1]['rank_score']==-1


def test_missing_or_duplicate_model_rows_remain_visible_and_do_not_get_scored():
    e,c=fixture();r=rerank(e,c,{'results':[{'expert_id':'e1','matches':[link()]},
        {'expert_id':'e1','matches':[link()]}]})
    assert r['coverage']['retained']==2
    assert r['coverage']['matching_errors']==2
    assert all(x['rank_score']==0 for x in r['ranked_experts'])


def test_previously_excluded_candidate_is_scored_but_not_reintroduced_to_ranking():
    e,c=fixture();e[1]['ranking_eligible']=False
    r=rerank(e,c,{'results':[{'expert_id':'e1','matches':[]},
        {'expert_id':'e2','matches':[link()]}]})
    assert r['ranked_experts'][0]['id']=='e1'
    assert r['ranked_experts'][1]['support']==1
    assert r['ranked_experts'][1]['new_rank'] is None
