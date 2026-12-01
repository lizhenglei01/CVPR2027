from copy import deepcopy

from test_hierarchical_check_review import fixture
from tools.run_summary_check_pipeline import validate_candidates
from tools.score_saved_check_tree import make_jobs,merge_scores,items
from mam.check_tree_scoring import score_generated_checks


def setup_tree():
    bundle,packet,raw=fixture();tree=validate_candidates(bundle,raw)
    return bundle,packet,raw,tree


def test_jobs_withhold_generation_refs_previous_reviews_and_final(tmp_path):
    bundle,packet,raw,tree=setup_tree()
    item=items(tree)[0];item['generation_refs']=[{'quote':'TARGET_ONLY_MARKER'}]
    item['missing_evidence']=['PREVIOUS_OPINION_MARKER']
    packet['history_steps']=[{'text':'HISTORY_ONLY_MARKER'}]
    jobs=make_jobs(tree,packet,bundle,raw['source_role_policy'],tmp_path)
    assert len(jobs)==1
    p=jobs[0]['packet'];text=str(p)
    assert all(m['role']=='initial_asset' for m in p['materials'])
    assert all(v not in text for v in ('TARGET_ONLY_MARKER','PREVIOUS_OPINION_MARKER','HISTORY_ONLY_MARKER','Saved value is red.'))
    assert set(p['assigned_items'][0])=={'id','label','expected_condition','scope','requirement_kind'}


def test_frozen_identity_unchanged_and_proof_scores_via_existing_scorer():
    bundle,packet,raw,tree=setup_tree();original=deepcopy(items(tree)[0])
    row={'id':original['id'],'label':'MUTATED','expected_condition':'MUTATED','review':deepcopy(raw['groups'][0]['subgroups'][0]['items'][0]['review'])}
    responses={'s':{'raw':{'results':[row],'evidence':deepcopy(raw['evidence'])}}}
    merged=merge_scores(tree,responses,raw['source_role_policy'])
    score_generated_checks(bundle,packet,tree,merged)
    item=items(tree)[0]
    assert item['label']==original['label'] and item['expected_condition']==original['expected_condition']
    assert item['assessment']['required_support_score']==1
    assert merged['evidence'][0]['id']=='s/e1'


def test_missing_duplicate_or_unassigned_result_never_deletes_candidate():
    for rows in ([],[{'id':'not_assigned','review':{}}],[{'id':'c1','review':{}},{'id':'c1','review':{}}]):
        bundle,packet,raw,tree=setup_tree()
        merged=merge_scores(tree,{'s':{'raw':{'results':rows}}},raw['source_role_policy'])
        score_generated_checks(bundle,packet,tree,merged)
        assert len(items(tree))==1 and items(tree)[0]['assessment']['requiredness_state']=='UNKNOWN'
        assert merged['response_errors']


def test_duplicate_evidence_is_not_arbitrarily_selected():
    bundle,packet,raw,tree=setup_tree();review=raw['groups'][0]['subgroups'][0]['items'][0]['review']
    responses={'s':{'raw':{'results':[{'id':'c1','review':review}],
        'evidence':raw['evidence']+[deepcopy(raw['evidence'][0])]}}}
    merged=merge_scores(tree,responses,raw['source_role_policy'])
    score_generated_checks(bundle,packet,tree,merged)
    assert items(tree)[0]['assessment']['required_support_score']==0
    assert merged['response_errors']
