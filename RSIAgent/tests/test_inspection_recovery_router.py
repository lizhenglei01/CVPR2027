from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace
import pytest

from mam.contextual_evidence_graph import make_source_bundle
from mam.check_tree_scoring import attach_final_observations
from mam.inspection_recovery_router import plan_recovery
from mam.controller import Controller
from mam.types import MAMConfig
from mam.attribution import source_only_attribution_input,_primary_observed_text


def fixture():
    task='Match the reference color.'
    initial='Reference color is blue.';final='Saved color is red.'
    bundle=make_source_bundle('generic_task','original_run',task,{
        'initial':{'role':'initial_asset','sha256':sha256(initial.encode()).hexdigest(),
                   'observed_text':initial,'elements':[]},
        'final':{'role':'final_artifact','sha256':sha256(final.encode()).hexdigest(),
                 'observed_text':final,'elements':[]}})
    item={'id':'color','label':'Target color','expected_condition':'Target uses blue.',
        'requirement_refs':[{'source_id':'task_instruction','quote':task}],
        'bound_scoring_evidence':[{'source_ref':{'source_id':'initial','quote':initial}}],
        'assessment':{'review_status':'REVIEWED','comprehensive_support':1,
                      'comprehensive_refutation':0},'scope':'target color'}
    tree={'task_id':'generic_task','run_id':'original_run','groups':[
        {'id':'g','operation':'EDIT','subgroups':[{'id':'s','items':[item]}]}]}
    repair={'check_id':'color','target':'target color','instruction':'Set the target color to blue.',
        'operation':'EDIT','preconditions_known':True,'within_scope':True,
        'reversible':True,'requires_method_change':False}
    observations=[{'id':'color','state':'MISMATCH','observation':final,
                   'refs':[{'source_id':'final','quote':final}]}]
    assert not attach_final_observations(bundle,tree,observations)
    return bundle,tree,repair


def item(tree):return tree['groups'][0]['subgroups'][0]['items'][0]


def as_trial(repair):
    repair['mode']='TRIAL'
    repair['trial']=dict(hypothesis='The referenced color should apply to this target.',
        write_scope='Only the target color.',verification='Read back color and compare unchanged properties.',
        rollback='Restore the original saved color and verify the original file.',
        accept_if='Preferred color is persisted and no unrelated property changes.',
        reject_if='The target cannot be identified or another property changes.',
        commit_policy='LOCAL_ONLY_UNTIL_VALIDATED',assumption_check_ids=[],shared_context_id='',
        refs=[{'source_id':'initial','quote':'Reference color is blue.'}])
    return repair


def test_supported_deviation_routes_to_direct_without_changing_scores():
    b,t,p=fixture();before=deepcopy(t)
    result=plan_recovery(b,t,[p])
    assert result['route']=='DIRECT' and result['direct_check_ids']==['color']
    assert result['model_calls']==0 and result['task_completion_claimed'] is False
    assert t==before


def test_transferred_half_support_can_be_a_reversible_preferred_repair():
    b,t,p=fixture();item(t)['assessment']['comprehensive_support']=0
    item(t)['comprehensive_assessment']={'combined_positive':0.5,'combined_negative':0}
    result=plan_recovery(b,t,[as_trial(p)])
    assert result['route']=='DIRECT'
    assert result['decisions'][0]['requirement_state']=='PREFERRED'
    assert result['decisions'][0]['repair_mode']=='TRIAL'


def test_preferred_repair_requires_complete_trial_contract_and_cannot_be_confirmed():
    b,t,p=fixture();item(t)['assessment']['comprehensive_support']=0.5
    assert plan_recovery(b,t,[p])['next_action']=='AMA'
    p['mode']='CONFIRMED'
    assert plan_recovery(b,t,[p])['next_action']=='AMA'
    as_trial(p);p['trial']['commit_policy']='SUBMIT_NOW'
    assert plan_recovery(b,t,[p])['next_action']=='AMA'


def test_trial_feedback_retains_uncertainty_and_prohibits_irreversible_commit():
    from mam.inspection_recovery_router import direct_feedback
    b,t,p=fixture();item(t)['assessment']['comprehensive_support']=0.5
    plan=plan_recovery(b,t,[as_trial(p)])
    feedback=direct_feedback(plan)
    assert 'not a confirmed correction' in feedback and 'Do not submit' in feedback
    assert 'Rollback:' in feedback


def test_unresolved_operational_parameter_only_dispatches_read_only_preflight():
    from mam.inspection_recovery_router import direct_feedback
    b,t,p=fixture();item(t)['assessment']['comprehensive_support']=0.5
    as_trial(p);p['preconditions_known']=False
    result=plan_recovery(b,t,[p])
    assert result['next_action']=='ACTOR'
    assert result['decisions'][0]['actor_phase']=='READ_ONLY_PREFLIGHT'
    feedback=direct_feedback(result)
    assert 'Do not edit' in feedback and 'Set the target color to blue.' not in feedback


@pytest.mark.parametrize('change',[
    {'comprehensive_support':0}, {'comprehensive_refutation':0.5},
    {'review_status':'CITATION_LOCALIZATION_ERROR'}])
def test_unknown_conflicting_or_invalid_evidence_is_not_direct(change):
    b,t,p=fixture();item(t)['assessment'].update(change)
    assert plan_recovery(b,t,[p])['route']=='AMA'


@pytest.mark.parametrize('change',[
    {'preconditions_known':False},{'within_scope':False},{'reversible':False},
    {'requires_method_change':True},{'operation':'UPLOAD'},{'instruction':''}])
def test_unclear_or_out_of_scope_repair_goes_to_experts(change):
    b,t,p=fixture();p.update(change)
    assert plan_recovery(b,t,[p])['route']=='AMA'


def test_missing_repair_does_not_invent_actor_instructions():
    b,t,_=fixture();result=plan_recovery(b,t)
    assert result['route']=='AMA' and result['decisions'][0]['repair'] is None


def test_matched_final_state_needs_no_repair():
    b,t,p=fixture();item(t)['comparison']['state']='MATCH'
    assert plan_recovery(b,t,[p])['route']=='CONTINUE'


def test_unbound_or_wrong_source_final_comparison_goes_to_experts():
    b,t,p=fixture();item(t)['comparison']['refs']=[{'source_id':'initial','quote':'Reference color is blue.'}]
    result=plan_recovery(b,t,[p])
    assert result['route']=='AMA' and result['errors']


def test_duplicate_proposals_and_cross_run_data_are_rejected():
    b,t,p=fixture()
    assert plan_recovery(b,t,[p,p])['route']=='AMA'
    t['run_id']='another_run'
    with pytest.raises(ValueError,match='Cross-run'):plan_recovery(b,t,[p])


def test_mixed_plan_retains_unresolved_items_and_focus_is_explicit():
    b,t,p=fixture();second=deepcopy(item(t));second['id']='other'
    second['assessment']['comprehensive_support']=0
    t['groups'][0]['subgroups'][0]['items'].append(second)
    result=plan_recovery(b,t,[p])
    assert result['route']=='AMA' and set(result['attribution_check_ids'])=={'color','other'}
    focused=plan_recovery(b,t,[p],focus_check_ids=['color'])
    assert focused['route']=='AMA' and focused['excluded_from_focus']==['other']
    assert focused['decisions'][0]['blocking_check_ids']==['other']


def uncertainty_fixture():
    b,t,p=fixture();second=deepcopy(item(t));second['id']='other'
    second['assessment']['comprehensive_support']=0
    t['groups'][0]['subgroups'][0]['items'].append(second)
    impact=dict(repair_check_id='color',unknown_check_id='other',effect='INDEPENDENT',
                reason='This unresolved question has no effect on the bounded color edit.',
                refs=[{'source_id':'task_instruction','quote':'Match the reference color.'}])
    return b,t,p,impact


def test_independent_unknown_is_retained_without_immediate_expert_call():
    b,t,p,impact=uncertainty_fixture()
    result=plan_recovery(b,t,[p],uncertainty_assessments=[impact])
    assert result['next_action']=='ACTOR' and result['route']=='DIRECT'
    assert result['deferred_check_ids']==['other'] and result['attribution_check_ids']==[]
    assert result['unresolved_check_ids']==['other']
    assert result['decisions'][0]['semantic_independence_verified'] is False


@pytest.mark.parametrize('effect',['BLOCKING','UNRESOLVED'])
def test_blocking_or_unresolved_effect_prevents_direct(effect):
    b,t,p,impact=uncertainty_fixture();impact['effect']=effect
    result=plan_recovery(b,t,[p],uncertainty_assessments=[impact])
    assert result['next_action']=='AMA' and result['direct_check_ids']==[]


def test_false_independence_citation_and_duplicate_impact_are_not_accepted():
    b,t,p,impact=uncertainty_fixture()
    invalid=deepcopy(impact);invalid['refs'][0]['quote']='Not in the original source'
    assert plan_recovery(b,t,[p],uncertainty_assessments=[invalid])['next_action']=='AMA'
    assert plan_recovery(b,t,[p],uncertainty_assessments=[impact,impact])['next_action']=='AMA'


def test_repeated_support_quote_is_scoped_to_bound_target_instead_of_first_occurrence():
    b,t,p,impact=uncertainty_fixture()
    text='B: Saved color is red.\nA: Saved color is red.'
    source=b['sources']['final'];source['observed_text']=text
    source['content_sha256']=sha256(text.encode()).hexdigest();source['sha256']=source['content_sha256']
    for row in t['groups'][0]['subgroups'][0]['items']:
        row['comparison']['refs']=[{'source_id':'final','quote':'A: Saved color is red.'}]
    impact['refs']=[{'source_id':'final','quote':'Saved color is red.'}]
    result=plan_recovery(b,t,[p],uncertainty_assessments=[impact])
    assert result['next_action']=='ACTOR'
    bound=result['citation_context_bindings'][0]['bound']
    assert len(bound)==1 and bound[0]['start']==text.rfind('Saved color is red.')
    item(t)['comparison']['refs']=[{'source_id':'final','quote':'Saved color is red.'}]
    assert plan_recovery(b,t,[p],uncertainty_assessments=[impact])['next_action']=='AMA'


def test_repeated_support_text_retains_all_spans_without_selecting_a_target():
    b,t,p,impact=uncertainty_fixture()
    text='Reference color is blue.\nReference color is blue.'
    source=b['sources']['initial'];source['observed_text']=text
    source['content_sha256']=sha256(text.encode()).hexdigest();source['sha256']=source['content_sha256']
    for row in t['groups'][0]['subgroups'][0]['items']:row['bound_scoring_evidence']=[]
    impact['refs']=[{'source_id':'initial','quote':'Reference color is blue.'}]
    result=plan_recovery(b,t,[p],uncertainty_assessments=[impact])
    assert result['next_action']=='ACTOR'
    assert len(result['citation_context_bindings'][0]['bound'])==2
    assert result['decisions'][0]['support']==1


def test_joint_trial_requires_shared_supported_context_and_preserves_unknown():
    b,t,p,impact=uncertainty_fixture();as_trial(p)
    first=item(t);second=t['groups'][0]['subgroups'][0]['items'][1]
    for row in [first,second]:
        row['assessment']['comprehensive_support']=0.5
        row['judgment_group']='reference_color'
        row['score_provenance']={'incoming_paths':[{'context_node_id':'shared_reference'}]}
    p['trial'].update(assumption_check_ids=['other'],shared_context_id='shared_reference')
    impact['effect']='JOINT_TRIAL'
    result=plan_recovery(b,t,[p],uncertainty_assessments=[impact])
    assert result['next_action']=='ACTOR' and result['deferred_check_ids']==['other']
    assert result['decisions'][0]['requirement_state']=='PREFERRED'
    second['assessment']['comprehensive_support']=0
    assert plan_recovery(b,t,[p],uncertainty_assessments=[impact])['next_action']=='AMA'
    second['assessment']['comprehensive_support']=0.5;second['judgment_group']='another_issue'
    assert plan_recovery(b,t,[p],uncertainty_assessments=[impact])['next_action']=='AMA'


def test_namespaced_joint_context_must_exactly_match_saved_group_context_and_unit():
    b,t,p,impact=uncertainty_fixture();as_trial(p)
    for row in t['groups'][0]['subgroups'][0]['items']:
        row['assessment']['comprehensive_support']=0.5
        row['judgment_group']='color_reference'
        row['score_provenance']={'incoming_paths':[{'context_node_id':'reference','sender_unit_id':'proof/1'}]}
    p['trial'].update(assumption_check_ids=['other'],shared_context_id='color_reference:reference:proof/1')
    impact['effect']='JOINT_TRIAL'
    result=plan_recovery(b,t,[p],uncertainty_assessments=[impact])
    assert result['next_action']=='ACTOR'
    assert result['decisions'][0]['uncertainty_gate'][0]['context_binding']['bound']=='reference'
    p['trial']['shared_context_id']='something_else:reference:proof/1'
    assert plan_recovery(b,t,[p],uncertainty_assessments=[impact])['next_action']=='AMA'


def test_saved_score_provenance_exposes_donor_context_without_changing_scores():
    from mam.inspection_repair_review import attach_score_provenance,prepare_input
    b,t,p=fixture();before=deepcopy(t)
    summary={'object_id':'color','hypotheses':{'blue':{'incoming_units':[
        {'sender':'color','receiver':'color','context_node_id':'reference','contribution':0.5}]}}}
    result=attach_score_provenance(t,[summary],{'nodes':[{'id':'reference','label':'Reference object'}],'edges':[]})
    assert t==before and item(result)['assessment']==item(before)['assessment']
    packet=prepare_input(b,result)
    trace=packet['checks'][0]['score_provenance']
    assert trace['incoming_paths'][0]['context']['label']=='Reference object'
    assert trace['path_semantics_independently_verified'] is False


def test_failed_local_repair_requests_attribution():
    b,t,p=fixture();p['repair_failed']=True
    assert plan_recovery(b,t,[p])['next_action']=='AMA'


def test_controller_direct_with_independent_unknown_does_not_call_experts(tmp_path):
    b,t,p,impact=uncertainty_fixture();model=FakeExpertModel();c=controller(tmp_path,model)
    result=c.recover_inspection(b,t,[p],remaining=100,uncertainty_assessments=[impact])
    assert result['action']=='RETRY' and result['recovery_plan']['deferred_check_ids']==['other']
    assert model.calls==[]


def test_model_review_binds_comparison_and_expands_independent_group():
    from mam.inspection_repair_review import apply_review
    b,t,p,impact=uncertainty_fixture()
    raw=dict(repairs=[dict(p,comparison=dict(state='MISMATCH',observation='Saved color is red.',
              refs=[{'source_id':'final','quote':'Saved color is red.'}]))],
             uncertainty_groups=[dict(repair_check_id='color',unknown_check_ids=['other'],
                 effect='INDEPENDENT',reason=impact['reason'],refs=impact['refs'])])
    before=deepcopy(t)
    result=apply_review(b,t,raw)
    assert t==before and result['validation_errors']==[]
    assert result['recovery_plan']['next_action']=='ACTOR'


def test_mixed_comparison_citations_keep_reference_basis_separate_from_actual_final_state():
    from mam.inspection_repair_review import apply_review
    b,t,p=fixture()
    refs=[{'source_id':'final','quote':'Saved color is red.'},
          {'source_id':'initial','quote':'Reference color is blue.'}]
    result=apply_review(b,t,{'repairs':[dict(p,comparison=dict(state='MISMATCH',observation='red vs blue',refs=refs))]})
    assert not result['validation_errors'] and result['recovery_plan']['next_action']=='ACTOR'
    assert [r['source_id'] for r in item(result['tree'])['comparison']['refs']]==['final']
    assert result['repair_proposals'][0]['comparison_basis_refs'][0]['source_id']=='initial'


def test_model_review_omitted_effect_and_nonfinal_mismatch_do_not_authorize_repair():
    from mam.inspection_repair_review import apply_review
    b,t,p,impact=uncertainty_fixture()
    raw=dict(repairs=[dict(p,comparison=dict(state='MISMATCH',observation='Saved color is red.',
              refs=[{'source_id':'final','quote':'Saved color is red.'}]))])
    assert apply_review(b,t,raw)['recovery_plan']['next_action']=='AMA'
    raw['repairs'][0]['comparison']['refs']=[{'source_id':'initial','quote':'Reference color is blue.'}]
    result=apply_review(b,t,raw)
    assert result['validation_errors'] and result['recovery_plan']['direct_check_ids']==[]


def test_post_comparison_hook_can_attach_plan_without_inference():
    b,t,p=fixture();obs=[{'id':'color','state':'MISMATCH','observation':'Saved color is red.',
                         'refs':[{'source_id':'final','quote':'Saved color is red.'}]}]
    assert not attach_final_observations(b,t,obs,repair_proposals=[p])
    assert t['recovery_plan']['route']=='DIRECT'


class FakeExpertModel:
    staged_attribution=True
    attribution_mode='parallel_experts'
    attribution_call_count=4
    def __init__(self):self.calls=[]
    def route_attribution(self,prompt,data):
        self.calls.append(data)
        return ({'layer':'none','confidence':0,'reason':'Need a source check.',
                 'prediction':'','evidence':[],'actor_feedback':'Inspect the unresolved target.'},
                {'attribution_result':'Unresolved inspection lead.'})


def controller(tmp_path,model):
    return Controller('Match the reference color.',None,
        SimpleNamespace(max_resumes=2,model='unused'),tmp_path,MAMConfig(),model=model)


def test_controller_direct_and_preview_never_call_model(tmp_path):
    b,t,p=fixture();model=FakeExpertModel();c=controller(tmp_path,model)
    assert c.recover_inspection(b,t,[p],remaining=100,plan_only=True)['route']=='DIRECT'
    decision=c.recover_inspection(b,t,[p],remaining=100)
    assert decision['action']=='RETRY' and 'blue' in decision['feedback']
    assert model.calls==[]


def test_controller_expert_branch_reuses_existing_diagnosis_and_intervention(tmp_path):
    b,t,p=fixture();item(t)['assessment']['comprehensive_support']=0
    model=FakeExpertModel();c=controller(tmp_path,model)
    decision=c.recover_inspection(b,t,[p],remaining=100,iters=4)
    assert decision['action']=='RETRY' and len(model.calls)==1
    assert 'unresolved target' in decision['feedback']
    data=source_only_attribution_input(model.calls[0])
    events=[e for e in data['events'] if e['kind']=='inspection_attribution']
    assert events and events[0]['inspection_leads'][0]['check_id']=='color'
    assert 'Reference color is blue.' in _primary_observed_text(data)
    assert 'Requirement or competing interpretation remains unresolved.' not in _primary_observed_text(data)
    assert data['hypothesis_generation_policy']=='EXPLORE_BEFORE_EXECUTION'


def test_exploratory_expert_generation_does_not_require_proof_and_never_authorizes_edits():
    from mam.expert_attribution import collect_exploratory_hypotheses
    raw=dict(expert_id='requirements',status='completed',output=dict(exploratory_hypotheses=[
        dict(statement='The duration might describe intended use, not a fixed product term.',
             mechanism='An added interpretation may exclude a viable option.',
             target_or_process='Product-term interpretation',missing_evidence=['A decisive scope definition.'],
             validation_plan=dict(action='Compare the two interpretations with task and offer.',
                                  supports_if='A task-compatible option was excluded solely by the extra premise.',
                                  refutes_if='The task explicitly requires a fixed term.'))]))
    rows,errors=collect_exploratory_hypotheses([raw])
    assert not errors and len(rows)==1 and rows[0]['structural_gaps']==[]
    assert rows[0]['hypothesis_status']=='UNRESOLVED'
    assert rows[0]['execution_authorized'] is False
    assert rows[0]['evidence_sufficiency_required_for_generation'] is False
    rejected=[dict(expert_id='execution',candidate=dict(id='candidate_without_complete_evidence',
        statement='A different export procedure might retain missing motion.',mechanism='Possible lossy representation.',
        target_field='Animation export',unresolved_facts=['Need to inspect the source sequence.']),
        reasons=['observation_not_anchored'])]
    retained,_=collect_exploratory_hypotheses([],rejected)
    assert retained[0]['original_candidate_id']=='candidate_without_complete_evidence'
    assert retained[0]['execution_authorized'] is False
    assert retained[0]['former_evidence_claims_accepted'] is False


def test_four_expert_adapter_is_local_to_new_dispatch(monkeypatch,tmp_path):
    b,t,p=fixture();item(t)['assessment']['comprehensive_support']=0
    original=SimpleNamespace();created=[]
    def adapter(model,actor_config,budget,settings,archive_root):
        assert settings.attribution_mode=='parallel_experts'
        assert settings.attribution_compatibility_expert_enabled is False
        result=FakeExpertModel();created.append(result);return result
    monkeypatch.setattr('mam.expert_attribution.ExpertAttributionAdapter',adapter)
    c=controller(tmp_path,original)
    decision=c.recover_inspection(b,t,[p],remaining=100,iters=4)
    assert decision['action']=='RETRY' and len(created[0].calls)==1
    assert c.model is original and c.config.attribution_mode=='legacy'
