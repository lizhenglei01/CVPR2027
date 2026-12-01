"""Synthetic protocol tests only; no experimental outcomes are generated here."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from .protocol import ARMS, PHASES, plan_trials, summarize, validate_protocol

def config():
    x=json.loads((Path(__file__).parent/'protocol.json').read_text())
    x.update(model='test-model',model_revision='test-revision',provider='fake-provider',temperature=0.5)
    x['budget']={'model_calls':20,'inference_tokens':1000,'gui_actions':30}
    return x

def case():
    return {'task':'synthetic_case','split':'historical','replay_status':'VERIFIED',
            'state_fingerprint':'synthetic-state','restoration_manifest':'synthetic-manifest',
            'baseline_rechecked':True}

def rows():
    p=plan_trials([case()],config());out=[]
    for t in p:
        x=deepcopy(t)
        x.update(status='COMPLETED',initial_state_reverified=True,initial_score=0.5,
                 final_score=1.0 if t['seed']==0 else 0.25,
                 initial_requirements={'kept':True,'missing':False},
                 final_requirements={'kept':t['seed']==0,'missing':True},billed_cost_usd=2.0)
        x['phase_costs']={phase:{'model_calls':1,'inference_tokens':10,'gui_actions':1} for phase in PHASES}
        out.append(x)
    return p,out

def test_draft_does_not_silently_choose_a_model_or_budget():
    x=json.loads((Path(__file__).parent/'protocol.json').read_text())
    with pytest.raises(ValueError,match='model'):validate_protocol(x)

def test_same_state_and_budget_for_every_arm_and_repeat():
    p=plan_trials([case()],config())
    assert len(p)==9 and {x['arm'] for x in p}==set(ARMS)
    assert len({x['state_fingerprint'] for x in p})==1
    p[0]['budget']['model_calls']=1
    assert p[1]['budget']['model_calls']==20

@pytest.mark.parametrize('change',[{'replay_status':'NOT_VERIFIED'}, {'baseline_rechecked':False},
                                 {'split':'heldout','holdout_verified':False}])
def test_records_are_not_mistaken_for_verified_states_or_holdout_tasks(change):
    c=case();c.update(change)
    with pytest.raises(ValueError):plan_trials([c],config())

def test_every_repeat_and_all_attempt_costs_are_counted():
    p,r=rows();s=summarize(p,r)
    for arm in ARMS:
        assert s[arm]['attempts']==3
        assert s[arm]['fully_recovered']==1
        assert s[arm]['billed_cost_per_full_recovery_usd']==6
        assert s[arm]['total_inference_tokens']==150
        assert s[arm]['checkpoint_regression_rate']==pytest.approx(2/3)

def test_missing_trial_cannot_carry_baseline_or_be_called_a_failure():
    p,r=rows()
    with pytest.raises(ValueError,match='Missing trials'):summarize(p,r[:-1])

def test_best_repeated_run_cannot_replace_a_repeat():
    p,r=rows()
    with pytest.raises(ValueError,match='best run'):summarize(p,r+[r[0]])

@pytest.mark.parametrize('field,value',[('model','other'),('state_fingerprint','other'),
                                        ('temperature',1.0)])
def test_mismatched_conditions_rejected(field,value):
    p,r=rows();r[0][field]=value
    with pytest.raises(ValueError,match='Mismatched'):summarize(p,r)

def test_initial_checkpoint_difference_rejected():
    p,r=rows();r[0]['initial_requirements']['kept']=False
    with pytest.raises(ValueError,match='Different initial'):summarize(p,r)

def test_unknown_post_check_is_not_silently_counted_as_preserved():
    p,r=rows();r[0]['final_requirements']['kept']=None
    with pytest.raises(ValueError,match='Missing post'):summarize(p,r)

def test_diagnosis_cost_is_not_free():
    p,r=rows();del r[0]['phase_costs']['diagnosis']
    with pytest.raises(ValueError,match='Cost must cover'):summarize(p,r)

def test_budget_exceeded_rejected():
    p,r=rows();r[0]['phase_costs']['inspection']['inference_tokens']=1001
    with pytest.raises(ValueError,match='Budget exceeded'):summarize(p,r)

def test_unknown_dollar_cost_is_not_reported_as_zero():
    p,r=rows();r[0]['billed_cost_usd']=None
    assert summarize(p,r)[r[0]['arm']]['billed_cost_per_full_recovery_usd'] is None
