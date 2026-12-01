"""Sealed item feedback: no answer text, no guessed binding or group closure."""
from copy import deepcopy
import json

import pytest

from mam.candidate_batch import TrialResult, evaluate_ranked_candidates
from mam.item_completion import SealedItemCompletion
from mam.problem_schedule import ProblemProgress


INSTRUCTION = 'Enter alpha and beta counts and the title into out.xlsx.'
EVENTS = [{'kind':'program', 'exit_code':0,
           'code':"read('/home/user/Desktop/out.xlsx')",
           'stdout':"SHEET Main XML xl/worksheets/sheet1.xml\n"
                    "ROW 4 [('A4','Alpha count'),('C4','')]\n"
                    "ROW 5 [('A5','Beta count'),('C5','')]\n"
                    "ROW 6 [('A6','Title'),('C6','')]"}]


def candidates():
    outputs=[{'id':key,'target_field':f'out.xlsx!Main.C{row}'}
             for key,row in [('a',4),('b',5),('t',6)]]
    return [dict(id=identity,statement=identity,
                 problem_group={'id':group,'role':'answer',
                                'output_ids':keys,'candidate_output_ids':keys,
                                'outputs':[o for o in outputs if o['id'] in keys]})
            for identity,group,keys in [('title-one','title',['t']),('title-two','title',['t']),
                                      ('counts','counts',['a','b'])]]


def report(alpha=1,beta=0,title=0):
    values={'alpha':alpha,'beta':beta,'title':title}
    weights={'alpha':.25,'beta':.25,'title':.5}
    return {'score':sum(values[k]*weights[k] for k in values),
            'partial_scores':{k:{'score':v,'weight':weights[k],
                                  'description':'SECRET EXPECTED ANSWER MUST STAY HOST SIDE'}
                              for k,v in values.items()}}


def setup():
    state={'value':'current'}
    seal=SealedItemCompletion(INSTRUCTION,EVENTS,
                              lambda candidate:json.dumps(state,sort_keys=True))
    rows=candidates();p=ProblemProgress();p.register(rows)
    seal.bind(rows,report());fingerprint=seal.fingerprint()
    seal.seal(report(),fingerprint,fingerprint)
    return state,seal,p,rows


def test_literal_public_question_labels_bind_without_using_report_descriptions():
    state,seal,p,rows=setup()
    assert seal.audit['status']=='bound'
    assert seal.bindings=={'alpha':'a','beta':'b','title':'t'}
    seal.refresh(p,report())
    context=p.context(rows[2])
    assert context['completed_targets']==['out.xlsx!Main.C4']
    assert context['pending_targets']==['out.xlsx!Main.C5']
    assert 'SECRET' not in json.dumps(context)
    assert not p.solved(rows[0]) and not p.solved(rows[2])


def test_title_completion_stops_other_title_trials_with_counts_still_unresolved():
    state,seal,p,rows=setup()
    state['value']='title fixed'
    new=report(title=1);fp=seal.fingerprint();seal.seal(new,fp,fp)
    seal.refresh(p,new)
    assert p.solved(rows[0]) and p.solved(rows[1])
    assert not p.solved(rows[2])
    assert new['score']<1


def test_later_retained_change_that_loses_item_score_reopens_old_group():
    state,seal,p,rows=setup()
    good=report(title=1);fp=seal.fingerprint();seal.seal(good,fp,fp);seal.refresh(p,good)
    assert p.solved(rows[1])
    state['value']='title regressed'
    bad=report(alpha=1,beta=1,title=0);fp=seal.fingerprint();seal.seal(bad,fp,fp)
    seal.refresh(p,bad)
    assert not p.solved(rows[1]) and p.solved(rows[2])


@pytest.mark.parametrize('variant',['description_only','ambiguous','wrong_file','wrong_sheet','key_not_in_task'])
def test_ambiguous_or_unanchored_mapping_remains_unknown(variant):
    events=deepcopy(EVENTS);instruction=INSTRUCTION;r=report()
    if variant=='description_only':
        r['partial_scores']['hidden']=r['partial_scores'].pop('alpha')
        r['partial_scores']['hidden']['description']='Alpha expected answer: SECRET'
    if variant=='ambiguous':events[0]['stdout']=events[0]['stdout'].replace('Beta count','Alpha beta count')
    if variant=='wrong_file':events[0]['code']="read('/tmp/another.xlsx')"
    if variant=='wrong_sheet':events[0]['stdout']=events[0]['stdout'].replace('SHEET Main','SHEET Other')
    if variant=='key_not_in_task':instruction='Fill the provided workbook.'
    seal=SealedItemCompletion(instruction,events,lambda c:'stable')
    seal.bind(candidates(),r)
    assert seal.audit['status']=='ambiguous_public_mapping' and not seal.bindings


@pytest.mark.parametrize('variant',['no_items','nonfinite','invalid_weight','points','partial_schema'])
def test_unsupported_report_does_not_guess_completion(variant):
    r=report()
    if variant=='no_items':r.pop('partial_scores')
    if variant=='nonfinite':r['partial_scores']['title']['score']=float('nan')
    if variant=='invalid_weight':r['partial_scores']['title']['weight']=-1
    if variant=='points':r['partial_scores']['title']['max_score']=10
    if variant=='partial_schema':r['partial_scores'].pop('beta')
    seal=SealedItemCompletion(INSTRUCTION,EVENTS,lambda c:'stable');seal.bind(candidates(),r)
    assert seal.audit['status']=='unsupported_report_schema'


def test_unsealed_changed_state_cannot_reuse_old_item_completion():
    state,seal,p,rows=setup()
    full=report(title=1);fp=seal.fingerprint();seal.seal(full,fp,fp);seal.refresh(p,full)
    assert p.solved(rows[1])
    state['value']='unscored change';seal.refresh(p,full)
    assert not p.solved(rows[1])


def test_scoring_side_effect_prevents_completion_until_stable_recheck():
    state,seal,p,rows=setup()
    def evaluate():
        state['value']='overwritten during scoring'
        return report(title=1)
    returned=seal.evaluate(evaluate);seal.refresh(p,returned)
    assert not p.solved(rows[1])


def test_rolled_back_trial_report_cannot_replace_retained_report_flags():
    state,seal,p,rows=setup()
    retained=report(title=1);fp=seal.fingerprint();seal.seal(retained,fp,fp)
    state['value']='trial-state';trial=report(beta=1);fp=seal.fingerprint();seal.seal(trial,fp,fp)
    state['value']='current';seal.refresh(p,retained)
    assert p.solved(rows[1]) and not p.solved(rows[2])


def test_partial_item_score_is_not_full_completion():
    state,seal,p,rows=setup()
    partial=report(title=.5);fp=seal.fingerprint();seal.seal(partial,fp,fp);seal.refresh(p,partial)
    assert not p.solved(rows[1])


def test_native_scheduler_skips_sealed_group_without_calling_executor():
    state,seal,p,rows=setup()
    full=report(title=1);fp=seal.fingerprint();seal.seal(full,fp,fp);seal.refresh(p,full)
    from test_mam_candidate_batch import Checkpoint
    executed=[]
    def execute(c):
        executed.append(c['id']);return TrialResult(.75,False)
    result=evaluate_ranked_candidates(rows,.75,Checkpoint(),execute,problem_progress=p)
    assert executed==['counts']
    assert len(result['skipped_candidates'])==2
    assert result['final_score']==.75
