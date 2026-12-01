"""Fail-closed controls and outcome accounting for a prospective paired pilot.

This module neither calls a model nor restores a GUI. An execution backend must
provide verified restoration and sealed before/after evaluation records first.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from itertools import product
import math

ARMS = ('cuadebug_style', 'free_inspection', 'decision_sensitive')
PHASES = ('diagnosis', 'inspection', 'planning', 'execution', 'verification')


def validate_protocol(config):
    for field in ('model', 'model_revision', 'provider', 'temperature'):
        if config.get(field) is None:
            raise ValueError(f'Unfixed protocol field: {field}')
    if set(config.get('arms', [])) != set(ARMS) or len(config['arms']) != 3:
        raise ValueError('Exactly the three declared comparison arms are required')
    seeds=config.get('repeat_seeds', [])
    if len(seeds)<3 or len(set(seeds))!=len(seeds):
        raise ValueError('At least three distinct prospective repetition seeds are required')
    for field in ('model_calls','inference_tokens','gui_actions'):
        value=config.get('budget',{}).get(field)
        if not isinstance(value,int) or isinstance(value,bool) or value<=0:
            raise ValueError(f'Unfixed positive budget: {field}')
    for field in ('shared_actor','shared_observation_tools','restore_before_every_arm_and_repeat',
                  'require_state_fingerprint_match','require_pre_repair_baseline_recheck'):
        if config.get(field) is not True:
            raise ValueError(f'Required control missing: {field}')
    for field in ('choose_best_repeated_score','carry_baseline_for_unrun_trials',
                  'return_host_evaluator_details_to_agent'):
        if config.get(field) is not False:
            raise ValueError(f'Forbidden outcome shortcut: {field}')


def plan_trials(cases, config):
    validate_protocol(config)
    tasks=[case['task'] for case in cases]
    if len(set(tasks))!=len(tasks):raise ValueError('Duplicate task')
    trials=[]
    for case in cases:
        if case.get('replay_status')!='VERIFIED':
            raise ValueError(f"Failure state not verified: {case['task']}")
        if not case.get('state_fingerprint') or not case.get('restoration_manifest'):
            raise ValueError('A score or artifact filename cannot replace a state manifest')
        if case.get('baseline_rechecked') is not True:
            raise ValueError('Initial state must be reevaluated before the comparison')
        if case.get('split')=='heldout' and case.get('holdout_verified') is not True:
            raise ValueError('Outside the historical ledger is not verified holdout status')
        for seed,arm in product(config['repeat_seeds'],ARMS):
            trials.append({'task':case['task'],'split':case['split'],'seed':seed,'arm':arm,
                           'state_fingerprint':case['state_fingerprint'],
                           'restoration_manifest':case['restoration_manifest'],
                           'model':config['model'],'model_revision':config['model_revision'],
                           'provider':config['provider'],'temperature':config['temperature'],
                           'budget':deepcopy(config['budget']),'status':'PLANNED'})
    return trials


def summarize(plan, observations):
    """Require all paired trials; keep every final outcome, including regressions."""
    planned={(p['task'],p['seed'],p['arm']):p for p in plan}
    if len(planned)!=len(plan):raise ValueError('Duplicate planned trial')
    observed={}
    for row in observations:
        key=(row['task'],row['seed'],row['arm'])
        if key in observed:raise ValueError('A repeat cannot be replaced by its best run')
        if key not in planned:raise ValueError('Unplanned trial')
        p=planned[key]
        for name in ('state_fingerprint','model','model_revision','provider','temperature'):
            if row.get(name)!=p.get(name):raise ValueError('Mismatched condition: '+name)
        if row.get('initial_state_reverified') is not True:
            raise ValueError('Unverified restoration cannot enter recovery results')
        if row.get('status')!='COMPLETED':raise ValueError('Incomplete trial is not a scored failure')
        for name in ('initial_score','final_score'):
            x=row.get(name)
            if not isinstance(x,(int,float)) or not math.isfinite(x) or not 0<=x<=1:
                raise ValueError('Missing or invalid score: '+name)
        if row['initial_score']>=1-1e-12:raise ValueError('Initial task is already complete')
        before=row.get('initial_requirements');after=row.get('final_requirements')
        if not isinstance(before,dict) or not isinstance(after,dict):
            raise ValueError('Checkpoint regressions require sealed before/after evidence')
        for check,passed in before.items():
            if passed is True and (check not in after or after[check] not in (True,False)):
                raise ValueError('Missing post-repair check is not a preserved requirement')
        if set(row.get('phase_costs',{}))!=set(PHASES):
            raise ValueError('Cost must cover diagnosis through verification')
        usage={k:0 for k in ('model_calls','inference_tokens','gui_actions')}
        for phase in PHASES:
            for k in usage:
                value=row['phase_costs'][phase].get(k)
                if not isinstance(value,int) or isinstance(value,bool) or value<0:
                    raise ValueError('Missing or invalid usage accounting')
                usage[k]+=value
        if any(usage[k]>p['budget'][k] for k in usage):raise ValueError('Budget exceeded')
        dollars=row.get('billed_cost_usd')
        if dollars is not None and (not isinstance(dollars,(int,float)) or not math.isfinite(dollars) or dollars<0):
            raise ValueError('Invalid billed cost')
        observed[key]=(row,usage)
    if set(observed)!=set(planned):raise ValueError('Missing trials: do not carry baseline into unrun cells')
    # Paired initial states and protected checkpoint definitions must also agree.
    groups=defaultdict(list)
    for key,(row,usage) in observed.items():groups[(key[0],key[1])].append(row)
    for rows in groups.values():
        if len(rows)!=3:raise ValueError('Missing comparison arm')
        if any((r['initial_score'],r['initial_requirements'])!=(rows[0]['initial_score'],rows[0]['initial_requirements']) for r in rows[1:]):
            raise ValueError('Different initial checkpoints across comparison arms')
    result={}
    for arm in ARMS:
        samples=[v for k,v in observed.items() if k[2]==arm]
        successes=sum(abs(r['final_score']-1)<1e-12 for r,u in samples)
        protected=sum(v is True for r,u in samples for v in r['initial_requirements'].values())
        damaged=sum(v is True and r['final_requirements'][k] is False for r,u in samples for k,v in r['initial_requirements'].items())
        tokens=sum(u['inference_tokens'] for r,u in samples)
        gui=sum(u['gui_actions'] for r,u in samples)
        costs=[r.get('billed_cost_usd') for r,u in samples]
        dollars=sum(costs) if all(c is not None for c in costs) else None
        result[arm]={'attempts':len(samples),'fully_recovered':successes,
            'full_recovery_rate':successes/len(samples),'total_billed_cost_usd':dollars,
            'billed_cost_per_full_recovery_usd':dollars/successes if dollars is not None and successes else None,
            'total_inference_tokens':tokens,'inference_tokens_per_full_recovery':tokens/successes if successes else None,
            'total_gui_actions':gui,'initially_passed_checkpoint_observations':protected,
            'passed_to_failed_checkpoint_observations':damaged,
            'checkpoint_regression_rate':damaged/protected if protected else None}
    return result
