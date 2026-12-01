#!/usr/bin/env python3
"""Read-only replay of saved scores, pre-repair state and pre-Actor handoffs.

Legacy format adaptation only: no new strengths, graph inference, Actor calls
or grading. Only the three archived local repair targets are in replay scope.
This does not demonstrate automatic whole-task detection or online routing.
"""
from copy import deepcopy
from hashlib import sha256
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mam.check_tree_scoring import attach_final_observations
from mam.inspection_recovery_router import plan_recovery
from mam.store import atomic_json


def read(path):return json.loads(Path(path).read_text())


def check_hash(path,expected):
    if sha256(Path(path).read_bytes()).hexdigest()!=expected:
        raise ValueError('Archived pre-repair file changed: '+str(path))


def replay_presentation(output):
    run=ROOT/'runtime_runs/t004_check_relation_graph_20261031/validated/comprehensive'
    tree=read(run/'CHECK_TREE.json')
    bundle=read(ROOT/'runtime_runs/t004_generation_reference_scoring_20261031/evidence_bundle.json')
    handoff=read(ROOT/'runtime_runs/t004_actor_link_repair_20261031/actor_handoff.json')
    original=read(ROOT/'runtime_runs/t004_actor_link_repair_20261031/frozen_plan.json')
    check_hash(original['source_final_artifact'],original['source_sha256'])
    ids=[i['id'] for g in tree['groups'] for s in g['subgroups'] for i in s['items']
         if i['label']=='文献点击链接']
    if len(ids)!=1:raise ValueError('Archived target is ambiguous')
    cid=ids[0]
    records=[(sid,e) for sid,source in bundle['sources'].items() if source['kind']=='final_artifact'
             for e in source.get('elements',[]) if e['location']=='slide:19/object:3']
    if len(records)!=1:raise ValueError('Archived final object is ambiguous')
    sid,record=records[0];properties=json.loads(record['text'])
    if properties['explicit_hyperlinks']!=[]:raise ValueError('Archived pre-repair mismatch no longer exists')
    errors=attach_final_observations(bundle,tree,[{'id':cid,'state':'MISMATCH',
        'observation':'Archived final citation object has no explicit hyperlinks.',
        'refs':[{'source_id':sid,'location':record['location'],'quote':'"explicit_hyperlinks":[]'}]}])
    if errors:raise ValueError(errors)
    proposals=[dict(check_id=cid,target='Slide 19, the two existing paper citations',
        instruction=handoff['goal'],operation='EDIT',preconditions_known=True,
        within_scope=True,reversible=True,requires_method_change=False,
        assessment_provenance='Archived bounded pre-Actor handoff; native pre-repair hash rechecked.')]
    result=plan_recovery(bundle,tree,proposals,focus_check_ids=ids)
    save(output,bundle,tree,proposals,result,dict(
        score_archive=str(run/'comprehensive_scores.json'),
        proposal_archive=str(ROOT/'runtime_runs/t004_actor_link_repair_20261031/actor_handoff.json'),
        observation_method='Exact archived final slide object; no new visual or model judgment.'))
    return result


def replay_field_alternatives(output):
    root=ROOT/'runtime_runs/t008_five_expense_family_scores_20261031'
    cards=read(root/'FAMILY_SCORES.json');analysis=read(root/'analysis.json')
    bundle=read(ROOT/'runtime_runs/t008_library_field_review_20261031/evidence_bundle.json')
    original=read(ROOT/'runtime_runs/t008_actor_category_repair_20261031/frozen_plan.json')
    check_hash(original['source_final_state'],original['source_final_sha256'])
    report=read(original['source_final_state'])['submitted_expense_reports'][0]
    task_ref={'source_id':'task_instruction','quote':bundle['sources']['task_instruction']['observed_text']}
    final_id=next(sid for sid,s in bundle['sources'].items()
                  if s['kind']=='final_artifact' and s['path']==original['source_final_state'])
    items=[];observations=[];proposals=[]
    for edit in original['edits']:
        group,key=edit['record'].split('/')
        actual=report[group][key][edit['field']]
        if actual!=edit['before']:raise ValueError('Pre-repair field changed')
        matches=[c for c in cards if c['preference_differs_from_submission']
                 and c['actual_submitted_type']==actual]
        if len(matches)!=1:raise ValueError('Archived comparison is ambiguous')
        card=matches[0];cid=card['field_id'];preferred=card['preferred_family']
        support=card['scores'][preferred]['total']
        counter=max((v['total'] for k,v in card['scores'].items() if k!=preferred),default=0)
        if edit['after'].split(' - ')[0]!=preferred:
            raise ValueError('Archived repair disagrees with archived preferred hypothesis')
        items.append(dict(id=cid,label=edit['record']+':'+edit['field'],scope=edit['record'],
            expected_condition=preferred,requirement_refs=[task_ref],
            bound_scoring_evidence=deepcopy(analysis['objects'][cid]['evidence']),
            assessment=dict(review_status='REVIEWED',score_axis='ALTERNATIVE_SELECTION',
                            comprehensive_support=support,comprehensive_refutation=counter)))
        observations.append(dict(id=cid,state='MISMATCH',observation=actual,
             refs=[{'source_id':final_id,'quote':actual}]))
        proposals.append(dict(check_id=cid,target='Existing submitted report '+edit['record']+'/'+edit['field'],
            instruction='Change only this field from '+edit['before']+' to '+edit['after']+
                '. Save and resubmit the existing claim; preserve the other claim fields and attachment bytes.',
            operation='FILL',preconditions_known=True,within_scope=True,reversible=True,
            requires_method_change=False,
            assessment_provenance='Archived two-field pre-Actor repair contract; pre-repair state hash rechecked.'))
    tree=dict(task_id=bundle['task_id'],run_id=bundle['run_id'],groups=[dict(
        id='saved_report',operation='FILL',allowed_operations=['FILL','SUBMIT'],
        subgroups=[dict(id='saved_local_repairs',items=items)])])
    errors=attach_final_observations(bundle,tree,observations)
    if errors:raise ValueError(errors)
    result=plan_recovery(bundle,tree,proposals)
    save(output,bundle,tree,proposals,result,dict(score_archive=str(root/'FAMILY_SCORES.json'),
        proposal_archive=str(ROOT/'runtime_runs/t008_actor_category_repair_20261031/frozen_plan.json'),
        observation_method='Exact saved submitted field values; no model comparison regenerated.'))
    return result


def save(out,bundle,tree,proposals,result,provenance):
    atomic_json(out/'evidence_bundle.json',bundle)
    atomic_json(out/'compared_tree.json',tree)
    atomic_json(out/'repair_proposals.json',proposals)
    atomic_json(out/'recovery_plan.json',result)
    atomic_json(out/'audit.json',dict(**provenance,model_calls=0,actor_calls=0,
        evaluator_calls=0,new_end_to_end_validation=False,
        prior_repair_contract_reused=True,task_identity_used_for_routing=False,
        archived_scores_changed=False,plan_semantics_newly_verified=False,
        scope='Only already identified archived local repair targets; not whole-task automatic routing.'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);a=p.parse_args()
    if a.output.exists():raise ValueError('Keep old results; use a fresh output directory')
    a.output.mkdir(parents=True)
    results={'t004':replay_presentation(a.output/'t004'),
             't008':replay_field_alternatives(a.output/'t008')}
    summary={task:{'route':plan['route'],'direct_check_ids':plan['direct_check_ids'],
        'attribution_check_ids':plan['attribution_check_ids'],
        'support':{d['check_id']:d.get('support') for d in plan['decisions']},
        'errors':plan['errors']} for task,plan in results.items()}
    atomic_json(a.output/'SUMMARY.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
