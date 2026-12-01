#!/usr/bin/env python3
"""Score a frozen saved check tree; candidate generation never runs here."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mam.check_tree_scoring import score_generated_checks
from mam.edit_scope_evidence import restrict_to_reference_regions
from mam.hierarchical_check_review import LEAF_PROMPT,requiredness_context
from mam.store import atomic_json
from tools.run_parallel_field_review import execute
from tools.run_summary_check_pipeline import render_tree


def items(tree):
    return [i for g in tree['groups'] for s in g['subgroups'] for i in s['items']]


def make_jobs(tree,context,bundle,policy,out):
    reference=restrict_to_reference_regions(requiredness_context(context),bundle,policy)
    light=[{k:g.get(k) for k in ('id','label','operation','scope')} for g in tree['groups']]
    jobs=[]
    for g in tree['groups']:
        for s in g['subgroups']:
            packet=deepcopy(reference)
            packet.update(batch_id=s['id'],assigned_group={k:g.get(k) for k in ('id','label','operation','scope')},
                assigned_subgroup={k:s[k] for k in ('id','label','scope','category_key') if k in s},
                assigned_items=[{k:i.get(k) for k in ('id','label','expected_condition','scope','requirement_kind')}
                                for i in s['items']],all_group_scopes=light)
            jobs.append({'packet':packet,'prompt':LEAF_PROMPT,'role':'score_frozen_checks',
                         'output':str(Path(out)/'evidence_scoring'/s['id'])})
    return jobs


def merge_scores(tree,responses,policy):
    raw={'groups':deepcopy(tree['groups']),'evidence':[],'limitations':[],
         'score_axis':'CHECK_REQUIREDNESS','source_role_policy':policy,'response_errors':[]}
    for g in raw['groups']:
        for s in g['subgroups']:
            response=responses.get(s['id'],{});proposal=response.get('raw') or {}
            if not isinstance(proposal,dict):proposal={}
            by_id={};duplicates=set();expected={i['id'] for i in s['items']}
            rows=proposal.get('results',[])
            for row in rows if isinstance(rows,list) else []:
                if not isinstance(row,dict) or row.get('id') not in expected:
                    raw['response_errors'].append({'subgroup':s['id'],'error':'Unassigned result','row':row});continue
                if row['id'] in by_id:duplicates.add(row['id'])
                by_id[row['id']]=row
            evidence=proposal.get('evidence',[])
            evidence=evidence if isinstance(evidence,list) else []
            counts=Counter(e.get('id') for e in evidence if isinstance(e,dict) and isinstance(e.get('id'),str))
            for e in evidence:
                if not isinstance(e,dict) or not isinstance(e.get('id'),str) or counts[e['id']]!=1:
                    raw['response_errors'].append({'subgroup':s['id'],'error':'Malformed or duplicate evidence ID','row':e});continue
                raw['evidence'].append({**deepcopy(e),'id':s['id']+'/'+e['id']})
            for i in s['items']:
                # Frozen identity/condition always come from the saved tree.
                review=deepcopy(by_id.get(i['id'],{}).get('review'))
                error=response.get('error')
                if i['id'] in duplicates or not isinstance(review,dict):error=error or 'Missing or duplicate frozen-item score'
                elif review.get('axis')!='CHECK_REQUIREDNESS' or not isinstance(review.get('units'),list):
                    error='Malformed requiredness review'
                if error:
                    raw['response_errors'].append({'item_id':i['id'],'error':error})
                    review={'axis':'CHECK_REQUIREDNESS','units':[],'missing_conditions':[error],'reason':error}
                valid=[]
                for u in review['units']:
                    if (not isinstance(u,dict) or u.get('direction') not in {'SUPPORT','REFUTE'}
                            or type(u.get('strength')) not in (int,float) or u['strength'] not in (0,.5,1)
                            or not isinstance(u.get('evidence_ids'),list)
                            or any(not isinstance(e,str) for e in u['evidence_ids'])
                            or not isinstance(u.get('missing_conditions',[]),list)):
                        raw['response_errors'].append({'item_id':i['id'],'error':'Malformed proof unit','unit':u});continue
                    u['evidence_ids']=[s['id']+'/'+e for e in u['evidence_ids']];valid.append(u)
                review['units']=valid;i['review']=review
                i['evidence_ids']=list(dict.fromkeys(e for u in valid for e in u['evidence_ids']))
            raw['limitations'].extend(proposal.get('limitations',[]))
    return raw


def run(generated,output,policy_path=None,replay_dir=None):
    generated=Path(generated).resolve(strict=True);out=Path(output).resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new output directory')
    manifest=json.loads((generated/'input_manifest.json').read_text())
    cp=Path(manifest['source_context']);bp=Path(manifest['asset_bundle']);tp=generated/'CHECK_TREE.json'
    if sha256(cp.read_bytes()).hexdigest()!=manifest['source_context_sha256']:raise ValueError('Source context changed')
    jp=Path(manifest['joint_result'])
    if sha256(jp.read_bytes()).hexdigest()!=manifest['joint_result_sha256']:raise ValueError('Joint classification changed')
    context=json.loads(cp.read_text());bundle=json.loads(bp.read_text());tree=json.loads(tp.read_text())
    pp=Path(policy_path) if policy_path else cp.parent/'edit_scope_policy.json'
    policy=json.loads(pp.read_text())
    for m in context['materials']:
        if m['role']!='initial_asset' or sha256(m['observed_text'].encode()).hexdigest()!=bundle['sources'][m['source_id']]['content_sha256']:
            raise ValueError('Original source observation changed')
    ids=[i['id'] for i in items(tree)]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate frozen check IDs')
    frozen=[{k:i.get(k) for k in ('id','label','expected_condition','scope')} for i in items(tree)]
    out.mkdir(parents=True);(out/'empty_workspace').mkdir()
    os.environ.update(CODEX_RELAY_CWD=str(out/'empty_workspace'),RSIAGENT_CODEX_RELAY_WORKSPACE=str(out/'model_transport'))
    atomic_json(out/'input_manifest.json',{'generated_run':str(generated),'inputs':{
        str(p):sha256(p.read_bytes()).hexdigest() for p in (tp,cp,bp,pp,jp)}})
    atomic_json(out/'frozen_checks.json',frozen)
    atomic_json(out/'frozen_hypotheses.json',[{'id':i['id'],'SUPPORT':'应当要求：'+i['expected_condition'],
        'REFUTE':'不应当要求：'+i['expected_condition']} for i in items(tree)])
    jobs=make_jobs(tree,context,bundle,policy,out)
    for j in jobs:
        folder=Path(j['output']);folder.mkdir(parents=True);(folder/'prompt.txt').write_text(j['prompt'])
        if replay_dir:j['replay']=str(Path(replay_dir)/'evidence_scoring'/j['packet']['batch_id']/'model_output.json')
    atomic_json(out/'reference_boundary_audit.json',{'policy':policy,'score_source_kinds':['task_instruction','initial_asset'],
        'final_and_history_sent':False,'generation_refs_sent':False,'previous_scores_sent':False,
        'visible_records':{m['source_id']:m['record_locations'] for m in jobs[0]['packet']['materials']}})
    status={'status':'SCORING','checks':len(ids),'subgroups':len(jobs),'concurrency_cap':None,
            'checks_regenerated':False,'actor_executed':False,'grader_read':False,'comparison_performed':False}
    atomic_json(out/'execution.json',status);start=time.monotonic()
    print('START',len(jobs),'concurrent subgroup evidence-scoring requests;',len(ids),'frozen checks',flush=True)
    responses=execute(jobs,len(jobs));model_seconds=time.monotonic()-start
    atomic_json(out/'responses.json',responses);begin=time.monotonic()
    raw=merge_scores(tree,responses,policy);atomic_json(out/'merged_model_output.json',raw)
    result=score_generated_checks(bundle,context,tree,raw)
    assert frozen==[{k:i.get(k) for k in ('id','label','expected_condition','scope')} for i in items(tree)]
    for i in items(tree):i.setdefault('evidence_refs',[])
    atomic_json(out/'CHECK_TREE.json',tree);(out/'CHECK_TREE.txt').write_text(render_tree(tree))
    for name,value in result.items():atomic_json(out/(name+'.json'),value)
    metrics=[r.get('metrics',{}) for r in responses.values()]
    status.update(status='COMPLETE_WITH_ERRORS' if raw['response_errors'] or result['evidence_policy_errors'] else 'COMPLETE',
        seconds=time.monotonic()-start,model_seconds=model_seconds,local_seconds=time.monotonic()-begin,
        model_calls=sum(m.get('model_calls',0) for m in metrics),
        counts=dict(Counter(i['assessment']['requiredness_state'] for i in items(tree))),
        response_errors=len(raw['response_errors']),evidence_policy_errors=len(result['evidence_policy_errors']),
        citation_normalizations=len(result['citation_normalizations']),
        all_candidates_retained=len(items(tree))==len(ids),replay_only=bool(replay_dir),
        input_tokens=sum(m['input_tokens'] for m in metrics) if all(m.get('input_tokens') is not None for m in metrics) else None,
        output_tokens=sum(m['output_tokens'] for m in metrics) if all(m.get('output_tokens') is not None for m in metrics) else None)
    atomic_json(out/'execution.json',status)
    (out/'REPORT.txt').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(status,ensure_ascii=False),flush=True);return tree


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('generated',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--policy',type=Path);p.add_argument('--replay-dir',type=Path)
    a=p.parse_args();run(a.generated,a.output,a.policy,a.replay_dir)
