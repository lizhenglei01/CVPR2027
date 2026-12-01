#!/usr/bin/env python3
"""Balanced process-isolated model calls; same baseline material in every batch."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mam.parallel_field_review import PROMPT,split_packets,aggregate
from mam.object_evidence_scoring import fingerprint
from mam.store import atomic_json


def worker(job):
    """Called in a fresh spawned process: no inherited relay lock or session."""
    out=Path(job['output']);out.mkdir(parents=True,exist_ok=True)
    packet=job['packet'];atomic_json(out/'model_input.json',packet)
    prompt=job.get('prompt',PROMPT)
    start=time.perf_counter();usage=[];first_delta=[]
    metrics={'pid':os.getpid(),'started_at':time.time(),'input_chars':len(prompt)+len(json.dumps(packet,ensure_ascii=False)),
        'input_tokens':None,'output_tokens':None,'reasoning_output_tokens':None,'model_calls':0}
    try:
        if job.get('replay'):
            raw=json.loads(Path(job['replay']).read_text());metrics['mode']='REPLAY'
        else:
            from llm.codex_relay import _get_backend
            from tools.run_requirement_ledger_shadow import ModelJSON
            backend=_get_backend();original=backend._read_message
            def observe(*a,**kw):
                message=original(*a,**kw);method=message.get('method');params=message.get('params') or {}
                if method=='thread/tokenUsage/updated':usage.append(params.get('tokenUsage',{}))
                if method=='item/agentMessage/delta' and not first_delta:first_delta.append(time.perf_counter()-start)
                return message
            backend._read_message=observe
            metrics.update(mode='LIVE',model_calls=1)
            images=[Path(p).read_bytes() for p in job.get('image_paths',[])]
            try:raw=ModelJSON('gpt-6.1-sol','codex_relay',images)(prompt,packet,job.get('role','parallel_field_review'))
            finally:backend._read_message=original
        atomic_json(out/'model_output.json',raw);metrics['output_chars']=len(json.dumps(raw,ensure_ascii=False))
        result={'batch_id':packet['batch_id'],'raw':raw}
    except Exception as exc:
        result={'batch_id':packet['batch_id'],'error':type(exc).__name__+': '+str(exc)}
        atomic_json(out/'failure.json',result)
    finally:
        if usage:
            last=usage[-1].get('last') or usage[-1].get('lastTokenUsage') or {}
            metrics.update(input_tokens=last.get('inputTokens'),output_tokens=last.get('outputTokens'),
                reasoning_output_tokens=last.get('reasoningOutputTokens'),token_usage_events=usage)
        metrics.update(seconds=time.perf_counter()-start,finished_at=time.time(),
            first_text_seconds=first_delta[0] if first_delta else None)
        atomic_json(out/'metrics.json',metrics)
    return {**result,'metrics':metrics}


def execute(jobs, parallel_models=10, worker_fn=worker):
    results={}
    with ProcessPoolExecutor(max_workers=parallel_models,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures={pool.submit(worker_fn,j):j['packet']['batch_id'] for j in jobs}
        for future in as_completed(futures):
            bid=futures[future]
            try:results[bid]=future.result()
            except Exception as exc:results[bid]={'batch_id':bid,'error':type(exc).__name__+': '+str(exc)}
            print('Returned',bid,'ERROR' if 'error' in results[bid] else 'OK',flush=True)
    return results


def run(prior,graph_path,output,parallel_models=10,dry_run=False,replay_dir=None):
    prior=Path(prior).resolve(strict=True);gp=Path(graph_path).resolve(strict=True);out=Path(output).resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new output directory')
    if out==prior or out in prior.parents or out==gp or out in gp.parents:raise ValueError('Output contains input')
    packet=json.loads((prior/'model_input.json').read_text());bundle=json.loads((prior/'evidence_bundle.json').read_text())
    hashes=json.loads((prior/'input_hashes.json').read_text())
    if hashes.get(str(gp))!=sha256(gp.read_bytes()).hexdigest():raise ValueError('Graph differs from baseline snapshot')
    graph=json.loads(gp.read_text())
    scope_paths=[]
    for name,digest in hashes.items():
        p=Path(name)
        if p.name=='field_scope.json':
            if sha256(p.read_bytes()).hexdigest()!=digest:raise ValueError('Frozen field scope changed')
            scope_paths.append(p)
    if len(scope_paths)!=1:raise ValueError('Unique baseline scope is required')
    scope=json.loads(scope_paths[0].read_text())
    if not (packet['run_id']==scope['run_id']==bundle['run_id']==graph['run_id']):raise ValueError('Cross-run input')
    if {f['id'] for f in packet['fields']}!={f['id'] for f in scope['fields']}:raise ValueError('Scope/packet mismatch')
    packets=split_packets(packet,parallel_models);out.mkdir(parents=True)
    atomic_json(out/'batch_plan.json',{'parallel_models':parallel_models,'batch_sizes':[len(j['assigned_fields']) for j in packets],
        'field_ids':[[f['id'] for f in j['assigned_fields']] for j in packets],
        'material_fingerprints':[j['material_fingerprint'] for j in packets],
        'material_scope':'Identical to supplied baseline, including its documented missing/excerpted content.',
        'new_material_filtering':False,'cached_verdicts_supplied':False})
    (out/'prompt.txt').write_text(PROMPT)
    status={'status':'PREPARED','run_id':bundle['run_id'],'parallel_models':parallel_models,
        'batches':len(packets),'expected_fields':len(scope['fields']),'model_calls':0,
        'dry_run':dry_run,'actor_executed':False,'grader_read':False,'repair_executed':False}
    atomic_json(out/'execution.json',status)
    if dry_run:
        for p in packets:atomic_json(out/p['batch_id']/'model_input.json',p)
        return status
    started=time.perf_counter();jobs=[{'packet':p,'output':str(out/p['batch_id']),
        'replay':str(Path(replay_dir).resolve()/p['batch_id']/'model_output.json') if replay_dir else None} for p in packets]
    status['status']='RUNNING';atomic_json(out/'execution.json',status)
    responses=execute(jobs,parallel_models);model_wall=time.perf_counter()-started
    atomic_json(out/'batch_responses.json',responses)
    begin=time.perf_counter();result=aggregate(scope,bundle,graph,packets,responses);local=time.perf_counter()-begin
    for name,value in result.items():atomic_json(out/(name+'.json'),value)
    counts=dict(Counter(r['state'] for r in result['field_results']))
    status.update(status='COMPLETE_WITH_ERRORS' if result['batch_errors'] else 'COMPLETE',
        model_calls=sum(r.get('metrics',{}).get('model_calls',0) for r in responses.values()),
        model_wall_seconds=model_wall,local_processing_seconds=local,total_seconds=time.perf_counter()-started,
        coverage=result['coverage_metrics'],counts=counts,batch_errors=len(result['batch_errors']),
        token_usage_complete=all(r.get('metrics',{}).get('input_tokens') is not None and r.get('metrics',{}).get('output_tokens') is not None for r in responses.values()),
        total_input_tokens=sum(r.get('metrics',{}).get('input_tokens') or 0 for r in responses.values()) if all(r.get('metrics',{}).get('input_tokens') is not None for r in responses.values()) else None,
        total_output_tokens=sum(r.get('metrics',{}).get('output_tokens') or 0 for r in responses.values()) if all(r.get('metrics',{}).get('output_tokens') is not None for r in responses.values()) else None,
        replay_only=bool(replay_dir),independent_processes=True,
        scoring_semantics='Existing proof-unit and transfer functions; model-supplied compact evidence conjunctions are expanded by the adapter.')
    atomic_json(out/'execution.json',status)
    (out/'RESULTS.txt').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n'+'\n'.join(json.dumps(r,ensure_ascii=False) for r in result['field_results'])+'\n')
    print(json.dumps(status,ensure_ascii=False),flush=True);return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('prior','graph','output'):p.add_argument(n,type=Path)
    p.add_argument('--parallel-models',type=int,default=10)
    p.add_argument('--dry-run',action='store_true');p.add_argument('--replay-dir',type=Path)
    a=p.parse_args();run(a.prior,a.graph,a.output,a.parallel_models,a.dry_run,a.replay_dir)
