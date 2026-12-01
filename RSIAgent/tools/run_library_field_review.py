#!/usr/bin/env python3
"""Ten process-isolated reviews using cached text and selected archive reads."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mam.library_field_review import prepare,select_materials,SELECT_PROMPT,SCORING_NOTE
from mam.parallel_field_review import PROMPT,split_packets,aggregate
from mam.store import atomic_json
from tools.run_parallel_field_review import execute,worker


def review_worker(job):
    out=Path(job['output']);packet=job['packet'];bid=packet['batch_id'];started=time.perf_counter()
    selected=worker({'packet':packet,'prompt':SELECT_PROMPT,'role':'select_preprocessed_evidence',
                     'output':str(out/'selection')})
    if selected.get('error'):return selected
    try:
        score_packet=select_materials(packet,selected['raw'],job['bundle'],job['history'])
    except Exception as exc:return {'batch_id':bid,'error':'Selection validation failed: '+str(exc)}
    result=worker({'packet':score_packet,'prompt':SCORING_NOTE+PROMPT,'role':'score_selected_evidence',
                   'output':str(out/'score')})
    metrics=[selected.get('metrics',{}),result.get('metrics',{})]
    return {**result,'selected':selected['raw'],'score_packet_path':str(out/'score'/'model_input.json'),
        'metrics':{'seconds':time.perf_counter()-started,'model_calls':sum(m.get('model_calls',0) for m in metrics),
            'input_tokens':sum(m.get('input_tokens') or 0 for m in metrics),
            'output_tokens':sum(m.get('output_tokens') or 0 for m in metrics)}}


def run(scope_path,bundle_path,graph_path,ledger_path,library,steps_path,output,parallel_models=10):
    out=Path(output).resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new output directory')
    paths=[Path(p).resolve(strict=True) for p in [scope_path,bundle_path,graph_path,ledger_path,steps_path]]
    scope,base,graph,ledger,step_rows=[json.loads(p.read_text()) for p in paths]
    bundle,packet,history=prepare(scope,base,ledger,library,step_rows)
    packets=split_packets(packet,parallel_models);out.mkdir(parents=True)
    atomic_json(out/'field_scope.json',scope);atomic_json(out/'evidence_bundle.json',bundle)
    atomic_json(out/'navigation_input.json',packet)
    atomic_json(out/'input_hashes.json',{str(p):__import__('hashlib').sha256(p.read_bytes()).hexdigest() for p in paths})
    atomic_json(out/'batch_plan.json',{'fields':len(scope['fields']),'parallel_models':parallel_models,
        'batch_sizes':[len(p['assigned_fields']) for p in packets],
        'asset_conversion_repeated':False,'history_head_tail_clipping':False,
        'previous_scores_provided':False})
    status={'status':'RUNNING','expected_fields':len(scope['fields']),'parallel_models':parallel_models,
        'started_at':time.time(),'actor_executed':False,'grader_read':False,'repair_executed':False}
    atomic_json(out/'execution.json',status);start=time.perf_counter()
    responses=execute([{'packet':p,'bundle':bundle,'history':history,'output':str(out/p['batch_id'])}
                       for p in packets],parallel_models,worker_fn=review_worker)
    atomic_json(out/'batch_responses.json',responses)
    actual=[]
    for p in packets:
        path=responses[p['batch_id']].get('score_packet_path')
        actual.append(json.loads(Path(path).read_text()) if path and Path(path).exists() else p)
    atomic_json(out/'actual_scoring_packets.json',actual)
    begin=time.perf_counter();result=aggregate(scope,bundle,graph,actual,responses);local=time.perf_counter()-begin
    for name,value in result.items():atomic_json(out/(name+'.json'),value)
    status.update(status='COMPLETE_WITH_ERRORS' if result['batch_errors'] else 'COMPLETE',
        total_seconds=time.perf_counter()-start,local_processing_seconds=local,
        coverage=result['coverage_metrics'],counts=dict(Counter(r['state'] for r in result['field_results'])),
        citation_errors=result['evidence_metrics']['citation_errors'],batch_errors=len(result['batch_errors']),
        model_calls=sum(r.get('metrics',{}).get('model_calls',0) for r in responses.values()),
        input_tokens=sum(r.get('metrics',{}).get('input_tokens',0) for r in responses.values()),
        output_tokens=sum(r.get('metrics',{}).get('output_tokens',0) for r in responses.values()))
    atomic_json(out/'execution.json',status);print(json.dumps(status,ensure_ascii=False),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('scope','bundle','graph','ledger','library','steps','output'):p.add_argument(name,type=Path)
    p.add_argument('--parallel-models',type=int,default=10)
    a=p.parse_args();run(a.scope,a.bundle,a.graph,a.ledger,a.library,a.steps,a.output,a.parallel_models)
