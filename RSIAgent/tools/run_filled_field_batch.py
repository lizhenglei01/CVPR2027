#!/usr/bin/env python3
"""Two batch LLM requests, followed by deterministic offline proof scoring."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mam.filled_field_batch import (HYPOTHESIS_PROMPT,EVIDENCE_PROMPT,field_packet,
    validate_hypotheses,score_batch)
from mam.object_evidence_scoring import fingerprint,source_catalog
from mam.store import atomic_json


def model_json(prompt,data):
    from llm.client import chat
    os.environ['RSIAGENT_LLM_BACKEND']='codex_relay'
    raw=chat('gpt-6.1-sol',prompt+'\nReturn one JSON object only.',
        json.dumps(data,ensure_ascii=False),json_object=True,max_tokens=24000,
        temperature=0.0,reasoning_effort='medium').strip()
    if raw.startswith('```'):raw=raw.partition('\n')[2].rsplit('```',1)[0].strip()
    result=json.loads(raw)
    if not isinstance(result,dict):raise ValueError('Model did not return JSON object')
    return result


def run(scope_path,bundle_path,graph_path,run_path,output,model=model_json,
        replay_hypotheses=None,replay_evidence=None):
    out=Path(output).resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new output directory')
    paths=[Path(p).resolve(strict=True) for p in (scope_path,bundle_path,graph_path)]
    if any(out==p or out in p.parents for p in paths):raise ValueError('Output contains input')
    scope,bundle,graph=[json.loads(p.read_text()) for p in paths]
    root=Path(run_path).resolve(strict=True)
    if root.name!=scope['run_id'] or scope['run_id']!=bundle['run_id']:raise ValueError('Cross-run scope')
    if graph['run_id']!=bundle['run_id'] or graph['source_bundle_sha256']!=fingerprint(bundle):
        raise ValueError('Graph/source mismatch')
    hashes={str(p):sha256(p.read_bytes()).hexdigest() for p in paths}
    for f in scope['fields']:
        for w in f['writes']:
            ref=w['source_ref'];p=(root/ref['relative_path']).resolve(strict=True)
            if root not in p.parents or ref['run_id']!=root.name:raise ValueError('Wrong assignment source')
            if sha256(p.read_bytes()).hexdigest()!=ref['sha256']:raise ValueError('Assignment source changed')
            hashes[str(p)]=ref['sha256']
    origins=source_catalog(bundle)
    sources=[{'source_id':sid,'kind':s['kind'],'origin':origins[sid]['origin'],
        'observed_text':s['observed_text']} for sid,s in bundle['sources'].items()]
    nodes=[{k:n[k] for k in ('id','type','label') if k in n} for n in graph['nodes']]
    edges=[{k:e[k] for k in ('id','from','to','relation','basis','state') if k in e} for e in graph['edges']]
    out.mkdir(parents=True)
    snapshot=out/'code_snapshot';snapshot.mkdir()
    for rel in ('mam/filled_field_batch.py','tools/run_filled_field_batch.py','tests/test_filled_field_batch.py'):
        p=ROOT/rel
        if p.exists():shutil.copyfile(p,snapshot/p.name)
    atomic_json(out/'field_scope.json',scope);atomic_json(out/'input_hashes.json',hashes)
    status={'status':'RUNNING','task_id':bundle['task_id'],'run_id':bundle['run_id'],
        'input_fields':len(scope['fields']),'model_calls':0,'stages':[],
        'actor_executed':False,'grader_read':False,'runtime_assignment_success_verified':False}
    atomic_json(out/'execution.json',status)
    start=time.monotonic()
    def call(stage,prompt,packet,replay):
        atomic_json(out/(stage+'_input.json'),packet);(out/(stage+'_prompt.txt')).write_text(prompt)
        print(stage,'started',len(scope['fields']),'fields',flush=True)
        status['active_stage']=stage;atomic_json(out/'execution.json',status)
        began=time.monotonic()
        if replay:raw=json.loads(Path(replay).read_text())
        else:
            status['model_calls']+=1;atomic_json(out/'execution.json',status)
            raw=model(prompt,packet)
        atomic_json(out/(stage+'_raw.json'),raw)
        metric={'stage':stage,'seconds':time.monotonic()-began,
            'input_chars':len(prompt)+len(json.dumps(packet,ensure_ascii=False)),
            'output_chars':len(json.dumps(raw,ensure_ascii=False)),'replay':bool(replay)}
        atomic_json(out/(stage+'_metrics.json'),metric);status['stages'].append(metric)
        atomic_json(out/'execution.json',status)
        print(stage,'returned',round(metric['seconds'],1),'seconds',flush=True)
        return raw
    try:
        packet={'task_id':bundle['task_id'],'run_id':bundle['run_id'],'fields':field_packet(scope),
            'sources':sources,'record_nodes':nodes,
            'limits':'All fields requested, including Actor writes not explicitly mandatory. No full history search in this batch.'}
        raw=call('stage1_hypotheses',HYPOTHESIS_PROMPT,packet,replay_hypotheses)
        frozen=validate_hypotheses(bundle,graph,scope,raw)
        atomic_json(out/'hypotheses.json',frozen)
        print('Stage1 validated',len(frozen['objects']),'judged fields,',len(frozen['open_fields']),'open',flush=True)
        packet={'task_id':bundle['task_id'],'run_id':bundle['run_id'],'fields':field_packet(scope),
            'frozen_hypotheses':frozen['objects'],'sources':sources,
            'context_graph':{'nodes':nodes,'edges':edges},
            'limits':'No complete history access or active file search. Missing facts must remain unknown.'}
        raw=call('stage2_evidence',EVIDENCE_PROMPT,packet,replay_evidence)
        result=score_batch(bundle,graph,frozen,raw)
        for key,value in result.items():atomic_json(out/(key+'.json'),value)
        for p,d in hashes.items():
            if sha256(Path(p).read_bytes()).hexdigest()!=d:raise ValueError('Frozen source changed during run')
        status.update(status='COMPLETE',active_stage=None,seconds=time.monotonic()-start,
            coverage=result['coverage'],validation_errors=len(result['validation_errors']),
            semantic_entailment_independently_verified=False,
            score_metric='Existing best_single_support_path; not calibrated probability or independent-proof bonus')
        lines=['T008 two-batch exploratory field scoring' if bundle['task_id']=='T008' else 'Two-batch exploratory field scoring',
            json.dumps(result['coverage'],ensure_ascii=False),
            'Scores are support paths, not truth or official task scores. All requiredness labels are model judgments.']
        for row in result['support_scores']['summaries']:
            values={row['hypothesis_statements'][h]:v['best_single_support_path'] for h,v in row['hypotheses'].items()}
            lines.append(json.dumps({'field':row['object_id'],'record':row['target_node_id'],'control':row['control_id'],
                'question':row['question'],'scores':values,'status':row['status']},ensure_ascii=False))
        (out/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
        print('COMPLETE',result['coverage'],'validation errors',len(result['validation_errors']),flush=True)
        return result
    except BaseException as exc:
        status.update(status='FAILED',error_type=type(exc).__name__,error=str(exc),seconds=time.monotonic()-start)
        raise
    finally:atomic_json(out/'execution.json',status)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('scope','bundle','graph','run','output'):p.add_argument(n,type=Path)
    p.add_argument('--replay-hypotheses',type=Path);p.add_argument('--replay-evidence',type=Path)
    a=p.parse_args();run(a.scope,a.bundle,a.graph,a.run,a.output,
        replay_hypotheses=a.replay_hypotheses,replay_evidence=a.replay_evidence)
