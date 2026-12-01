#!/usr/bin/env python3
"""One model batch: historical basis recovery and existing proof-unit scoring."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mam.history_guided_field_scoring import HISTORY_PROMPT,prepare_history_packet,assess_history_batch
from mam.store import atomic_json
from tools.run_filled_field_batch import model_json


def run(scope_path,bundle_path,graph_path,ledger_path,output,replay=None,model=model_json):
    paths=[Path(p).resolve(strict=True) for p in (scope_path,bundle_path,graph_path,ledger_path)]
    out=Path(output).resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new output directory')
    if any(out==p or out in p.parents for p in paths):raise ValueError('Output contains inputs')
    scope,bundle,graph,ledger=[json.loads(p.read_text()) for p in paths]
    hashes={str(p):sha256(p.read_bytes()).hexdigest() for p in paths}
    prepared,frozen,packet=prepare_history_packet(bundle,scope,ledger)
    out.mkdir(parents=True);snap=out/'code_snapshot';snap.mkdir()
    for rel in ('mam/history_guided_field_scoring.py','tools/run_history_guided_field_scoring.py',
                'mam/filled_field_batch.py','tests/test_history_guided_field_scoring.py'):
        p=ROOT/rel
        if p.exists():shutil.copyfile(p,snap/p.name)
    atomic_json(out/'model_input.json',packet);atomic_json(out/'frozen_targets.json',frozen)
    atomic_json(out/'evidence_bundle.json',prepared);atomic_json(out/'input_hashes.json',hashes)
    (out/'prompt.txt').write_text(HISTORY_PROMPT)
    start=time.monotonic()
    status={'status':'RUNNING','run_id':scope['run_id'],'input_fields':len(scope['fields']),
        'model_calls':0 if replay else 1,'hypothesis_generation_model_calls':0,
        'actor_executed':False,'grader_read':False,'repair_executed':False,
        'cross_field_transfer_applied':False,'input_chars':len(json.dumps(packet,ensure_ascii=False))+len(HISTORY_PROMPT)}
    atomic_json(out/'execution.json',status)
    print('History-guided evidence assessment started:',status['input_fields'],'fields,',status['input_chars'],'input characters',flush=True)
    try:
        raw=json.loads(Path(replay).read_text()) if replay else model(HISTORY_PROMPT,packet)
        atomic_json(out/'model_output.json',raw)
        atomic_json(out/'model_metrics.json',{'seconds':time.monotonic()-start,
            'output_chars':len(json.dumps(raw,ensure_ascii=False))})
        result=assess_history_batch(prepared,graph,frozen,raw)
        for name,value in result.items():atomic_json(out/(name+'.json'),value)
        for p,d in hashes.items():
            if sha256(Path(p).read_bytes()).hexdigest()!=d:raise ValueError('Input changed')
        counts=dict(Counter(r['state'] for r in result['field_results']))
        status.update(status='COMPLETE',seconds=time.monotonic()-start,counts=counts,
            validation_errors=len(result['validation_errors']),
            semantic_strength_and_entailment_are_model_judgments=True,
            runtime_assignment_success_verified=False)
        lines=['History-guided recorded-field evidence assessment',json.dumps(counts,ensure_ascii=False),
            'Scope: intended value support, not proof of successful UI write or task completion.']
        for r in result['field_results']:
            lines.append(json.dumps({k:r[k] for k in ('field_id','target_node_id','control_id','state',
                'own_support','own_refutation','evidence_route')},ensure_ascii=False))
        (out/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
        print('COMPLETE',counts,'validation errors',len(result['validation_errors']),flush=True)
        return result
    except BaseException as exc:
        status.update(status='FAILED',error_type=type(exc).__name__,error=str(exc),seconds=time.monotonic()-start)
        raise
    finally:atomic_json(out/'execution.json',status)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('scope','bundle','graph','ledger','output'):p.add_argument(n,type=Path)
    p.add_argument('--replay',type=Path)
    a=p.parse_args();run(a.scope,a.bundle,a.graph,a.ledger,a.output,replay=a.replay)
