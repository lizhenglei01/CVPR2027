#!/usr/bin/env python3
"""Ten real independent model requests, with 3-4 full-text steps each."""
import argparse
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mam.step_history_batch import PROMPT,build_batches,validate_result
from mam.store import atomic_json
from tools.run_parallel_field_review import execute


def run(ledger_path,output,parallel_models=10,include_all_step_records=False):
    out=Path(output)
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new output directory')
    out.mkdir(parents=True);ledger=json.loads(Path(ledger_path).read_text())
    batches=build_batches(ledger,parallel_models,include_all_step_records)
    atomic_json(out/'plan.json',{'steps':len(ledger['steps']),'parallel_models':parallel_models,
        'batch_steps':{b['batch_id']:[s['iteration'] for s in b['steps']] for b in batches},
        'full_source_chars':sum(len(s['text']) for b in batches for step in b['steps'] for s in step['sources']),
        'input_truncated':False,'previous_model_summaries_provided':False})
    if include_all_step_records:
        atomic_json(out/'record_coverage.json',{'all_step_record_paths_included':True,
            'expected_records':sum(len(s['record_paths']) for s in ledger['steps']),
            'included_records':sum(len(s['sources']) for b in batches for s in b['steps'])})
    status={'status':'RUNNING','model_calls':len(batches),'started_at':time.time(),
        'actor_executed':False,'grader_read':False,'scoring_executed':False}
    atomic_json(out/'execution.json',status);start=time.perf_counter()
    responses=execute([{'packet':b,'prompt':PROMPT,'role':'step_action_evidence_result',
                        'output':str(out/b['batch_id'])} for b in batches],parallel_models)
    rows=[];errors=[]
    for b in batches:
        response=responses[b['batch_id']]
        if response.get('error'):
            errors.append({'batch_id':b['batch_id'],'error':response['error']})
            raw={}
        else:raw=response['raw']
        clean,issues=validate_result(b,raw);rows.extend(clean);errors.extend(issues)
    rows.sort(key=lambda r:r['iteration']);atomic_json(out/'STEPS.json',rows)
    atomic_json(out/'validation_errors.json',errors)
    lines=[]
    for row in rows:
        pointers=[]
        for ref in row['evidence']:
            pointer=ref['path']+':'+str(ref['line'])
            if pointer not in pointers:pointers.append(pointer)
        lines.append('第'+str(row['iteration'])+'步：'+row['sentence']+'（证据：'+'；'.join(pointers)+'）')
    (out/'STEPS.txt').write_text('\n'.join(lines)+'\n')
    metrics=[r.get('metrics',{}) for r in responses.values()]
    status.update(status='COMPLETE_WITH_ERRORS' if errors else 'COMPLETE',seconds=time.perf_counter()-start,
        steps=len(rows),validation_errors=len(errors),missing_steps=sum(r['status']=='SUMMARY_MISSING' for r in rows),
        model_failures=sum('error' in r for r in responses.values()),
        input_tokens=sum(m.get('input_tokens') or 0 for m in metrics),
        output_tokens=sum(m.get('output_tokens') or 0 for m in metrics))
    atomic_json(out/'execution.json',status);print(json.dumps(status,ensure_ascii=False),flush=True)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('ledger',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--parallel-models',type=int,default=10)
    a=p.parse_args();run(a.ledger,a.output,a.parallel_models)
