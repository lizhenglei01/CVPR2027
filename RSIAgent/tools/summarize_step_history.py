#!/usr/bin/env python3
"""Read-only full-coverage chunk summarization; no task scoring or repairs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mam.history_summary import PROMPT,collect_sources,make_jobs,assemble
from mam.store import atomic_json
from tools.run_parallel_field_review import execute


def run(ledger_path,bundle_path,output,parallel_models=10,chunk_chars=18000,replay=None,scope_path=None):
    out=Path(output).resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new output directory')
    ledger=json.loads(Path(ledger_path).read_text());bundle=json.loads(Path(bundle_path).read_text())
    sources=collect_sources(ledger,bundle);packets=make_jobs(sources,chunk_chars)
    out.mkdir(parents=True)
    atomic_json(out/'sources.json',sources)
    atomic_json(out/'plan.json',{'run_id':ledger['run_id'],'source_count':len(sources),
        'chunks':len(packets),'parallel_models':parallel_models,'chunk_chars':chunk_chars,
        'total_chars':sum(len(s['observed_text']) for s in sources.values())})
    status={'status':'RUNNING','model_calls':0 if replay else len(packets),
        'actor_executed':False,'grader_read':False,'scoring_executed':False}
    atomic_json(out/'execution.json',status);start=time.perf_counter()
    jobs=[{'packet':p,'output':str(out/p['batch_id']),'prompt':PROMPT,'role':'source_summary',
        'replay':str(Path(replay)/p['batch_id']/'model_output.json') if replay else None} for p in packets]
    responses=execute(jobs,parallel_models)
    atomic_json(out/'responses.json',responses)
    result=assemble(sources,packets,responses,ledger['run_id'])
    atomic_json(out/'summaries.json',result)
    steps=[]
    for step in ledger['steps']:
        records=[r for r in result['sources'].values() if r.get('iteration')==step['iteration']]
        steps.append({'step_id':step['step_id'],'iteration':step['iteration'],'sources':records,
                      'execution_status_is_not_correctness':True})
    atomic_json(out/'step_summaries.json',steps)
    lines=['逐步历史摘要（原始文本逐段覆盖；摘要解释仍可能遗漏）',
           '原文摘录已核对；模型描述不是独立事实证明。']
    for step in steps:
        lines.append('\n第'+str(step['iteration'])+'步')
        for record in step['sources']:
            lines.append('  '+record['path']+' '+str(record['chars'])+'字符，分段数'+str(len(record['chunks'])))
            for chunk in record['chunks']:
                lines.append('  摘要：'+chunk.get('summary',chunk.get('error','')))
                for note in chunk['notes']:
                    ref=note['source_ref'];lines.append('    '+note['kind']+'：'+note['description'])
                    lines.append('      原文['+str(ref['start'])+':'+str(ref['end'])+']：'+ref['quote'])
    (out/'STEPS_SUMMARIZED.txt').write_text('\n'.join(lines)+'\n')
    if scope_path and result['summary_calls_complete']:
        from mam.history_guided_field_scoring import prepare_history_packet
        scope=json.loads(Path(scope_path).read_text())
        prepared,frozen,packet=prepare_history_packet(bundle,scope,ledger,summaries=result,
                                                     include_later_history=True)
        for name,value in [('model_input',packet),('evidence_bundle',prepared),('frozen_targets',frozen)]:
            atomic_json(out/'prepared_inputs'/(name+'.json'),value)
    status.update(status='COMPLETE' if result['summary_calls_complete'] else 'INCOMPLETE',
        seconds=time.perf_counter()-start,source_count=len(sources),steps=len(steps),chunks=len(packets),
        total_chars=result['total_chars'],successfully_summarized_chars=result['successfully_summarized_chars'],
        citation_errors=sum(r['citation_errors'] for r in result['sources'].values()),
        model_failures=sum('error' in r for r in responses.values()),semantic_coverage_guaranteed=False)
    atomic_json(out/'execution.json',status);print(json.dumps(status,ensure_ascii=False),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('ledger','bundle','output'):p.add_argument(arg,type=Path)
    p.add_argument('--parallel-models',type=int,default=10)
    p.add_argument('--chunk-chars',type=int,default=18000)
    p.add_argument('--replay',type=Path)
    p.add_argument('--scope',type=Path)
    a=p.parse_args();run(a.ledger,a.bundle,a.output,a.parallel_models,a.chunk_chars,a.replay,a.scope)
