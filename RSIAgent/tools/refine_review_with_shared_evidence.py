#!/usr/bin/env python3
"""Reassess open items using only newly collected literal evidence, not verdicts."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mam.parallel_field_review import PROMPT,aggregate,split_packets
from mam.library_field_review import SCORING_NOTE
from mam.store import atomic_json
from tools.run_parallel_field_review import execute


def run(prior,graph_path,out,parallel_models=10,current=None):
    prior,out=Path(prior),Path(out)
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new output directory')
    out.mkdir(parents=True);start=time.perf_counter()
    current=Path(current) if current else prior
    scope=json.loads((prior/'field_scope.json').read_text());bundle=json.loads((prior/'evidence_bundle.json').read_text())
    graph=json.loads(Path(graph_path).read_text());fields=json.loads((current/'field_results.json').read_text())
    open_ids={r['id'] for r in fields if r['state'] not in {'EVIDENCE_SUFFICIENT','CONTRADICTED'}}
    first_jobs=json.loads((current/'actual_scoring_packets.json').read_text())
    first_responses=json.loads((current/'batch_responses.json').read_text())
    proposal=json.loads((current/'compact_proposal.json').read_text());by_source={}
    for e in proposal['evidence']:
        ref=e['source_ref'];by_source.setdefault(ref['source_id'],[]).append(ref)
    sources=[]
    for sid,refs in by_source.items():
        s=bundle['sources'][sid];text=s['observed_text'];ranges=[]
        for r in refs:
            # Share existing validated passages plus literal surrounding context,
            # not earlier semantic labels, scores, facts or explanations.
            ranges.append((max(0,r['start']-250),min(len(text),r['end']+250)))
        merged=[]
        for lo,hi in sorted(ranges):
            if merged and lo<=merged[-1][1]:merged[-1]=(merged[-1][0],max(hi,merged[-1][1]))
            else:merged.append((lo,hi))
        sources.append({'source_id':sid,'kind':s['kind'],'path':s.get('path'),
            'read_complete':False,'excerpts':[{'start':lo,'end':hi,'text':text[lo:hi]} for lo,hi in merged],
            'excerpt_origin':'original text around evidence discovered this run; not a complete-source read'})
    navigation=json.loads((prior/'navigation_input.json').read_text())
    # A shared evidence pool must not narrow the original task/final snapshot.
    # In particular, absence checks require the whole declared final artifact,
    # not just the small passages cited by some other item.
    complete_sources=navigation['sources']
    complete_ids={s['source_id'] for s in complete_sources}
    sources=[s for s in sources if s['source_id'] not in complete_ids]+deepcopy(complete_sources)
    packet={'run_id':scope['run_id'],'fields':[f for f in navigation['fields'] if f['id'] in open_ids],
        'sources':sources,'limitations':['Only newly discovered, bound literal passages are shared.',
            'No prior verdicts, strengths or model explanations are provided.',
            'No quoted passage is itself a proof of applicability.']}
    atomic_json(out/'shared_evidence_input.json',packet)
    new_jobs=split_packets(packet,parallel_models)
    reserved={j['batch_id'] for j in first_jobs}
    for job in new_jobs:
        name='shared_'+job['batch_id']
        while name in reserved:name='shared_'+name
        job['batch_id']=name;reserved.add(name)
    raw=execute([{'packet':j,'prompt':SCORING_NOTE+PROMPT,'role':'assess_shared_original_evidence',
                  'output':str(out/j['batch_id'])} for j in new_jobs],parallel_models)
    kept_jobs=[];kept_responses={}
    for j in first_jobs:
        kept=[f for f in j['assigned_fields'] if f['id'] not in open_ids]
        if not kept:continue
        j=deepcopy(j);j['assigned_fields']=kept;kept_jobs.append(j)
        response=deepcopy(first_responses[j['batch_id']]);ids={f['id'] for f in kept}
        response['raw']['results']=[r for r in response['raw']['results'] if r['id'] in ids]
        kept_responses[j['batch_id']]=response
    jobs=kept_jobs+new_jobs;responses={**kept_responses,**raw}
    result=aggregate(scope,bundle,graph,jobs,responses)
    atomic_json(out/'actual_scoring_packets.json',jobs);atomic_json(out/'batch_responses.json',responses)
    for name,value in result.items():atomic_json(out/(name+'.json'),value)
    previous={r['id']:r for r in fields}
    if any(r['state']!=previous[r['id']]['state'] for r in result['field_results'] if r['id'] not in open_ids):
        raise ValueError('Previously accepted rows changed during aggregation')
    changes=[{'field_id':r['id'],'old':previous[r['id']]['state'],'new':r['state']} for r in result['field_results'] if r['state']!=previous[r['id']]['state']]
    status={'status':'COMPLETE_WITH_ERRORS' if result['batch_errors'] else 'COMPLETE',
        'seconds':time.perf_counter()-start,'model_calls':len(new_jobs),'reassessed_fields':len(open_ids),
        'counts':dict(Counter(r['state'] for r in result['field_results'])),
        'coverage':result['coverage_metrics'],'citation_errors':result['evidence_metrics']['citation_errors'],
        'changes':changes,'previous_scores_provided_to_models':False,
        'previously_certain_model_rows_unchanged':True,'actor_executed':False,'grader_read':False}
    atomic_json(out/'execution.json',status);print(json.dumps(status,ensure_ascii=False),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('prior','graph','output'):p.add_argument(name,type=Path)
    p.add_argument('--parallel-models',type=int,default=10)
    p.add_argument('--current',type=Path)
    a=p.parse_args();run(a.prior,a.graph,a.output,a.parallel_models,a.current)
