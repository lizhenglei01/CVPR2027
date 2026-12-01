#!/usr/bin/env python3
"""Isolated Actor-write-scoped hypothesis, proof and transfer experiment."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mam.filled_field_scoring import (BIND_PROMPT,FIELD_PROMPT,collect_assignments,
    bind_fields,validate_field_result,combine_results)
from mam.object_evidence_scoring import OBJECT_PROMPT, fingerprint, source_catalog
from mam.evidence_proof_units import PROOF_PROMPT
from mam.store import atomic_json
from tools.run_requirement_ledger_shadow import ModelJSON


def run(run_path,bundle_path,graph_path,output,workers=2):
    output=Path(output).resolve()
    if output.exists() and any(output.iterdir()):raise ValueError('Use new output directory')
    output.mkdir(parents=True)
    paths=[Path(x).resolve(strict=True) for x in (bundle_path,graph_path)]
    hashes={str(p):sha256(p.read_bytes()).hexdigest() for p in paths}
    bundle,graph=[json.loads(p.read_text()) for p in paths]
    if graph['source_bundle_sha256']!=fingerprint(bundle):raise ValueError('Graph/source mismatch')
    manifest=collect_assignments(run_path)
    if bundle['run_id']!=manifest['run_id']:raise ValueError('Cross-run input')
    source_catalog(bundle)
    atomic_json(output/'assignments.json',manifest)
    sources=[{'source_id':sid,'kind':s['kind'],'observed_text':s['observed_text']}
        for sid,s in bundle['sources'].items()]
    packet={'task_id':bundle['task_id'],'run_id':bundle['run_id'],
        'sources':sources,'graph_nodes':graph['nodes'],'assignment_batches':manifest['batches']}
    model=ModelJSON('gpt-6.1-sol','codex_relay',[])
    atomic_json(output/'binding_input.json',packet);(output/'binding_prompt.txt').write_text(BIND_PROMPT)
    started=time.monotonic();print('Binding historical assignment batches to record fields',flush=True)
    raw=model(BIND_PROMPT,packet,'filled_field_binding')
    atomic_json(output/'binding_output.json',raw)
    atomic_json(output/'binding_metrics.json',{'seconds':time.monotonic()-started})
    scope=bind_fields(manifest,graph,raw);atomic_json(output/'field_scope.json',scope)
    grouped={}
    for f in scope['fields']:grouped.setdefault(f['target_node_id'],[]).append(f)
    print('Bound',len(scope['fields']),'fields across',len(grouped),'records',flush=True)
    prompt=FIELD_PROMPT+'\nAnalysis schema and strength criteria:\n'+OBJECT_PROMPT+'\nProof schema and criteria:\n'+PROOF_PROMPT
    (output/'assessment_prompt.txt').write_text(prompt)
    def assess(target,fields):
        dest=output/target;dest.mkdir()
        data={'task_id':bundle['task_id'],'run_id':bundle['run_id'],'sources':sources,
            'requested_fields':fields,'graph':graph,
            'note':'No prior diagnoses, scores, desired alternatives or hidden evaluator supplied.'}
        atomic_json(dest/'model_input.json',data);start=time.monotonic()
        print('Assessing',target,len(fields),'fields',flush=True)
        response=model(prompt,data,'filled_field_evidence_proofs')
        atomic_json(dest/'model_output.json',response)
        atomic_json(dest/'call_metrics.json',{'seconds':time.monotonic()-start})
        result=validate_field_result(bundle,graph,fields,response)
        for name,value in zip(('validated_analysis','proof_graph','proof_unit_audit'),result):
            atomic_json(dest/(name+'.json'),value)
        atomic_json(dest/'open_fields.json',response.get('open_fields',[]))
        print('Completed',target,'judgments',len(result[0]['objects']),'proofs',len(result[2]['units']),flush=True)
        return result
    results=[];failures=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(assess,t,fs):t for t,fs in grouped.items()}
        for fut in as_completed(futures):
            try:results.append(fut.result())
            except Exception as exc:
                failures.append({'target':futures[fut],'error':str(exc),'type':type(exc).__name__})
                atomic_json(output/'failures.json',failures)
                print('Assessment failed',futures[fut],str(exc),flush=True)
    analysis,audit,transfer=combine_results(bundle,graph,results)
    atomic_json(output/'validated_analysis.json',analysis)
    atomic_json(output/'proof_unit_audit.json',audit)
    atomic_json(output/'support_scores.json',transfer)
    for p,d in hashes.items():
        if sha256(Path(p).read_bytes()).hexdigest()!=d:raise ValueError('Input changed')
    atomic_json(output/'execution.json',{'run_id':bundle['run_id'],'task_id':bundle['task_id'],
        'model_calls':1+len(grouped),'records':len(grouped),'scoped_fields':len(scope['fields']),
        'scored_fields':len(analysis['objects']),'failed_records':failures,
        'input_hashes':hashes,'actor_executed':False,'grader_read':False,
        'assignment_success_verified':False,'strongest_proof_summary_not_probability':True,
        'semantic_entailment_independently_verified':False})
    print('Finished',output,'scored fields',len(analysis['objects']),'failures',len(failures),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('run','bundle','graph','output'):p.add_argument(n,type=Path)
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args();run(a.run,a.bundle,a.graph,a.output,a.workers)
