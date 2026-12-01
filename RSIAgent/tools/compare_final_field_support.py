#!/usr/bin/env python3
"""Recompute existing proof/transfer math and compare actual final field values."""
from copy import deepcopy
from collections import Counter
from hashlib import sha256
import argparse
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mam.final_field_comparison import final_value,adjudicate
from mam.evidence_proof_units import analyze_proof_units,preview_proof_transfers
from mam.parallel_field_review import frozen_targets
from mam.object_evidence_scoring import fingerprint,source_catalog
from mam.store import atomic_json


def run(result_path,base_path,graph_path,output):
    result,base,out=Path(result_path),Path(base_path),Path(output)
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new output directory')
    paths=[result/'analysis.json',result/'proof_graph.json',base/'field_scope.json',
           base/'evidence_bundle.json',Path(graph_path)]
    before={str(p.resolve()):sha256(p.read_bytes()).hexdigest() for p in paths}
    analysis,proof,scope,bundle,graph=[json.loads(p.read_text()) for p in paths]
    source_catalog(bundle)
    if {d['run_id'] for d in (analysis,proof,scope,bundle,graph)}!={bundle['run_id']}:raise ValueError('Cross-run comparison')
    if proof['source_bundle_fingerprint']!=fingerprint(bundle):raise ValueError('Proof/source snapshot changed')
    graph=deepcopy(graph);graph['source_bundle_sha256']=fingerprint(bundle)
    out.mkdir(parents=True);start=time.perf_counter()
    audit=analyze_proof_units(proof);scores=preview_proof_transfers(audit,analysis,graph,bundle)
    by_id={r['object_id']:r for r in scores['summaries']};frozen=frozen_targets(scope,bundle)
    hypotheses={o['id']:o['hypotheses'] for o in frozen['objects']};rows=[]
    for f in scope['fields']:
        pos,neg=[h['id'] for h in hypotheses[f['id']]];raw=by_id[f['id']]['hypotheses']
        p,n=raw[pos],raw[neg]
        try:
            actual=final_value(f,graph,bundle)
            verdict=adjudicate(p['best_single_support_path'],n['best_single_support_path'],
                p['own_best_single_proof'],n['own_best_single_proof'],actual['matches_assessed_value'])
        except (ValueError,KeyError,StopIteration,TypeError) as exc:
            actual={'binding_error':str(exc)};verdict='FINAL_BINDING_UNKNOWN'
        rows.append({'field_id':f['id'],'target_node_id':f['target_node_id'],'control_id':f['control_id'],
            **actual,'own_support':p['own_best_single_proof'],'own_refutation':n['own_best_single_proof'],
            'transferred_support':p['best_single_transfer'],'transferred_refutation':n['best_single_transfer'],
            'comprehensive_support':p['best_single_support_path'],'comprehensive_refutation':n['best_single_support_path'],
            'verdict':verdict,'replacement_value_proposed':False})
    for name,value in [('proof_unit_audit',audit),('comprehensive_scores',scores),('final_comparison',rows)]:
        atomic_json(out/(name+'.json'),value)
    status={'status':'COMPLETE','model_calls':0,'seconds':time.perf_counter()-start,
        'fields':len(rows),'counts':dict(Counter(r['verdict'] for r in rows)),
        'actual_final_values_matching_assessed_values':sum(r.get('matches_assessed_value',False) for r in rows),
        'transfer_attempts':len(scores['transfers']),'coefficient':scores['coefficient'],
        'formula':'best complete own proof or best eligible one-hop proof transfer; alternative proofs not summed',
        'semantic_hypothesis_space':'support/refute the frozen current value, not explicit alternative fill values',
        'actor_executed':False,'grader_read':False,'input_hashes':before}
    for path,digest in before.items():
        if sha256(Path(path).read_bytes()).hexdigest()!=digest:raise ValueError('Input changed')
    atomic_json(out/'execution.json',status)
    (out/'RESULTS.txt').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n'+'\n'.join(json.dumps(r,ensure_ascii=False) for r in rows)+'\n')
    print(json.dumps(status,ensure_ascii=False),flush=True)
    for row in rows:
        if row['verdict']!='CURRENT_VALUE_SUPPORTED':print(json.dumps(row,ensure_ascii=False),flush=True)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('result','base','graph','output'):p.add_argument(name,type=Path)
    a=p.parse_args();run(a.result,a.base,a.graph,a.output)
