#!/usr/bin/env python3
"""Build source-bound reference relations, then recompute frozen support scores."""
from copy import deepcopy
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mam.check_relation_graph import RELATION_PROMPT,bind_relations,apply_citation_repairs
from mam.edit_scope_evidence import restrict_to_reference_regions
from mam.hierarchical_check_review import requiredness_context
from mam.store import atomic_json
from tools.run_parallel_field_review import execute
from tools.compute_saved_check_support import run as compute_run


def make_packet(tree,context,bundle,policy):
    packet=restrict_to_reference_regions(requiredness_context(context),bundle,policy)
    packet['batch_id']='check_reference_relations'
    packet['check_tree']=[{k:deepcopy(g.get(k)) for k in ('id','label','operation','scope')} |
        {'subgroups':[{k:deepcopy(s.get(k)) for k in ('id','label','category_key','scope')} |
            {'checks':[{k:deepcopy(i.get(k)) for k in ('id','label','scope','expected_condition')}
                       for i in s['items']]} for s in g['subgroups']]} for g in tree['groups']]
    return packet


def run(prior,output,replay=None):
    prior=Path(prior).resolve(strict=True);out=Path(output).resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new output directory')
    manifest=json.loads((prior/'input_manifest.json').read_text())
    def locate(name):
        paths=[Path(p) for p in manifest['inputs'] if Path(p).name==name]
        if len(paths)!=1:raise ValueError('Missing unique input '+name)
        p=paths[0]
        if sha256(p.read_bytes()).hexdigest()!=manifest['inputs'][str(p)]:raise ValueError('Frozen input changed')
        return p
    paths={'context':locate('scope_identification_input.json'),'bundle':locate('evidence_bundle.json'),
        'policy':locate('edit_scope_policy.json'),'tree':prior/'CHECK_TREE.json','analysis':prior/'analysis.json'}
    hashes={str(p):sha256(p.read_bytes()).hexdigest() for p in paths.values()}
    data={k:json.loads(p.read_text()) for k,p in paths.items()}
    packet=make_packet(data['tree'],data['context'],data['bundle'],data['policy'])
    out.mkdir(parents=True);(out/'empty_workspace').mkdir()
    os.environ.update(CODEX_RELAY_CWD=str(out/'empty_workspace'),RSIAGENT_CODEX_RELAY_WORKSPACE=str(out/'model_transport'))
    atomic_json(out/'input_manifest.json',{'scoring_run':str(prior),'input_hashes':hashes})
    started=time.monotonic();calls=0
    status={'status':'BUILDING_REFERENCE_RELATIONS','checks':sum(len(s['items']) for g in data['tree']['groups'] for s in g['subgroups']),
        'model_calls':0,'strengths_changed':False,'actor_executed':False,'grader_read':False}
    atomic_json(out/'execution.json',status)
    def call(value,prompt,folder):
        nonlocal calls
        job={'packet':value,'prompt':prompt,'role':'source_bound_check_relations','output':str(out/folder)}
        Path(job['output']).mkdir(parents=True);(Path(job['output'])/'prompt.txt').write_text(prompt)
        if replay:
            if folder!='construction':raise ValueError('Replay requires already corrected saved relations')
            job['replay']=str(Path(replay).resolve())
        print('START',folder,'relation construction, no scores or known missing-item hints supplied',flush=True)
        response=execute([job],1)[value['batch_id']]
        calls+=response.get('metrics',{}).get('model_calls',0)
        if response.get('error'):raise ValueError(response['error'])
        return response['raw']
    raw=call(packet,RELATION_PROMPT,'construction')
    graph,view,audit=bind_relations(raw,data['bundle'],data['policy'],data['tree'],data['analysis'])
    atomic_json(out/'first_binding_audit.json',audit)
    if audit['errors'] and not replay:
        repair={**packet,'batch_id':'check_relation_citation_repair','previous_proposal':raw,
                'validation_errors':audit['errors']}
        corrected=call(repair,RELATION_PROMPT+'\n只修正报告中的引用或结构问题，不添加追求特定得分的关系。','citation_repair')
        corrected,repair_scope=apply_citation_repairs(raw,corrected,audit)
        atomic_json(out/'citation_repair_scope.json',repair_scope)
        atomic_json(out/'effective_relation_proposal.json',corrected)
        graph,view,audit=bind_relations(corrected,data['bundle'],data['policy'],data['tree'],data['analysis'])
    atomic_json(out/'relation_graph.json',graph);atomic_json(out/'relation_analysis.json',view)
    atomic_json(out/'relation_binding_audit.json',audit)
    for p,digest in hashes.items():
        if sha256(Path(p).read_bytes()).hexdigest()!=digest:raise ValueError('Original scoring snapshot changed')
    rows,calculation=compute_run(prior,out/'comprehensive',out/'relation_graph.json',out/'relation_analysis.json')
    status.update(status='COMPLETE_WITH_RELATION_ERRORS' if audit['errors'] else 'COMPLETE',
        seconds=time.monotonic()-started,model_calls=calls,contexts=sum('reference_anchor' in n for n in graph['nodes']),
        graph_nodes=len(graph['nodes']),graph_edges=len(graph['edges']),
        aligned_groups=len(graph['hypothesis_alignment_groups']),aligned_checks=len(audit['assignments']),
        unassigned_checks=len(audit['unassigned_check_ids']),relation_errors=len(audit['errors']),
        transfers=calculation['transfers'],changed_comprehensive_scores=calculation['changed_comprehensive_scores'],
        hypotheses_rewritten=False,semantic_relations_independently_verified=False)
    atomic_json(out/'execution.json',status)
    (out/'REPORT.txt').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(status,ensure_ascii=False,indent=2),flush=True)
    return rows,status


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('prior',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--replay',type=Path)
    a=p.parse_args();run(a.prior,a.output,a.replay)
