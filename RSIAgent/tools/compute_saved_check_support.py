#!/usr/bin/env python3
"""Run existing joint-proof/transfer arithmetic over a frozen check analysis.

No model, semantic regrouping, hypothesis relabeling, or fabricated graph edges.
An absent relation graph is explicit, rather than silently adding peer links.
"""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import argparse
import csv
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mam.evidence_proof_units import validate_proof_graph,analyze_proof_units,preview_proof_transfers
from mam.edit_scope_evidence import allowed_score_ref
from mam.object_evidence_scoring import fingerprint
from mam.store import atomic_json


def compute(bundle,analysis,proof_graph,tree,relation_graph=None):
    if proof_graph['source_bundle_fingerprint']!=fingerprint(bundle):
        raise ValueError('Saved proof/source snapshot mismatch')
    before=fingerprint([bundle,analysis,proof_graph,tree,relation_graph])
    raw=deepcopy(proof_graph)
    raw['facts']=list(raw['facts'].values());raw['nodes']=list(raw['nodes'].values())
    validated=validate_proof_graph(bundle,analysis,raw)
    audit=analyze_proof_units(validated)
    graph=deepcopy(relation_graph) if relation_graph is not None else {
        'task_id':bundle['task_id'],'run_id':bundle['run_id'],
        'source_bundle_sha256':fingerprint(bundle),
        'nodes':[{'id':o['target_node_id'],'type':'ENTITY','label':o['question']}
                 for o in analysis['objects'].values()], 'edges':[]}
    transfer=preview_proof_transfers(audit,analysis,graph,bundle)
    summaries={s['object_id']:s for s in transfer['summaries']}
    rows=[]
    for g in tree['groups']:
        for s in g['subgroups']:
            for i in s['items']:
                obj=analysis['objects'][i['id']];summary=summaries[i['id']]
                positive=[h for h,text in obj['hypotheses'].items() if text.startswith('应当要求：')]
                negative=[h for h,text in obj['hypotheses'].items() if text.startswith('不应当要求：')]
                if len(positive)!=1 or len(negative)!=1:raise ValueError('Unresolved normative hypothesis directions')
                pos,neg=[summary['hypotheses'][h[0]] for h in (positive,negative)]
                a=i['assessment']
                if (pos['own_best_single_proof'],neg['own_best_single_proof'])!=(a['required_support_score'],a['not_required_support_score']):
                    raise ValueError('Recomputed own score differs from frozen score')
                p,n=pos['best_single_support_path'],neg['best_single_support_path']
                preferred='应当要求' if p>n else '不应当要求' if n>p else 'UNKNOWN'
                rows.append({'id':i['id'],'major':g['label'],'subgroup':s['label'],'label':i['label'],
                    'expected_condition':i['expected_condition'],'own_positive':pos['own_best_single_proof'],
                    'own_negative':neg['own_best_single_proof'],'incoming_positive':pos['best_single_transfer'],
                    'incoming_negative':neg['best_single_transfer'],'combined_positive':p,'combined_negative':n,
                    'preferred_hypothesis':preferred,'requiredness_state':a['requiredness_state'],
                    'preferred_is_not_new_fact_confirmation':True,
                    'incoming_units':pos['incoming_units']+neg['incoming_units']})
    if len(rows)!=len(analysis['objects']):raise ValueError('Check/analysis coverage mismatch')
    certain={u['object_id'] for u in audit['units'] if u['source_weight']==u['strength']==1}
    blockers=Counter()
    for sender in certain:
        a=analysis['objects'][sender]
        for receiver,b in analysis['objects'].items():
            if receiver==sender:continue
            if receiver in certain:blockers['receiver_has_1_1_proof']+=1;continue
            if a['judgment_group']!=b['judgment_group']:blockers['different_judgment_groups']+=1;continue
    metadata={'checks':len(rows),'complete_proof_units':len(audit['units']),
        'sendable_1_1_units':sum(u['source_weight']==u['strength']==1 for u in audit['units']),
        'judgment_groups':len({o['judgment_group'] for o in analysis['objects'].values()}),
        'relation_graph_supplied':relation_graph is not None,'graph_nodes':len(graph['nodes']),
        'graph_edges':len(graph['edges']),'transfers':len(transfer['transfers']),
        'duplicate_transfers':len(transfer['duplicate_transfers']),
        'pair_blocker_counts':dict(blockers),
        'score_definition':'Existing strongest single support path: max(own complete proof, deduplicated one-hop incoming proof × 0.5). No unverified independent-proof sums.',
        'coefficient':.5,'source_strengths_changed':False,'hypotheses_changed':False,
        'semantic_group_or_mapping_added':False,'new_relations_added':False,
        'recursive_transfer':False,'model_calls':0,'actor_executed':False,'grader_read':False,
        'changed_comprehensive_scores':sum(r['combined_positive']!=r['own_positive'] or r['combined_negative']!=r['own_negative'] for r in rows),
        'limitations':['Same subgroup labels alone do not establish corresponding hypotheses or a shared reference relationship.',
                      'A preferred hypothesis is an evidence support comparison, not an observed final-artifact violation.']}
    assert before==fingerprint([bundle,analysis,proof_graph,tree,relation_graph])
    return rows,metadata,audit,transfer,graph


def run(prior,output,graph_path=None,relation_analysis_path=None):
    start=time.monotonic();prior=Path(prior).resolve(strict=True);out=Path(output).resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new output directory')
    manifest=json.loads((prior/'input_manifest.json').read_text())
    paths={name:prior/(name+'.json') for name in ('analysis','proof_graph','CHECK_TREE','support_scores')}
    def from_manifest(name):
        candidates=[Path(p) for p in manifest['inputs'] if Path(p).name==name]
        if len(candidates)!=1:raise ValueError('Missing/ambiguous manifest input: '+name)
        p=candidates[0]
        if sha256(p.read_bytes()).hexdigest()!=manifest['inputs'][str(p)]:raise ValueError('Archived scoring input changed')
        return p
    paths['bundle']=from_manifest('evidence_bundle.json');paths['policy']=from_manifest('edit_scope_policy.json')
    if graph_path:paths['relation_graph']=Path(graph_path).resolve(strict=True)
    if relation_analysis_path:paths['relation_analysis']=Path(relation_analysis_path).resolve(strict=True)
    hashes={str(p):sha256(p.read_bytes()).hexdigest() for p in paths.values()}
    data={k:json.loads(p.read_text()) for k,p in paths.items()}
    for obj in data['analysis']['objects'].values():
        for e in obj['evidence']:
            valid,reason=allowed_score_ref(e['source_ref'],data['bundle'],data['policy'])
            if not valid:raise ValueError('Forbidden score evidence: '+str(reason))
    view=data.get('relation_analysis',data['analysis'])
    if relation_analysis_path:
        baseline=deepcopy(data['analysis']);changed=deepcopy(view)
        if set(changed['objects'])!=set(baseline['objects']):raise ValueError('Relation view changed object coverage')
        for oid in baseline['objects']:
            changed['objects'][oid]['judgment_group']=baseline['objects'][oid]['judgment_group']
        if fingerprint(changed)!=fingerprint(baseline):raise ValueError('Only judgment-group assignments may change in the relation view')
    rows,status,audit,transfer,graph=compute(data['bundle'],view,data['proof_graph'],
        data['CHECK_TREE'],data.get('relation_graph'))
    status['semantic_group_or_mapping_added']=bool(relation_analysis_path)
    status['new_relations_added']=bool(data.get('relation_graph',{}).get('edges'))
    for p,digest in hashes.items():
        if sha256(Path(p).read_bytes()).hexdigest()!=digest:raise ValueError('Frozen input changed during calculation')
    out.mkdir(parents=True)
    atomic_json(out/'old_support_scores.json',data['support_scores'])
    atomic_json(out/'new_support_scores.json',transfer)
    atomic_json(out/'comprehensive_scores.json',rows);atomic_json(out/'proof_unit_audit.json',audit)
    atomic_json(out/'relation_graph_used.json',graph)
    atomic_json(out/'transfer_details.json',{'transfers':transfer['transfers'],'skips':transfer['skips'],
        'duplicate_transfers':transfer['duplicate_transfers'],'blockers':status['pair_blocker_counts']})
    updated=deepcopy(data['CHECK_TREE']);by_id={r['id']:r for r in rows}
    lines=['综合证据支持分（只读重算；不是官方得分，也未检查成品符合性）',
        '沿用现有联合证明算法：每方向取最强有效路径；来源权重、模型强度、0.5传递系数均未改变。']
    for g in updated['groups']:
        lines+=['','大类：'+g['label']]
        for s in g['subgroups']:
            lines+=['├─ 小类：'+s['label']]
            for i in s['items']:
                r=by_id[i['id']];i['comprehensive_assessment']=r
                lines+=['│  ├─ '+i['id']+' '+i['label'],
                    '│  │  应当要求：自身='+str(r['own_positive'])+'；传入='+str(r['incoming_positive'])+'；综合='+str(r['combined_positive']),
                    '│  │  不应当要求：自身='+str(r['own_negative'])+'；传入='+str(r['incoming_negative'])+'；综合='+str(r['combined_negative']),
                    '│  │  优先假设='+r['preferred_hypothesis']+'；原要求依据状态='+r['requiredness_state']]
    atomic_json(out/'CHECK_TREE.json',updated);(out/'COMPREHENSIVE_SCORES.txt').write_text('\n'.join(lines)+'\n')
    columns=['id','major','subgroup','label','own_positive','incoming_positive','combined_positive',
        'own_negative','incoming_negative','combined_negative','preferred_hypothesis','requiredness_state']
    with (out/'COMPREHENSIVE_SCORES.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');w.writeheader();w.writerows(rows)
    status.update(status='COMPLETE',seconds=time.monotonic()-start,input_hashes=hashes)
    atomic_json(out/'execution.json',status);print(json.dumps(status,ensure_ascii=False,indent=2))
    return rows,status


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('prior',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--relation-graph',type=Path)
    p.add_argument('--relation-analysis',type=Path)
    a=p.parse_args();run(a.prior,a.output,a.relation_graph,a.relation_analysis)
