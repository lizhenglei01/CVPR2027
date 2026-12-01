#!/usr/bin/env python3
"""Build text-only cards, reuse candidates and literal comparisons, no LLM."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mam.field_evidence_cards import build_cards
from mam.object_evidence_scoring import fingerprint
from mam.store import atomic_json


def run(scope_path,prior_directory,output):
    scope_path=Path(scope_path).resolve(strict=True);prior=Path(prior_directory).resolve(strict=True)
    out=Path(output).resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new output directory')
    scope=json.loads(scope_path.read_text());b=json.loads((prior/'evidence_bundle.json').read_text())
    raw=json.loads((prior/'model_output.json').read_text())
    hashes=json.loads((prior/'input_hashes.json').read_text())
    if hashes.get(str(scope_path))!=sha256(scope_path.read_bytes()).hexdigest():
        raise ValueError('Scope differs from prior assessment input')
    status=json.loads((prior/'execution.json').read_text())
    if status['run_id']!=scope['run_id']:raise ValueError('Cross-run prior assessment')
    cached={'run_id':scope['run_id'],'scope_fingerprint':fingerprint(scope),
        'bundle_fingerprint':fingerprint(b),
        'field_results':json.loads((prior/'field_results.json').read_text())}
    result=build_cards(scope,b,raw,cached)
    out.mkdir(parents=True);atomic_json(out/'evidence_cards.json',result)
    # Next-stage input intentionally excludes prior conclusions and strengths.
    shared={e['id']:e for c in result['cards'] for e in c['evidence']}
    compact=[]
    for c in result['cards']:
        compact.append({k:c[k] for k in ('id','target_node_id','control_id','latest_attempted_value',
            'writes','joint_candidate_evidence_ids','evidence_status')} |
            {'evidence_ids':[e['id'] for e in c['evidence']],
             'unbound_evidence_ids':[e['id'] for e in c['unbound_candidates']]})
    packet={'run_id':scope['run_id'],'fields':compact,'text_evidence':list(shared.values()),
        'prior_scores_or_verdicts_supplied':False,
        'note':'Evidence correspondence is proposed; literal binding does not establish applicability.'}
    atomic_json(out/'compact_evidence_input.json',packet)
    atomic_json(out/'reuse_plan.json',{k:result[k] for k in ('summary','reuse_groups','cached_judgments','pending_field_ids','literal_comparisons','limitations')})
    lines=['字段—填写值—文本证据清单（不含原评分及推理理由）',json.dumps(result['summary'],ensure_ascii=False),
        '引用核验只确认原文位置，不证明证据适用于本字段。程序字面匹配不等于任务正确。']
    for c in result['cards']:
        lines+=['',c['id']+' | '+c['target_node_id']+' | '+c['control_id']+' | '+str(c['latest_attempted_value'])]
        for e in c['evidence']:
            lines+=['  '+e['id']+' | '+str(e['source_path'])+' | '+str(e['source_ref'].get('start')),
                    '  '+e['text']]
        for e in c['unbound_candidates']:lines.append('  待核实引用 '+e['id']+'：'+e['error'])
        if not c['evidence']:lines.append('  未定位到可绑定的文本证据')
    (out/'FIELD_EVIDENCE.txt').write_text('\n'.join(lines)+'\n')
    atomic_json(out/'execution.json',{'run_id':scope['run_id'],'new_model_calls':0,
        'new_scores_computed':False,'new_semantic_judgments':False,
        'prior_assessment_directory':str(prior),'summary':result['summary'],
        'compact_input_chars':len(json.dumps(packet,ensure_ascii=False)),
        'new_model_call_scheduled':False})
    print(json.dumps(result['summary'],ensure_ascii=False));return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('scope','prior','output'):p.add_argument(n,type=Path)
    a=p.parse_args();run(a.scope,a.prior,a.output)
