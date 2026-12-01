#!/usr/bin/env python3
"""Recompute saved object analyses; zero LLM calls and zero new observations."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mam.automatic_evidence_transfer import calculate_automatic_transfer
from mam.store import atomic_json


def run(prior_dir, output):
    prior, output = Path(prior_dir).resolve(strict=True), Path(output).resolve()
    if output.exists() and any(output.iterdir()): raise ValueError('Use a new output directory')
    execution_path = prior / 'execution.json'
    execution = json.loads(execution_path.read_text())
    analysis_path, old_path = prior / 'validated_analysis.json', prior / 'support_scores.json'
    bundle_path, graph_path = [Path(p).resolve(strict=True) for p in execution['source_paths'][:2]]
    inputs = [execution_path, analysis_path, old_path, bundle_path, graph_path]
    hashes = {str(p): sha256(p.read_bytes()).hexdigest() for p in inputs}
    analysis, old, bundle, graph = [json.loads(p.read_text()) for p in
                                   (analysis_path, old_path, bundle_path, graph_path)]
    if old['task_id'] != analysis['task_id'] or old['run_id'] != analysis['run_id']:
        raise ValueError('Old comparison results belong to another task/run')
    from mam.object_evidence_scoring import fingerprint
    if execution['graph_fingerprint'] != fingerprint(graph):
        raise ValueError('Saved graph differs from the original analysis graph')
    result = calculate_automatic_transfer(analysis, graph, bundle)
    old_objects = {o['id']: o for o in old['objects']}
    comparison = []
    for obj in result['objects']:
        original = old_objects[obj['id']]
        scores = {}
        for hid, value in obj['scores'].items():
            if value['self_score'] != original['scores'][hid]['self_score']:
                raise ValueError('Self evidence score changed')
            scores[hid] = {'self_unchanged': value['self_score'],
                'old_total': original['scores'][hid]['total'], 'new_total': value['total'],
                'old_transfer': original['scores'][hid]['transfer_score_after_dedup'],
                'new_transfer': value['transfer_score_after_dedup']}
        comparison.append({'id': obj['id'], 'target_node_id': obj['target_node_id'],
            'question': obj['question'], 'scores': scores,
            'old_status': original['status'], 'old_selected': original['selected'],
            'new_status': obj['status'], 'new_selected': obj['selected']})
    for path in inputs:
        if sha256(path.read_bytes()).hexdigest() != hashes[str(path)]:
            raise ValueError('Original input changed')
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(old_path, output / 'old_support_scores.json')
    atomic_json(output / 'new_support_scores.json', result)
    atomic_json(output / 'comparison.json', comparison)
    atomic_json(output / 'transfer_details.json', {
        'eligibility': {o['id']: o['eligibility'] for o in result['objects']},
        'relations': result['relations'], 'transfer_attempts': result['transfer_attempts'],
        'pair_audit': result['pair_audit'], 'graph_validation_errors': result['graph_validation_errors']})
    atomic_json(output / 'execution.json', {'mode': 'offline_automatic_original_1_1_transfer',
        'model_calls': 0, 'new_observations': False, 'grader_or_score_read': False,
        'actor_executed': False, 'verifier_modified': False, 'original_strengths_changed': False,
        'original_self_scores_changed': False, 'source_weights_changed': False,
        'model_peer_lists_used': False, 'coefficient': .5, 'input_hashes': hashes,
        'evidence_count': sum(len(o['evidence']) for o in analysis['objects'].values()),
        'graph_nodes': len(graph['nodes']), 'graph_edges': len(graph['edges']),
        'implementation_sha256': sha256((ROOT / 'mam/automatic_evidence_transfer.py').read_bytes()).hexdigest()})
    return {'objects': len(result['objects']), 'automatic_relations': len(result['relations']),
            'original_evidence_transfers': len(result['transfer_attempts']),
            'output': str(output)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('prior_dir', type=Path);parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.prior_dir,args.output),ensure_ascii=False))
