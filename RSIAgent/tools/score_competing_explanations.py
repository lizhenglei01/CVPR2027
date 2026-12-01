#!/usr/bin/env python3
"""Score context paths on a frozen graph; read no artifacts or hidden grader."""
from __future__ import annotations

import argparse
from hashlib import sha256
import heapq
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mam.explanation_graph_scoring import (DEFAULT_POLICY, _edge_kind,
                                          compare_explanation_graphs, fingerprint)
from mam.store import atomic_json


def strongest_context_path(graph, start, target):
    """Maximum product path for a context query, not property inheritance."""
    edges = {e['id']: e for e in graph['edges']}
    adjacency = {}
    for e in graph['edges']:
        if e['relation'] not in {'PART_OF', 'ASSOCIATED_WITH', 'TEMPORALLY_ASSOCIATED', 'OBSERVED_IN'}:
            continue
        if e.get('proposed_state') == 'REFUTED':
            continue
        kind, _ = _edge_kind(e, edges)
        weight = DEFAULT_POLICY['reliability'][kind] * DEFAULT_POLICY['transfer'][e['relation']]
        adjacency.setdefault(e['from'], []).append((e['to'], e['id'], 'forward', weight))
        if e['relation'] != 'OBSERVED_IN':
            adjacency.setdefault(e['to'], []).append((e['from'], e['id'], 'reverse', weight))
    pending, best, count = [(-1.0, 0, start, [])], {start: 1.0}, 0
    while pending:
        negative, _, current, steps = heapq.heappop(pending)
        score = -negative
        if score < best[current]: continue
        if current == target: return steps
        for other, identity, direction, weight in adjacency.get(current, []):
            proposal = score * weight
            if proposal > best.get(other, -1):
                best[other] = proposal; count += 1
                heapq.heappush(pending, (-proposal, count, other,
                    steps + [{'edge_id': identity, 'direction': direction}]))
    return None


def proposals_from_saved_interpretations(graph, saved, rule_id):
    """Use only model-proposed scopes/subjects, ignoring prior check outcomes."""
    candidates, subjects = [], set()
    for interpretation in saved['interpretations']:
        paths = []
        for check in interpretation['checks']:
            if rule_id not in check['rule_ids']: continue
            subject, scope = check['subject_id'], check['scope_node_id']
            subjects.add(subject)
            steps = strongest_context_path(graph, scope, subject)
            if steps is not None:
                paths.append({'id': check['id'], 'seed_node_id': scope,
                              'target_node_id': subject, 'steps': steps})
        candidates.append({'id': interpretation['id'], 'label': interpretation['label'],
                           'rule_ids': [rule_id], 'paths': paths})
    return {'dimension': 'NORMATIVE_CLASSIFICATION', 'predicate': 'required_classification',
            'subject_ids': sorted(subjects)}, candidates


def run(graph_path, interpretations_path, output, rule_id):
    graph_path, interpretations_path, output = map(lambda p: Path(p).resolve(),
                                                  (graph_path, interpretations_path, output))
    if output.exists(): raise ValueError('Output directory already exists')
    graph_bytes, candidate_bytes = graph_path.read_bytes(), interpretations_path.read_bytes()
    graph, saved = json.loads(graph_bytes), json.loads(candidate_bytes)
    if saved['shared_graph_fingerprint'] != fingerprint(graph):
        raise ValueError('Interpretations refer to a different shared graph')
    target, candidates = proposals_from_saved_interpretations(graph, saved, rule_id)
    result = compare_explanation_graphs(graph, target, candidates)
    output.mkdir(parents=True)
    atomic_json(output / 'candidate_paths.json', {'target_claim': target, 'candidate_explanations': candidates})
    atomic_json(output / 'support_scores.json', result)
    atomic_json(output / 'execution.json', {
        'graph_path': str(graph_path), 'graph_file_sha256': sha256(graph_bytes).hexdigest(),
        'interpretation_path': str(interpretations_path), 'interpretation_file_sha256': sha256(candidate_bytes).hexdigest(),
        'fixed_graph': True, 'model_calls': 0, 'new_evidence': False, 'grader_or_score_read': False,
        'old_check_outcomes_used': False, 'weights': DEFAULT_POLICY,
        'node_count': len(graph['nodes']), 'edge_count': len(graph['edges'])})
    return {'status': result['status'], 'selected': result['selected'],
            'scores': [{k: h[k] for k in ('id', 'context_support', 'conclusion_support')}
                       for h in result['explanations']], 'output': str(output)}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('graph', type=Path); p.add_argument('interpretations', type=Path)
    p.add_argument('output', type=Path); p.add_argument('--rule-id', required=True)
    a = p.parse_args()
    print(json.dumps(run(a.graph, a.interpretations, a.output, a.rule_id), ensure_ascii=False))
