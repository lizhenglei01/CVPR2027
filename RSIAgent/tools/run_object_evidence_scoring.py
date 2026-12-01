#!/usr/bin/env python3
"""One semantic assessment call, then source-checked one-hop object scoring."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mam.object_evidence_scoring import (OBJECT_PROMPT, calculate_object_support,
    fingerprint, source_catalog, validate_object_analysis)
from mam.store import atomic_json
from tools.run_requirement_ledger_shadow import ModelJSON


def run(source_bundle, graph_path, requests_path, output, *, replay=None,
        model='gpt-6.1-sol', backend='codex_relay', coefficient=.5):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()): raise ValueError('Use a new output directory')
    paths = [Path(p).resolve(strict=True) for p in (source_bundle, graph_path, requests_path)]
    if any(output == p or output in p.parents for p in paths): raise ValueError('Output contains inputs')
    bundle, graph, requests = [json.loads(p.read_text()) for p in paths]
    if set(requests) != {'task_id', 'run_id', 'objects'}:
        raise ValueError('Requests may only specify judgment targets, not scores or answers')
    if requests['task_id'] != bundle['task_id'] or requests['run_id'] != bundle['run_id']:
        raise ValueError('Wrong task/run requests')
    before = fingerprint(graph)
    catalog = source_catalog(bundle)
    packet = {'task_id': bundle['task_id'], 'run_id': bundle['run_id'],
        'task_instruction': bundle['sources']['task_instruction']['observed_text'],
        'requested_objects': requests['objects'],
        'sources': [{k: v for k, v in s.items() if k != 'elements'} |
                    {'origin': catalog[identity]['origin']}
                    for identity, s in bundle['sources'].items()],
        'graph': {'nodes': [{k: n[k] for k in ('id', 'type', 'label', 'basis', 'reference_anchor') if k in n}
                            for n in graph['nodes']],
                  'edges': [{k: e[k] for k in ('id', 'from', 'to', 'relation', 'basis') if k in e}
                            for e in graph['edges']]}}
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'model_input.json', packet)
    (output / 'prompt.txt').write_text(OBJECT_PROMPT)
    started = time.monotonic()
    raw = json.loads(Path(replay).read_text()) if replay else ModelJSON(model, backend, [])(
        OBJECT_PROMPT, packet, 'mam_object_evidence_analysis')
    atomic_json(output / 'model_output.json', raw)
    atomic_json(output / 'call_metrics.json', {'model_calls': 0 if replay else 1,
        'seconds': time.monotonic() - started, 'input_chars': len(json.dumps(packet, ensure_ascii=False)) + len(OBJECT_PROMPT)})
    requested_ids = [r['target_node_id'] for r in requests['objects']]
    analysis = validate_object_analysis(bundle, graph, raw, requested_ids)
    result = calculate_object_support(analysis, coefficient)
    if fingerprint(graph) != before or fingerprint(json.loads(paths[1].read_text())) != before:
        raise ValueError('Input graph changed')
    atomic_json(output / 'validated_analysis.json', analysis)
    atomic_json(output / 'support_scores.json', result)
    atomic_json(output / 'execution.json', {'task_id': bundle['task_id'], 'run_id': bundle['run_id'],
        'graph_fingerprint': before, 'source_bundle_fingerprint': fingerprint(bundle),
        'source_paths': [str(p) for p in paths], 'model_calls': 0 if replay else 1,
        'actor_executed': False, 'grader_or_score_supplied': False, 'normal_path_modified': False,
        'replay_from': str(Path(replay).resolve()) if replay else None,
        'coefficient': coefficient, 'objects': len(result['objects']),
        'validation_errors': len(result['validation_errors'])})
    return {'objects': len(result['objects']), 'validation_errors': len(result['validation_errors']),
        'output': str(output)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('source_bundle', 'graph', 'requests', 'output'): parser.add_argument(name, type=Path)
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--model', default='gpt-6.1-sol')
    parser.add_argument('--backend', default='codex_relay')
    parser.add_argument('--coefficient', type=float, default=.5)
    a = parser.parse_args()
    print(json.dumps(run(a.source_bundle,a.graph,a.requests,a.output,replay=a.replay,
                         model=a.model,backend=a.backend,coefficient=a.coefficient),ensure_ascii=False))
