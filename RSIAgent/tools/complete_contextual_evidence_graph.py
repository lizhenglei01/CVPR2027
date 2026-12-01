#!/usr/bin/env python3
"""Add to a frozen graph and evaluate competing interpretations offline."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mam.relational_evidence_reasoning import (complete_and_check,
                                              complete_relational_graph, fingerprint)
from mam.store import atomic_json
from tools.run_requirement_ledger_shadow import ModelJSON


def run(bundle_path, graph_path, output, *, model='gpt-6.1-sol', backend='codex_relay', replay=None):
    bundle_path, graph_path, output = map(lambda p: Path(p).resolve(), (bundle_path, graph_path, output))
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a new output directory')
    if any(output == p or output in p.parents for p in (bundle_path, graph_path)):
        raise ValueError('Output may not contain inputs')
    bundle = json.loads(bundle_path.read_text())
    base = json.loads(graph_path.read_text())
    for source in bundle['sources'].values():
        if source['path'] and sha256(Path(source['path']).read_bytes()).hexdigest() != source['artifact_sha256']:
            raise ValueError('Source artifact changed: ' + source['source_id'])
    output.mkdir(parents=True, exist_ok=True)
    delegate = ModelJSON(model, backend, []) if replay is None else None
    calls = []

    def recorded(prompt, packet, role):
        atomic_json(output / 'call_01_input.json', packet)
        (output / 'call_01_prompt.txt').write_text(prompt)
        start = time.monotonic()
        raw = delegate(prompt, packet, role)
        atomic_json(output / 'call_01_output.json', raw)
        calls.append({'role': role, 'seconds': time.monotonic() - start,
                      'input_chars': len(prompt) + len(json.dumps(packet, ensure_ascii=False))})
        atomic_json(output / 'call_metrics.json', calls)
        return raw

    if replay is None:
        graph, report, _ = complete_relational_graph(bundle, base, recorded)
    else:
        graph, report = complete_and_check(bundle, base, json.loads(Path(replay).read_text()))
    if fingerprint(json.loads(graph_path.read_text())) != fingerprint(base):
        raise ValueError('Original graph changed during completion')
    for source in bundle['sources'].values():
        if source['path'] and sha256(Path(source['path']).read_bytes()).hexdigest() != source['artifact_sha256']:
            raise ValueError('Source changed during completion')
    atomic_json(output / 'evidence_graph.json', graph)
    atomic_json(output / 'interpretation_checks.json', report)
    summary = {'base_nodes': len(base['nodes']), 'completed_nodes': len(graph['nodes']),
        'base_edges': len(base['edges']), 'completed_edges': len(graph['edges']),
        'interpretations': len(report['interpretations']), 'conclusion': report['conclusion'],
        'model_calls': len(calls), 'output': str(output)}
    atomic_json(output / 'execution.json', {**summary,
        'source_bundle_path': str(bundle_path), 'source_bundle_sha256': sha256(bundle_path.read_bytes()).hexdigest(),
        'base_graph_path': str(graph_path), 'base_graph_sha256': sha256(graph_path.read_bytes()).hexdigest(),
        'actor_executed': False, 'grader_supplied': False, 'vm_started': False,
        'replay_from': str(Path(replay).resolve()) if replay else None})
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source_bundle', type=Path)
    parser.add_argument('base_graph', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', default='gpt-6.1-sol')
    parser.add_argument('--backend', default='codex_relay')
    parser.add_argument('--replay', type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.source_bundle, args.base_graph, args.output,
                         model=args.model, backend=args.backend, replay=args.replay), ensure_ascii=False))
