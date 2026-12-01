#!/usr/bin/env python3
"""Build an offline graph from explicitly supplied task sources; no live VM."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mam.acceptance_evidence import read_acceptance_artifact
from mam.contextual_evidence_graph import (GRAPH_PROMPT, build_contextual_graph,
    make_source_bundle, validate_contextual_graph)
from mam.store import atomic_json
from tools.run_requirement_ledger_shadow import ModelJSON


def run(manifest, output, *, model='gpt-6.1-sol', backend='codex_relay', replay=None):
    manifest_path = Path(manifest).resolve(strict=True)
    config = json.loads(manifest_path.read_text())
    permitted = {'task_id', 'run_id', 'task_instruction', 'initial_assets', 'final_artifacts', 'history_sources'}
    if set(config) - permitted:
        raise ValueError('Unexpected fields; scores/diagnoses cannot enter the graph input')
    instruction = config['task_instruction']
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError('Missing task instruction')
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a new output directory; previous graph runs are immutable')
    inputs = []
    for field, role in [('initial_assets', 'initial_asset'), ('final_artifacts', 'final_artifact'),
                        ('history_sources', None)]:
        for number, row in enumerate(config.get(field, [])):
            path = Path(row['path'])
            if not path.is_absolute():
                path = manifest_path.parent / path
            path = path.resolve(strict=True)
            if output == path or output in path.parents:
                raise ValueError('Graph output may not contain input sources')
            actual_role = role or row.get('role')
            if role == 'initial_asset' and (not row.get('designated_by')
                    or row['designated_by'] not in instruction):
                raise ValueError('Initial source lacks an exact task designation')
            if field == 'history_sources':
                if row.get('run_id') != config['run_id'] or config['run_id'] not in path.parts:
                    raise ValueError('History must identify and belong to the selected run')
                if actual_role not in {'actor_statement', 'verifier_statement', 'tool_observation', 'task_protocol'}:
                    raise ValueError('History requires an explicit producer/source role')
            reading = read_acceptance_artifact(path)
            inputs.append((actual_role + '_' + str(number), reading | {
                'role': actual_role, 'run_id': config['run_id'],
                'designated_by': row.get('designated_by', ''),
                'state_version': row.get('state_version'),
                'provenance': row.get('provenance', 'caller_supplied_source')}))
    if len({key for key, _ in inputs}) != len(inputs):
        raise ValueError('Source IDs collide')
    assets = dict(inputs)
    bundle = make_source_bundle(config['task_id'], config['run_id'], instruction, assets)
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'source_bundle.json', bundle)
    (output / 'prompt.txt').write_text(GRAPH_PROMPT)
    calls = []
    delegate = ModelJSON(model, backend, []) if not replay else None

    def recorded(prompt, packet, role):
        number = len(calls) + 1
        atomic_json(output / f'call_{number:02d}_input.json', packet)
        (output / f'call_{number:02d}_prompt.txt').write_text(prompt)
        started = time.monotonic()
        reply = delegate(prompt, packet, role)
        atomic_json(output / f'call_{number:02d}_output.json', reply)
        calls.append({'role': role, 'seconds': time.monotonic() - started,
                      'input_chars': len(prompt) + len(json.dumps(packet, ensure_ascii=False))})
        atomic_json(output / 'call_metrics.json', calls)
        return reply

    if replay:
        graph = validate_contextual_graph(bundle, json.loads(Path(replay).read_text()))
    else:
        graph, _, _ = build_contextual_graph(bundle, recorded)
    for _, asset in inputs:
        if sha256(Path(asset['path']).read_bytes()).hexdigest() != asset['sha256']:
            raise ValueError('Input changed during graph construction')
    atomic_json(output / 'evidence_graph.json', graph)
    summary = {'nodes': len(graph['nodes']), 'edges': len(graph['edges']),
        'sources': len(graph['sources']), 'questions': len(graph['open_questions']),
        'literal_observations_verified': sum('verified_observation' in n for n in graph['nodes']),
        'operation_errors': len(graph['operation_errors']), 'model_calls': len(calls),
        'output': str(output)}
    atomic_json(output / 'execution.json', {'mode': 'offline_graph_shadow', **summary,
        'actor_executed': False, 'vm_started': False, 'grader_or_feedback_supplied': False,
        'normal_mam_path_modified': False,
        'replay_from': str(Path(replay).resolve()) if replay else None,
        'implementation_sha256': sha256((ROOT / 'mam/contextual_evidence_graph.py').read_bytes()).hexdigest()})
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', default='gpt-6.1-sol')
    parser.add_argument('--backend', default='codex_relay')
    parser.add_argument('--replay', type=Path, help='Validate saved graph JSON without a model call')
    args = parser.parse_args()
    print(json.dumps(run(args.manifest, args.output, model=args.model,
                         backend=args.backend, replay=args.replay), ensure_ascii=False))
