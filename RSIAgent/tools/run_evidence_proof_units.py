#!/usr/bin/env python3
"""Isolated proof-dependency experiment over existing, same-run observations."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mam.evidence_proof_units import (PROOF_PROMPT, evidence_catalog,
    validate_proof_graph, analyze_proof_units, preview_proof_transfers)
from mam.object_evidence_scoring import fingerprint, source_catalog
from mam.store import atomic_json
from tools.run_requirement_ledger_shadow import ModelJSON


def run(bundle_path, graph_path, analysis_path, output, replay=None):
    paths = [Path(p).resolve(strict=True) for p in (bundle_path, graph_path, analysis_path)]
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()): raise ValueError('Use an empty output directory')
    if any(output == p or output in p.parents for p in paths): raise ValueError('Output contains inputs')
    hashes = {str(p): sha256(p.read_bytes()).hexdigest() for p in paths}
    for rel in ('mam/object_evidence_scoring.py', 'mam/automatic_evidence_transfer.py'):
        p = ROOT / rel; hashes[str(p)] = sha256(p.read_bytes()).hexdigest()
    bundle, graph, analysis = [json.loads(p.read_text()) for p in paths]
    if graph['source_bundle_sha256'] != fingerprint(bundle): raise ValueError('Graph/source mismatch')
    if (bundle['run_id'], bundle['task_id']) != (analysis['run_id'], analysis['task_id']):
        raise ValueError('Cross-run/task analysis')
    catalog = evidence_catalog(analysis)
    origins = source_catalog(bundle)
    packet = {'task_id': bundle['task_id'], 'run_id': bundle['run_id'],
        'task_instruction': bundle['sources']['task_instruction']['observed_text'],
        'objects': [{'id': oid, 'question': obj['question'], 'hypotheses': obj['hypotheses']}
                    for oid, obj in analysis['objects'].items()],
        'evidence_catalog': [{'key': key, 'source_ref': e['source_ref']}
                             for key, e in catalog.items()],
        'sources': [{'id': sid, 'kind': s['kind'], 'origin': origins[sid]['origin'],
                     'observed_text': s['observed_text']} for sid, s in bundle['sources'].items()]}
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'model_input.json', packet)
    (output / 'prompt.txt').write_text(PROOF_PROMPT)
    atomic_json(output / 'input_hashes.json', hashes)
    snapshot = output / 'code_snapshot'; snapshot.mkdir()
    for rel in ('mam/evidence_proof_units.py', 'tools/run_evidence_proof_units.py',
                'tests/test_evidence_proof_units.py'):
        shutil.copyfile(ROOT / rel, snapshot / Path(rel).name)
    started = time.monotonic()
    print('Recovering proof dependencies from frozen evidence; no prior scores supplied.', flush=True)
    raw = json.loads(Path(replay).read_text()) if replay else ModelJSON('gpt-6.1-sol', 'codex_relay', [])(
        PROOF_PROMPT, packet, 'evidence_proof_dependencies')
    atomic_json(output / 'model_output.json', raw)
    atomic_json(output / 'call_metrics.json', {'model_calls': 0 if replay else 1,
        'seconds': time.monotonic() - started,
        'input_chars': len(PROOF_PROMPT) + len(json.dumps(packet, ensure_ascii=False))})
    validated = validate_proof_graph(bundle, analysis, raw)
    audit = analyze_proof_units(validated)
    transfer = preview_proof_transfers(audit, analysis, graph, bundle)
    atomic_json(output / 'proof_graph.json', validated)
    atomic_json(output / 'proof_unit_audit.json', audit)
    atomic_json(output / 'transfer_preview.json', transfer)
    for path, digest in hashes.items():
        if sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError('Frozen input or original scoring/transfer implementation changed')
    atomic_json(output / 'execution.json', {'mode': 'independent_offline_proof_dependency_audit',
        'task_id': bundle['task_id'], 'run_id': bundle['run_id'],
        'model_calls': 0 if replay else 1, 'prior_strengths_or_totals_supplied_to_model': False,
        'frozen_evidence_count': len(catalog), 'proposed_facts': len(validated['facts']),
        'complete_units': len(audit['units']), 'duplicate_units': len(audit['duplicates']),
        'actor_executed': False, 'grader_read': False, 'new_observations': False,
        'original_scoring_modified': False, 'original_transfer_modified': False,
        'incremental_rewards_applied': False, 'input_hashes': hashes,
        'semantic_completeness_independently_verified': False})
    print(json.dumps({'output': str(output), 'complete_units': len(audit['units']),
                      'duplicates': len(audit['duplicates']), 'transfers': len(transfer['transfers'])},
                     ensure_ascii=False), flush=True)
    return audit, transfer


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('bundle', 'graph', 'analysis', 'output'): parser.add_argument(name, type=Path)
    parser.add_argument('--replay', type=Path)
    a = parser.parse_args()
    run(a.bundle, a.graph, a.analysis, a.output, a.replay)
