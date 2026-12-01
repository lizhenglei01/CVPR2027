#!/usr/bin/env python3
"""Discover targets/hypotheses from a source bundle without prior diagnoses."""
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
from mam.judgment_discovery import DISCOVERY_PROMPT, discovery_packet, validate_discovery
from mam.store import atomic_json
from tools.run_requirement_ledger_shadow import ModelJSON


def run(bundle_path, output, max_judgments=24, replay=None):
    source, output = Path(bundle_path).resolve(strict=True), Path(output).resolve()
    if output.exists() and any(output.iterdir()): raise ValueError('Use a new output directory')
    if output == source or output in source.parents: raise ValueError('Output contains input')
    digest = sha256(source.read_bytes()).hexdigest()
    bundle = json.loads(source.read_text())
    packet = discovery_packet(bundle, max_judgments)
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'model_input.json', packet)
    (output / 'prompt.txt').write_text(DISCOVERY_PROMPT)
    snapshot = output / 'code_snapshot'; snapshot.mkdir()
    for rel in ('mam/judgment_discovery.py', 'tools/run_judgment_discovery.py',
                'tests/test_judgment_discovery.py'):
        shutil.copyfile(ROOT / rel, snapshot / Path(rel).name)
    started = time.monotonic()
    print('Discovering targets/questions/hypotheses: no prior object or alternative lists supplied.', flush=True)
    raw = json.loads(Path(replay).read_text()) if replay else ModelJSON('gpt-6.1-sol', 'codex_relay', [])(
        DISCOVERY_PROMPT, packet, 'judgment_discovery')
    atomic_json(output / 'model_output.json', raw)
    atomic_json(output / 'call_metrics.json', {'model_calls': 0 if replay else 1,
        'seconds': time.monotonic() - started,
        'input_chars': len(DISCOVERY_PROMPT) + len(json.dumps(packet, ensure_ascii=False))})
    result = validate_discovery(bundle, raw, max_judgments)
    atomic_json(output / 'discovery.json', result)
    if sha256(source.read_bytes()).hexdigest() != digest: raise ValueError('Source snapshot changed')
    atomic_json(output / 'execution.json', {'task_id': bundle['task_id'], 'run_id': bundle['run_id'],
        'model_calls': 0 if replay else 1, 'source_path': str(source), 'source_sha256': digest,
        'predefined_targets_supplied': False, 'predefined_hypotheses_supplied': False,
        'previous_graph_or_scores_supplied': False, 'grader_read': False,
        'new_observations': False, 'actor_executed': False, 'normal_path_modified': False,
        'targets': len(result['targets']), 'judgments': len(result['judgments']),
        'validation_errors': len(result['validation_errors']),
        'coverage_state': 'UNKNOWN', 'downstream_proof_pipeline_executed': False})
    print(json.dumps({'output': str(output), 'targets': len(result['targets']),
        'judgments': len(result['judgments']), 'validation_errors': len(result['validation_errors'])},
        ensure_ascii=False), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('bundle', type=Path); parser.add_argument('output', type=Path)
    parser.add_argument('--max-judgments', type=int, default=24)
    parser.add_argument('--replay', type=Path)
    args = parser.parse_args()
    run(args.bundle, args.output, args.max_judgments, args.replay)
