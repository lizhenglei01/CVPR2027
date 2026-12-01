#!/usr/bin/env python3
"""Two separate offline calls with a program-validated scope gate between them."""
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
from mam.action_scoped_discovery import (SCOPE_PROMPT, QUESTION_PROMPT, scope_packet,
    validate_action_scope, question_packet, validate_scoped_questions)
from mam.store import atomic_json
from tools.run_requirement_ledger_shadow import ModelJSON


def run(bundle_path, output, max_targets=16, max_checks=32,
        replay_scope=None, replay_questions=None, scope_only=False):
    source, output = Path(bundle_path).resolve(strict=True), Path(output).resolve()
    if output.exists() and any(output.iterdir()): raise ValueError('Use a new output directory')
    if output == source or output in source.parents: raise ValueError('Output contains input')
    frozen = [source] + [ROOT / p for p in ('mam/judgment_discovery.py',
        'mam/object_evidence_scoring.py', 'mam/automatic_evidence_transfer.py')]
    hashes = {str(p): sha256(p.read_bytes()).hexdigest() for p in frozen}
    bundle = json.loads(source.read_text())
    packet = scope_packet(bundle, max_targets, max_checks)
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'input_hashes.json', hashes)
    snapshot = output / 'code_snapshot'; snapshot.mkdir()
    for rel in ('mam/action_scoped_discovery.py', 'tools/run_action_scoped_discovery.py',
                'tests/test_action_scoped_discovery.py'):
        shutil.copyfile(ROOT / rel, snapshot / Path(rel).name)
    model_calls = 0

    def call(stage, prompt, data, replay):
        nonlocal model_calls
        atomic_json(output / f'{stage}_model_input.json', data)
        (output / f'{stage}_prompt.txt').write_text(prompt)
        start = time.monotonic()
        raw = json.loads(Path(replay).read_text()) if replay else ModelJSON('gpt-6.1-sol', 'codex_relay', [])(
            prompt, data, 'action_scoped_' + stage)
        model_calls += 0 if replay else 1
        atomic_json(output / f'{stage}_model_output.json', raw)
        atomic_json(output / f'{stage}_call_metrics.json', {'model_calls': 0 if replay else 1,
            'seconds': time.monotonic() - start,
            'input_chars': len(prompt) + len(json.dumps(data, ensure_ascii=False))})
        return raw

    print('Stage 1: discover deliverables, action roles and minimum checks. No prior target list.', flush=True)
    raw_scope = call('scope', SCOPE_PROMPT, packet, replay_scope)
    scope = validate_action_scope(bundle, raw_scope, max_targets, max_checks)
    atomic_json(output / 'scope.json', scope)
    execution = {'task_id': bundle['task_id'], 'run_id': bundle['run_id'],
        'stage': 'SCOPE_VALIDATED', 'model_calls': model_calls,
        'predefined_targets_or_hypotheses_supplied': False, 'prior_diagnoses_or_scores_supplied': False,
        'grader_read': False, 'actor_executed': False, 'new_observations': False,
        'normal_path_modified': False, 'source_hashes': hashes,
        'scope_errors': len(scope['validation_errors']), 'targets': len(scope['targets']),
        'operations': len(scope['operations']), 'checks': len(scope['checks'])}
    atomic_json(output / 'execution.json', execution)
    print(json.dumps({'stage': 'scope_validated', 'targets': len(scope['targets']),
        'operations': len(scope['operations']), 'checks': len(scope['checks']),
        'errors': len(scope['validation_errors'])}, ensure_ascii=False), flush=True)
    result = None
    if not scope_only:
        if not scope['checks']: raise ValueError('No validated check scope; question stage not started')
        print('Stage 2: generate questions only inside validated action/check boundaries.', flush=True)
        raw_questions = call('questions', QUESTION_PROMPT, question_packet(bundle, scope), replay_questions)
        result = validate_scoped_questions(bundle, scope, raw_questions)
        atomic_json(output / 'judgments.json', result)
        execution.update(stage='QUESTIONS_VALIDATED', model_calls=model_calls,
            judgments=len(result['judgments']), question_errors=len(result['validation_errors']),
            unexpanded_checks=len(result['checks_without_questions']))
    for path, digest in hashes.items():
        if sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError('Frozen sources/baseline implementations changed')
    execution.update(coverage_state='UNKNOWN', semantic_scope_independently_verified=False,
                     downstream_proof_or_transfer_executed=False)
    atomic_json(output / 'execution.json', execution)
    print(json.dumps(execution, ensure_ascii=False), flush=True)
    return scope, result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('bundle', type=Path); parser.add_argument('output', type=Path)
    parser.add_argument('--max-targets', type=int, default=16)
    parser.add_argument('--max-checks', type=int, default=32)
    parser.add_argument('--replay-scope', type=Path); parser.add_argument('--replay-questions', type=Path)
    parser.add_argument('--scope-only', action='store_true')
    a = parser.parse_args()
    run(a.bundle, a.output, a.max_targets, a.max_checks,
        a.replay_scope, a.replay_questions, a.scope_only)
