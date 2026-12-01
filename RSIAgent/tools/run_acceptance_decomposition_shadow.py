#!/usr/bin/env python3
"""Generate atomic acceptance candidates from task + supplied initial/final files."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
from zipfile import BadZipFile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mam.acceptance_decomposition import DECOMPOSE_PROMPT, decompose_acceptance
from mam.acceptance_tree import CHECKPOINT_PROMPT, decompose_acceptance_tree
from mam.acceptance_evidence import read_acceptance_artifact
from mam.acceptance_review import review_acceptance_candidates
from mam.store import atomic_json
from tools.run_requirement_ledger_shadow import ModelJSON


def run(manifest, output, *, model, backend, layout='tree', review_candidates=False,
        review_from=None):
    if layout not in {'tree', 'flat', 'semantic'}:
        raise ValueError('Unknown acceptance layout')
    manifest_path = Path(manifest).resolve(strict=True)
    config = json.loads(manifest_path.read_text())
    allowed = {'task_id', 'run_id', 'task_instruction', 'initial_assets', 'final_artifacts'}
    if set(config) - allowed:
        raise ValueError('Unexpected input fields; only task and supplied initial/final assets are accepted')
    if not isinstance(config.get('task_instruction'), str) or not config['task_instruction'].strip():
        raise ValueError('Missing original instruction')
    if not config.get('initial_assets') or not config.get('final_artifacts'):
        raise ValueError('Both initial and final artifact lists are required')
    assets = {}
    output = Path(output).resolve()
    paths = []
    for key, role in [('initial_assets', 'initial_asset'), ('final_artifacts', 'final_artifact')]:
        for index, row in enumerate(config[key]):
            path = Path(row['path'])
            if not path.is_absolute():
                path = manifest_path.parent / path
            path = path.resolve(strict=True)
            paths.append(path)
            if output == path or output in path.parents:
                raise ValueError('Output must not contain input artifacts')
            if role == 'initial_asset':
                designation = row.get('designated_by', '')
                if not designation or designation not in config['task_instruction']:
                    raise ValueError('Initial asset needs an exact task designation quote')
            try:
                reading = read_acceptance_artifact(path)
            except (ValueError, OSError, KeyError, RuntimeError, BadZipFile, ET.ParseError) as error:
                reading = {'path': str(path), 'sha256': sha256(path.read_bytes()).hexdigest(),
                           'scope': 'read_failed', 'read_complete': False, 'elements': [],
                           'observed_text': '', 'read_issues': [str(error)],
                           'limitations': ['Artifact read failed; no absence conclusions allowed.']}
            assets[role + '_' + str(index)] = {**reading, 'role': role,
                'designated_by': row.get('designated_by', ''),
                'provenance': row.get('provenance', 'user_supplied')}
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'artifact_readings.json', assets)
    (output / 'prompt.txt').write_text(DECOMPOSE_PROMPT if layout == 'flat' else CHECKPOINT_PROMPT)
    delegate = ModelJSON(model, backend, [])
    calls = []

    def recorded(prompt, packet, role):
        number = len(calls) + 1
        atomic_json(output / f'call_{number:02d}_input.json', packet)
        (output / f'call_{number:02d}_prompt.txt').write_text(prompt)
        started = time.monotonic()
        result = delegate(prompt, packet, role)
        atomic_json(output / f'call_{number:02d}_output.json', result)
        calls.append({'seconds': time.monotonic() - started, 'role': role,
                      'input_chars': len(json.dumps(packet, ensure_ascii=False)) + len(prompt)})
        atomic_json(output / 'call_metrics.json', calls)
        return result

    if review_from:
        previous_path = Path(review_from).resolve(strict=True)
        result = json.loads(previous_path.read_text())
        if result.get('task_id') != config['task_id'] or result.get('run_id') != config['run_id']:
            raise ValueError('Saved candidates belong to a different task/run')
        if 'candidate_review' in result:
            raise ValueError('Resume from unreviewed candidates, not a filtered result')
        saved_sources = {s['id']: s for s in result.get('sources', [])}
        task_source = saved_sources.get('task_instruction', {})
        if task_source.get('sha256') != sha256(config['task_instruction'].encode()).hexdigest():
            raise ValueError('Saved task instruction changed')
        for key, reading in assets.items():
            source = saved_sources.get(key, {})
            if (source.get('artifact_sha256') != reading['sha256']
                    or source.get('sha256') != sha256(reading['observed_text'].encode()).hexdigest()):
                raise ValueError('Saved artifact or bounded reading changed: ' + key)
        raw = {'review_from': str(previous_path),
               'review_from_sha256': sha256(previous_path.read_bytes()).hexdigest()}
    else:
        decompose = decompose_acceptance if layout == 'flat' else decompose_acceptance_tree
        options = {'semantic': True} if layout == 'semantic' else {}
        result, raw, _ = decompose(config['task_id'], config['run_id'],
                                    config['task_instruction'], assets, recorded, **options)
    if review_candidates or review_from or layout == 'semantic':
        atomic_json(output / 'candidates_before_review.json', result)
        result, review_raw, _ = review_acceptance_candidates(
            result, config['task_instruction'], assets, recorded)
        raw['candidate_review'] = review_raw
    for path in paths:
        saved = next(x for x in assets.values() if x['path'] == str(path))
        if sha256(path.read_bytes()).hexdigest() != saved['sha256']:
            raise RuntimeError('Input changed during generation')
    atomic_json(output / 'candidate_acceptance_items.json', result)
    atomic_json(output / 'decomposition_replies.json', raw)
    atomic_json(output / 'execution.json', {'mode': 'shadow_candidates_only',
        'model': model, 'backend': backend, 'history_supplied': False,
        'layout': layout, 'model_calls': len(calls),
        'candidate_review_only': bool(review_from),
        'grader_or_score_supplied': False, 'actor_executed': False})
    return {'items': len(result['items']), 'explicit': sum(x['basis_type'] == 'EXPLICIT'
            for x in result['items']), 'inferred': sum(x['basis_type'] == 'INFERRED'
            for x in result['items']), 'checkpoints': len(result.get('root', {}).get('children', [])),
            'candidate_review': {k: v for k, v in result.get('candidate_review', {}).items()
                                 if k.endswith('_count')},
            'layout': layout, 'output': str(output)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', default='gpt-6.1-sol')
    parser.add_argument('--backend', default='codex_relay')
    parser.add_argument('--layout', choices=['tree', 'flat', 'semantic'], default='tree')
    parser.add_argument('--review-candidates', action='store_true',
                        help='Also review flat/tree candidates; semantic mode always reviews')
    parser.add_argument('--review-from', type=Path,
                        help='Review saved candidates once, without rerunning decomposition')
    args = parser.parse_args()
    print(json.dumps(run(args.manifest, args.output, model=args.model,
                         backend=args.backend, layout=args.layout,
                         review_candidates=args.review_candidates,
                         review_from=args.review_from), ensure_ascii=False))
