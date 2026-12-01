#!/usr/bin/env python3
"""Adjudicate a historical decision with autonomously found sources.

By default hypotheses are generated afresh from the prior decision. Source
files are discovered from their queries, same-run traces, and the attested
initial-asset manifest. This does not read a score, alter the VM, or dispatch
the Actor. Reusing frozen hypotheses is an explicit ablation only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mam.decision_premise_probe import (adjudicate_premise_tests,
                                        challenge_decision,
                                        discover_decision_sources,
                                        plan_missing_fact_search)
from mam.offline import instruction_from_run
from mam.store import atomic_json
from tools.run_requirement_ledger_shadow import ModelJSON


class BoundedModelJSON:
    """Retry one malformed transport response; never repair invented content."""

    def __init__(self, model: str, backend: str):
        self.delegate = ModelJSON(model, backend, [])
        self.retries = []

    def __call__(self, prompt: str, data: dict, role: str) -> dict:
        for attempt in range(2):
            try:
                return self.delegate(prompt, data, role)
            except json.JSONDecodeError as error:
                self.retries.append({'role': role, 'attempt': attempt + 1,
                                     'reason': 'invalid_json',
                                     'position': error.pos})
                if attempt:
                    raise
        raise AssertionError('unreachable')


def run(manifest_path: Path, frozen_path: Path, output: Path, *, model: str,
        backend: str, indices: list[int] | None = None,
        neutral_fresh: bool = True) -> dict:
    manifest = json.loads(manifest_path.read_text())
    frozen = json.loads(frozen_path.read_text())
    run_path = Path(manifest['run']).resolve(strict=True)
    if frozen['run_id'] != manifest['run_id'] or run_path.name != manifest['run_id']:
        raise ValueError('Frozen hypotheses and manifest must refer to the same run')
    model_json = BoundedModelJSON(model, backend)
    instruction = instruction_from_run(run_path)
    if neutral_fresh:
        fresh = challenge_decision(frozen['cases'][0], instruction,
                                   run_path, model_json,
                                   neutral_prompt=True)
        tests = fresh['tests']
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / 'fresh_hypotheses.json', fresh)
    else:
        tests = frozen['cases'][0]['premise_challenge']['tests']
    selected = list(range(len(tests))) if indices is None else indices
    if not selected or len(set(selected)) != len(selected) or any(
            type(i) is not int or i < 0 or i >= len(tests) for i in selected):
        raise ValueError('Invalid selected hypothesis indices')
    chosen = [tests[i] for i in selected]
    sources = discover_decision_sources(run_path, manifest, chosen, instruction)
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'discovered_sources.json', {
        'run_id': run_path.name, 'selected_test_indices': selected,
        'sources': sources, 'score_or_grader_supplied': False})
    result = adjudicate_premise_tests(chosen, sources, model_json,
                                      neutral_prompt=neutral_fresh)
    followups = []
    for row in result['results']:
        if row['blocker_status'] != 'UNRESOLVED':
            continue
        local_index = row['test_index']
        plan = plan_missing_fact_search(chosen[local_index], row, model_json)
        record = {'test_index': selected[local_index], 'plan': plan,
                  'first_result': dict(row)}
        if plan['status'] == 'PLANNED':
            focused = {**chosen[local_index],
                       'search_queries': plan['search_queries']}
            followup_sources = discover_decision_sources(
                run_path, manifest, [focused], instruction)
            atomic_json(output / f'followup_sources_{selected[local_index]}.json',
                        {'run_id': run_path.name, 'sources': followup_sources,
                         'score_or_grader_supplied': False})
            second = adjudicate_premise_tests([chosen[local_index]],
                                               followup_sources, model_json,
                                               neutral_prompt=neutral_fresh)
            if second['results']:
                updated = second['results'][0]
                updated['test_index'] = local_index
                row.update(updated)
                record['second_result'] = updated
            record['followup_source_count'] = len(followup_sources)
        followups.append(record)
    result['followups'] = followups
    result['transport_retries'] = model_json.retries
    result['neutral_fresh'] = neutral_fresh
    for row in result['results']:
        row['frozen_test_index'] = selected[row['test_index']]
    atomic_json(output / 'adjudication.json', result)
    return {'run_id': run_path.name, 'selected_tests': selected,
            'source_count': len(sources),
            'blocker_states': [(row['frozen_test_index'], row['blocker_status'])
                               for row in result['results']],
            'missing_test_indices': result['missing_test_indices'],
            'actor_dispatched': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest', type=Path)
    parser.add_argument('frozen', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--test-index', action='append', type=int)
    parser.add_argument('--reuse-frozen', action='store_true',
                        help='Ablation only: reuse archived hypotheses instead of regenerating them')
    parser.add_argument('--model', default='gpt-6.1-sol')
    parser.add_argument('--backend', default='codex_relay')
    args = parser.parse_args()
    print(json.dumps(run(args.manifest, args.frozen, args.output,
                         model=args.model, backend=args.backend,
                         indices=args.test_index,
                         neutral_fresh=not args.reuse_frozen), ensure_ascii=False))
