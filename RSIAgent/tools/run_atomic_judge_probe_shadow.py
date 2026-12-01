#!/usr/bin/env python3
"""Resume atomic premise hypotheses with model-directed, read-only probes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mam.atomic_probe_bridge import investigate_atomic_hypotheses
from mam.atomic_premise_probe import investigate_atomic_judgment_basis
from mam.store import atomic_json
from tools.run_judge_probe_shadow import JSONRole
from tools.run_requirement_ledger_shadow import ModelJSON


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest', type=Path)
    parser.add_argument('verifier_record', type=Path)
    parser.add_argument('output', type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--claim', help='Generate atomic hypotheses from this judgment')
    source.add_argument('--atomic-result', type=Path,
                        help='Debug-only continuation; does not test hypothesis generation')
    parser.add_argument('--judge-model', default='gpt-6.1-sol')
    parser.add_argument('--probe-model', default='gpt-6.1-sol')
    parser.add_argument('--backend', default='codex_relay')
    parser.add_argument('--max-probes-per-hypothesis', type=int, default=3)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    if args.claim is not None:
        atomic_result = investigate_atomic_judgment_basis(
            args.claim, args.verifier_record, Path(manifest['run']),
            ModelJSON(args.judge_model, args.backend, []), assess_history=False)
        atomic_json(args.output / 'atomic_hypotheses.json', atomic_result)
    else:
        atomic_result = json.loads(args.atomic_result.read_text())
    result = investigate_atomic_hypotheses(
        atomic_result=atomic_result, manifest=manifest,
        verifier_record=args.verifier_record, output=args.output,
        judge_model=JSONRole(args.judge_model, args.backend),
        probe_model=JSONRole(args.probe_model, args.backend),
        max_probes_per_hypothesis=args.max_probes_per_hypothesis)
    print(json.dumps({'run_id': result['run_id'],
                      'fresh_hypotheses_generated': args.claim is not None,
                      'active_statuses': [(row['premise_id'], row['active_status'])
                                          for row in result['results']],
                      'result': str((args.output / 'result.json').resolve()),
                      'actor_dispatched': False, 'hidden_grading_used': False},
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
