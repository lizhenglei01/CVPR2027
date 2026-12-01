#!/usr/bin/env python3
"""Fresh premise generation followed by a model-written sandboxed evidence probe."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mam.atomic_premise_probe import investigate_atomic_judgment_basis
from mam.designed_probe import run_designed_probe
from mam.store import atomic_json
from tools.run_requirement_ledger_shadow import ModelJSON


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest', type=Path)
    parser.add_argument('verifier_record', type=Path)
    parser.add_argument('claim')
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', default='gpt-6.1-sol')
    parser.add_argument('--backend', default='codex_relay')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    model = ModelJSON(args.model, args.backend, [])
    args.output.mkdir(parents=True, exist_ok=True)
    atomic = investigate_atomic_judgment_basis(
        args.claim, args.verifier_record, Path(manifest['run']),
        model, assess_history=False)
    atomic_json(args.output / 'atomic_hypotheses.json', atomic)
    result = run_designed_probe(
        atomic_result=atomic, manifest=manifest,
        verifier_record=args.verifier_record, output=args.output,
        design_model=model, judge_model=model)
    print(json.dumps({'result': str((args.output / 'result.json').resolve()),
                      'judgments': [(x['hypothesis_id'], x['status'])
                                    for x in result['judgments']],
                      'source_count': result['source_count'],
                      'full_source_pass': result['full_source_pass'],
                      'actor_dispatched': False, 'hidden_grading_used': False},
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
