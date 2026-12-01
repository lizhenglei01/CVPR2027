#!/usr/bin/env python3
"""Run one archived claim through the read-only EG-PST investigation.

The runner reads the selected run, its witnessed public assets, and the
Verifier record. It never invokes the Actor or an evaluator.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mam.eg_pst import investigate_claim
from mam.store import atomic_json
from tools.run_requirement_ledger_shadow import ModelJSON


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest', type=Path)
    parser.add_argument('verifier_record', type=Path)
    parser.add_argument('claim')
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', required=True)
    parser.add_argument('--backend', default='codex_relay')
    parser.add_argument('--max-probes', type=int, default=5)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    run = Path(manifest['run']).resolve(strict=True)
    record = args.verifier_record.resolve(strict=True)
    if run.name != manifest.get('run_id') or not record.is_relative_to(run):
        raise ValueError('Verifier record and manifest must belong to one run')
    if args.max_probes < 0 or args.max_probes > 12:
        raise ValueError('Probe budget must be between 0 and 12')
    args.output.mkdir(parents=True, exist_ok=True)
    result = investigate_claim(
        args.claim, record, run, ModelJSON(args.model, args.backend, []),
        run_manifest=manifest, evidence_output=args.output / 'observations',
        max_probes=args.max_probes)
    atomic_json(args.output / 'result.json', result)
    print(json.dumps({'status': result['status'],
                      'proof_obligations': result.get('proof_obligations'),
                      'probe_count': len(result.get('verification', {}).get('records', [])),
                      'result': str((args.output / 'result.json').resolve()),
                      'actor_dispatched': False, 'hidden_grading_used': False},
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
