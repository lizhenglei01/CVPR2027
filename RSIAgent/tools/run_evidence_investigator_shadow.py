#!/usr/bin/env python3
"""Investigate an existing shadow ledger conflict with bounded read-only probes.

The script neither invokes an Actor nor reads a scorer.  It reuses a frozen
ledger so a conflict investigation does not repeat extraction/review calls.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mam.offline import instruction_from_run
from mam.requirement_investigation import investigate_conflicts
from mam.decision_premise_probe import challenge_decision
from mam.requirement_history import read_run_observations
from mam.requirement_evidence import read_public_artifact
from mam.store import atomic_json
from tools.run_requirement_ledger_shadow import ModelJSON


def run(manifest_path: Path, ledger_dir: Path, output: Path,
        *, evidence_dir: Path | None = None,
        probe_sources_path: Path | None = None,
        premise_model: str | None = None,
        backend: str = 'codex_relay') -> dict:
    manifest = json.loads(manifest_path.read_text())
    run_path = Path(manifest['run']).resolve(strict=True)
    if run_path.name != manifest['run_id']:
        raise ValueError('Manifest run ID mismatch')
    ledger = json.loads((ledger_dir / 'requirement_ledger.json').read_text())
    review = json.loads((ledger_dir / 'evidence_review.json').read_text())
    evidence_dir = evidence_dir or ledger_dir
    observations_path = evidence_dir / 'run_observations.json'
    if observations_path.is_file():
        observations = json.loads(observations_path.read_text())
    else:
        observations = read_run_observations(
            run_path, manifest.get('run_observations', []))
    if ledger.get('task_id') != manifest['task_id'] or ledger.get('run_id') != run_path.name:
        raise ValueError('Frozen ledger does not match the selected run')
    instruction = instruction_from_run(run_path)
    initial_path = evidence_dir / 'initial_asset_readings.json'
    initial_assets = json.loads(initial_path.read_text()) if initial_path.is_file() else []
    extra_probes = []
    if probe_sources_path is not None:
        source_specs = json.loads(probe_sources_path.read_text())
        if not isinstance(source_specs, list) or len(source_specs) > 6:
            raise ValueError('Expected at most six witness-backed probe sources')
        for spec in source_specs:
            public_task_root = (ROOT.parent / 'image' / manifest['task_id']).resolve()
            source_path = Path(spec['path']).resolve(strict=True)
            if (not source_path.is_relative_to(public_task_root)
                    or any(token in source_path.name.lower()
                           for token in ('_gt.', 'ground_truth', 'grader', 'score'))):
                raise ValueError('Probe source is outside public task assets')
            reading = read_public_artifact(spec['path'])
            if reading['sha256'] != spec.get('sha256'):
                raise ValueError('Probe source hash mismatch')
            witness = read_run_observations(run_path, [{**spec['witness'],
                'kind': 'actor_tool_output'}])[0]
            if reading['sha256'] not in witness['quote']:
                raise ValueError('Same-run witness does not identify probe source')
            reading.update(run_id=run_path.name,
                           same_run_artifact_confirmed=True,
                           witness_path=witness['path'],
                           witness_sha256=witness['sha256'])
            extra_probes.append(reading)
    initial_assets.extend(extra_probes)
    result = investigate_conflicts(ledger, review, observations, initial_assets,
                                   run_path, instruction)
    if premise_model:
        model_json = ModelJSON(premise_model, backend, [])
        for case in result['cases']:
            case['premise_challenge'] = challenge_decision(
                case, instruction, run_path, model_json)
    else:
        for case in result['cases']:
            case['premise_challenge'] = {'status': 'NOT_RUN', 'tests': []}
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'conflict_investigation.json', result)
    atomic_json(output / 'additional_probe_sources.json', extra_probes)
    return {'cases': len(result['cases']),
            'active_probes': sum(case['active_probes']['preceding_verifier']['status'] == 'OBSERVED'
                                 for case in result['cases']),
            'actor_dispatched': False,
            'action_states': [case['repair_candidate']['status']
                              for case in result['cases']]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest', type=Path)
    parser.add_argument('ledger_dir', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--evidence-dir', type=Path,
                        help='Same-run frozen observation/initial-asset readings')
    parser.add_argument('--probe-sources', type=Path,
                        help='Additional public files with same-run SHA-256 witnesses')
    parser.add_argument('--premise-model',
                        help='Optional single narrow LLM call for premise alternatives')
    parser.add_argument('--backend', default='codex_relay')
    args = parser.parse_args()
    print(json.dumps(run(args.manifest, args.ledger_dir, args.output,
                         evidence_dir=args.evidence_dir,
                         probe_sources_path=args.probe_sources,
                         premise_model=args.premise_model,
                         backend=args.backend),
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
