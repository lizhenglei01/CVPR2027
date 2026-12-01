#!/usr/bin/env python3
"""Run an isolated, read-only Judge–Probe investigation on one archived claim."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mam.decision_premise_probe import discover_decision_sources
from mam.judge_probe_loop import ReadOnlyObservationSession, run_judge_probe
from mam.offline import instruction_from_run
from mam.store import atomic_json


class JSONRole:
    def __init__(self, model: str, backend: str):
        self.model, self.backend = model, backend

    def __call__(self, prompt: str, packet: dict, role: str,
                 images: list[bytes]) -> dict:
        from llm.client import chat
        from llm.usage import request_role
        os.environ['RSIAGENT_LLM_BACKEND'] = self.backend
        with request_role(role):
            raw = chat(self.model, prompt + '\nReturn one JSON object only.',
                       json.dumps(packet, ensure_ascii=False),
                       image=images or None, json_object=True,
                       max_tokens=2800, temperature=0.0,
                       reasoning_effort='low')
        value = raw.strip()
        if value.startswith('\x60'*3 + 'json'):
            value = value.partition('\n')[2].rsplit('\x60'*3, 1)[0].strip()
        result = json.loads(value)
        if not isinstance(result, dict):
            raise ValueError(f'{role} did not return a JSON object')
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest', type=Path)
    parser.add_argument('verifier_record', type=Path)
    parser.add_argument('claim')
    parser.add_argument('output', type=Path)
    parser.add_argument('--judge-model', required=True)
    parser.add_argument('--probe-model', required=True)
    parser.add_argument('--backend', default='codex_relay')
    parser.add_argument('--max-probes', type=int, default=5)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    run = Path(manifest['run']).resolve(strict=True)
    record = args.verifier_record.resolve(strict=True)
    if run.name != manifest.get('run_id') or not record.is_relative_to(run):
        raise ValueError('Manifest and Verifier record must identify one run')
    instruction = instruction_from_run(run)
    cutoff = (int(record.parent.name[5:]) if
              record.parent.name.startswith('iter_') else 10**9)
    discovered = discover_decision_sources(
        run, manifest, [], instruction,
        cutoff_iteration=cutoff, read_originals=False)
    args.output.mkdir(parents=True, exist_ok=True)
    session = ReadOnlyObservationSession(
        run=run, discovered=discovered, output=args.output,
        cutoff_iteration=cutoff)
    result = run_judge_probe(
        claim=args.claim, original_task=instruction,
        verifier_record=record.read_text(errors='replace'),
        session=session,
        judge_model=JSONRole(args.judge_model, args.backend),
        probe_model=JSONRole(args.probe_model, args.backend),
        max_probes=args.max_probes)
    atomic_json(args.output / 'result.json', result)
    print(json.dumps({'status': result['status'],
                      'rounds': len(result['rounds']),
                      'stop_reason': result['stop_reason'],
                      'result': str((args.output / 'result.json').resolve()),
                      'actor_dispatched': False,
                      'hidden_grading_used': False}, ensure_ascii=False))


if __name__ == '__main__':
    main()
