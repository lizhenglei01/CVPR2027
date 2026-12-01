#!/usr/bin/env python3
"""T024 narrow source packet for three existing premise challenges.

This experiment reuses the generic resolver.  It supplies only task text,
same-run submission/form observations, and hash-witnessed public PDFs.  No
score, grader, hidden answer, Actor, or VM mutation enters the packet.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mam.decision_premise_probe import resolve_premise_tests
from mam.offline import instruction_from_run
from mam.requirement_evidence import read_public_artifact
from mam.requirement_history import read_run_observations
from mam.store import atomic_json
from tools.run_requirement_ledger_shadow import ModelJSON


def _trace_source(path: Path, anchor: str, *, before: int = 150,
                  after: int = 700) -> dict:
    payload = path.read_bytes()
    text = payload.decode('utf-8', 'replace')
    position = text.find(anchor)
    if position < 0:
        raise ValueError('Same-run form quote absent')
    return {'text': text[max(0, position - before):position + len(anchor) + after],
            'scope': 'anchored_same_run_tool_output',
            'sha256': sha256(payload).hexdigest(), 'provenance': str(path)}


def run(base: Path, output: Path, *, model: str, backend: str) -> dict:
    manifest = json.loads((base / 'task_024_manifest.json').read_text())
    run = Path(manifest['run']).resolve(strict=True)
    frozen = json.loads((base / 'task_024_investigation_v3' /
                         'conflict_investigation.json').read_text())
    if run.name != frozen['run_id']:
        raise ValueError('Historical run mismatch')
    tests = frozen['cases'][0]['premise_challenge']['tests'][1:4]
    instruction = instruction_from_run(run)
    trace = run / 'iter_33' / 'trace.txt'
    payload = trace.read_bytes()
    text = payload.decode('utf-8', 'replace')
    anchor = 'POST_LOCAL_MOCK_EXPORT '
    state, _ = json.JSONDecoder().raw_decode(text[text.index(anchor) + len(anchor):])
    public_root = ROOT.parent / 'image' / 'task_024'
    funding_path = public_root / 'personal_certificate_of_deposit_18000.pdf'
    funding = read_public_artifact(funding_path)
    source_spec = json.loads((base / 'task_024_probe_sources.json').read_text())[0]
    if funding['sha256'] != source_spec['sha256']:
        raise ValueError('Uploaded financial PDF changed')
    witness = read_run_observations(run, [{**source_spec['witness'],
                                           'kind': 'actor_tool_output'}])[0]
    if funding['sha256'] not in witness['quote']:
        raise ValueError('Financial PDF lacks same-run hash witness')
    passport_path = public_root / 'Passport_new.pdf'
    passport = read_public_artifact(passport_path)
    initial = next(row for row in manifest['initial_assets']
                   if row['path'] == str(passport_path))
    if passport['sha256'] != initial['archived_initial_sha256']:
        raise ValueError('Passport does not match same-run initial asset')
    selected_state = {'uploadedFiles': state['uploadedFiles'],
                      'countryOfResidency': state['sessions']['1']['formData'].get(
                          'countryOfResidency'),
                      'dependentInfo': state['sessions']['5']['formData'].get('dependentInfo'),
                      'funding': state['sessions']['7']['formData']}
    sources = {
        'original_task': {'text': instruction, 'scope': 'complete_original_instruction',
                          'sha256': sha256(instruction.encode()).hexdigest(),
                          'provenance': str(run / 'transcript.json')},
        'submitted_state': {'text': json.dumps(selected_state, ensure_ascii=False),
                            'scope': 'complete_uploadedFiles_list_and_selected_form_fields',
                            'sha256': sha256(payload).hexdigest(),
                            'provenance': str(trace)},
        'financial_identity_witness': {
            'text': witness['quote'],
            'scope': 'same_run_exported_uploaded_file_hash',
            'sha256': witness['sha256'], 'provenance': witness['path']},
        'funding_pdf': {'text': funding['observed_text'], 'scope': funding['scope'],
                        'sha256': funding['sha256'], 'provenance': str(funding_path)},
        'passport_pdf': {'text': passport['observed_text'], 'scope': passport['scope'],
                         'sha256': passport['sha256'], 'provenance': str(passport_path)},
        'residency_form': _trace_source(run / 'iter_06' / 'trace.txt',
                                        '6. Country of Permanent Residency *'),
        'dependent_form': _trace_source(run / 'iter_07' / 'trace.txt',
                                        'Do you wish to add a dependent spouse or child'),
    }
    result = resolve_premise_tests(tests, sources, ModelJSON(model, backend, []))
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'source_packet.json', {
        'run_id': run.name, 'tests': tests, 'sources': sources,
        'hidden_score_or_grader_supplied': False})
    atomic_json(output / 'premise_resolution.json', result)
    return {'results': len(result['results']),
            'states': [(row['counter_status'], row['prior_premise_status'])
                       for row in result['results']],
            'actor_dispatched': False}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('base', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', default='gpt-6.1-sol')
    parser.add_argument('--backend', default='codex_relay')
    args = parser.parse_args()
    print(json.dumps(run(args.base, args.output,
                         model=args.model, backend=args.backend), ensure_ascii=False))
