#!/usr/bin/env python3
"""Build a shadow ledger from an archived run, without Actor or evaluator access.

The manifest names public task sources, archived deliverables, attested final
state snapshots, and selected same-run history. Result, grading, ground-truth,
and evaluator files are never read by this tool.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mam.offline import instruction_from_run
from mam.requirement_evidence import read_public_artifact
from mam.requirement_extractor import extract_ledger
from mam.requirement_history import read_run_observations
from mam.requirement_ledger import Source
from mam.requirement_review import review_artifacts
from mam.store import atomic_json


class ModelJSON:
    def __init__(self, model: str, backend: str, images: list[bytes]):
        if backend not in {'codex_relay', 'api', 'direct_api', 'openrouter'}:
            raise ValueError('Unsupported model backend')
        self.model, self.backend, self.images = model, backend, images

    def __call__(self, prompt: str, data: dict, role: str) -> dict:
        from llm.client import chat
        os.environ['RSIAGENT_LLM_BACKEND'] = self.backend
        raw = chat(self.model, prompt + '\nReturn one JSON object only.',
                   json.dumps(data, ensure_ascii=False), image=self.images or None,
                   json_object=True, max_tokens=12000,
                   temperature=0.0, reasoning_effort='medium')
        value = raw.strip()
        if value.startswith('```json'):
            value = value.partition('\n')[2].rsplit('```', 1)[0].strip()
        result = json.loads(value)
        if not isinstance(result, dict):
            raise ValueError(role + ' did not return a JSON object')
        return result


def _read_source(row: dict, task_instruction: str) -> Source:
    path = Path(row['path']).resolve(strict=True)
    if 'member' in row:
        with ZipFile(path) as archive:
            info = archive.getinfo(row['member'])
            if info.file_size > 200000:
                raise ValueError('Source member exceeds text limit')
            text = archive.read(info).decode('utf-8', 'replace')
        location = str(path) + '#' + row['member']
    else:
        if path.stat().st_size > 200000:
            raise ValueError('Source file exceeds text limit')
        text = path.read_text(encoding='utf-8', errors='replace')
        location = str(path)
    designation = row['designated_by']
    if not designation or designation not in task_instruction:
        raise ValueError('Source is not explicitly designated by the task: ' + row['id'])
    return Source(row['id'], text, row.get('kind', 'task_designated_source'),
                  location, designation)


def run(manifest_path: Path, output: Path, *, model: str, backend: str) -> dict:
    manifest = json.loads(manifest_path.read_text())
    run = Path(manifest['run']).resolve(strict=True)
    if run.name != manifest['run_id'] or not (run / 'transcript.json').is_file():
        raise ValueError('Manifest does not identify an archived Actor transcript')
    instruction = instruction_from_run(run)
    observations = read_run_observations(run, manifest.get('run_observations', []))
    sources = [Source('task_instruction', instruction)]
    sources.extend(_read_source(row, instruction) for row in manifest.get('sources', []))
    images = []
    image_records = []
    for row in manifest.get('task_images', []):
        designation = row.get('designated_by', '')
        if not designation or designation not in instruction:
            raise ValueError('Image is not explicitly designated by the task')
        path = Path(row['path']).resolve(strict=True)
        payload = path.read_bytes()
        if len(payload) > 8 * 1024 * 1024 or not payload.startswith((b'\xff\xd8', b'\x89PNG')):
            raise ValueError('Invalid public task image')
        digest = hashlib.sha256(payload).hexdigest()
        images.append(payload)
        image_records.append({'path': str(path), 'sha256': digest,
                              'designated_by': designation})
    # No grading, result, evaluator, or other run enters this model request.
    model_json = ModelJSON(model, backend, images)
    ledger, audit, replies = extract_ledger(
        manifest['task_id'], manifest['run_id'], sources, model_json)
    output.mkdir(parents=True, exist_ok=True)
    initial_assets = []
    for row in manifest.get('initial_assets', []):
        try:
            designation = row.get('designated_by', '')
            if not designation or designation not in instruction:
                raise ValueError('Initial asset is not designated by the task')
            asset = read_public_artifact(row['path'])
            witness = row.get('same_run_hash_witness')
            witnessed = False
            if (isinstance(witness, dict) and isinstance(witness.get('quote'), str)
                    and asset['sha256'] in witness['quote']):
                proof = read_run_observations(run, [{**witness,
                    'kind': 'actor_tool_output'}])[0]
                witnessed = proof['run_id'] == manifest['run_id']
            asset.update(
                run_id=manifest['run_id'],
                initial_asset_confirmed=(
                    row.get('source_run_id') == manifest['run_id']
                    and row.get('initial_file_attested') is True
                    and row.get('archived_initial_sha256') == asset['sha256']
                    and witnessed),
                designated_by=designation,
                provenance=row.get('provenance', 'unknown'),
            )
        except Exception as error:
            asset = {'path': row.get('path'), 'run_id': manifest['run_id'],
                     'read_error': type(error).__name__ + ': ' + str(error),
                     'initial_asset_confirmed': False}
        initial_assets.append(asset)
    readings = []
    for kind, rows in (('final_artifact', manifest.get('artifacts', [])),
                       ('terminal_state', manifest.get('terminal_states', []))):
        for row in rows:
            try:
                if kind == 'terminal_state':
                    if (row.get('run_id') != manifest['run_id']
                            or Path(row['path']).suffix.lower() != '.json'
                            or not row.get('provenance')
                            or any(token in Path(row['path']).name.lower()
                                   for token in ('grading', 'score', 'evaluation', 'result'))):
                        raise ValueError('Terminal state lacks same-run JSON provenance')
                reading = read_public_artifact(row['path'])
                expected = row.get('archived_original_sha256')
                original = bool(expected and expected == reading['sha256']
                                and row.get('original_submission_attested') is True
                                and kind == 'final_artifact')
                terminal = bool(expected and expected == reading['sha256']
                                and row.get('terminal_state_attested') is True
                                and kind == 'terminal_state')
                reading.update(provenance=row.get('provenance', 'unknown'),
                               original_submission_confirmed=original,
                               terminal_state_confirmed=terminal,
                               positive_completion_attested=(
                                   terminal and row.get('full_predicate_scope_attested') is True),
                               evidence_kind=kind,
                               run_id=manifest['run_id'])
            except Exception as error:
                reading = {'path': row.get('path'), 'run_id': manifest['run_id'],
                           'read_error': type(error).__name__ + ': ' + str(error),
                           'original_submission_confirmed': False,
                           'terminal_state_confirmed': False,
                           'evidence_kind': kind}
            readings.append(reading)
    for observation in observations:
        if not observation['is_final_state_proof']:
            continue
        readings.append({
            'path': observation['path'], 'sha256': observation['sha256'],
            'run_id': manifest['run_id'], 'method': 'final_verifier_direct_tool_output',
            'scope': observation['scope'] + ':' + observation['state_key'],
            'read_complete': True, 'observed_text': observation['excerpt'],
            'original_submission_confirmed': False,
            'terminal_state_confirmed': True, 'evidence_kind': 'terminal_state',
            'positive_completion_attested': False,
            'provenance': observation['provenance'],
        })
    evidence_review = review_artifacts(ledger, readings, model_json, observations,
                                       initial_assets)
    atomic_json(output / 'requirement_ledger.json', ledger.serialize())
    atomic_json(output / 'coverage_audit.json', audit)
    atomic_json(output / 'evidence_review.json', evidence_review)
    atomic_json(output / 'model_replies.json', replies)
    atomic_json(output / 'artifact_readings.json', readings)
    atomic_json(output / 'run_observations.json', observations)
    atomic_json(output / 'initial_asset_readings.json', initial_assets)
    atomic_json(output / 'source_manifest.json', {
        'task_id': manifest['task_id'], 'run_id': manifest['run_id'],
        'sources': [source.public_record() for source in sources],
        'task_images': image_records,
        'model': model, 'backend': backend,
        'hidden_score_or_grader_supplied': False,
        'actor_reexecuted': False, 'verifier_reexecuted': False})
    return {'requirements': len(ledger.requirements), 'relations': len(ledger.relations),
            'coverage_state': ledger.coverage_state, 'evidence_files': len(readings),
            'history_observations': len(observations),
            'initial_assets': len(initial_assets),
            'confirmed_original_files': sum(r.get('original_submission_confirmed', False)
                                            for r in readings),
            'confirmed_terminal_states': sum(r.get('terminal_state_confirmed', False)
                                             for r in readings)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', default='gpt-6.1-sol')
    parser.add_argument('--backend', default='codex_relay')
    args = parser.parse_args()
    print(json.dumps(run(args.manifest, args.output,
                         model=args.model, backend=args.backend), ensure_ascii=False))


if __name__ == '__main__':
    main()
