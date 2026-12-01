#!/usr/bin/env python3
"""Run one fresh OSWorld task with MAM and Codex Relay.

No arguments runs task_010 with the repository's shared online profile.
An optional task ID reuses the same profile for another task.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OSWORLD = ROOT.parent / 'OSWorld-V2'
sys.path.insert(0, str(ROOT))
ACTOR_CONFIG = ROOT / 'config/osworld/mam_codex_relay_online.yaml'
MAM_CONFIG = ROOT / 'config/osworld/mam.direct_edit_online.json'
CHAIN = ROOT / 'tools/full_online_mam_chain.py'
NATIVE_TASK = ROOT / 'benchmarks/osworld/task.py'
MODEL = 'gpt-6-sol'


def build_run(task_id: str, *, now: datetime | None = None,
              environment: dict[str, str] | None = None,
              candidate_checkpoint_scope: str = '') -> dict:
    """Resolve the reusable profile and validate it before starting a VM."""
    if not re.fullmatch(r'task_\d{3}', task_id):
        raise ValueError('Task ID must look like task_010')
    if candidate_checkpoint_scope not in ('', 'guest_local'):
        raise ValueError('Unsupported candidate checkpoint scope')
    environment = dict(os.environ if environment is None else environment)
    from config.settings import load
    from config.runtime_paths import normalize_verifier_config_paths
    from mam.types import MAMConfig

    config = normalize_verifier_config_paths(load(str(ACTOR_CONFIG)), ROOT)
    verifier_path = Path(config.agentic_verifier_config)
    if not verifier_path.is_file():
        raise FileNotFoundError(f'Verifier config missing: {verifier_path}')
    if config.model != MODEL or not config.independent_verify:
        raise ValueError('Shared online profile must use the expected Actor and Verifier')
    mam = MAMConfig.load(str(MAM_CONFIG))
    if not (mam.post_score_diagnosis_enabled and mam.post_score_candidate_direct_score):
        raise ValueError('Shared MAM profile must enable post-score direct trials')

    asset_root = environment.get('OSWORLD_FILE_BASE_URL') or str(ROOT.parent / 'osworld_v2_assets')
    if '://' not in asset_root and not (Path(asset_root) / task_id).is_dir():
        raise FileNotFoundError(f'Task assets missing: {Path(asset_root) / task_id}')
    interpreter = OSWORLD / '.venv/bin/python'
    if not interpreter.is_file():
        raise FileNotFoundError(f'OSWorld interpreter missing: {interpreter}')
    if not CHAIN.is_file():
        raise FileNotFoundError(f'Online chain missing: {CHAIN}')

    stamp = (now or datetime.now()).strftime('%Y%m%d_%H%M%S_%f')
    tag = f'mam_online_{task_id}_{stamp}'
    work = ROOT / 'runtime_runs' / tag
    entrypoint = NATIVE_TASK if candidate_checkpoint_scope else CHAIN
    command = [str(interpreter), '-u', str(entrypoint), task_id,
               '--config', str(ACTOR_CONFIG), '--seed', '0', '--tag', tag,
               '--backend', 'codex_relay', '--arm', 'mam', '--mam-config', str(MAM_CONFIG)]
    if candidate_checkpoint_scope:
        command.extend(['--candidate-checkpoint-scope', candidate_checkpoint_scope])
    environment.update({
        'PYTHONPATH': os.pathsep.join(filter(None, [str(ROOT), str(OSWORLD),
                                                   environment.get('PYTHONPATH', '')])),
        'OSWORLD_FILE_BASE_URL': asset_root,
        'RSIAGENT_ONLINE_WORK': str(work),
        'RSIAGENT_OSWORLD_CACHE_DIR': str(work / 'cache'),
        'RSIAGENT_CODEX_RELAY_WORKSPACE': str(work / 'relay'),
        'RSIAGENT_RUN_ID': tag,
        'RSIAGENT_CODEX_MODEL': MODEL,
        'RSIAGENT_CODEX_REASONING_EFFORT': 'high',
    })
    # The benchmark's applicant simulator is a separate model channel. Route
    # it through the same available transport instead of an unrelated API key.
    environment.setdefault('OSWORLD_USER_SIM_PROVIDER', 'codex_relay')
    environment.setdefault('OSWORLD_USER_SIM_MODEL', MODEL)
    environment.setdefault('OSWORLD_USER_SIM_REASONING_EFFORT', 'high')
    if candidate_checkpoint_scope:
        environment['OSWORLD_DOCKER_VM_STATE_DIR'] = str(work / 'vm_state')
    return {'task': task_id, 'tag': tag, 'work': str(work),
            'result': str(ROOT / 'results' / task_id / f'seed0_{tag}'),
            'command': command, 'environment': environment,
            'verifier_config': str(verifier_path), 'asset_root': asset_root,
            'candidate_checkpoint_scope': candidate_checkpoint_scope}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task_id', nargs='?', default='task_010')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--candidate-checkpoint-scope', choices=['guest_local'],
                        default='', help='Use native restorable candidate batches for VM-local tasks')
    args = parser.parse_args(argv)
    run = build_run(args.task_id, candidate_checkpoint_scope=args.candidate_checkpoint_scope)
    public = {key: value for key, value in run.items() if key != 'environment'}
    if args.dry_run:
        print(json.dumps(public, ensure_ascii=False, indent=2))
        return 0
    work = Path(run['work'])
    work.mkdir(parents=True, exist_ok=False)
    (work / 'launch.json').write_text(json.dumps(public, ensure_ascii=False, indent=2) + '\n')
    log = work / 'run.log'
    print(f'Starting {run["task"]}; log: {log}', flush=True)
    with log.open('w') as stream:
        code = subprocess.run(run['command'], cwd=ROOT, env=run['environment'],
                              stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
    result_file = Path(run['result']) / 'result.json'
    result = json.loads(result_file.read_text()) if result_file.is_file() else None
    print(json.dumps({'returncode': code, 'result': result_file.as_posix() if result else None,
                      'score': result.get('score') if result else None,
                      'log': str(log)}, ensure_ascii=False), flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
