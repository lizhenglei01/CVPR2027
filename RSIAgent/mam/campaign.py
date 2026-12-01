"""Durable fixed-cohort comparison; one declared attempt per task/arm."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import uuid

from mam.store import atomic_json

ROOT = Path(__file__).resolve().parents[1]
TASKS = ('task_005', 'task_012', 'task_044')
ARMS = ('mam', 'original', 'monitor_retry')


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def source_hash():
    digest = hashlib.sha256()
    files = sorted(list((ROOT / 'mam').glob('*.py')) +
                   [ROOT / name for name in ('core/loop.py', 'core/verifier.py',
                    'core/verifier_runtime.py', 'core/run_budget.py', 'llm/client.py',
                    'llm/codex_relay.py', 'llm/usage.py', 'benchmarks/osworld/task.py')])
    for path in files:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def capacity():
    import docker
    import psutil
    client = docker.from_env()
    try:
        guests = [c for c in client.containers.list()
                  if 'osworld' in c.name.lower() or 'rsiagent' in c.name.lower()]
    finally:
        client.close()
    return len(guests) < 8 and psutil.virtual_memory().available > 2 * 1024**3


def port_group():
    for base in range(39000, 40000, 100):
        sockets = []
        try:
            for offset in (0, 3006, 3080, 4222):
                handle = socket.socket()
                sockets.append(handle)
                handle.bind(('127.0.0.1', base + offset))
            return base
        except OSError:
            continue
        finally:
            for handle in sockets:
                handle.close()
    raise RuntimeError('No experiment port group is available')


def summarize(root, state):
    rows = []
    for job in state['jobs']:
        payload = read_json(Path(job['result_dir']) / 'result.json')
        metrics = payload.get('experiment') or read_json(
            Path(job['result_dir']) / 'experiment/summary.json')
        mam = metrics.get('mam') or {}
        events = Path(job['result_dir']) / 'mam/events.jsonl'
        counts = {}
        if events.exists():
            for line in events.read_text().splitlines():
                try:
                    kind = json.loads(line)['kind']
                    counts[kind] = counts.get(kind, 0) + 1
                except (ValueError, KeyError):
                    continue
        rows.append(dict(task=job['task'], arm=job['arm'], status=job['status'],
            score=payload.get('score'), agent_status=payload.get('status'),
            actor_iters=metrics.get('actor_iters'), verifier_turns=metrics.get('verifier_turns'),
            mam_llm_calls=mam.get('mam_llm_calls', 0),
            diagnosis_attempts=mam.get('diagnosis_attempts'),
            diagnoses_completed=mam.get('diagnoses_completed', counts.get('root_cause_diagnosed', 0)),
            evolution_attempts=mam.get('evolution_attempts', 0),
            candidates_generated=mam.get('candidates_generated', counts.get('candidate_generated', 0)),
            candidates_gate_accepted=mam.get('candidates_gate_accepted'),
            candidate_activations=counts.get('local_gate_passed_and_loaded', 0),
            candidate_context_deliveries=mam.get('candidate_context_deliveries'),
            component_rollbacks=counts.get('rollback', 0),
            verifier_confirmations=counts.get('behavior_confirmed', 0),
            semantic_skill_use_proven=False, environment_rollback_performed_by_mam=False,
            transport_requests=metrics.get('transport_requests'),
            known_input_tokens=metrics.get('known_input_tokens'),
            known_output_tokens=metrics.get('known_output_tokens'),
            unknown_usage_requests=metrics.get('token_usage_unknown_requests'),
            triggers=metrics.get('triggers', {}),
            result_dir=job['result_dir'], exit_code=job.get('exit_code'),
            source_hash_at_launch=job.get('source_hash_at_launch')))
    atomic_json(root / 'summary.json', dict(
        protocol=state['protocol'], tasks=TASKS, runs=rows,
        score_selection='all_predeclared_attempts_no_history_max',
        behavioral_gate_scope='local_static_and_evidence_plus_existing_verifier_followup',
        semantic_skill_use_requires_trace_review=True))
    with (root / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--actor-config', type=Path, required=True)
    parser.add_argument('--mam-config', type=Path, default=ROOT / 'config/osworld/mam.online.json')
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'campaign.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_file = root / 'state.json'
    state = read_json(state_file)
    if not state:
        actor = root / 'actor_config.yaml'
        shutil.copy2(args.actor_config, actor)
        shutil.copy2(args.mam_config, root / 'mam_config.json')
        state = dict(protocol='online_mam_v1_fixed_3task_3arm', started_at=time.time(),
                     actor_config=str(actor), actor_iters_limit=500, total_role_round_limit=500,
                     model='gpt-6-sol', backend='codex_relay', seconds_limit=None,
                     max_additional_vms=1, max_global_vms=8, source_hash=source_hash(), jobs=[])
        for task in TASKS:
            for arm in ARMS:
                tag = root.name + '_' + arm + '_' + task
                state['jobs'].append(dict(task=task, arm=arm, tag=tag, status='pending',
                    result_dir=str(ROOT / 'results' / task / ('seed0_' + tag))))
        atomic_json(state_file, state)
    owner = 'mam-probe-' + root.name
    for job in state['jobs']:
        if job['status'] in {'scored', 'unscored', 'infrastructure_error', 'abandoned_after_restart'}:
            continue
        if job['status'] in {'running', 'reserved'}:
            # No duplicate attempt after a scheduler crash.
            import psutil
            if job.get('pid') and psutil.pid_exists(job['pid']):
                while psutil.pid_exists(job['pid']):
                    time.sleep(30)
            if (Path(job['result_dir']) / 'result.json').is_file():
                job['status'] = 'scored'
            else:
                job['status'] = 'abandoned_after_restart'
            atomic_json(state_file, state)
            summarize(root, state)
            continue
        while not capacity():
            state['waiting_for_capacity'] = time.time()
            atomic_json(state_file, state)
            time.sleep(30)
        work = root / job['task'] / job['arm']
        work.mkdir(parents=True, exist_ok=True)
        for name in ('relay', 'cache', 'tmp'):
            (work / name).mkdir(exist_ok=True)
        port = port_group()
        env = os.environ.copy()
        for key in ('OSWORLD_DOCKER_VM_STATE_DIR', 'OSWORLD_DOCKER_RESTORE_SNAPSHOT',
                    'RSIAGENT_AGENT_DEADLINE', 'LH_HARNESS_CODEX_MODEL'):
            env.pop(key, None)
        env.update(dict(PYTHONPATH=str(ROOT) + ':/home/lzl/OSWorld-V2', RSIAGENT_ROOT=str(ROOT),
            OSWORLD_ROOT='/home/lzl/OSWorld-V2', OSWORLD_FILE_BASE_URL='/mnt/docker_disk/tmp/data/image',
            OSWORLD_DOCKER_VM_DIR=env.get('OSWORLD_DOCKER_VM_DIR',
                str((ROOT.parent / 'OSWorld-V2' / 'docker_vm_data').resolve())),
            RSIAGENT_GUEST_APT_PROXY=env.get('RSIAGENT_GUEST_APT_PROXY', 'http://172.17.0.1:7890'),
            OSWORLD_DOCKER_RAM_SIZE='1536M', OSWORLD_DOCKER_RAM_CHECK='N',
            OSWORLD_DOCKER_PORT_BASE=str(port), WEBSITE_HOST_SUFFIX='site.hku.icu',
            RSIAGENT_LLM_BACKEND='codex_relay', CODEX_RELAY_DISABLE_APPS='1',
            CODEX_RELAY_DISABLE_HOST_TOOLS='1', RSIAGENT_CODEX_MODEL='gpt-6-sol',
            RSIAGENT_CODEX_TIMEOUT='3600', RSIAGENT_VM_OWNER=owner,
            OSWORLD_DOCKER_RUN_ID='mam-' + job['task'] + '-' + uuid.uuid4().hex[:8],
            RSIAGENT_OSWORLD_CACHE_DIR=str(work / 'cache'),
            RSIAGENT_CODEX_RELAY_WORKSPACE=str(work / 'relay'), CODEX_RELAY_CWD=str(work / 'relay'),
            TMPDIR=str(work / 'tmp'), RSIAGENT_RUN_ID=job['tag'], RSIAGENT_NO_TIME_LIMIT='1',
            RSIAGENT_BOOT_DIAGNOSTICS_DIR=str(work / 'boot_failures')))
        command = [sys.executable, '-u', '-m', 'benchmarks.osworld.task', job['task'],
            '--config', state['actor_config'], '--seed', '0', '--tag', job['tag'],
            '--experiment-arm', job['arm'], '--max-iters', '500', '--total-round-limit', '500']
        if job['arm'] == 'mam':
            command.extend(['--mam-config', str(root / 'mam_config.json')])
        job.update(status='reserved', command=command, port=port,
                   source_hash_at_launch=source_hash(), started_at=time.time())
        atomic_json(state_file, state)
        print(f"Launching {job['task']} {job['arm']} port={port}", flush=True)
        with (work / 'run.log').open('ab') as log:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        job.update(status='running', pid=child.pid)
        atomic_json(state_file, state)
        while child.poll() is None:
            state['updated_at'] = time.time()
            atomic_json(state_file, state)
            summarize(root, state)
            time.sleep(30)
        job.update(exit_code=child.returncode, ended_at=time.time(), status=(
            'scored' if (Path(job['result_dir']) / 'result.json').is_file() else 'infrastructure_error'))
        atomic_json(state_file, state)
        summarize(root, state)
        # A preserved grading/Verifier recovery VM must be reviewed before continuing.
        import docker
        client = docker.from_env()
        try:
            leftovers = [c.name for c in client.containers.list()
                         if c.labels.get('rsiagent.owner') == owner]
        finally:
            client.close()
        if leftovers:
            state['stopped_for_preserved_vm'] = leftovers
            atomic_json(state_file, state)
            print('Preserved candidate VM requires recovery; stopping campaign', flush=True)
            return 75
    state['completed_at'] = time.time()
    atomic_json(state_file, state)
    summarize(root, state)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
