"""Run a declared frozen-skill reuse comparison through the existing task runner."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

from mam.campaign import ROOT, capacity, port_group, read_json, source_hash
from mam.store import atomic_json


def prepare(args, root):
    candidate = read_json(args.candidate)
    directory = args.candidate.resolve().parent
    gate = read_json(directory / 'gate.json')
    if candidate.get('layer') != 'skill' or not all(
            gate.get(key) is True for key in
            ('accepted', 'grounded', 'reusable', 'constraints_preserved')):
        raise ValueError('Expected a Skill candidate accepted by the local gate')
    frozen = root / 'frozen_memory'
    hashes = {}
    for name, digest in candidate['files'].items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe candidate file path')
        if relative.name not in {'SKILL.md', 'SKILL.json'}:
            raise ValueError('Only reusable Skill content may enter this experiment')
        data = (directory / relative).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError('Source Skill integrity check failed')
        target = frozen / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        hashes[name] = digest
    if not hashes:
        raise ValueError('Empty Skill candidate')
    actor = root / 'actor_config.yaml'
    shutil.copy2(args.actor_config, actor)
    state = dict(protocol='frozen_skill_online_reuse_vs_original', task=args.task,
        created_at=time.time(), actor_config=str(actor), skill_version=candidate['version'],
        source_candidate=str(args.candidate.resolve()), skill_files_sha256=hashes,
        memory_dir=str(frozen), actual_model='gpt-6-sol', backend='codex_relay',
        actor_iters_limit=500, total_role_round_limit=500, seconds_limit=None,
        max_additional_vms=1, source_hash=source_hash(), jobs=[],
        online_evolution_enabled=False, hidden_evaluator_feedback_used=False,
        assessment='All declared attempts; scores only after final task termination',
        limitations=['Single pair is exploratory, not a causal effectiveness estimate',
                    'Same-task historical Skill, not held-out generalization',
                    'Memory attachment is not proof of Actor reading or semantic use',
                    'No VM or document state is restored by component rollback'])
    for arm in ('frozen_skill', 'original'):
        tag = root.name + '_' + arm
        state['jobs'].append(dict(arm=arm, tag=tag, status='pending',
            result_dir=str(ROOT / 'results' / args.task / ('seed0_' + tag))))
    atomic_json(root / 'state.json', state)
    return state


def summarize(root, state):
    rows = []
    for job in state['jobs']:
        directory = Path(job['result_dir'])
        result = read_json(directory / 'result.json')
        metrics = read_json(directory / 'experiment/summary.json')
        progress = read_json(directory / 'experiment/progress.json')
        rows.append(dict(arm=job['arm'], status=job['status'], score=result.get('score'),
            agent_status=result.get('status'), exit_code=job.get('exit_code'),
            started_at=job.get('started_at'), result_dir=str(directory),
            metrics=metrics, progress=progress, skill_semantic_use='requires_trace_review'))
    atomic_json(root / 'summary.json', dict(task=state['task'], runs=rows,
        protocol=state['protocol'], skill_version=state['skill_version'],
        updated_at=time.time(), score_selection='all_predeclared_attempts_no_history_max',
        online_evolution_enabled=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--task', default='task_056')
    parser.add_argument('--actor-config', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'campaign.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = root / 'state.json'
    state = read_json(state_path) or prepare(args, root)
    if state['task'] != args.task:
        raise ValueError('Cannot change the declared task on resume')
    owner = 'skill-probe-' + root.name
    for job in state['jobs']:
        if job['status'] in {'scored', 'unscored', 'infrastructure_error',
                             'abandoned_after_restart'}:
            continue
        if job['status'] in {'running', 'reserved'}:
            import psutil
            while job.get('pid') and psutil.pid_exists(job['pid']):
                summarize(root, state)
                time.sleep(30)
            job['status'] = ('scored' if read_json(Path(job['result_dir']) / 'result.json')
                             .get('score') is not None else 'abandoned_after_restart')
            atomic_json(state_path, state)
            summarize(root, state)
            # A detached grader or preserved VM must be reviewed before another launch.
            return 75
        while not capacity():
            state['waiting_for_capacity_at'] = time.time()
            atomic_json(state_path, state)
            summarize(root, state)
            time.sleep(30)
        for name, digest in state['skill_files_sha256'].items():
            if hashlib.sha256((Path(state['memory_dir']) / name).read_bytes()).hexdigest() != digest:
                raise ValueError('Frozen Skill changed before launch')
        work = root / job['arm']
        for name in ('relay', 'cache', 'tmp'):
            (work / name).mkdir(parents=True, exist_ok=True)
        port = port_group()
        env = os.environ.copy()
        for key in ('OSWORLD_DOCKER_VM_STATE_DIR', 'OSWORLD_DOCKER_RESTORE_SNAPSHOT',
                    'RSIAGENT_AGENT_DEADLINE', 'LH_HARNESS_CODEX_MODEL'):
            env.pop(key, None)
        env.update(dict(PYTHONPATH=str(ROOT) + ':/home/lzl/OSWorld-V2',
            RSIAGENT_ROOT=str(ROOT), OSWORLD_ROOT='/home/lzl/OSWorld-V2',
            OSWORLD_FILE_BASE_URL='/mnt/docker_disk/tmp/data/image',
            OSWORLD_DOCKER_VM_DIR=env.get('OSWORLD_DOCKER_VM_DIR',
                str((ROOT.parent / 'OSWorld-V2' / 'docker_vm_data').resolve())),
            RSIAGENT_GUEST_APT_PROXY=env.get('RSIAGENT_GUEST_APT_PROXY', 'http://172.17.0.1:7890'),
            OSWORLD_DOCKER_RAM_SIZE='1536M', OSWORLD_DOCKER_RAM_CHECK='N',
            OSWORLD_DOCKER_PORT_BASE=str(port), WEBSITE_HOST_SUFFIX='site.hku.icu',
            RSIAGENT_LLM_BACKEND='codex_relay', CODEX_RELAY_DISABLE_APPS='1',
            CODEX_RELAY_DISABLE_HOST_TOOLS='1', RSIAGENT_CODEX_MODEL='gpt-6-sol',
            CODEX_RELAY_APP_SERVER_BINARY=str(ROOT / 'tools/codex-app-server-3m/codex-app-server'),
            RSIAGENT_CODEX_TIMEOUT='3600', RSIAGENT_VM_OWNER=owner,
            OSWORLD_DOCKER_RUN_ID='skill-' + args.task + '-' + uuid.uuid4().hex[:8],
            RSIAGENT_OSWORLD_CACHE_DIR=str(work / 'cache'),
            RSIAGENT_CODEX_RELAY_WORKSPACE=str(work / 'relay'), CODEX_RELAY_CWD=str(work / 'relay'),
            TMPDIR=str(work / 'tmp'), RSIAGENT_RUN_ID=job['tag'], RSIAGENT_NO_TIME_LIMIT='1',
            RSIAGENT_BOOT_DIAGNOSTICS_DIR=str(work / 'boot_failures')))
        command = [sys.executable, '-u', '-m', 'benchmarks.osworld.task', args.task,
            '--config', state['actor_config'], '--seed', '0', '--tag', job['tag'],
            '--backend', 'codex_relay', '--experiment-arm', 'original',
            '--max-iters', '500', '--total-round-limit', '500']
        if job['arm'] == 'frozen_skill':
            command.extend(['--memory-dir', state['memory_dir']])
        if Path(job['result_dir']).exists():
            raise FileExistsError('Refusing to overwrite an earlier run')
        job.update(status='reserved', command=command, port=port, started_at=time.time(),
                   source_hash_at_launch=source_hash(), log=str(work / 'run.log'))
        atomic_json(state_path, state)
        with (work / 'run.log').open('ab') as log:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        job.update(status='running', pid=child.pid)
        atomic_json(state_path, state)
        print(f"Started {args.task} {job['arm']} pid={child.pid} port={port}", flush=True)
        while child.poll() is None:
            state['updated_at'] = time.time()
            atomic_json(state_path, state)
            summarize(root, state)
            time.sleep(30)
        result = read_json(Path(job['result_dir']) / 'result.json')
        job.update(exit_code=child.returncode, ended_at=time.time(), status=(
            'scored' if result.get('score') is not None else
            'unscored' if result else 'infrastructure_error'))
        atomic_json(state_path, state)
        summarize(root, state)
        import docker
        client = docker.from_env()
        try:
            leftovers = [container.name for container in client.containers.list()
                         if container.labels.get('rsiagent.owner') == owner]
        finally:
            client.close()
        if leftovers:
            state['stopped_for_preserved_vm'] = leftovers
            atomic_json(state_path, state)
            return 75
    state['completed_at'] = time.time()
    atomic_json(state_path, state)
    summarize(root, state)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
