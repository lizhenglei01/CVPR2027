"""Launch an isolated OSWorld attempt using the current CC Switch Codex selection."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mam.campaign import capacity, port_group, source_hash
from mam.store import atomic_json
from config.cc_switch import resolve_route


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=('task_024','task_049','task_056'), default='task_024')
    parser.add_argument('--arm', choices=('mam','baseline'), default='mam')
    args = parser.parse_args()
    route = resolve_route()
    if not capacity():
        raise RuntimeError('Insufficient capacity for the single task VM')
    tag = args.arm + '_t' + args.task.removeprefix('task_') + '_ccswitch_' + time.strftime('%Y%m%d_%H%M%S')
    root = ROOT / 'runtime_runs' / tag
    root.mkdir(exist_ok=False)
    for name in ('relay', 'cache', 'tmp'):
        (root / name).mkdir()
    binary = Path('/home/lzl/.codex/packages/app-server-daemon/releases/0.162.1-x86_64-unknown-linux-musl/bin/codex')
    if not binary.is_file():
        raise FileNotFoundError(binary)
    wrapper = root / 'app_server.sh'
    wrapper.write_text('#!/bin/sh\nexec ' + str(binary) + ' app-server "$@"\n')
    wrapper.chmod(0o755)
    prior = ROOT / 'results/mam_comparisons/mam_t024_start_20261013_212224/online_mam_usersimrelay_retry1'
    actor = yaml.safe_load((prior / 'actor_config.yaml').read_text())
    for key in ('model', 'verifier_model', 'vision_model', 'escalation_model'):
        actor[key] = route.model
    actor['reasoning_effort'] = route.reasoning_effort
    for key in ('agentic_verifier_config', 'escalation_agentic_verifier_config'):
        role = yaml.safe_load((ROOT / actor[key]).read_text())
        role['model'] = route.model
        role['reasoning_effort'] = route.reasoning_effort
        path = root / (key + '.yaml')
        path.write_text(yaml.safe_dump(role, sort_keys=False))
        actor[key] = str(path)
    (root / 'actor_config.yaml').write_text(yaml.safe_dump(actor, sort_keys=False))
    mam_config = (json.loads((ROOT / 'config/osworld/mam.evidence.json').read_text())
                  if args.arm=='mam' else None)
    if mam_config is not None:
        atomic_json(root / 'mam_config.json', mam_config)
    port = port_group()
    env = os.environ.copy()
    for key in ('OSWORLD_DOCKER_VM_STATE_DIR', 'OSWORLD_DOCKER_RESTORE_SNAPSHOT',
                'RSIAGENT_AGENT_DEADLINE', 'LH_HARNESS_CODEX_MODEL'):
        env.pop(key, None)
    env.update(
        PYTHONPATH=str(ROOT) + ':' + str(ROOT.parent / 'OSWorld-V2'),
        RSIAGENT_ROOT=str(ROOT), OSWORLD_ROOT=str(ROOT.parent / 'OSWorld-V2'),
        OSWORLD_FILE_BASE_URL=str(ROOT.parent / 'image'),
        OSWORLD_DOCKER_VM_DIR=env.get('OSWORLD_DOCKER_VM_DIR',
            str((ROOT.parent / 'v2_vm_clean2').resolve())),
        OSWORLD_DOCKER_RAM_SIZE='3G', OSWORLD_DOCKER_RAM_CHECK='N',
        OSWORLD_DOCKER_PORT_BASE=str(port), OSWORLD_DOCKER_RUN_ID=tag,
        RSIAGENT_VM_OWNER=tag, WEBSITE_HOST_SUFFIX='site.hku.icu',
        RSIAGENT_GUEST_APT_PROXY='http://172.17.0.1:7890',
        RSIAGENT_LLM_BACKEND='cc_switch', CODEX_RELAY_DISABLE_HOST_TOOLS='1',
        CODEX_RELAY_DISABLE_APPS='1', RSIAGENT_CODEX_MODEL=route.model,
        RSIAGENT_CODEX_REASONING_EFFORT=route.reasoning_effort, RSIAGENT_CODEX_TIMEOUT='3600',
        CODEX_RELAY_APP_SERVER_BINARY=str(wrapper),
        RSIAGENT_OSWORLD_CACHE_DIR=str(root / 'cache'),
        RSIAGENT_CODEX_RELAY_WORKSPACE=str(root / 'relay'),
        CODEX_RELAY_CWD=str(root / 'relay'), TMPDIR=str(root / 'tmp'),
        RSIAGENT_RUN_ID=tag, RSIAGENT_NO_TIME_LIMIT='1',
        RSIAGENT_BOOT_DIAGNOSTICS_DIR=str(root / 'boot_failures'),
        OSWORLD_USER_SIM_PROVIDER='codex_relay', OSWORLD_USER_SIM_MODEL=route.model,
        OSWORLD_USER_SIM_REASONING_EFFORT=route.reasoning_effort, OSWORLD_USER_SIM_TIMEOUT='3600',
        OSWORLD_USER_SIM_RELAY_WORKSPACE=str(root / 'relay'),
    )
    env['RSIAGENT_CC_SWITCH_ROUTE'] = json.dumps(route.metadata())
    bypass = ','.join(dict.fromkeys(value.strip() for source in (
        env.get('NO_PROXY',''), env.get('no_proxy',''),
        '127.0.0.1,localhost,::1,.site.hku.icu,site.hku.icu')
        for value in source.split(',') if value.strip()))
    for key in ('NO_PROXY', 'no_proxy'):
        env[key] = bypass
    command = [sys.executable, '-u', '-m', 'benchmarks.osworld.task', args.task,
               '--config', str(root / 'actor_config.yaml'), '--seed', '0', '--tag', tag,
               '--arm', args.arm, '--backend', 'cc_switch',
               '--max-iters', '500', '--total-round-limit', '500']
    if args.arm=='mam':
        command.extend(['--experiment-arm','mam','--mam-config',str(root/'mam_config.json')])
    result = ROOT / 'results' / args.task / ('seed0_' + tag)
    manifest = dict(task=args.task, arm=args.arm, mam_enabled=args.arm=='mam', tag=tag, command=command,
                    model=route.model, reasoning_effort=route.reasoning_effort, auth_type=route.kind,
                    cc_switch_route=route.metadata(),
                    app_server_version='0.162.1', created_at=time.time(),
                    result_dir=str(result), port=port, source_hash=source_hash(),
                    actor_iteration_limit=500, shared_role_round_limit=500,
                    evidence_aware_verifier=bool(mam_config and mam_config['evidence_aware_verifier']),
                    mam_trigger_policy=mam_config['trigger_policy'] if mam_config else None,
                    vm_image=str(Path(env['OSWORLD_DOCKER_VM_DIR'])/'osworld-v2-ubuntu-x86.qcow2'),
                    evaluator_feedback_online=False, credential_values_recorded=False)
    atomic_json(root / 'launch.json', manifest)
    with (root / 'run.log').open('ab') as log:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    manifest.update(pid=child.pid, status='launched')
    atomic_json(root / 'launch.json', manifest)
    print(json.dumps(dict(pid=child.pid, run_dir=str(root), result_dir=str(result))))


if __name__ == '__main__':
    main()
