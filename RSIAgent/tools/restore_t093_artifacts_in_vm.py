#!/usr/bin/env python3
"""Host-owned T093 restoration session; no MAM or new Actor is started.

Jobs keep each real guest operation and exported asset in the normal results
layout.  The fresh guest's persistent overlay survives closing this session.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import time
from contextlib import redirect_stdout

ROOT = Path(__file__).resolve().parents[1]
OSWORLD = ROOT.parent / 'OSWorld-V2'
sys.path[:0] = [str(ROOT), str(OSWORLD)]
TAG = os.environ.get('RSIAGENT_RESTORE_TAG', 't093_restore_091_' + time.strftime('%Y%m%d_%H%M%S'))
WORK = ROOT / 'runtime_runs' / TAG
OUTPUT = ROOT / 'results/task_093' / ('seed0_' + TAG)
SOURCE = ROOT / 'results/task_093/seed0_task_093_relay_roundonly_20261010_1737'
VM_STATE = Path(os.environ.get('RSIAGENT_RESTORE_VM_STATE', '/media/lzl/Windows-SSD1/RSIAgent_vm_archive/' + TAG))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    logging.basicConfig(level=logging.INFO, format='[%(levelname)s %(name)s] %(message)s')
    if WORK.exists() or OUTPUT.exists() or VM_STATE.exists():
        raise FileExistsError('Restoration requires fresh run paths')
    shutil.copytree(SOURCE, OUTPUT)
    for name in ('result', 'grading', 'grading_checkpoint', 'transcript'):
        src = OUTPUT / (name + '.json')
        if src.exists(): src.rename(OUTPUT / ('original_' + name + '.json'))
    if (OUTPUT / 'verifier_agent').exists():
        (OUTPUT / 'verifier_agent').rename(OUTPUT / 'original_verifier_agent')
    (WORK / 'jobs').mkdir(parents=True)
    (OUTPUT / 'assets').mkdir()
    VM_STATE.mkdir(parents=True)
    os.environ.update(OSWORLD_FILE_BASE_URL=str(ROOT.parent / 'osworld_v2_assets'),
                      OSWORLD_DOCKER_VM_DIR=str(ROOT.parent / 'v2_vm_clean2'),
                      OSWORLD_DOCKER_VM_STATE_DIR=str(VM_STATE),
                      OSWORLD_DOCKER_RUN_ID=TAG, RSIAGENT_VM_OWNER=TAG,
                      OSWORLD_DOCKER_PORT_BASE='43400')
    from benchmarks.osworld.runtime import _install_paths
    _install_paths()
    from desktop_env.desktop_env import DesktopEnv
    from env.vm import VM
    from core.trace import ArtifactSink
    from task_loader import load_task_config, resolve_task_json_path
    task = load_task_config(resolve_task_json_path(task_id='task_093', base_dir='evaluation_examples', eval_version='v2'), task_id='task_093', base_dir='evaluation_examples', eval_version='v2')
    grading_source = OSWORLD / 'evaluation_examples/task_class/task_093.py'
    grader_sha = hashlib.sha256(grading_source.read_bytes()).hexdigest()
    manifest = dict(task='task_093', tag=TAG, source_run=str(SOURCE), work=str(WORK), output=str(OUTPUT), vm_state=str(VM_STATE),
                    mode='new_vm_host_reconstruction_of_archived_deliverables',
                    restored_complete_vm_snapshot=False, mam_started=False, actor_started=False,
                    expected_baseline=.91, protected_grader_sha256=grader_sha)
    write(WORK / 'launch.json', manifest)
    write(OUTPUT / 'result.json', dict(manifest, score=None, status='booting'))
    env = DesktopEnv(provider_name='docker', action_space='pyautogui', os_type='Ubuntu',
                     screen_size=(1920,1080), headless=True, require_a11y_tree=False,
                     cache_dir=str(WORK/'cache'))
    index = [dict(iter=i, origin='archived_original_execution', source=str(SOURCE/f'iter_{i:02d}')) for i in range(1,67)]
    cursor = 66
    sink = ArtifactSink(str(OUTPUT))
    try:
        env.reset(task_config=task)
        vm = VM(env)
        write(WORK/'status.json', dict(stage='vm_ready', controller=env.controller.http_server, output=str(OUTPUT), vm_state=str(VM_STATE)))
        print('RESTORATION_VM_READY', env.controller.http_server, flush=True)
        done = set()
        deadline = time.monotonic() + 5400
        while time.monotonic() < deadline:
            pending = [p for p in sorted((WORK/'jobs').glob('*.json')) if p.name not in done]
            if not pending:
                time.sleep(.5)
                continue
            for jobpath in pending:
                job = json.loads(jobpath.read_text())
                cursor += 1
                phase = job['op']
                sink.save_turn(cursor, json.dumps(job, ensure_ascii=False, indent=2))
                write(OUTPUT/f'iter_{cursor:02d}/continuation_origin.json', dict(phase='host_restoration_'+phase, actor_generated=False, source_job=str(jobpath)))
                index.append(dict(iter=cursor, origin='host_restoration_'+phase, source=str(jobpath)))
                write(OUTPUT/'trajectory_index.json', index)
                write(WORK/'status.json', dict(stage='job_running', job=jobpath.name, op=phase, iter=cursor, controller=env.controller.http_server))
                try:
                    if phase == 'run':
                        sink.save_program(cursor, job.get('lang','python'), job['code'])
                        trace = vm.run_script(job.get('lang','python'),job['code'],timeout=job.get('timeout',120),cap=0)
                        sink.save_trace(cursor,trace)
                        receipt = dict(ok=trace.exit_code==0 and not trace.infra_fail, exit_code=trace.exit_code,stdout=trace.stdout)
                    elif phase == 'push':
                        ok,reason=vm.push_file(job['local'],job['remote'],timeout=120)
                        receipt=dict(ok=ok,reason=reason)
                    elif phase == 'fetch':
                        data,reason=vm.fetch_file(job['remote'])
                        if data:
                            local=OUTPUT/job['relative'];local.parent.mkdir(parents=True,exist_ok=True);local.write_bytes(data)
                            receipt=dict(ok=True,path=str(local),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
                        else: receipt=dict(ok=False,reason=reason)
                    elif phase == 'screenshot':
                        data=env.controller.get_screenshot()
                        if not data: raise RuntimeError('Guest screenshot unavailable')
                        target=OUTPUT/job['relative'];target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
                        receipt=dict(ok=True,path=str(target))
                    elif phase == 'evaluate':
                        stream=io.StringIO()
                        with redirect_stdout(stream): report=env.evaluate()
                        (OUTPUT/f'iter_{cursor:02d}/trace.txt').write_text(stream.getvalue())
                        score=float(report.get('score',report) if isinstance(report,dict) else report)
                        write(OUTPUT/'grading.json',dict(status='complete',score=score,expected_baseline=.91))
                        receipt=dict(ok=True,score=score,report=report)
                    elif phase == 'finalize':
                        assert hashlib.sha256(grading_source.read_bytes()).hexdigest()==grader_sha
                        result=job['result']
                        write(OUTPUT/'result.json',dict(manifest,**result,iters=cursor))
                        receipt=dict(ok=True,result=str(OUTPUT/'result.json'))
                    elif phase == 'stop':
                        receipt=dict(ok=True)
                    else: raise ValueError('Unsupported operation '+phase)
                except Exception as exc:
                    receipt=dict(ok=False,error=type(exc).__name__+': '+str(exc))
                write(OUTPUT/f'iter_{cursor:02d}/operation_result.json',receipt)
                write(WORK/'receipts'/jobpath.name,receipt)
                done.add(jobpath.name)
                write(WORK/'status.json',dict(stage='job_completed',job=jobpath.name,receipt=receipt,controller=env.controller.http_server))
                print('JOB_RESULT',jobpath.name,json.dumps(receipt,ensure_ascii=False)[:300],flush=True)
                if phase=='stop': return
        raise TimeoutError('Restoration session reached its idle deadline')
    finally:
        env.close()
        write(WORK/'session_closed.json',dict(vm_closed=True,persistent_overlay_preserved=str(VM_STATE)))


if __name__=='__main__':main()
