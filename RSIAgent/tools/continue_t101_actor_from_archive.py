#!/usr/bin/env python3
"""Continue T101 from a scored workbook using archived blind attribution."""

from dataclasses import fields
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import shlex
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OSWORLD = ROOT.parent / 'OSWorld-V2'
sys.path[:0] = [str(ROOT), str(OSWORLD)]

SOURCE = ROOT / 'results/task_101/seed1_rsiagent_t101_codex_relay_local_model_baseline_parallel2_20261019_2220'
SOURCE_BOOK = ROOT / 'runtime_runs/rsiagent_t101_codex_relay_local_model_baseline_parallel2_20261019_2220/cache/101/answers.xlsx'
ATTRIBUTION = ROOT / 'runtime_runs/t101_offline_attribution_025_20261020'
TAG = os.environ.get('RSIAGENT_CONTINUATION_TAG', 't101_actor_continuation_from_025_20261020')
OUTPUT = ROOT / 'results/task_101' / ('seed1_' + TAG)
WORK = ROOT / 'runtime_runs' / TAG
VM_STATE = Path(os.environ.get('RSIAGENT_CONTINUATION_VM_STATE',
                               '/media/lzl/Data/rsiagent_vm/' + TAG))
ACTOR_CONFIG = ROOT / 'config/osworld/mam_codex_relay_online.yaml'
MAM_CONFIG = ROOT / 'config/osworld/mam.direct_edit_online.json'

logging.basicConfig(level=logging.INFO, format='[%(levelname)s %(name)s] %(message)s')
log = logging.getLogger('rsiagent.t101_continuation')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def score_of(report):
    return float(report.get('score', report) if isinstance(report, dict) else report)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_workbook(vm):
    script = '''import hashlib, json, zipfile
from xml.etree import ElementTree as ET
from pathlib import Path
p=Path('/home/user/Desktop/answers.xlsx')
ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
with zipfile.ZipFile(p) as z:
    shared=[]
    if 'xl/sharedStrings.xml' in z.namelist():
        root=ET.fromstring(z.read('xl/sharedStrings.xml'))
        shared=[''.join(t.text or '' for t in item.findall('.//m:t',ns)) for item in root.findall('m:si',ns)]
    root=ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
    values={f'B{i}':None for i in range(4,8)}
    for cell in root.findall('.//m:c',ns):
        ref=cell.attrib.get('r','')
        if ref not in values: continue
        value=cell.find('m:v',ns)
        if cell.attrib.get('t')=='s' and value is not None:
            values[ref]=shared[int(value.text)]
        elif cell.attrib.get('t')=='inlineStr':
            values[ref]=''.join(t.text or '' for t in cell.findall('.//m:t',ns))
        elif value is not None:
            values[ref]=value.text
print(json.dumps({'values':values,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size},ensure_ascii=False))
'''
    trace = vm.run_script('python', script, timeout=60)
    if trace.exit_code != 0 or trace.infra_fail:
        raise RuntimeError('Cannot read guest answer workbook: ' + trace.stdout[-1000:])
    text = trace.stdout.lstrip()
    value, _ = json.JSONDecoder().raw_decode(text)
    if not isinstance(value.get('values'), dict):
        raise ValueError('Guest workbook readback is malformed')
    return value


def close_calc(vm):
    trace = vm.run_command(
        "wmctrl -a answers.xlsx >/dev/null 2>&1 || true; "
        "xdotool key ctrl+q >/dev/null 2>&1 || true; "
        "for i in $(seq 1 20); do ! pgrep -x soffice.bin >/dev/null && exit 0; sleep 0.5; done; "
        "pkill -TERM -x soffice.bin >/dev/null 2>&1 || true; sleep 1; "
        "! pgrep -x soffice.bin >/dev/null",
        timeout=20)
    if '[channel error:' in trace or 'False' in trace:
        raise RuntimeError('Could not close the setup LibreOffice process: ' + str(trace))


def main():
    if OUTPUT.exists() or WORK.exists() or VM_STATE.exists():
        raise FileExistsError('Continuation paths already exist')
    source_result = json.loads((SOURCE / 'result.json').read_text())
    attribution = json.loads((ATTRIBUTION / 'reconcile_attribution.json').read_text())
    analysis = json.loads((ATTRIBUTION / 'reconcile_classification.json').read_text())
    archived_input = json.loads((ATTRIBUTION / 'reconcile_input.json').read_text())
    if (source_result.get('task'), source_result.get('score')) != ('task_101', 0.25):
        raise ValueError('Unexpected T101 source score')
    if attribution.get('attribution_status') != 'SUPPORTED':
        raise ValueError('Archived attribution did not complete its evidence audit')
    if not any(row.get('id') == 'final_edit_not_preserved'
               for row in analysis.get('hypothesis_queue', [])):
        raise ValueError('Archived attribution queue lacks the persistence candidate')
    if not SOURCE_BOOK.is_file():
        raise FileNotFoundError(SOURCE_BOOK)

    shutil.copytree(SOURCE, OUTPUT)
    for name in ('result', 'grading', 'grading_checkpoint'):
        path = OUTPUT / (name + '.json')
        if path.exists():
            path.rename(OUTPUT / ('original_' + name + '.json'))
    WORK.mkdir(parents=True)
    VM_STATE.mkdir(parents=True)
    write_json(WORK / 'launch.json', {
        'task': 'task_101', 'source_run': str(SOURCE),
        'source_workbook': str(SOURCE_BOOK), 'source_workbook_sha256': digest(SOURCE_BOOK),
        'source_score': source_result['score'], 'output': str(OUTPUT),
        'vm_state': str(VM_STATE), 'offline_attribution': str(ATTRIBUTION),
        'actor_config': str(ACTOR_CONFIG), 'mam_config': str(MAM_CONFIG),
        'score_details_supplied_to_actor': False,
    })
    os.environ.update({
        'OSWORLD_FILE_BASE_URL': str(ROOT.parent / 'osworld_v2_assets'),
        'OSWORLD_DOCKER_VM_STATE_DIR': str(VM_STATE),
        'RSIAGENT_ONLINE_WORK': str(WORK),
        'RSIAGENT_OSWORLD_CACHE_DIR': str(WORK / 'cache'),
        'RSIAGENT_CODEX_RELAY_WORKSPACE': str(WORK / 'relay'),
        'RSIAGENT_RUN_ID': TAG,
        'RSIAGENT_LLM_BACKEND': 'codex_relay',
        'RSIAGENT_CODEX_MODEL': 'gpt-6-sol',
        'RSIAGENT_CODEX_REASONING_EFFORT': 'high',
        'WEBSITE_HOST_SUFFIX': 'site.hku.icu',
    })

    from benchmarks.osworld.runtime import _install_paths
    _install_paths()
    from benchmarks.osworld.provider import prepare_checkpointable_docker_provider
    from benchmarks.osworld.actor_boundary import quarantine_actor_visible_evaluators
    from config.settings import load as load_config
    from config.runtime_paths import normalize_verifier_config_paths
    from core.loop import LoopResult
    from core.run_budget import AgentBudget
    from core.trace import ArtifactSink
    from desktop_env.desktop_env import DesktopEnv
    from desktop_env.evaluators.model_client import evaluate_with_model_guard
    from env.vm import VM
    from env.office_artifact_handoff import LibreOfficeArtifactHandoff
    from mam.controller import Controller
    from mam.runtime import run_post_score_repairs
    from mam.types import MAMConfig
    from task_loader import load_task_config, resolve_task_json_path

    cfg = load_config(str(ACTOR_CONFIG))
    normalize_verifier_config_paths(cfg, ROOT)
    prepare_checkpointable_docker_provider(cfg.verifier_execution_mode)
    task_file = resolve_task_json_path(task_id='task_101', base_dir='evaluation_examples',
                                       eval_version='v2')
    task = load_task_config(task_file, task_id='task_101', base_dir='evaluation_examples',
                            eval_version='v2')
    instruction = str(getattr(task, 'instruction', None) or task['instruction'])
    if instruction != archived_input['instruction']:
        raise ValueError('Live T101 instruction differs from archived trajectory')

    env = DesktopEnv(provider_name='docker', action_space='pyautogui', os_type='Ubuntu',
                     screen_size=(1920, 1080), headless=True, require_a11y_tree=False,
                     cache_dir=str(WORK / 'cache'), volume_size=60)
    completed = False
    try:
        log.info('Booting fresh T101 VM and restoring the scored workbook')
        env.reset(task_config=task)
        vm = VM(env)
        close_calc(vm)
        guest_path = '/home/user/Desktop/answers.xlsx'
        ok, reason = vm.push_file(str(SOURCE_BOOK), guest_path, timeout=120)
        if not ok:
            raise RuntimeError('Could not restore scored workbook: ' + reason)
        observed = vm.run_command('sha256sum ' + guest_path, timeout=30)
        source_hash = digest(SOURCE_BOOK)
        if source_hash not in observed or '[channel error:' in observed:
            raise RuntimeError('Restored workbook hash mismatch: ' + observed)
        profile = 'file:///tmp/rsiagent-t101-libreoffice-profile'
        accept = 'socket,host=127.0.0.1,port=2002;urp;StarOffice.ServiceManager'
        vm.run_command(
            'nohup libreoffice --calc --accept=' + shlex.quote(accept) +
            ' -env:UserInstallation=' + shlex.quote(profile) + ' ' +
            shlex.quote(guest_path) +
            ' >/tmp/t101-continuation-calc.log 2>&1 &', timeout=20)
        time.sleep(2)
        restored_values = read_workbook(vm)
        write_json(OUTPUT / 'restored_workbook.json', {
            'guest': guest_path, 'sha256': source_hash, 'readback': restored_values,
        })

        report = evaluate_with_model_guard(env.evaluate)
        baseline = score_of(report)
        write_json(OUTPUT / 'restored_baseline.json', {
            'score': baseline, 'expected_score': source_result['score'],
            'official_report': report, 'workbook_after_evaluator_save': read_workbook(vm),
        })
        if abs(baseline - source_result['score']) > 1e-12:
            raise RuntimeError(f'Restored VM scored {baseline}, not 0.25')
        log.info('Restored workbook officially graded: %.2f', baseline)

        quarantine_actor_visible_evaluators(vm)
        artifact_handoff = LibreOfficeArtifactHandoff(vm, guest_path)
        mam_config = MAMConfig.load(str(MAM_CONFIG))
        controller = Controller(instruction, vm, cfg, OUTPUT / 'mam', mam_config)
        events = archived_input['events']
        controller.events.extend(events)
        controller.post_score_history = [
            {'kind': 'task_instruction', 'iters': 0, 'text': instruction},
            *events,
        ]
        controller.last_iters = source_result.get('iters', source_result.get('turns', 121))
        history = json.loads((SOURCE / 'transcript.json').read_text())['messages']
        result = LoopResult(**{field.name: source_result[field.name]
                               for field in fields(LoopResult)
                               if field.name in source_result})
        session = {
            'controller': controller, 'config': cfg, 'verifier_sessions': {},
            'runtime_state': {'active_history': history, 'active_cfg': cfg},
            'candidate_checkpoint_scope': 'guest_local',
            'candidate_host_state': env.user_simulator,
            'candidate_batch_analysis': analysis,
            'candidate_artifact_observer': lambda _candidate: json.dumps(
                read_workbook(vm)['values'], ensure_ascii=False, sort_keys=True),
            'candidate_artifact_sync': artifact_handoff.sync,
            'candidate_noop_retry': False,
        }
        budget = AgentBudget(time.time() + cfg.wall_clock_secs)
        sink = ArtifactSink(str(OUTPUT))

        def evaluate():
            return evaluate_with_model_guard(env.evaluate)

        def prepare_actor():
            artifact_handoff.prepare()
            quarantine_actor_visible_evaluators(vm)

        result, history, mam_summary, final_report, post_score = run_post_score_repairs(
            instruction, vm, cfg, sink, result, history, report, session, budget,
            evaluate=evaluate, prepare_actor=prepare_actor)
        final_score = score_of(final_report)
        write_json(OUTPUT / 'grading.json', {
            'status': 'complete', 'score': final_score,
            'restored_baseline_score': baseline,
        })
        write_json(OUTPUT / 'result.json', {
            'task': 'task_101', 'seed': 1, 'tag': TAG, 'score': final_score,
            'status': result.status, 'iters': result.iters,
            'original_actor_iters': source_result.get('iters'),
            'post_score_repair': post_score, 'mam': mam_summary,
            'actual_actor_continuation': True,
            'offline_attribution_reused': True,
        })
        completed = True
        print('=== RESULT ' + json.dumps({
            'score': final_score, 'result': str(OUTPUT / 'result.json'),
            'post_score_repair': post_score}, ensure_ascii=False), flush=True)
    finally:
        if completed:
            env.close()
        else:
            write_json(OUTPUT / 'recovery.json', {
                'status': 'incomplete', 'vm_preserved': True,
                'work': str(WORK), 'vm_state': str(VM_STATE),
            })
            log.exception('T101 continuation interrupted; preserving VM')


if __name__ == '__main__':
    main()
