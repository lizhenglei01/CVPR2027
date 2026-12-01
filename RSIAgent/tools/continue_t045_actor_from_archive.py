#!/usr/bin/env python3
"""Continue T045 in a fresh VM from the archived 0.95 GIF and Actor trajectory.

The raw old recording was not archived. Only the scored deliverable is restored;
the Actor must make any new recording inside this VM. The official evaluator
confirms the restored baseline before native MAM attribution and Skill trials.
"""

from dataclasses import fields
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OSWORLD = ROOT.parent / 'OSWorld-V2'
sys.path[:0] = [str(ROOT), str(OSWORLD)]

SOURCE = ROOT / 'results/task_045/seed0_rsi_candidates_51_relay_20261010_2300_task_045'
SOURCE_GIF = (ROOT.parent / 'OSWorld-V1/runtime_runs/'
              'rsi_candidates_51_relay_20261010_2300/task_045/cache/045/promo.gif')
ARCHIVED_INPUT = ROOT / 'runtime_runs/t045_blind_attribution_20261019/input.json'
TAG = os.environ.get('RSIAGENT_CONTINUATION_TAG',
                     't045_native_continuation_from_095_20261019')
OUTPUT = ROOT / 'results/task_045' / ('seed0_' + TAG)
WORK = ROOT / 'runtime_runs' / TAG
VM_STATE = Path(os.environ.get('RSIAGENT_CONTINUATION_VM_STATE',
                               '/media/lzl/Data/rsiagent_vm/' + TAG))
ACTOR_CONFIG = ROOT / 'config/osworld/mam_codex_relay_online.yaml'
MAM_CONFIG = ROOT / 'config/osworld/mam.direct_edit_online.json'

logging.basicConfig(level=logging.INFO, format='[%(levelname)s %(name)s] %(message)s')
log = logging.getLogger('rsiagent.t045_native_continuation')


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def score_of(report):
    return float(report.get('score', report) if isinstance(report, dict) else report)


def flatten_actor_turns(original_iters):
    cursor = original_iters + 1
    for batch in sorted((OUTPUT / 'candidate_batches').glob('batch_*')):
        analysis = batch / 'analysis.json'
        if analysis.is_file():
            target = OUTPUT / f'iter_{cursor:02d}'
            target.mkdir(exist_ok=False)
            shutil.copy2(analysis, target / 'analysis.json')
            (target / 'turn.txt').write_text('MAM post-score attribution and candidate queue.\n')
            write_json(target / 'trace_meta.json', {'phase': 'mam_attribution'})
            cursor += 1
        for trial in sorted(batch.glob('trial_*')):
            for phase_dir, phase in ((trial / 'clarification', 'task_user_clarification'),
                                     (trial / 'post_score', 'candidate_execution'),
                                     (trial / 'inspection_actor', 'existing_artifact_inspection')):
                roots = ([phase_dir] if phase == 'task_user_clarification'
                         else sorted(phase_dir.glob('repair_*'))
                         if phase == 'candidate_execution' else [phase_dir])
                for folder in roots:
                    for turn in sorted(folder.glob('iter_*'),
                                       key=lambda p: int(p.name[5:])):
                        target = OUTPUT / f'iter_{cursor:02d}'
                        shutil.copytree(turn, target)
                        write_json(target / 'continuation_trial.json', {
                            'batch': batch.name, 'trial': trial.name,
                            'phase': phase, 'stage_iter': turn.name})
                        cursor += 1
    return cursor - 1


def main():
    if OUTPUT.exists() or WORK.exists() or VM_STATE.exists():
        raise FileExistsError('Continuation directory already exists')
    source_result = json.loads((SOURCE / 'result.json').read_text())
    if (source_result.get('task'), source_result.get('score'),
            source_result.get('status')) != ('task_045', 0.95, 'done'):
        raise ValueError('Unexpected archived T045 checkpoint')
    archived_input = json.loads(ARCHIVED_INPUT.read_text())
    events = archived_input['events']
    if len(events) != 16 or 'full walkthrough' not in archived_input['instruction']:
        raise ValueError('Archived trajectory is not the blind T045 input')
    from mam.offline import instruction_from_run
    if instruction_from_run(SOURCE) != archived_input['instruction'].strip():
        raise ValueError('Task instruction differs from saved Actor opening')
    if not SOURCE_GIF.is_file():
        raise FileNotFoundError(SOURCE_GIF)

    shutil.copytree(SOURCE, OUTPUT)
    for name in ('result', 'grading', 'grading_checkpoint'):
        path = OUTPUT / (name + '.json')
        if path.exists():
            path.rename(OUTPUT / ('original_' + name + '.json'))
    WORK.mkdir(parents=True)
    VM_STATE.mkdir(parents=True)
    write_json(WORK / 'launch.json', {
        'task': 'task_045', 'source_run': str(SOURCE), 'source_gif': str(SOURCE_GIF),
        'source_gif_sha256': digest(SOURCE_GIF), 'historical_score': 0.95,
        'output': str(OUTPUT), 'vm_state': str(VM_STATE),
        'archived_attribution_input': str(ARCHIVED_INPUT),
        'handwritten_skill_loaded': False, 'frozen_attribution_loaded': False,
        'actor_config': str(ACTOR_CONFIG), 'mam_config': str(MAM_CONFIG),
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
    from mam.controller import Controller
    from mam.runtime import run_post_score_repairs
    from mam.types import MAMConfig
    from task_loader import load_task_config, resolve_task_json_path

    cfg = load_config(str(ACTOR_CONFIG))
    normalize_verifier_config_paths(cfg, ROOT)
    prepare_checkpointable_docker_provider(cfg.verifier_execution_mode)
    task_file = resolve_task_json_path(task_id='task_045', base_dir='evaluation_examples',
                                       eval_version='v2')
    task = load_task_config(task_file, task_id='task_045',
                            base_dir='evaluation_examples', eval_version='v2')
    instruction = str(getattr(task, 'instruction', None) or task['instruction'])
    if instruction != archived_input['instruction'].strip():
        raise ValueError('Live T045 instruction differs from archived trajectory')

    env = DesktopEnv(provider_name='docker', action_space='pyautogui', os_type='Ubuntu',
                     screen_size=(1920, 1080), headless=True, require_a11y_tree=False,
                     cache_dir=str(WORK / 'cache'), volume_size=60)
    completed = False
    try:
        log.info('Booting fresh T045 VM and restoring archived 0.95 GIF')
        env.reset(task_config=task)
        vm = VM(env)
        guest = '/home/user/Desktop/promo.gif'
        expected = digest(SOURCE_GIF)
        mkdir = vm.run_command('mkdir -p /home/user/Desktop', timeout=30)
        if '[channel error:' in mkdir:
            raise RuntimeError('Cannot create guest Desktop: ' + mkdir)
        ok, reason = vm.push_file(str(SOURCE_GIF), guest, timeout=120)
        if not ok:
            raise RuntimeError('Cannot restore GIF: ' + reason)
        observed = vm.run_command('sha256sum /home/user/Desktop/promo.gif', timeout=30)
        if expected not in observed or '[channel error:' in observed:
            raise RuntimeError('Restored GIF hash differs: ' + observed)
        write_json(OUTPUT / 'restored_gif.json', {
            'source': str(SOURCE_GIF), 'guest': guest,
            'sha256': expected, 'bytes': SOURCE_GIF.stat().st_size,
            'raw_155_frame_source_restored': False,
        })
        report = evaluate_with_model_guard(env.evaluate)
        baseline = score_of(report)
        write_json(OUTPUT / 'restored_baseline.json', {
            'score': baseline, 'expected_score': source_result['score'],
            'official_report': report,
        })
        if abs(baseline - source_result['score']) > 1e-12:
            raise RuntimeError(f'Restored VM scored {baseline}, not 0.95')
        log.info('Restored baseline officially graded: %.2f', baseline)

        quarantine_actor_visible_evaluators(vm)
        mam_config = MAMConfig.load(str(MAM_CONFIG))
        controller = Controller(instruction, vm, cfg, OUTPUT / 'mam', mam_config)
        controller.events.extend(events)
        controller.post_score_history = list(events)
        controller.last_iters = source_result['iters']
        history = json.loads((SOURCE / 'transcript.json').read_text())['messages']
        result = LoopResult(**{field.name: source_result[field.name]
                               for field in fields(LoopResult) if field.name in source_result})
        session = {
            'controller': controller, 'config': cfg, 'verifier_sessions': {},
            'runtime_state': {'active_history': history, 'active_cfg': cfg},
            'candidate_checkpoint_scope': 'guest_local',
            'candidate_host_state': env.user_simulator,
        }
        budget = AgentBudget(time.time() + cfg.wall_clock_secs)
        sink = ArtifactSink(str(OUTPUT))

        def evaluate():
            return evaluate_with_model_guard(env.evaluate)

        def prepare_actor():
            quarantine_actor_visible_evaluators(vm)

        result, history, mam_summary, final_report, post_score = run_post_score_repairs(
            instruction, vm, cfg, sink, result, history, report, session, budget,
            evaluate=evaluate, ask_user=(env.user_simulator.respond
                                         if env.user_simulator is not None else None),
            prepare_actor=prepare_actor)
        final_score = score_of(final_report)
        last_iter = flatten_actor_turns(source_result['iters'])
        write_json(OUTPUT / 'grading.json', {
            'status': 'complete', 'score': final_score,
            'restored_baseline_score': baseline,
        })
        write_json(OUTPUT / 'result.json', {
            'task': 'task_045', 'seed': 0, 'tag': TAG, 'score': final_score,
            'status': result.status, 'iters': last_iter,
            'actor_iters': result.iters, 'original_actor_iters': source_result['iters'],
            'post_score_repair': post_score, 'mam': mam_summary,
            'actual_actor_continuation': True,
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
            log.error('T045 continuation interrupted; preserving VM')


if __name__ == '__main__':
    main()
