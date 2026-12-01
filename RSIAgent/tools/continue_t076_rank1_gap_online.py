#!/usr/bin/env python3
"""Resume T076 from its restored 0.95 artifact using the archived rank-1 cause.

No attribution experts are called here. The old expert outputs are re-merged and
ranked by current code; the first candidate is handed to the existing MAM planner
and Actor in a fresh OSWorld VM, then graded by the official evaluator.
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

TAG = os.environ.get('RSIAGENT_CONTINUATION_TAG', 't076_rank1_gap_online_20261026')
SOURCE = ROOT / 'results/task_076/seed0_rsi_queue_045_108_20261009_task_076'
RESTORED = Path(os.environ.get(
    'RSIAGENT_CONTINUATION_ARTIFACT',
    str(ROOT / 'results/task_076/seed0_t076_restored_095_20261023/assets/Rainforest_Monitoring_Draft.pptx')))
RESTORATION = ROOT / 'results/task_076/seed0_t076_restored_095_20261023/restoration.json'
ATTRIBUTION_ROOT = Path(os.environ.get(
    'RSIAGENT_CONTINUATION_ATTRIBUTION_ROOT',
    str(ROOT / 'runtime_runs/t076_full_attribution_20261026/formal_parallel/parallel_experts/20261026_101937_b6ca7ea8b77a')))
OUTPUT = ROOT / 'results/task_076' / ('seed0_' + TAG)
WORK = ROOT / 'runtime_runs' / TAG
VM_STATE = Path(os.environ.get(
    'RSIAGENT_CONTINUATION_VM_STATE',
    '/mnt/docker_disk/tmp/data/mam_vm/' + TAG))
ACTOR_CONFIG = ROOT / 'config/osworld/mam_codex_relay_online.yaml'
BASE_MAM_CONFIG = ROOT / 'config/osworld/mam.direct_edit_online.json'

logging.basicConfig(level=logging.INFO, format='[%(levelname)s %(name)s] %(message)s')
log = logging.getLogger('rsiagent.t076_rank1_gap_continuation')


def write_json(path, value):
    path = Path(path)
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


def flatten_continuation(source_iters):
    cursor = source_iters + 1
    mam_root = OUTPUT / 'mam'
    if mam_root.exists():
        for event_file in sorted(mam_root.rglob('events.jsonl')):
            target = OUTPUT / f'iter_{cursor:02d}'
            target.mkdir(exist_ok=False)
            shutil.copy2(event_file, target / 'mam_events.jsonl')
            (target / 'turn.txt').write_text(
                'MAM reused the archived rank-1 T076 candidate; see mam_events.jsonl.\n')
            write_json(target / 'trace_meta.json', {'phase': 'mam_candidate_planning'})
            cursor += 1
    for repair in sorted((OUTPUT / 'post_score_repairs').glob('repair_*')):
        for turn in sorted(repair.rglob('iter_*'), key=lambda p: p.name):
            if not turn.is_dir():
                continue
            target = OUTPUT / f'iter_{cursor:02d}'
            shutil.copytree(turn, target)
            write_json(target / 'continuation_origin.json', {
                'phase': 'online_actor_candidate_trial', 'source': str(turn)})
            cursor += 1
    return cursor - 1


def main():
    if OUTPUT.exists() or WORK.exists() or VM_STATE.exists():
        raise FileExistsError('T076 continuation output/work/VM path already exists')
    source_result = json.loads((SOURCE / 'result.json').read_text())
    restoration = json.loads(RESTORATION.read_text())
    if (source_result.get('task'), source_result.get('score'), source_result.get('status')) != (
            'task_076', 0.9500000000000001, 'done'):
        if (source_result.get('task'), round(float(source_result.get('score', -1)), 2),
                source_result.get('status')) != ('task_076', 0.95, 'done'):
            raise ValueError('Unexpected archived T076 0.95 source run')
    expected_artifact_sha256 = os.environ.get(
        'RSIAGENT_CONTINUATION_ARTIFACT_SHA256', restoration['restored_sha256'])
    if digest(RESTORED) != expected_artifact_sha256:
        raise ValueError('Restored artifact does not match the recorded T076 baseline')

    # Reuse the archived ranked queue exactly as produced by the formal
    # attribution run. Values are taken from the model-generated candidate;
    # this runner does not invent an edit or rerank alternatives.
    packet = json.loads((ATTRIBUTION_ROOT.parent.parent / 'evidence.json').read_text())
    queue = json.loads((ATTRIBUTION_ROOT / 'queue.json').read_text())
    archived_attribution = json.loads((ATTRIBUTION_ROOT / 'attribution.json').read_text())
    candidates = archived_attribution.get('candidate_hypotheses', queue)
    rejected = json.loads((ATTRIBUTION_ROOT / 'rejected.json').read_text())
    if not queue or not ('slide 2' in queue[0].get('target_field', '').lower()
                         and 'text' in queue[0].get('target_field', '').lower()):
        raise RuntimeError('The formal attribution did not rank a slide 2 text-box candidate first')
    selected = queue[0]
    attribution = {
        'task_goal': packet['instruction'],
        'attribution_result': selected['statement'],
        'attribution_status': 'UNRESOLVED',
        'candidate_hypotheses': candidates,
        'ranked_queue': queue,
        'rejected_candidates': [
            {'expert_id': row.get('expert_id'),
             'candidate_id': row.get('candidate', {}).get('id'),
             'reasons': row.get('reasons', [])} for row in rejected],
        'source': 'archived four-expert outputs; no model call during replay',
    }

    shutil.copytree(SOURCE, OUTPUT)
    for name in ('result', 'grading', 'grading_checkpoint'):
        old = OUTPUT / (name + '.json')
        if old.exists():
            old.rename(OUTPUT / ('original_' + name + '.json'))
    WORK.mkdir(parents=True)
    VM_STATE.mkdir(parents=True)
    mam_config = json.loads(BASE_MAM_CONFIG.read_text())
    mam_config['attribution_mode'] = 'parallel_experts'
    mam_config_path = WORK / 'mam_rank1_continuation.json'
    write_json(mam_config_path, mam_config)
    write_json(WORK / 'launch.json', {
        'task': 'task_076', 'source_run': str(SOURCE),
        'restored_artifact': str(RESTORED), 'restored_sha256': digest(RESTORED),
        'restored_baseline_score': 0.95, 'selected_candidate_id': selected['id'],
        'selected_candidate_target': selected['target_field'],
        'selected_candidate_rank': 1,
        'attribution_source': str(ATTRIBUTION_ROOT / 'results.json'),
        'attribution_reexecuted': False, 'vm_state': str(VM_STATE),
        'output': str(OUTPUT), 'actor_config': str(ACTOR_CONFIG),
        'mam_config': str(mam_config_path), 'ground_truth_supplied_to_actor': False,
    })
    write_json(OUTPUT / 'reused_ranked_attribution.json', attribution)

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
    from mam.runtime import _run_post_score_single
    from mam.types import MAMConfig
    from mam.trial_execution import (direct_edit_execution_instruction,
                                     validate_direct_edit_plan)
    from task_loader import load_task_config, resolve_task_json_path

    cfg = load_config(str(ACTOR_CONFIG))
    normalize_verifier_config_paths(cfg, ROOT)
    prepare_checkpointable_docker_provider(cfg.verifier_execution_mode)
    task_file = resolve_task_json_path(task_id='task_076', base_dir='evaluation_examples',
                                       eval_version='v2')
    task = load_task_config(task_file, task_id='task_076', base_dir='evaluation_examples',
                            eval_version='v2')
    instruction = str(getattr(task, 'instruction', None) or task['instruction'])
    if not packet['instruction'].strip().startswith(instruction.strip()):
        raise ValueError('Live task instruction differs from archived attribution input')

    env = DesktopEnv(provider_name='docker', action_space='pyautogui', os_type='Ubuntu',
                     screen_size=(1920, 1080), headless=True, require_a11y_tree=False,
                     cache_dir=str(WORK / 'cache'), volume_size=60)
    completed = False
    try:
        log.info('Booting fresh T076 VM and restoring the verified 0.95 PPTX')
        env.reset(task_config=task)
        vm = VM(env)
        guest = '/home/user/Desktop/Rainforest_Monitoring_Draft.pptx'
        mkdir = vm.run_command('mkdir -p /home/user/Desktop', timeout=30)
        if '[channel error:' in mkdir:
            raise RuntimeError('Cannot prepare guest Desktop: ' + mkdir)
        ok, reason = vm.push_file(str(RESTORED), guest, timeout=120)
        if not ok:
            raise RuntimeError('Cannot restore T076 scored PPTX: ' + reason)
        check = vm.run_command('sha256sum /home/user/Desktop/Rainforest_Monitoring_Draft.pptx',
                               timeout=30)
        if expected_artifact_sha256 not in check or '[channel error:' in check:
            raise RuntimeError('Guest restored file hash differs: ' + check)
        write_json(OUTPUT / 'restored_guest_artifact.json', {
            'guest_path': guest, 'sha256': restoration['restored_sha256'],
            'bytes': RESTORED.stat().st_size,
        })

        report = evaluate_with_model_guard(env.evaluate)
        baseline = score_of(report)
        write_json(OUTPUT / 'restored_baseline.json', {
            'score': baseline, 'expected_score': 0.95, 'official_report': report})
        if abs(baseline - 0.95) > 1e-9:
            raise RuntimeError(f'Restored VM scored {baseline}, not 0.95')
        log.info('Restored T076 baseline officially graded: %.4f', baseline)

        quarantine_actor_visible_evaluators(vm)
        mcfg = MAMConfig.load(str(mam_config_path))
        controller = Controller(instruction, vm, cfg, OUTPUT / 'mam', mcfg)
        controller.events.extend(packet.get('events', []))
        controller.post_score_history = list(packet.get('events', []))
        controller.last_iters = source_result['iters']
        controller.candidate_validation_history = list(
            packet.get('candidate_validation_history', []))
        history = json.loads((SOURCE / 'transcript.json').read_text())['messages']
        result = LoopResult(**{field.name: source_result[field.name]
                               for field in fields(LoopResult) if field.name in source_result})
        # Extract the trial values and object identity from the admitted
        # model-generated candidate. Do not substitute a host-derived edit.
        import re
        candidate_action = selected['validation_plan']['action']
        evidence_text = '\n'.join(selected.get('evidence', []))
        current_match = re.search(r'"y_emu"\s*:\s*"?([\d,]+)', evidence_text)
        alternative_y = selected.get('alternative_value')
        if alternative_y is None:
            alternative_match = re.search(r'\bto\s+([\d,]+)\s*EMU', candidate_action)
            alternative_y = (int(alternative_match.group(1).replace(',', ''))
                             if alternative_match else None)
        if not current_match or not isinstance(alternative_y, int):
            raise RuntimeError('The selected attribution candidate lacks a parseable target/value pair')
        current_y = int(current_match.group(1).replace(',', ''))
        target_shape_name = 'TextBox 3'
        probe_code = r'''import hashlib, json
from zipfile import ZipFile
from lxml import etree
path='/home/user/Desktop/Rainforest_Monitoring_Draft.pptx'
ns={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
h=hashlib.sha256(); selected_y=None
with ZipFile(path) as z:
 for name in sorted(z.namelist()):
  payload=z.read(name)
  if name=='ppt/slides/slide2.xml':
   root=etree.fromstring(payload)
   rows=root.xpath('//p:sp[p:nvSpPr/p:cNvPr[@name="TARGET_SHAPE_NAME"]]',namespaces=ns)
   if len(rows)!=1: raise RuntimeError('Description text box name is not unique')
   off=rows[0].find('p:spPr/a:xfrm/a:off',namespaces=ns)
   if off is None: raise RuntimeError('Description text box position is unavailable')
   selected_y=int(off.get('y')); off.set('y','<selected-y-excluded>')
   payload=etree.tostring(root,method='c14n')
  h.update(name.encode('utf-8')+b'\0'+hashlib.sha256(payload).digest())
print(json.dumps({'target':path,'state':{'description_box_y':selected_y},'invariant_fingerprint':h.hexdigest()}))'''.replace('TARGET_SHAPE_NAME', target_shape_name)
        source_basis = [selected['requirement_quote'], *selected['evidence']]
        plan = validate_direct_edit_plan({
            'target': f'/home/user/Desktop/Rainforest_Monitoring_Draft.pptx, slide 2, uniquely named {target_shape_name} y-position',
            'current_value': current_y, 'alternative_value': alternative_y,
            'edit_instruction': candidate_action,
            'source_basis': source_basis,
            'effect_probe': {
                'lang': 'python', 'code': probe_code,
                'purpose': 'Read back the candidate-selected slide 2 text-box position and verify all other uncompressed PPTX parts remain unchanged.',
                'change_path': ['description_box_y'],
                'alternative_value': alternative_y,
                'source_basis': source_basis,
            },
        })
        plan = {**plan, 'edit_instruction': direct_edit_execution_instruction(plan, selected)}
        diagnosis = {
            'layer': 'none', 'confidence': 1.0,
            'reason': 'Execute the offline-attributed rank-1 UNRESOLVED candidate as one isolated score trial; this does not establish the hypothesis as true.',
            'evidence': source_basis,
            'prediction': 'The saved deck may score higher if the additional text-box clearance improves the required slide presentation.',
            'actor_feedback': plan['edit_instruction'],
            'attribution_result': selected['statement'],
            'candidate_trial': True, 'trial_route': 'direct_edit',
            'direct_edit_plan': plan, 'selected_hypothesis': selected,
            'hypothesis_queue': queue,
        }
        selection = {'candidate': selected, 'attribution': attribution,
                     'diagnosis': diagnosis}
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

        def reuse_existing_rank1(remaining):
            return controller.review_score(baseline, remaining, selection=selection)

        result, history, mam_summary, final_report, post_score = _run_post_score_single(
            instruction, vm, cfg, sink, result, history, report, session, budget,
            evaluate=evaluate,
            ask_user=(env.user_simulator.respond if env.user_simulator is not None else None),
            prepare_actor=prepare_actor, prepare_candidate=reuse_existing_rank1)
        final_score = score_of(final_report)
        write_json(OUTPUT / 'grading.json', {
            'status': 'complete', 'score': final_score,
            'restored_baseline_score': baseline, 'official_report': final_report})
        write_json(OUTPUT / 'result.json', {
            'task': 'task_076', 'seed': 0, 'tag': TAG, 'score': final_score,
            'status': result.status, 'iters': result.iters,
            'actor_iters': result.iters - source_result['iters'],
            'original_actor_iters': source_result['iters'],
            'post_score_repair': post_score, 'mam': mam_summary,
            'actual_actor_continuation': True,
            'selected_candidate_rank': 1,
            'attribution_reexecuted': False,
        })
        completed = True
        print('=== RESULT ' + json.dumps({
            'score': final_score, 'baseline': baseline,
            'result': str(OUTPUT / 'result.json'),
            'selected_candidate_rank': 1,
            'post_score_repair': post_score}, ensure_ascii=False), flush=True)
    finally:
        if completed:
            env.close()
        else:
            write_json(OUTPUT / 'recovery.json', {
                'status': 'incomplete', 'vm_preserved': True,
                'work': str(WORK), 'vm_state': str(VM_STATE),
            })
            log.exception('T076 continuation stopped; preserve VM and artifacts')


if __name__ == '__main__':
    main()
