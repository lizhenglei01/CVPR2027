#!/usr/bin/env python3
"""One manual-Skill offline Actor trial, followed by unchanged official VM grading.

The Actor receives only a copied historical deliverable, the original template,
selected historical observations, the task, and a generic Skill. It does not
receive grader inputs, expected rows, cell-level scoring, or the host diagnosis.
No attribution or further repair round is performed in this experiment.
"""
from dataclasses import replace
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
sys.path[:0] = [str(ROOT), str(BASE / 'OSWorld-V2')]
TAG = os.environ.get('RSIAGENT_T035_SKILL_TAG', 't035_manual_delivery_skill_' + time.strftime('%Y%m%d_%H%M%S'))
WORK = ROOT / 'runtime_runs' / TAG
SOURCE = ROOT / 'results/task_035/seed0_rsi_scope82_relay_20261011_restart_task_035_retry_20261011_200456_192689'
ARCHIVE = BASE / 'OSWorld-V1/runtime_runs/rsi_scope82_relay_20261011_restart/task_035_retry_20261011_200456_192689/cache/035'
SKILL = ROOT / 'skills/preserve-structured-spreadsheet-delivery/SKILL.md'
GUEST = '/home/user/Desktop/purchase_order_form.xlsx'
logging.basicConfig(level=logging.INFO, format='[%(levelname)s %(name)s] %(message)s')


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def status(stage, **details):
    dump(WORK / 'status.json', dict(stage=stage, timestamp=time.time(), **details))
    print(stage, details, flush=True)


def cell_inventory(path):
    import openpyxl
    book = openpyxl.load_workbook(path, data_only=False)
    return {sheet.title: {cell.coordinate: {'value': cell.value, 'type': cell.data_type}
                         for row in sheet for cell in row if cell.value is not None}
            for sheet in book}


def main():
    if WORK.exists():
        raise FileExistsError(WORK)
    WORK.mkdir(parents=True)
    started = time.monotonic()
    from config.cc_switch import configure_runtime
    from config.settings import load
    from mam.offline import instruction_from_run
    cfg, route = configure_runtime(load(str(ROOT / 'config/osworld/mam_codex_relay_online.yaml')))
    if route['kind'] not in ('official_chatgpt', 'official_api') or cfg.model != 'gpt-6.1-sol':
        raise ValueError('This experiment requires the selected official gpt-6.1-sol route')
    actor_dir = WORK / 'actor_workspace'
    for directory in ('input', 'outputs', 'components'):
        (actor_dir / directory).mkdir(parents=True)
    source_file = ARCHIVE / 'purchase_order_form.xlsx'
    template_file = ARCHIVE / 'ad5425bc-c57b-5d5c-9223-1ab6c2be1485_purchase_order_form.xlsx'
    shutil.copy2(source_file, actor_dir / 'outputs/purchase_order_form.xlsx')
    shutil.copy2(template_file, actor_dir / 'input/original_template.xlsx')
    shutil.copy2(SKILL, actor_dir / 'components/SKILL.md')
    instruction = instruction_from_run(SOURCE)
    (actor_dir / 'input/task_instruction.txt').write_text(instruction)
    observations = []
    for number in (8, 12, 14):
        f = SOURCE / f'iter_{number:02d}/trace.txt'
        observations.append(f'Historical iteration {number}; original tool output, including any Actor-authored interpretation:\n' + f.read_text())
    (actor_dir / 'input/historical_observations.txt').write_text('\n\n'.join(observations))
    protected = [source_file, template_file, SKILL,
                 BASE / 'OSWorld-V2/evaluation_examples/task_class/task_035.py',
                 BASE / 'OSWorld-V2/desktop_env/evaluators/model_client.py']
    hashes = {str(f): sha(f) for f in protected}
    prompt = (
        'Perform one authorized offline repair of an existing spreadsheet deliverable. '
        'Read input/task_instruction.txt, components/SKILL.md, input/original_template.xlsx, '
        'and input/historical_observations.txt. The historical guest path '
        + GUEST + ' maps to outputs/purchase_order_form.xlsx in this workspace. '
        'The original template is read-only source evidence, not a completed answer. '
        'Apply the supplied generic Skill to the existing saved deliverable. '
        'Focus on its delivery structure; preserve source-supported business decisions and values. '
        'Use the historical observations as evidence; distinguish actual messages from the previous '
        'Actor\'s own interpretations. This is a file-based continuation, not a restored live website. '
        'Do not restart the task, contact people, or wait for new messages. '
        'Actually implement justified repairs, save and reopen outputs/purchase_order_form.xlsx, '
        'and write repair_report.json recording evidence, cell changes, and persistence checks. '
        'Preserve any moved explanation in handoff_notes.txt. '
        'Work only inside this workspace. Do not inspect parent or sibling directories, evaluator '
        'code, expected answers, previous successful runs, or scoring files. Do not call a scorer. '
        'Do not modify the input files or supplied Skill. The host will grade this one saved '
        'candidate once after your completion; do not claim an official score yourself.'
    )
    dump(WORK / 'actor_prompt.json', {'prompt': prompt})
    dump(WORK / 'manifest.json', dict(task='task_035', source_run=str(SOURCE),
        historical_score=0.0, source_artifact=str(source_file), source_sha256=sha(source_file),
        actor_model=cfg.model, route=route, skill=str(SKILL), manual_skill=True,
        attribution_enabled=False, actor_mode='offline workspace file repair',
        official_grading_mode='fresh task VM, unchanged official evaluate',
        one_candidate_only=True, protected_sha256=hashes,
        hidden_reference_in_actor_input=False, scoring_feedback_in_actor_input=False))
    dump(WORK / 'before_inventory.json', cell_inventory(source_file))
    command = ['codex', 'exec', '-C', str(actor_dir), '--sandbox', 'workspace-write',
               '--skip-git-repo-check', '--ephemeral', '-m', cfg.model,
               '-c', 'model_reasoning_effort="' + cfg.reasoning_effort + '"',
               '--json', '-o', str(WORK / 'actor_last_message.txt'), '-']
    actor_env = os.environ.copy()
    actor_env.pop('CODEX_API_KEY', None)
    status('actor_started', model=cfg.model, workspace=str(actor_dir))
    with (WORK / 'actor_events.jsonl').open('w') as out, (WORK / 'actor_stderr.log').open('w') as err:
        actor = subprocess.run(command, input=prompt, cwd=actor_dir, env=actor_env,
                               text=True, stdout=out, stderr=err)
    if actor.returncode:
        raise RuntimeError(f'Offline Actor exited {actor.returncode}')
    target = actor_dir / 'outputs/purchase_order_form.xlsx'
    if sha(actor_dir / 'input/original_template.xlsx') != hashes[str(template_file)]:
        raise RuntimeError('Actor modified its source template')
    dump(WORK / 'after_inventory.json', cell_inventory(target))
    before = cell_inventory(source_file)
    after = cell_inventory(target)
    diff = []
    for sheet in sorted(set(before) | set(after)):
        for cell in sorted(set(before.get(sheet, {})) | set(after.get(sheet, {}))):
            a, b = before.get(sheet, {}).get(cell), after.get(sheet, {}).get(cell)
            if a != b:
                diff.append(dict(sheet=sheet, cell=cell, before=a, after=b))
    dump(WORK / 'cell_diff.json', diff)
    status('actor_completed', logical_cell_changes=len(diff), candidate_sha256=sha(target))

    os.environ.update(OSWORLD_FILE_BASE_URL=str(BASE / 'osworld_v2_assets'),
        OSWORLD_DOCKER_VM_DIR=str(BASE / 'v2_vm_clean2'),
        OSWORLD_DOCKER_VM_STATE_DIR=str(WORK / 'vm_state'),
        OSWORLD_DOCKER_PORT_BASE='43400', RSIAGENT_VM_OWNER=TAG,
        OSWORLD_DOCKER_RUN_ID=TAG, RSIAGENT_ONLINE_WORK=str(WORK),
        RSIAGENT_OSWORLD_CACHE_DIR=str(WORK / 'cache'),
        RSIAGENT_CODEX_RELAY_WORKSPACE=str(WORK / 'relay'), RSIAGENT_RUN_ID=TAG,
        CODEX_RELAY_APP_SERVER_BINARY=str(ROOT / 'runtime_runs/t024_official_smoke_20261014/current_app_server.sh'),
        WEBSITE_HOST_SUFFIX='site.hku.icu', OSWORLD_EVAL_SAVE_RAW_DIR=str(WORK / 'scoring_raw'))
    (WORK / 'empty_inference').mkdir()
    os.environ['CODEX_RELAY_CWD'] = str(WORK / 'empty_inference')
    from benchmarks.osworld.runtime import _install_paths
    _install_paths()
    from benchmarks.osworld.provider import prepare_checkpointable_docker_provider
    from desktop_env.desktop_env import DesktopEnv
    from desktop_env.evaluators.model_client import evaluate_with_model_guard
    from env.vm import VM
    from task_loader import load_task_config, resolve_task_json_path
    from llm.codex_relay import close
    prepare_checkpointable_docker_provider(cfg.verifier_execution_mode)
    path = resolve_task_json_path(task_id='task_035', base_dir='evaluation_examples', eval_version='v2')
    task = load_task_config(path, task_id='task_035', base_dir='evaluation_examples', eval_version='v2')
    live_instruction = str(getattr(task, 'instruction', None) or task['instruction'])
    if live_instruction != instruction:
        raise ValueError('Archived and current task instructions differ')
    env = DesktopEnv(provider_name='docker', action_space='pyautogui', os_type='Ubuntu',
        screen_size=(1920,1080), headless=True, require_a11y_tree=False,
        cache_dir=str(WORK / 'cache'), volume_size=60)
    grades = {}
    try:
        status('booting_grading_vm')
        env.reset(task_config=task)
        vm = VM(env)
        for label, artifact in [('baseline', source_file), ('candidate', target)]:
            vm.run_command('pkill -TERM -x soffice.bin || true', timeout=30)
            vm.push_file(str(artifact), GUEST)
            env.setup_controller.launch(['libreoffice', '--calc', GUEST])
            env.setup_controller._sleep_setup(3)
            status('official_scoring', artifact=label, model=cfg.model)
            raw = evaluate_with_model_guard(env.evaluate)
            score = float(raw.get('score', raw) if isinstance(raw, dict) else raw)
            grades[label] = score
            cache_file = WORK / 'cache/035/purchase_order_form.xlsx'
            if cache_file.exists():
                shutil.copy2(cache_file, WORK / f'official_{label}_readback.xlsx')
            dump(WORK / f'{label}_grading.json', dict(score=score, report=raw))
            status('official_score_received', artifact=label, score=score)
        result = dict(task='task_035', status='completed', baseline_score=grades['baseline'],
            historical_score=0.0, baseline_reproduced=abs(grades['baseline']) < 1e-12,
            candidate_score=grades['candidate'], improved=grades['candidate'] > grades['baseline'],
            full_score=grades['candidate'] >= 1.0, actor_model=cfg.model,
            manual_skill=True, attribution_calls=0, actor_executed=True,
            actor_mode='offline workspace file repair', restored_full_vm_snapshot=False,
            official_grader_unchanged=all(sha(p) == v for p,v in hashes.items()),
            logical_cell_changes=diff, source_artifact=str(source_file), candidate_artifact=str(target),
            elapsed_seconds=round(time.monotonic()-started,2), further_trials_started=False)
        dump(WORK / 'result.json', result)
        status('completed', baseline_score=grades['baseline'], candidate_score=grades['candidate'])
    finally:
        close()
        env.close()


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        dump(WORK / 'failure.json', dict(error=str(error), traceback=traceback.format_exc()))
        status('failed', error=str(error))
        raise
