#!/usr/bin/env python3
"""Restore archived T035 output and run native five-expert candidate trials.

No saved attribution, selected target, manual component or item-level feedback
is supplied. The host restores source files; only the Actor edits candidates.
"""
from dataclasses import asdict, fields, replace
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import shlex
import shutil
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
sys.path[:0] = [str(ROOT), str(BASE / 'OSWorld-V2')]
SOURCE = ROOT / 'results/task_035/seed0_rsi_scope82_relay_20261011_restart_task_035_retry_20261011_200456_192689'
ARCHIVE = BASE / 'OSWorld-V1/runtime_runs/rsi_scope82_relay_20261011_restart/task_035_retry_20261011_200456_192689/cache/035'
INPUT = ROOT / 'runtime_runs/t035_blind_archived_attribution_20261021_113702/input.json'
TAG = os.environ.get('RSIAGENT_CONTINUATION_TAG', 't035_five_experts_online_' + time.strftime('%Y%m%d_%H%M%S'))
OUTPUT = ROOT / 'results/task_035' / ('seed0_' + TAG)
WORK = ROOT / 'runtime_runs' / TAG
GUEST = '/home/user/Desktop/purchase_order_form.xlsx'
ACTOR_CONFIG = ROOT / 'config/osworld/mam_codex_relay_online.yaml'
MAM_CONFIG = ROOT / 'config/osworld/mam.parallel_experts_compatibility.json'
logging.basicConfig(level=logging.INFO, format='[%(levelname)s %(name)s] %(message)s')


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def status(stage, **values):
    dump(WORK / 'status.json', dict(stage=stage, timestamp=time.time(), **values))
    print(json.dumps(dict(stage=stage, **values), ensure_ascii=False), flush=True)


def workbook(data):
    import openpyxl
    book = openpyxl.load_workbook(io.BytesIO(data), data_only=False)
    return {'artifact': GUEST, 'sheets': [dict(name=s.title,
        dimensions=s.calculate_dimension(), merged_ranges=[str(r) for r in s.merged_cells.ranges],
        rows=[[dict(cell=c.coordinate,value=c.value,type=c.data_type) for c in row]
              for row in s.iter_rows()]) for s in book]}


def flatten_turns(original_iters):
    index = [dict(iter=i, origin='archived_original_execution', source=str(SOURCE/f'iter_{i:02d}'))
             for i in range(1,original_iters+1)]
    cursor = original_iters+1
    batch_roots = [OUTPUT/'candidate_batches'] + sorted(OUTPUT.glob('transport_resume_*/candidate_batches'))
    for batch in [b for root in batch_roots for b in sorted(root.glob('batch_*'))]:
        analysis=batch/'analysis.json'
        if analysis.exists():
            target=OUTPUT/f'iter_{cursor:02d}';target.mkdir(exist_ok=True)
            shutil.copy2(analysis,target/'analysis.json')
            resumed = batch.parent != OUTPUT/'candidate_batches'
            phase = 'same_experiment_queue_resumed' if resumed else 'five_expert_attribution'
            dump(target/'trace_meta.json',{'phase':phase})
            index.append(dict(iter=cursor,origin=phase,source=str(analysis)))
            cursor+=1
        for trial in sorted(batch.glob('trial_*'),key=lambda p:int(p.name.split('_')[-1])):
            groups=[]
            for method in [trial, *sorted(trial.glob('method_*'))]:
                groups += [('clarification',method/'clarification')]
                groups += [('actor',p) for p in sorted(method.glob('post_score/repair_*'))]
                groups += [('inspection_actor',p) for p in sorted(method.glob('inspection_actor*')) if p.is_dir()]
            for phase,group in groups:
                for turn in sorted(group.glob('iter_*'),key=lambda p:int(p.name[5:])):
                    target=OUTPUT/f'iter_{cursor:02d}'
                    shutil.copytree(turn,target)
                    dump(target/'continuation_origin.json',dict(phase=phase,source=str(turn)))
                    index.append(dict(iter=cursor,origin='new_online_'+phase,source=str(turn)))
                    cursor+=1
    dump(OUTPUT/'trajectory_index.json',index)
    return cursor-1


def main():
    if OUTPUT.exists() or WORK.exists():
        raise FileExistsError('Continuation directories must be fresh')
    old=json.loads((SOURCE/'result.json').read_text())
    assert old['score']==0.0 and old['iters']==21
    packet=json.loads(INPUT.read_text())
    source_file=ARCHIVE/'purchase_order_form.xlsx'
    template=ARCHIVE/'ad5425bc-c57b-5d5c-9223-1ab6c2be1485_purchase_order_form.xlsx'
    historical=json.loads(INPUT.with_name('manifest.json').read_text())['protected_sha256']
    backup=ROOT/'runtime_runs/t035_manual_delivery_skill_20261020_231554/actor_workspace'
    def identical_copy(original,candidates):
        expected=historical[str(original)]
        for path in (original,*candidates):
            if path.is_file() and sha(path)==expected:
                return path
        raise FileNotFoundError('No hash-identical historical artifact: '+str(original))
    source_file=identical_copy(source_file,[backup/'repair_backup/purchase_order_form.before.xlsx'])
    template=identical_copy(template,[backup/'input/original_template.xlsx'])
    protected={str(p):sha(p) for p in (source_file,template,
        BASE/'OSWorld-V2/evaluation_examples/task_class/task_035.py',
        BASE/'OSWorld-V2/desktop_env/evaluators/model_client.py')}
    shutil.copytree(SOURCE,OUTPUT)
    for name in ('result','grading','grading_checkpoint'):
        p=OUTPUT/(name+'.json')
        if p.exists():p.rename(OUTPUT/('original_'+name+'.json'))
    WORK.mkdir(parents=True)
    (WORK/'empty_inference').mkdir()
    os.environ.update(OSWORLD_FILE_BASE_URL=str(BASE/'osworld_v2_assets'),
        OSWORLD_DOCKER_VM_DIR=str(BASE/'v2_vm_clean2'),
        OSWORLD_DOCKER_VM_STATE_DIR=str(WORK/'vm_state'),
        OSWORLD_DOCKER_PORT_BASE=os.environ.get('RSIAGENT_CONTINUATION_PORT_BASE','44800'),
        RSIAGENT_VM_OWNER=TAG, OSWORLD_DOCKER_RUN_ID=TAG,
        RSIAGENT_ONLINE_WORK=str(WORK),RSIAGENT_OSWORLD_CACHE_DIR=str(WORK/'cache'),
        RSIAGENT_CODEX_RELAY_WORKSPACE=str(WORK/'relay'),RSIAGENT_RUN_ID=TAG,
        CODEX_RELAY_CWD=str(WORK/'empty_inference'),WEBSITE_HOST_SUFFIX='site.hku.icu',
        CODEX_RELAY_APP_SERVER_BINARY=str(ROOT/'runtime_runs/t024_official_smoke_20261014/current_app_server.sh'),
        OSWORLD_EVAL_SAVE_RAW_DIR=str(WORK/'scoring_raw'))
    from benchmarks.osworld.runtime import _install_paths
    _install_paths()
    from config.cc_switch import configure_runtime
    from config.settings import load
    from config.runtime_paths import normalize_verifier_config_paths
    from benchmarks.osworld.provider import prepare_checkpointable_docker_provider
    from benchmarks.osworld.actor_boundary import quarantine_actor_visible_evaluators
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
    from task_loader import load_task_config,resolve_task_json_path
    from llm.codex_relay import close
    cfg,route=configure_runtime(load(str(ACTOR_CONFIG)))
    if cfg.model!='gpt-6.1-sol' or route['kind'] not in ('official_chatgpt','official_api'):
        raise ValueError('This run requires the official gpt-6.1-sol route')
    normalize_verifier_config_paths(cfg,ROOT)
    settings=replace(MAMConfig.load(str(MAM_CONFIG)),model=cfg.model)
    assert settings.attribution_compatibility_expert_enabled and settings.attribution_mode=='parallel_experts'
    assert not settings.memory_candidate_path and not settings.seed_library_enabled
    dump(WORK/'mam_config.json',asdict(settings))
    dump(WORK/'launch.json',dict(task='task_035',source_run=str(SOURCE),source_artifact=str(source_file),
        source_sha256=sha(source_file),output=str(OUTPUT),route=route,
        actor_max_iters=cfg.max_iters,wall_clock_secs=cfg.wall_clock_secs,
        actor_config=str(ACTOR_CONFIG),mam_config=str(MAM_CONFIG),protected_sha256=protected,
        restored_scope='Saved workbook restored into fresh VM, not an original full VM snapshot.',
        prior_attribution_reused=False,prewritten_components_supplied=False,
        item_level_feedback_supplied=False,hidden_ground_truth_supplied=False))
    prepare_checkpointable_docker_provider(cfg.verifier_execution_mode)
    task=load_task_config(resolve_task_json_path(task_id='task_035',base_dir='evaluation_examples',eval_version='v2'),
        task_id='task_035',base_dir='evaluation_examples',eval_version='v2')
    instruction=str(task.instruction)
    assert instruction==packet['instruction']
    env=DesktopEnv(provider_name='docker',action_space='pyautogui',os_type='Ubuntu',
        screen_size=(1920,1080),headless=True,require_a11y_tree=False,cache_dir=str(WORK/'cache'),volume_size=60)
    completed=False
    try:
        status('booting_fresh_vm',output=str(OUTPUT),model=cfg.model)
        env.reset(task_config=task)
        vm=VM(env)
        vm.run_command('pkill -TERM -x soffice.bin || true',timeout=30)
        vm.push_file(str(source_file),GUEST)
        data=env.controller.get_file(GUEST)
        if not data or hashlib.sha256(data).hexdigest()!=sha(source_file):
            raise RuntimeError('Restored artifact hash mismatch')
        sources='/home/user/Desktop/continuation_sources'
        vm.push_file(str(template),sources+'/original_template.xlsx')
        history_source=WORK/'historical_observations.txt'
        history_source.write_text('\n\n'.join('Iteration '+str(e.get('iters'))+'\n'+e.get('stdout','')
            for e in packet['events'] if e.get('kind')=='program'))
        vm.push_file(str(history_source),sources+'/historical_observations.txt')
        profile='file:///tmp/t035-continuation-office-profile'
        accept='socket,host=127.0.0.1,port=2002;urp;StarOffice.ServiceManager'
        vm.run_command('nohup libreoffice --calc --accept='+shlex.quote(accept)+
            ' -env:UserInstallation='+shlex.quote(profile)+' '+shlex.quote(GUEST)+
            ' >/tmp/t035-continuation-calc.log 2>&1 &',timeout=30)
        env.setup_controller._sleep_setup(3)
        status('initial_official_scoring')
        report=evaluate_with_model_guard(env.evaluate)
        baseline=float(report.get('score',report) if isinstance(report,dict) else report)
        restored=env.controller.get_file(GUEST)
        dump(OUTPUT/'restored_baseline.json',dict(score=baseline,expected_score=old['score'],
            byte_hash_before_editor=sha(source_file),byte_hash_after_editor=hashlib.sha256(restored).hexdigest(),
            restored_full_vm_snapshot=False))
        if baseline!=old['score']:
            raise RuntimeError('Restored baseline did not reproduce 0.0: '+str(baseline))
        status('baseline_confirmed',score=baseline)
        quarantine_actor_visible_evaluators(vm)
        handoff=LibreOfficeArtifactHandoff(vm,GUEST)
        controller=Controller(instruction,vm,cfg,OUTPUT/'mam',settings)
        events=list(packet['events'])
        events.append(dict(kind='program',iters=21,code='Read the current restored workbook without editing.',
            stdout=json.dumps(workbook(restored),ensure_ascii=False),exit_code=0,infra_fail=False))
        controller.events.extend(events)
        controller.post_score_history=list(events)
        controller.last_iters=old['iters']
        history=json.loads((SOURCE/'transcript.json').read_text())['messages']
        history=[dict(row) for row in history]
        assert len(history)%2==0 and history[-2]['role']=='user'
        history[-2]['content']+=('\n\n[Host continuation environment notice]\n'
            'The archived saved workbook is restored at '+GUEST+' in a fresh VM. '
            'This is not a restored full browser session or a replay of old actions. '
            'The original template and historical tool observations are available in '+sources+'. '
            'Historical file paths and images may no longer exist; inspect the current environment when needed. '
            'Recorded interpretations are not task requirements. Continue the original task.')
        result=LoopResult(**{f.name:old[f.name] for f in fields(LoopResult) if f.name in old})
        session=dict(controller=controller,config=cfg,verifier_sessions={},
            runtime_state=dict(active_history=history,active_cfg=cfg),candidate_checkpoint_scope='guest_local',
            candidate_host_state=env.user_simulator,candidate_artifact_sync=handoff.sync,
            candidate_artifact_paths=[GUEST],
            historical_actor_observations=sources+'/historical_observations.txt',
            candidate_artifact_observer=lambda candidate:json.dumps(workbook(env.controller.get_file(GUEST)),
                ensure_ascii=False,sort_keys=True))
        budget=AgentBudget(time.time()+cfg.wall_clock_secs)
        def evaluate():
            status('official_candidate_scoring',actor_iters=controller.last_iters)
            return evaluate_with_model_guard(env.evaluate)
        def prepare_actor():
            handoff.prepare()
            quarantine_actor_visible_evaluators(vm)
        status('five_expert_online_continuation_started',score=baseline)
        result,history,summary,final_report,post=run_post_score_repairs(instruction,vm,cfg,
            ArtifactSink(str(OUTPUT)),result,history,report,session,budget,evaluate=evaluate,
            ask_user=env.user_simulator.respond if env.user_simulator is not None else None,
            prepare_actor=prepare_actor)
        score=float(final_report.get('score',final_report) if isinstance(final_report,dict) else final_report)
        count=flatten_turns(old['iters'])
        dump(OUTPUT/'continuation_transcript.json',dict(messages=history))
        dump(OUTPUT/'grading.json',dict(status='complete',score=score,restored_baseline_score=baseline))
        dump(OUTPUT/'result.json',dict(task='task_035',seed=0,tag=TAG,score=score,status=result.status,
            iters=count,actor_iters=result.iters,original_actor_iters=old['iters'],mam=summary,
            post_score_repair=post,actual_actor_continuation=True,five_experts_enabled=True,
            prior_attribution_reused=False,protected_files_unchanged=all(sha(Path(p))==h for p,h in protected.items())))
        completed=True
        status('completed',score=score,result=str(OUTPUT/'result.json'))
    finally:
        close()
        if completed:
            env.close()
        else:
            dump(OUTPUT/'recovery.json',dict(status='incomplete',vm_preserved=True,work=str(WORK)))


if __name__=='__main__':
    try:
        main()
    except BaseException as error:
        dump(WORK/'failure.json',dict(error=str(error),traceback=traceback.format_exc()))
        status('failed',error=str(error))
        raise
