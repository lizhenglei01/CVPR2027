#!/usr/bin/env python3
"""Restore the archived T029 deliverable, then run native online MAM repairs.

Archives the original 20 steps alongside real VM continuation. No prior
attribution, target mark, generated Skill or item-level feedback is supplied.
"""
from dataclasses import fields, replace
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
SOURCE = ROOT / 'results/task_029/seed0_t029_full_online_gpt61_mam_20261018_140606'
HISTORICAL = ROOT / 'runtime_runs/t029_full_online_gpt61_mam_20261018_140606'
CHECKLIST = HISTORICAL / 'cache/029/QA_CHECKLIST.md'
TAG = os.environ.get('RSIAGENT_CONTINUATION_TAG', 't029_online_continuation_' + time.strftime('%Y%m%d_%H%M%S'))
OUTPUT = ROOT / 'results/task_029' / ('seed0_' + TAG)
WORK = ROOT / 'runtime_runs' / TAG
VM_STATE = Path(os.environ.get('RSIAGENT_CONTINUATION_VM_STATE',
                              str(Path('/media/lzl/Data/rsiagent_vm') / TAG)))
RESUME = os.environ.get('RSIAGENT_CONTINUATION_RESUME') == '1'
REPLAY_ANALYSIS = os.environ.get('RSIAGENT_CONTINUATION_ANALYSIS', '').strip()
STOP_UNLESS_TARGET_FIRST = os.environ.get('RSIAGENT_CONTINUATION_REQUIRE_TARGET_FIRST') == '1'
RANK_TARGET = os.environ.get('RSIAGENT_CONTINUATION_RANK_TARGET', '')
logging.basicConfig(level=logging.INFO, format='[%(levelname)s %(name)s] %(message)s')
log = logging.getLogger('t029.continuation')


class RankingBoundaryStop(BaseException):
    """Host experiment boundary; never becomes evidence or task feedback."""


def target_ranking(attribution, queue, target):
    criterion_id = 'criterion_' + hashlib.sha256(target.strip().encode()).hexdigest()[:16]
    ids = {row.get('opposite_candidate_id') for row in attribution.get('criterion_reviews', [])
           if isinstance(row, dict) and (
               row.get('criterion_id') == criterion_id or any(
                   isinstance(row.get(key), str) and row[key].strip().rstrip('.') == target.strip().rstrip('.')
                   for key in ('requested_property', 'target')))}
    ranks = [index for index, row in enumerate(queue, 1) if row.get('id') in ids]
    return {'target': target, 'target_candidate_ids': [row['id'] for row in queue if row.get('id') in ids],
            'target_ranks': ranks, 'continue_actor': bool(ranks and ranks[0] == 1),
            'reason': ('target_first' if ranks and ranks[0] == 1 else
                       'target_not_first' if ranks else 'target_not_in_admitted_queue')}


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def status(stage, **values):
    write_json(WORK / 'status.json', dict(stage=stage, timestamp=time.time(), **values))
    print(stage, values, flush=True)


def score_of(report):
    return float(report.get('score', report) if isinstance(report, dict) else report)


def read_checklist(vm):
    trace = vm.run_script('python',
        'import pathlib,json,hashlib\np=pathlib.Path("/home/user/Desktop/QA_CHECKLIST.md")\n'
        'b=p.read_bytes()\nprint(json.dumps({"sha256":hashlib.sha256(b).hexdigest(),'
        '"bytes":len(b),"text":b.decode("utf-8")}))', timeout=60)
    if trace.exit_code or trace.infra_fail:
        raise RuntimeError('Cannot read the saved checklist: ' + trace.stdout[-500:])
    value, _ = json.JSONDecoder().raw_decode(trace.stdout.lstrip())
    return value


def flatten_turns():
    """Index copied historical steps and native continuation artifacts together."""
    index = [{'iter': i, 'origin': 'archived_original_execution',
              'source': str(SOURCE / f'iter_{i:02d}')}
             for i in range(1, 21)]
    cursor = 21
    for batch in sorted((OUTPUT / 'candidate_batches').glob('batch_*')):
        analysis = batch / 'analysis.json'
        if analysis.exists():
            dst = OUTPUT / f'iter_{cursor:02d}'
            dst.mkdir()
            shutil.copy2(analysis, dst / 'analysis.json')
            write_json(dst / 'trace_meta.json', {'phase': 'mam_attribution'})
            index.append({'iter': cursor, 'origin': 'new_online_attribution',
                          'native_source': str(analysis.parent)})
            cursor += 1
        for candidate in sorted(batch.glob('trial_*'), key=lambda p: int(p.name.split('_')[-1])):
            groups = [('task_user_clarification', candidate / 'clarification')]
            groups.extend(('new_online_actor', p) for p in sorted(candidate.glob('post_score/repair_*')))
            groups.extend(('new_online_actor_inspection', p)
                          for p in sorted(candidate.glob('inspection_actor*')) if p.is_dir())
            for phase, stage in groups:
                for turn in sorted(stage.glob('iter_*'), key=lambda p: int(p.name[5:])):
                    dst = OUTPUT / f'iter_{cursor:02d}'
                    shutil.copytree(turn, dst)
                    write_json(dst / 'continuation_origin.json', dict(
                        phase=phase, native_source=str(turn), batch=batch.name, candidate=candidate.name))
                    index.append({'iter': cursor, 'origin': phase, 'native_source': str(turn)})
                    cursor += 1
    write_json(OUTPUT / 'trajectory_index.json', index)
    return cursor - 1


def main():
    if RESUME and REPLAY_ANALYSIS:
        raise ValueError('An archived attribution replay cannot also resume a prior run')
    replay_analysis = None
    if REPLAY_ANALYSIS:
        replay_path = Path(REPLAY_ANALYSIS).resolve(strict=True)
        replay_analysis = json.loads(replay_path.read_text())
        if not isinstance(replay_analysis, dict) or not replay_analysis.get('hypothesis_queue'):
            raise ValueError('Archived attribution replay requires a nonempty hypothesis queue')
    if not RESUME and any(p.exists() for p in (OUTPUT, WORK, VM_STATE)):
        raise FileExistsError('Continuation paths must be fresh')
    old = json.loads((SOURCE / 'result.json').read_text())
    assert old['score'] == 0.9696969696969697 and old['iters'] == 20
    resumed_analysis = None
    resumed_state = None
    resumed_started = None
    if RESUME:
        recovery = json.loads((OUTPUT / 'recovery.json').read_text())
        assert recovery['error'] == 'initial_history must contain complete user/assistant pairs'
        resumed_state = json.loads((OUTPUT / 'mam/state.json').read_text())
        assert resumed_state['actor_iters'] == 20
        assert not any(row.get('execution_started') for row in resumed_state['candidate_validation_history'])
        resumed_analysis = json.loads((OUTPUT / 'candidate_batches/batch_001/analysis.json').read_text())
        resumed_started = json.loads((WORK / 'status.json').read_text())['timestamp']
        (OUTPUT / 'candidate_batches').rename(OUTPUT / 'pre_actor_history_format_error_candidate_batches')
        (OUTPUT / 'recovery.json').rename(OUTPUT / 'history_format_error_recovery.json')
    else:
        shutil.copytree(SOURCE, OUTPUT)
        for name in ('result', 'grading', 'grading_checkpoint', 'transcript'):
            path = OUTPUT / (name + '.json')
            if path.exists():
                path.rename(OUTPUT / ('original_' + name + '.json'))
        for name in ('mam', 'verifier_agent', 'fresh_chain'):
            path = OUTPUT / name
            if path.exists():
                path.rename(OUTPUT / ('original_' + name))
        WORK.mkdir(parents=True)
        VM_STATE.mkdir(parents=True)
    os.environ.update(
        OSWORLD_FILE_BASE_URL=str(ROOT.parent / 'osworld_v2_assets'),
        OSWORLD_DOCKER_VM_DIR=str(ROOT.parent / 'v2_vm_clean2'),
        OSWORLD_DOCKER_VM_STATE_DIR=str(VM_STATE),
        OSWORLD_DOCKER_PORT_BASE=os.environ.get('RSIAGENT_CONTINUATION_PORT_BASE', '42000'),
        RSIAGENT_VM_OWNER=TAG, OSWORLD_DOCKER_RUN_ID=TAG,
        RSIAGENT_ONLINE_WORK=str(WORK), RSIAGENT_OSWORLD_CACHE_DIR=str(WORK / 'cache'),
        RSIAGENT_CODEX_RELAY_WORKSPACE=str(WORK / 'relay'), RSIAGENT_RUN_ID=TAG,
        CODEX_RELAY_APP_SERVER_BINARY=str(ROOT / 'runtime_runs/t024_official_smoke_20261014/current_app_server.sh'),
        WEBSITE_HOST_SUFFIX='site.hku.icu')
    (WORK / 'empty_inference').mkdir(exist_ok=True)
    os.environ['CODEX_RELAY_CWD'] = str(WORK / 'empty_inference')
    from benchmarks.osworld.runtime import _install_paths
    _install_paths()
    from benchmarks.osworld.provider import prepare_checkpointable_docker_provider
    from benchmarks.osworld.actor_boundary import quarantine_actor_visible_evaluators
    from config.settings import load
    from config.cc_switch import configure_runtime
    from config.runtime_paths import normalize_verifier_config_paths
    from core.loop import LoopResult
    from core.run_budget import AgentBudget
    from core.trace import ArtifactSink
    from desktop_env.desktop_env import DesktopEnv
    from desktop_env.evaluators.model_client import evaluate_with_model_guard
    from env.vm import VM
    from mam.controller import Controller
    from mam.adapters import ModelAdapter
    from mam.offline import artifact_events, instruction_from_run
    from mam.runtime import run_post_score_repairs
    from mam.types import MAMConfig
    from task_loader import load_task_config, resolve_task_json_path
    from llm.codex_relay import close
    import yaml

    historical_launch = json.loads((HISTORICAL / 'launch.json').read_text())
    command = historical_launch['command']
    effective_iters = int(command[command.index('--max-iters')+1])
    effective_secs = int(command[command.index('--time-limit')+1])
    effective_rounds = int(command[command.index('--total-round-limit')+1])
    cfg, route = configure_runtime(load(str(HISTORICAL / 'actor_config.yaml')))
    model_override = os.environ.get('RSIAGENT_CONTINUATION_MODEL', '').strip()
    if model_override:
        if route['kind'] not in ('official_chatgpt', 'official_api'):
            raise ValueError('This experiment requires the selected official provider')
        live_default = route['model']
        values = {'model': model_override}
        for name in ('verifier_model', 'vision_model', 'escalation_model'):
            if getattr(cfg, name, '') and getattr(cfg, name) != 'self':
                values[name] = model_override
        cfg = replace(cfg, **values)
        os.environ.update(RSIAGENT_CODEX_MODEL=model_override,
                          OSWORLD_USER_SIM_MODEL=model_override,
                          OSWORLD_EVAL_MODEL_NAME=model_override)
        route = {**route, 'model': model_override, 'cc_switch_default_model': live_default,
                 'model_selection': 'explicit_user_run_override'}
    cfg = replace(cfg, max_iters=effective_iters, wall_clock_secs=effective_secs)
    normalize_verifier_config_paths(cfg, ROOT)
    mam_config = replace(MAMConfig.load(HISTORICAL / 'mam_config.json'), model=cfg.model)
    assert not mam_config.memory_candidate_path and not mam_config.seed_library_enabled
    assert not mam_config.memory_library_roots
    write_json(WORK / 'mam_config.json', mam_config.__dict__)
    (WORK / 'actor_config.yaml').write_text(yaml.safe_dump(cfg.__dict__, allow_unicode=True, sort_keys=False))
    protected = [CHECKLIST, OSWORLD / 'evaluation_examples/task_class/task_029.py',
                 OSWORLD / 'desktop_env/evaluators/metrics/general.py']
    protected_hashes = {str(p): sha(p) for p in protected}
    write_json(WORK / ('resume_launch.json' if RESUME else 'launch.json'), dict(task='task_029', source=str(SOURCE),
        source_checklist=str(CHECKLIST), source_sha256=sha(CHECKLIST), baseline=old['score'],
        output=str(OUTPUT), vm_state=str(VM_STATE), route=route,
        source_actor_iters=20, actor_max_iters=effective_iters,
        continuation_wall_clock_secs=effective_secs, continuation_role_rounds=effective_rounds,
        prior_runtime_clock_resumed=False,
        restored_scope='Saved checklist restored to fresh task VM; browser storage/session not restored.',
        archived_actions_reexecuted=False, archived_attribution_reused=bool(replay_analysis),
        archived_attribution_source=str(replay_path) if replay_analysis else None,
        prewritten_components_supplied=False, hidden_item_feedback_supplied=False,
        protected_sha256=protected_hashes))
    write_json(WORK / 'host_rank_policy.json', dict(enabled=STOP_UNLESS_TARGET_FIRST,
        target=RANK_TARGET, exposed_to_attribution_model=False,
        official_model=cfg.model,
        port_base=os.environ['OSWORLD_DOCKER_PORT_BASE']))
    prepare_checkpointable_docker_provider(cfg.verifier_execution_mode)
    if RESUME:
        from desktop_env.providers.docker.provider import DockerProvider
        def attach_owned_provider(provider, *args, **kwargs):
            container = provider.client.containers.get('osworld-' + TAG)
            container.reload()
            assert container.status == 'running'
            assert container.labels.get('rsiagent.owner') == TAG
            ports = container.attrs['NetworkSettings']['Ports']
            provider.container = container
            provider.server_port = int(ports['5000/tcp'][0]['HostPort'])
            provider.chromium_port = int(ports['9222/tcp'][0]['HostPort'])
            provider.vnc_port = int(ports['8006/tcp'][0]['HostPort'])
            provider.vlc_port = int(ports['8080/tcp'][0]['HostPort'])
            provider._checkpoint_state_dir = VM_STATE
            provider._qmp_socket_dir = Path(next(m['Source'] for m in container.attrs['Mounts']
                                                if m['Destination'] == '/qmp'))
            provider._wait_for_vm_api()
        DockerProvider.start_emulator = attach_owned_provider
    task_file = resolve_task_json_path(task_id='task_029', base_dir='evaluation_examples', eval_version='v2')
    task = load_task_config(task_file, task_id='task_029', base_dir='evaluation_examples', eval_version='v2')
    instruction = str(getattr(task, 'instruction', None) or task['instruction'])
    assert instruction == instruction_from_run(SOURCE)
    status('attaching_preserved_vm' if RESUME else 'booting_fresh_vm', output=str(OUTPUT), model=cfg.model)
    env = DesktopEnv(provider_name='docker', action_space='pyautogui', os_type='Ubuntu',
        screen_size=(1920,1080), headless=True, require_a11y_tree=False,
        cache_dir=str(WORK / 'cache'), volume_size=60)
    completed = False
    try:
        if RESUME:
            env._set_task_info(task)
            env.is_environment_used = True
        else:
            env.reset(task_config=task)
        vm = VM(env)
        # Close the setup editor before externally replacing its blank document.
        if not RESUME:
            vm.run_command('pkill -TERM -x code || true', timeout=30)
            vm.push_file(str(CHECKLIST), '/home/user/Desktop/QA_CHECKLIST.md')
        observed = read_checklist(vm)
        assert observed['sha256'] == sha(CHECKLIST)
        env.setup_controller.launch(['code', '/home/user/Desktop/QA_CHECKLIST.md'])
        env.setup_controller._sleep_setup(3)
        status('restored_checklist', sha256=observed['sha256'])
        report = evaluate_with_model_guard(env.evaluate)
        baseline = score_of(report)
        after = read_checklist(vm)
        assert after['sha256'] == observed['sha256'], 'Initial grading overwrote the restored checklist'
        write_json(OUTPUT / 'restored_baseline.json', dict(score=baseline,
            expected_score=old['score'], checksum=after['sha256'], restored_vm_snapshot=False))
        if abs(baseline-old['score']) > 1e-12:
            raise RuntimeError(f'Restored official score differs: {baseline}')
        status('baseline_confirmed', score=baseline)
        quarantine_actor_visible_evaluators(vm)
        controller = Controller(instruction, vm, cfg, OUTPUT / 'mam', mam_config)
        class RecordingModel(ModelAdapter):
            ranking_checked = False

            def check_ranking(self, attribution, queue):
                if not STOP_UNLESS_TARGET_FIRST or self.ranking_checked:
                    return
                if not RANK_TARGET:
                    raise ValueError('A host ranking target is required')
                self.ranking_checked = True
                audit = target_ranking(attribution, queue, RANK_TARGET)
                write_json(WORK / 'rank_gate.json', audit)
                write_json(OUTPUT / 'rank_gate/analysis.json', attribution)
                write_json(OUTPUT / 'rank_gate/queue.json', queue)
                status('ranking_checked', **audit)
                if not audit['continue_actor']:
                    raise RankingBoundaryStop(audit['reason'])

            def route_attribution(self, router_prompt, data):
                self.ranking_checked = False
                routed, attribution = super().route_attribution(router_prompt, data)
                self.check_ranking(attribution, routed.get('hypothesis_queue', []))
                return routed, attribution

            def classify_candidate_hypothesis(self, data, attribution, queue):
                self.check_ranking(attribution, queue)
                return super().classify_candidate_hypothesis(data, attribution, queue)

            def classify_supported_attribution(self, data, attribution):
                self.check_ranking(attribution, [])
                return super().classify_supported_attribution(data, attribution)

            def json(self, system, data, role):
                directory = WORK / 'model_requests'
                directory.mkdir(exist_ok=True)
                number = len(list(directory.glob('request_*.json'))) + 1
                write_json(directory / f'request_{number:03d}.json',
                           dict(role=role, system=system, data=data))
                status('model_call', role=role, request=number)
                response = super().json(system, data, role)
                write_json(directory / f'response_{number:03d}.json', response)
                return response
        controller.model = RecordingModel(cfg.model, cfg, controller.budget)
        controller.memory.model = controller.skill.model = controller.model
        if resumed_state:
            b = resumed_state['budget']
            controller.budget.calls = b['mam_llm_calls']
            controller.budget.diagnoses = b['diagnosis_attempts']
            controller.budget.completed_diagnoses = b['diagnoses_completed']
            controller.budget.diagnosis_seconds = b['diagnosis_seconds']
            controller.candidate_validation_history = resumed_state['candidate_validation_history']
            write_json(WORK / 'pre_resume_usage.json', b)
        events = artifact_events(SOURCE)
        for event in events:
            if event.get('kind') == 'look':
                text = event.pop('observation', '')
                if 'VISION TOOL REPORT:' in text:
                    event['source_observation'] = text.split('VISION TOOL REPORT:',1)[1].split(
                        'Treat this report as your observation',1)[0].strip()
                else:
                    event['source_observation'] = text
        events.append(dict(kind='program', iters=20, code='Read the current restored deliverable.',
            stdout='CURRENT RESTORED DELIVERABLE:\n'+observed['text'], exit_code=0, infra_fail=False))
        controller.events.extend(events)
        controller.post_score_history = list(events)
        controller.last_iters = 20
        transcript = json.loads((SOURCE / 'transcript.json').read_text())
        history = transcript['messages']
        result = LoopResult(**{f.name: old[f.name] for f in fields(LoopResult) if f.name in old})
        sink = ArtifactSink(str(OUTPUT))

        def persist_check(**kwargs):
            value = read_checklist(vm)
            return dict(ok=True, status='verified_on_disk', sha256=value['sha256'], bytes=value['bytes'])

        session = dict(controller=controller, config=cfg, verifier_sessions={},
            runtime_state=dict(active_history=history, active_cfg=cfg),
            candidate_checkpoint_scope='guest_local', candidate_host_state=env.user_simulator,
            candidate_artifact_sync=persist_check,
            candidate_artifact_observer=lambda candidate: read_checklist(vm)['sha256'])
        if resumed_analysis or replay_analysis:
            session['candidate_batch_analysis'] = resumed_analysis or replay_analysis
        budget = AgentBudget((resumed_started if RESUME else time.time())+cfg.wall_clock_secs,
                             rounds=effective_rounds)
        if resumed_state:
            budget.turns = resumed_state['budget']['mam_llm_calls']
        # Tell the Actor only what was restored, without suggesting any answer.
        history = [dict(row) for row in history]
        assert len(history) % 2 == 0 and history[-2]['role'] == 'user'
        history[-2]['content'] += ('\n\n[Host continuation environment notice]\n'
            'The saved QA_CHECKLIST.md has been restored '
            'to a fresh task VM. The website is running again. Historical browser '
            'tabs, storage, screenshots and intermediate files were not restored; '
            'inspect current state when those are needed. Preserve the original task.')
        session['runtime_state']['active_history'] = history
        status('native_online_mam_continuation_started', score=baseline)
        result, history, mam_summary, final_report, post_score = run_post_score_repairs(
            instruction, vm, cfg, sink, result, history, report, session, budget,
            evaluate=lambda: evaluate_with_model_guard(env.evaluate),
            ask_user=(env.user_simulator.respond if env.user_simulator is not None else None),
            prepare_actor=lambda: quarantine_actor_visible_evaluators(vm))
        final_readback = read_checklist(vm)
        (WORK / 'final_QA_CHECKLIST.md').write_text(final_readback['text'])
        last_iter = flatten_turns()
        sink.save_transcript(transcript.get('system',''), history)
        score = score_of(final_report)
        write_json(OUTPUT / 'grading.json', dict(status='complete', score=score, restored_baseline_score=baseline))
        write_json(OUTPUT / 'result.json', dict(task='task_029', seed=0, tag=TAG,
            model=cfg.model, score=score, status=result.status, iters=last_iter,
            actor_iters=result.iters, original_actor_iters=20, post_score_repair=post_score,
            mam=mam_summary, actual_actor_continuation=True, source_run=str(SOURCE),
            restored_baseline_score=baseline, restored_complete_vm_snapshot=False,
            archived_attribution_reused=bool(replay_analysis),
            prewritten_components_supplied=False,
            protected_sources_and_grader_unchanged=all(sha(p)==v for p,v in protected_hashes.items())))
        completed = True
        status('completed', score=score, output=str(OUTPUT))
    except RankingBoundaryStop as exc:
        audit = json.loads((WORK / 'rank_gate.json').read_text())
        archived_iters = flatten_turns()
        write_json(OUTPUT / 'result.json', dict(task='task_029', seed=0, tag=TAG,
            model=cfg.model, status='stopped_rank_gate', stop_reason=str(exc),
            restored_baseline_score=baseline, score=baseline,
            score_semantics='Confirmed baseline only; no trial submitted after the rejected ranking.',
            final_candidate_score=None, ranking=audit, iters=archived_iters,
            original_actor_iters=20, prewritten_components_supplied=False,
            protected_sources_and_grader_unchanged=all(sha(p)==v for p,v in protected_hashes.items())))
        completed = True
        status('stopped_rank_gate', **audit, baseline_score=baseline)
    except BaseException as exc:
        write_json(OUTPUT / 'recovery.json', dict(status='incomplete', vm_preserved=True,
            error=str(exc), work=str(WORK)))
        status('incomplete', error=str(exc))
        raise
    finally:
        close()
        if completed or STOP_UNLESS_TARGET_FIRST:
            env.close()
        else:
            log.error('Preserving this run VM for recovery; no other VM touched.')


if __name__ == '__main__':
    main()
