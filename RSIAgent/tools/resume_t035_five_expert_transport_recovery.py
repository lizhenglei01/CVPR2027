#!/usr/bin/env python3
"""Resume this experiment's preserved VM and pending native candidate queue."""
import os
os.environ['RSIAGENT_CONTINUATION_TAG'] = 't035_five_experts_online_20261021_205956'
import continue_t035_five_experts_from_archive as original
from copy import deepcopy
from dataclasses import fields, replace
import hashlib
import json
from pathlib import Path
import time

ROOT, WORK, OUTPUT, TAG = original.ROOT, original.WORK, original.OUTPUT, original.TAG
RESUME = OUTPUT / 'transport_resume_001'


def read(path):
    return json.loads(path.read_text())


def main():
    assert not RESUME.exists(), 'Use a fresh recovery stage, never overwrite a prior one'
    RESUME.mkdir()
    os.environ.update(OSWORLD_FILE_BASE_URL=str(original.BASE/'osworld_v2_assets'),
        OSWORLD_DOCKER_VM_DIR=str(original.BASE/'v2_vm_clean2'),
        OSWORLD_DOCKER_VM_STATE_DIR=str(WORK/'vm_state'),
        OSWORLD_DOCKER_PORT_BASE='44800', RSIAGENT_VM_OWNER=TAG, OSWORLD_DOCKER_RUN_ID=TAG,
        RSIAGENT_ONLINE_WORK=str(WORK), RSIAGENT_OSWORLD_CACHE_DIR=str(WORK/'cache'),
        RSIAGENT_CODEX_RELAY_WORKSPACE=str(WORK/'relay_transport_resume'), RSIAGENT_RUN_ID=TAG,
        CODEX_RELAY_CWD=str(WORK/'empty_inference'), WEBSITE_HOST_SUFFIX='site.hku.icu',
        CODEX_RELAY_APP_SERVER_BINARY=str(ROOT/'runtime_runs/t024_official_smoke_20261014/current_app_server.sh'),
        OSWORLD_EVAL_SAVE_RAW_DIR=str(WORK/'scoring_raw_transport_resume'))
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
    from desktop_env.providers.docker.provider import DockerProvider
    from env.vm import VM
    from env.office_artifact_handoff import LibreOfficeArtifactHandoff
    from mam.controller import Controller
    from mam.runtime import run_post_score_repairs
    from mam.types import MAMConfig
    from task_loader import load_task_config, resolve_task_json_path
    from llm.codex_relay import close
    cfg, route = configure_runtime(load(str(original.ACTOR_CONFIG)))
    assert cfg.model == 'gpt-6.1-sol' and route['kind'] in ('official_api','official_chatgpt')
    normalize_verifier_config_paths(cfg, ROOT)
    settings = replace(MAMConfig.load(str(original.MAM_CONFIG)), model=cfg.model)
    prepare_checkpointable_docker_provider(cfg.verifier_execution_mode)

    def attach(provider, *args, **kwargs):
        container = provider.client.containers.get('osworld-' + TAG)
        container.reload()
        assert container.status == 'running' and container.labels.get('rsiagent.owner') == TAG
        ports = container.attrs['NetworkSettings']['Ports']
        provider.container = container
        for name, port in [('server_port','5000/tcp'),('chromium_port','9222/tcp'),
                           ('vnc_port','8006/tcp'),('vlc_port','8080/tcp')]:
            setattr(provider, name, int(ports[port][0]['HostPort']))
        provider._checkpoint_state_dir = WORK/'vm_state'
        provider._qmp_socket_dir = Path(next(m['Source'] for m in container.attrs['Mounts']
                                            if m['Destination'] == '/qmp'))
        provider._wait_for_vm_api()
    DockerProvider.start_emulator = attach
    task = load_task_config(resolve_task_json_path(task_id='task_035', base_dir='evaluation_examples',
        eval_version='v2'),task_id='task_035',base_dir='evaluation_examples',eval_version='v2')
    instruction = str(task.instruction)
    env = DesktopEnv(provider_name='docker', action_space='pyautogui', os_type='Ubuntu',
        screen_size=(1920,1080), headless=True, require_a11y_tree=False,
        cache_dir=str(WORK/'cache'),volume_size=60)
    completed = False
    try:
        env._set_task_info(task)
        env.is_environment_used = True
        vm = VM(env)
        artifact = env.controller.get_file(original.GUEST)
        expected = (WORK/'cache/035/purchase_order_form.xlsx').read_bytes()
        assert artifact and hashlib.sha256(artifact).digest() == hashlib.sha256(expected).digest(), \
            'Preserved VM no longer contains the last officially scored retained workbook'
        (RESUME/'retained_start.xlsx').write_bytes(artifact)
        original.status('resuming_preserved_vm', retained_score=0.5)
        state = read(OUTPUT/'mam/state.json')
        prior_cost = state['budget']
        original.dump(RESUME/'prior_runtime_state.json', state)
        batch = OUTPUT/'candidate_batches/batch_001'
        analysis = read(batch/'analysis.json')
        progress = read(batch/'progress.json')
        assert progress['retained_score'] == 0.5
        completed_ids = {t['candidate_id'] for t in progress['trials']
                         if t.get('status') == 'completed' and t.get('score_after_decision') is not None}
        analysis['hypothesis_queue'] = [c for c in analysis['hypothesis_queue']
                                        if c['id'] not in completed_ids]
        assert analysis['hypothesis_queue']
        original.dump(RESUME/'recovery_plan.json', dict(
            reused_same_experiment_attribution=True, new_attribution_calls=0,
            retained_score=0.5, completed_candidate_ids=sorted(completed_ids),
            remaining_candidate_ids=[c['id'] for c in analysis['hypothesis_queue']],
            original_order_preserved=True, prior_runtime_cost=prior_cost,
            transport_only_repair=True, grader_unchanged=True))
        controller = Controller(instruction, vm, cfg, OUTPUT/'mam', settings)
        mapping = {'calls':'mam_llm_calls','diagnoses':'diagnosis_attempts',
            'completed_diagnoses':'diagnoses_completed','evolutions':'evolution_attempts',
            'candidate_evolutions':'candidate_evolution_attempts','candidates_generated':'candidates_generated',
            'candidates_accepted':'candidates_gate_accepted','candidate_activations':'candidate_activations',
            'candidate_context_deliveries':'candidate_context_deliveries',
            'verification_seconds':'verification_seconds','diagnosis_seconds':'diagnosis_seconds',
            'evolution_seconds':'evolution_seconds','turns_by_role':'completed_turns_by_role'}
        for attr, key in mapping.items():
            setattr(controller.budget,attr,deepcopy(prior_cost[key]))
        controller.budget.started -= prior_cost['elapsed_seconds']
        events = read(original.INPUT)['events']
        logged = [json.loads(line) for line in (OUTPUT/'mam/events.jsonl').read_text().splitlines()]
        events += [row['event'] for row in logged if row.get('kind') == 'isolated_trial_observation']
        controller.candidate_validation_history = state['candidate_validation_history']
        controller.action_sequence = max([int(str(r.get('action_event_id','A0'))[1:])
            for r in logged if r.get('kind') == 'action_started'] or [0])
        controller.segment = max([r.get('segment',-1) for r in logged
                                  if r.get('kind') == 'actor_context_loaded'] or [-1])
        controller.last_iters = 85
        events.append(dict(kind='program',iters=85,code='Read preserved current workbook without editing.',
            stdout=json.dumps(original.workbook(artifact),ensure_ascii=False),exit_code=0,infra_fail=False))
        controller.post_score_history = events
        controller.events.extend(events)
        kept = batch/'trial_4/method_003/post_score'
        history = read(kept/'repair_001/transcript.json')['messages']
        before = read(OUTPUT/'mam/summary.json')
        evaluation = read(kept/'evaluation_001.json')
        result = LoopResult(status='candidate_submitted',iters=85,turns=85,
            programs_run=before['programs_run'],looks=before['look_requests'],
            inspections=evaluation['agent_result']['inspections'])
        handoff = LibreOfficeArtifactHandoff(vm, original.GUEST)
        session = dict(controller=controller, config=cfg,verifier_sessions={},
            candidate_batch_analysis=analysis,
            runtime_state=dict(active_history=history,active_cfg=cfg),candidate_checkpoint_scope='guest_local',
            candidate_host_state=env.user_simulator,candidate_artifact_sync=handoff.sync,
            candidate_artifact_paths=[original.GUEST],
            historical_actor_observations='/home/user/Desktop/continuation_sources/historical_observations.txt',
            candidate_artifact_observer=lambda candidate:json.dumps(original.workbook(
                env.controller.get_file(original.GUEST)),ensure_ascii=False,sort_keys=True))
        started = (WORK/'launch.json').stat().st_mtime
        budget = AgentBudget(started + cfg.wall_clock_secs)
        def evaluate():
            original.status('official_candidate_scoring',actor_iters=controller.last_iters,recovery=True)
            return evaluate_with_model_guard(env.evaluate)
        def prepare():
            handoff.prepare()
            quarantine_actor_visible_evaluators(vm)
        original.status('pending_candidates_resumed',score=0.5,candidates=len(analysis['hypothesis_queue']))
        result,history,summary,report,post = run_post_score_repairs(instruction,vm,cfg,
            ArtifactSink(str(RESUME)),result,history,0.5,session,budget,evaluate=evaluate,
            ask_user=env.user_simulator.respond if env.user_simulator is not None else None,
            prepare_actor=prepare)
        score = float(report.get('score',report) if isinstance(report,dict) else report)
        original.dump(RESUME/'continuation_transcript.json',dict(messages=history))
        original.dump(RESUME/'result.json',dict(score=score,status=result.status,iters=result.iters,
            mam=summary,post_score_repair=post,previous_phase_cost=prior_cost,
            request_usage_scope='request records in this summary cover the recovery phase; counters retain previous phase',
            restored_same_preserved_vm=True))
        timeline_iters = original.flatten_turns(21)
        original.dump(OUTPUT/'grading.json',dict(status='complete',score=score,restored_baseline_score=0.0))
        original.dump(OUTPUT/'result.json',dict(task='task_035',score=score,status=result.status,
            iters=timeline_iters,actor_iters=result.iters,original_actor_iters=21,actual_actor_continuation=True,
            five_experts_enabled=True,transport_recovery=str(RESUME/'result.json'),
            prior_attribution_reused=False,same_experiment_attribution_resumed=True,
            protected_files_unchanged=all(original.sha(Path(p))==h
                for p,h in read(WORK/'launch.json')['protected_sha256'].items())))
        completed=True
        original.status('completed',score=score,result=str(OUTPUT/'result.json'))
    finally:
        close()
        if completed:
            env.close()
        else:
            original.dump(RESUME/'recovery.json',dict(vm_preserved=True))


if __name__ == '__main__':
    main()
