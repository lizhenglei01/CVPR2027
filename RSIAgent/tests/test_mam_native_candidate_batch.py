"""The real post-score entry connects the scheduler to Actor, grading and restore."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import pytest

from config.settings import Config
from core.loop import LoopResult
from core.run_budget import AgentBudget, current_budget
from core.trace import ArtifactSink
from env.vm import Trace
from mam.controller import Controller
from mam.runtime import run_post_score_repairs
from mam.post_score_batch import existing_artifact_trial_prompt, run_candidate_batches
from mam.checkpoint import VMTaskCheckpoint
from mam.store import atomic_json
from mam.types import MAMConfig
from test_mam_candidate_direct_score import DirectEditVM, DIRECT_PROBE, DONE, program


def test_grouped_native_batch_hands_public_observations_to_next_actor(tmp_path):
    from mam.problem_schedule import ProblemProgress
    vm = BatchVM()
    vm.push_file = Mock(return_value=(True, ''))
    cfg = Config(model='scripted', max_iters=30, independent_verify=False,
                 strict_one_action=False, split_done_gate=False, done_witness_gates=False)
    c = Controller('Save the result.', vm, cfg, tmp_path/'mam',
                   MAMConfig(post_score_candidate_direct_score=True,
                             attribution_mode='parallel_experts'))
    group = {'id': 'shared-output', 'output_ids': ['part-a','part-b'],
             'candidate_output_ids': ['part-a','part-b']}
    queue = [dict(id=identity, statement='A possible output repair.',
                  problem_group=deepcopy(group), target_field='/tmp/result',
                  hypothesis_status='UNRESOLVED', validation_plan={'action':'Inspect the source.'},
                  trial_priority={'trial_mode':'inspect_existing', 'fact_dependency':'existing_artifact'})
             for identity in ['first','second']]
    session = dict(controller=c, config=cfg, verifier_sessions={},
                   runtime_state=dict(active_cfg=cfg, active_history=[]),
                   candidate_batch_analysis={'hypothesis_queue':queue, 'attribution':{}},
                   candidate_artifact_observer=lambda candidate: vm.field,
                   existing_artifact_max_variants=1, candidate_batch_max_batches=1)
    checkpoint=Checkpoint(vm,c,session)
    prompts=[]
    def chat(*messages,**kwargs):
        prompts.append(str(messages))
        return [program('select:new'),DONE,program('select:other'),DONE][len(prompts)-1]
    with patch('core.loop.chat',side_effect=chat):
        _,_,_,_,summary=run_candidate_batches(
            'Save the result.',vm,cfg,ArtifactSink(str(tmp_path/'run')),
            LoopResult(status='done',iters=3,turns=3),[],{'score':.2},session,
            AgentBudget(None,100),lambda:{'score':.4},checkpoint)
    assert summary['final_score']==.4
    assert len(summary['ranked_candidate_batches'][0]['trials'])==2
    vm.push_file.assert_called_once()
    path=Path(vm.push_file.call_args.args[0])
    shared=json.loads(path.read_text())
    assert shared['trials'][0]['public_observations']
    assert 'verified_complete_outputs' not in shared
    assert 'report' not in shared['trials'][0]
    assert any('Full public observations and trial history:' in p for p in prompts[2:])


def test_native_batch_uses_official_items_to_skip_alternatives_and_preserve_completed_parts(tmp_path):
    from test_mam_item_completion import INSTRUCTION, EVENTS, candidates, report
    vm=BatchVM();vm.push_file=Mock(return_value=(True,''))
    cfg=Config(model='scripted',max_iters=30,independent_verify=False,
               strict_one_action=False,split_done_gate=False,done_witness_gates=False)
    c=Controller(INSTRUCTION,vm,cfg,tmp_path/'mam',MAMConfig(
        post_score_candidate_direct_score=True,attribution_mode='parallel_experts'))
    c.post_score_history.extend(deepcopy(EVENTS))
    queue=candidates()
    for item in queue:
        item.update(target_field='/tmp/result',hypothesis_status='UNRESOLVED',
                    validation_plan={'action':'Inspect and test the available source.'},
                    trial_priority={'trial_mode':'inspect_existing','fact_dependency':'existing_artifact'})
    session=dict(controller=c,config=cfg,verifier_sessions={},
                 runtime_state=dict(active_cfg=cfg,active_history=[]),
                 candidate_batch_analysis={'hypothesis_queue':queue,'attribution':{}},
                 candidate_artifact_observer=lambda candidate:vm.field,
                 existing_artifact_max_variants=1,candidate_batch_max_batches=1)
    prompts=[]
    def chat(*messages,**kwargs):
        prompts.append(str(messages))
        return [program('select:new'),DONE,program('select:other'),DONE][len(prompts)-1]
    def evaluate():
        return report(title=1,beta=int(vm.field=='other'))
    with patch('core.loop.chat',side_effect=chat):
        _,_,_,observed,summary=run_candidate_batches(
            INSTRUCTION,vm,cfg,ArtifactSink(str(tmp_path/'run')),
            LoopResult(status='done',iters=3,turns=3),[],report(),session,
            AgentBudget(None,100),evaluate,Checkpoint(vm,c,session))
    batch=summary['ranked_candidate_batches'][0]
    assert [r['candidate_id'] for r in batch['trials']]==['title-one','counts']
    assert [r['candidate_id'] for r in batch['skipped_candidates']]==['title-two']
    assert len(prompts)==4 and observed['score']==1
    assert summary['item_level_completion_flags_entered_agent'] is True
    assert summary['item_score_values_or_descriptions_entered_agent'] is False
    assert 'SECRET EXPECTED ANSWER' not in ''.join(prompts)
    context=json.loads(Path(vm.push_file.call_args.args[0]).read_text())
    assert context['completed_targets']==['out.xlsx!Main.C4']
    assert context['pending_targets']==['out.xlsx!Main.C5']
    assert 'SECRET EXPECTED ANSWER' not in json.dumps(context)


class BatchVM(DirectEditVM):
    def run_script(self, lang, code, **kwargs):
        if code.startswith('select:'):
            self.field = code.split(':')[1]
            return Trace(stdout='Changed the saved result.', exit_code=0, secs=.01)
        return super().run_script(lang, code, **kwargs)


class Checkpoint:
    scope = 'test_vm_state_and_actor_context'

    def __init__(self, vm, controller, session):
        self.vm, self.controller, self.session = vm, controller, session
        self.restored = []

    def capture(self):
        return (self.vm.field, deepcopy(self.controller.store.active()),
                deepcopy(self.session['runtime_state']))

    def matches(self, token):
        return self.vm.field == token[0] and self.controller.store.active() == token[1]

    def restore(self, token):
        self.vm.field = token[0]
        atomic_json(self.controller.store.registry, token[1])
        self.session['runtime_state'] = deepcopy(token[2])
        self.controller.pending_direct_trial = self.controller.pending = None
        self.restored.append(token[0])

    def discard(self, token):
        pass


@pytest.mark.parametrize('failure', ['sync', 'scorer'])
def test_native_rollback_preserves_submitted_file_despite_handoff_failure(tmp_path, failure):
    vm = BatchVM()
    cfg = Config(model='scripted', max_iters=20, independent_verify=False,
                 strict_one_action=False, split_done_gate=False, done_witness_gates=False)
    c = Controller('Save the result.', vm, cfg, tmp_path/'mam',
                   MAMConfig(post_score_candidate_direct_score=True))
    candidate = dict(id='repair', statement='The saved label may need an update.',
        target_field='/tmp/result', hypothesis_status='UNRESOLVED',
        validation_plan={'action': 'Compare the source.'},
        trial_priority={'trial_mode':'inspect_existing', 'fact_dependency':'existing_artifact'})
    session = dict(controller=c, config=cfg, verifier_sessions={},
        runtime_state=dict(active_cfg=cfg, active_history=[]),
        candidate_batch_analysis={'hypothesis_queue':[candidate], 'attribution':{}},
        candidate_artifact_observer=lambda candidate: vm.field,
        candidate_artifact_paths=['/tmp/result'],
        candidate_artifact_reader=lambda path: vm.field.encode(),
        existing_artifact_max_variants=1, candidate_batch_max_batches=1)
    checkpoint = Checkpoint(vm, c, session)
    def sync(**kwargs):
        assert any(p.read_bytes() == b'new' for p in tmp_path.rglob('objects/*/result'))
        return {'ok': failure != 'sync', 'status': 'test_fault'}
    session['candidate_artifact_sync'] = sync
    scoring = Mock(side_effect=RuntimeError('official evaluation unavailable'))
    def run():
        return run_candidate_batches('Save the result.', vm, cfg, ArtifactSink(str(tmp_path/'run')),
            LoopResult(status='done', iters=3, turns=3), [], {'score':.2}, session,
            AgentBudget(None,100), scoring, checkpoint)
    with patch('core.loop.chat', side_effect=[program('select:new'),DONE]):
        if failure == 'scorer':
            with pytest.raises(RuntimeError, match='official evaluation unavailable'):
                run()
        else:
            run()
            scoring.assert_not_called()
    assert vm.field == 'old' and checkpoint.restored
    assert any(p.read_bytes() == b'new' for p in tmp_path.rglob('objects/*/result'))


@pytest.mark.parametrize('clobber_during_scoring', [False, True])
def test_existing_artifact_candidate_runs_actor_without_task_user(tmp_path, clobber_during_scoring):
    vm = BatchVM()
    cfg = Config(model='scripted', max_iters=20, independent_verify=False,
                 strict_one_action=False, split_done_gate=False, done_witness_gates=False)
    c = Controller('Save the result.', vm, cfg, tmp_path/'mam',
                   MAMConfig(post_score_candidate_direct_score=True))
    selected = dict(id='existing', statement='The saved label may be incomplete.',
                    target_field='/tmp/result: label 2', hypothesis_status='UNRESOLVED',
                    validation_plan={'action':'Inspect the supplied source.'},
                    trial_priority={'trial_mode':'inspect_existing',
                                    'fact_dependency':'existing_artifact'})
    session = dict(controller=c, config=cfg, verifier_sessions={},
                   runtime_state=dict(active_cfg=cfg, active_history=[]),
                   candidate_batch_analysis={'hypothesis_queue':[selected], 'attribution':{}},
                   candidate_artifact_observer=lambda candidate: vm.field,
                   existing_artifact_max_variants=1)
    checkpoint = Checkpoint(vm, c, session)
    evaluated = []

    def evaluate():
        evaluated.append(vm.field)
        score = 1.0 if vm.field == 'new' else .2
        if clobber_during_scoring:
            vm.field = 'old'
        return {'score': score}

    with patch('core.loop.chat', side_effect=[program('select:new'), DONE]) as actor:
        result, _, _, report, summary = run_candidate_batches(
            'Save the result.', vm, cfg, ArtifactSink(str(tmp_path/'run')),
            LoopResult(status='done', iters=3, turns=3), [], {'score':.2},
            session, AgentBudget(None, 100), evaluate, checkpoint, ask_user=None)
    assert actor.call_count == 2
    assert evaluated == ['new']
    assert report['score'] == summary['final_score'] == (.2 if clobber_during_scoring else 1.0)
    assert summary['ranked_candidate_batches'][0]['trials'][0]['retained'] is (not clobber_during_scoring)
    assert vm.field == ('old' if clobber_during_scoring else 'new')
    assert result.iters == 5


def test_existing_artifact_trial_brief_requests_bounded_reversible_edit():
    candidate = {
        'statement': 'The saved field may omit required content.',
        'target_field': 'output.bin: field 2',
        'expected_decision_change': 'Replace the supported portion only.',
        'evidence': ['Observed source fragment'],
        'validation_plan': {
            'action': 'Compare the source and saved field.',
            'supports_if': 'A required part is missing.',
            'refutes_if': 'The saved field matches the source.',
        },
    }
    brief = existing_artifact_trial_prompt(candidate)
    assert 'ONE scoped candidate edit' in brief
    assert 'do not invent unsupported content' in brief
    assert 'restore the checkpoint' in brief
    assert 'output.bin: field 2' in brief
    assert 'Observed source fragment' in brief
    assert 'precise missing observation or capability' in brief
    assert 'map every recorded observation' in brief
    assert 'recorded alternatives as leads, not a complete list' in brief
    assert 'reconstruct a new bounded candidate' in brief
    assert 'missing convenience artifact' in brief
    assert 'public source artifacts relevant to the disputed target' in brief
    assert 'all major components and regions for both omitted and extra parts' in brief
    assert 'explicitly assigns a different value' in brief
    assert 'remaining uncertainty or an imperfect visual boundary' in brief
    assert 'candidate_review.json' in brief
    assert 'mapping_status' in brief
    assert 'one authoritative writer' in brief
    assert 'never save an older editor copy' in brief
    assert 'independent changes' in brief
    assert 'Reopen the same deliverable from disk' in brief
    assert 'self-reported update' in brief


def test_existing_artifact_noop_gets_one_scoped_retry(tmp_path):
    vm = BatchVM()
    cfg = Config(model='scripted', max_iters=20, independent_verify=False,
                 strict_one_action=False, split_done_gate=False, done_witness_gates=False)
    c = Controller('Save the result.', vm, cfg, tmp_path/'mam',
                   MAMConfig(post_score_candidate_direct_score=True))
    selected = dict(id='retry', statement='The saved field may omit a source part.',
                    target_field='/tmp/result: field', hypothesis_status='UNRESOLVED',
                    validation_plan={'action':'Compare the source and current output.'},
                    trial_priority={'trial_mode':'inspect_existing',
                                    'fact_dependency':'existing_artifact'})
    session = dict(controller=c, config=cfg, verifier_sessions={},
                   runtime_state=dict(active_cfg=cfg, active_history=[]),
                   candidate_batch_analysis={'hypothesis_queue':[selected], 'attribution':{}},
                   candidate_artifact_observer=lambda candidate: vm.field,
                   existing_artifact_max_variants=2,
                   existing_artifact_retry_max_iters=5,
                   candidate_batch_max_batches=1)
    checkpoint = Checkpoint(vm, c, session)
    with patch('core.loop.chat', side_effect=[DONE, program('select:new'), DONE]) as actor:
        result, _, _, report, summary = run_candidate_batches(
            'Save the result.', vm, cfg, ArtifactSink(str(tmp_path/'run')),
            LoopResult(status='done', iters=3, turns=3), [], {'score':.2},
            session, AgentBudget(None, 100),
            lambda: {'score': .8 if vm.field == 'new' else .2},
            checkpoint, ask_user=None)
    assert actor.call_count == 3
    assert any('was not an evaluated alternative' in str(call)
               for call in actor.call_args_list)
    attempts = json.loads((tmp_path/'run/candidate_batches/batch_001/'
                           'trial_1/actor_trial_attempts.json').read_text())
    assert [row['target_changed'] for row in attempts] == [False, True]
    assert [row['execution_completed'] for row in attempts] == [False, True]
    assert [row['execution_status'] for row in attempts] == ['not_executed', 'edited']
    assert 'score' not in attempts[0]
    assert report['score'] == summary['final_score'] == .8
    assert summary['stopped_reason'] == 'candidate_batch_limit_reached'
    assert result.iters == 6


def test_unedited_actor_done_is_deferred_not_completed_or_scored(tmp_path):
    vm = BatchVM()
    cfg = Config(model='scripted', max_iters=20, independent_verify=False,
                 strict_one_action=False, split_done_gate=False, done_witness_gates=False)
    c = Controller('Save the result.', vm, cfg, tmp_path/'mam',
                   MAMConfig(post_score_candidate_direct_score=True))
    selected = dict(id='noop', statement='Test the supplied alternative.',
                    target_field='/tmp/result: field', hypothesis_status='UNRESOLVED',
                    trial_priority={'trial_mode': 'inspect_existing',
                                    'fact_dependency': 'existing_artifact'})
    session = dict(controller=c, config=cfg, verifier_sessions={},
                   runtime_state=dict(active_cfg=cfg, active_history=[]),
                   candidate_batch_analysis={'hypothesis_queue': [selected], 'attribution': {}},
                   candidate_artifact_observer=lambda candidate: vm.field,
                   existing_artifact_max_variants=1, candidate_batch_max_batches=1)
    evaluate = Mock(return_value={'score': .2})
    with patch('core.loop.chat', return_value=DONE):
        _, _, _, report, summary = run_candidate_batches(
            'Save the result.', vm, cfg, ArtifactSink(str(tmp_path/'run')),
            LoopResult(status='done', iters=3, turns=3), [], {'score': .2},
            session, AgentBudget(None, 100), evaluate,
            Checkpoint(vm, c, session), ask_user=None)
    trial = summary['ranked_candidate_batches'][0]['trials'][0]
    assert trial['status'] == 'deferred'
    assert trial['validation_performed'] is False
    assert trial['score_after_trial'] is None
    assert trial['score_effect_status'] == 'not_scored'
    assert report['score'] == .2 and vm.field == 'old'
    evaluate.assert_not_called()


def test_existing_artifact_variants_are_scored_from_common_baseline_and_keep_best(tmp_path):
    vm = BatchVM()
    cfg = Config(model='scripted', max_iters=40, independent_verify=False,
                 strict_one_action=False, split_done_gate=False, done_witness_gates=False)
    c = Controller('Save the result.', vm, cfg, tmp_path/'mam',
                   MAMConfig(post_score_candidate_direct_score=True))
    selected = dict(id='variants', statement='The saved field may be incomplete.',
                    target_field='/tmp/result: field', hypothesis_status='UNRESOLVED',
                    validation_plan={'action':'Compare source and current output.'},
                    trial_priority={'trial_mode':'inspect_existing',
                                    'fact_dependency':'existing_artifact'})
    session = dict(controller=c, config=cfg, verifier_sessions={},
                   runtime_state=dict(active_cfg=cfg, active_history=[]),
                   candidate_batch_analysis={'hypothesis_queue':[selected], 'attribution':{}},
                   candidate_artifact_observer=lambda candidate: vm.field,
                   existing_artifact_max_variants=3,
                   existing_artifact_trial_max_iters=6,
                   existing_artifact_retry_max_iters=6,
                   candidate_batch_max_batches=1)
    checkpoint = Checkpoint(vm, c, session)
    scored_states = []

    def evaluate():
        scored_states.append(vm.field)
        return {'score': {'a': .5, 'b': .3, 'c': .8}[vm.field]}

    replies = [reply for value in ('a', 'b', 'c')
               for reply in (program('select:' + value), DONE)]
    with patch('core.loop.chat', side_effect=replies) as actor:
        result, _, _, report, summary = run_candidate_batches(
            'Save the result.', vm, cfg, ArtifactSink(str(tmp_path/'run')),
            LoopResult(status='done', iters=3, turns=3), [], {'score':.2},
            session, AgentBudget(None, 100), evaluate, checkpoint, ask_user=None)

    assert actor.call_count == 6
    assert scored_states == ['a', 'b', 'c']
    assert vm.field == 'c'
    assert report['score'] == summary['final_score'] == .8
    attempts = json.loads((tmp_path/'run/candidate_batches/batch_001/'
                           'trial_1/actor_trial_attempts.json').read_text())
    assert [row['score'] for row in attempts] == [.5, .3, .8]
    assert [row['target_changed'] for row in attempts] == [True, True, True]
    assert summary['ranked_candidate_batches'][0]['trials'][0]['retained'] is True


def test_existing_artifact_variants_roll_back_when_none_improves(tmp_path):
    vm = BatchVM()
    cfg = Config(model='scripted', max_iters=40, independent_verify=False,
                 strict_one_action=False, split_done_gate=False, done_witness_gates=False)
    c = Controller('Save the result.', vm, cfg, tmp_path/'mam',
                   MAMConfig(post_score_candidate_direct_score=True))
    selected = dict(id='variants', statement='The saved field may be incomplete.',
                    target_field='/tmp/result: field', hypothesis_status='UNRESOLVED',
                    validation_plan={'action':'Compare source and current output.'},
                    trial_priority={'trial_mode':'inspect_existing',
                                    'fact_dependency':'existing_artifact'})
    session = dict(controller=c, config=cfg, verifier_sessions={},
                   runtime_state=dict(active_cfg=cfg, active_history=[]),
                   candidate_batch_analysis={'hypothesis_queue':[selected], 'attribution':{}},
                   candidate_artifact_observer=lambda candidate: vm.field,
                   existing_artifact_max_variants=2,
                   existing_artifact_trial_max_iters=6,
                   existing_artifact_retry_max_iters=6,
                   candidate_batch_max_batches=1)
    checkpoint = Checkpoint(vm, c, session)
    replies = [reply for value in ('a', 'b')
               for reply in (program('select:' + value), DONE)]
    with patch('core.loop.chat', side_effect=replies):
        _, _, _, report, summary = run_candidate_batches(
            'Save the result.', vm, cfg, ArtifactSink(str(tmp_path/'run')),
            LoopResult(status='done', iters=3, turns=3), [], {'score':.2},
            session, AgentBudget(None, 100), lambda: {'score': .1}, checkpoint,
            ask_user=None)

    assert vm.field == 'old'
    assert report['score'] == summary['final_score'] == .2
    assert summary['ranked_candidate_batches'][0]['trials'][0]['retained'] is False


def test_counterfactual_trial_is_recorded_scored_and_updates_approved_river_model(tmp_path):
    vm = BatchVM()
    cfg = Config(model='scripted', max_iters=20, independent_verify=False,
                 strict_one_action=False, split_done_gate=False, done_witness_gates=False)
    c = Controller('Save the result.', vm, cfg, tmp_path/'mam',
                   MAMConfig(post_score_candidate_direct_score=True))
    selected = dict(id='one-edit', statement='One grounded alternative may improve the result.',
                    target_field='/tmp/result: field', hypothesis_status='UNRESOLVED',
                    evidence=['Source evidence supports a bounded alternative.'],
                    contrary_evidence=[], unresolved_facts=['Whether this alternative improves the score.'],
                    alternative_value='new',
                    validation_plan={'action':'Apply the bounded alternative.'},
                    trial_priority={'trial_mode':'inspect_existing',
                                    'fact_dependency':'existing_artifact'})
    class Model:
        def __init__(self): self.learned=[]; self.saved=0
        def predict_proba_one(self, features): return {1:.8, 0:.2}
        def learn_one(self, features, label): self.learned.append((features,label)); return self
    model=Model()
    session = dict(controller=c, config=cfg, verifier_sessions={},
        runtime_state=dict(active_cfg=cfg, active_history=[]),
        candidate_batch_analysis={'hypothesis_queue':[selected], 'attribution':{}},
        candidate_artifact_observer=lambda candidate:vm.field,
        existing_artifact_max_variants=1, candidate_batch_max_batches=1,
        counterfactual_learning={
            'record_trials':True, 'task_id':'T_TEST', 'run_id':'test-run',
            'evaluator_id':'test-official-evaluator',
            'evaluator_kind':'official_task_evaluator', 'execution_mode':'actor',
            'ranker_approved':True, 'online_update_approved':True, 'model':model,
            'save_model':lambda updated:setattr(model,'saved',model.saved+1)})
    checkpoint=Checkpoint(vm,c,session)
    with patch('core.loop.chat',side_effect=[program('select:new'),DONE]):
        _,_,_,report,summary=run_candidate_batches(
            'Save the result.',vm,cfg,ArtifactSink(str(tmp_path/'run')),
            LoopResult(status='done',iters=3,turns=3),[],{'score':.2},session,
            AgentBudget(None,100),lambda:{'score':.8 if vm.field=='new' else .2},checkpoint)
    batch_dir=tmp_path/'run/candidate_batches/batch_001'
    rank_audit=json.loads((batch_dir/'counterfactual_ranker.json').read_text())
    records=(tmp_path/'run/candidate_batches/counterfactual_outcomes.jsonl').read_text().splitlines()
    sample=json.loads(records[0])
    update=json.loads(next(batch_dir.glob('*_river_update.json')).read_text())
    assert rank_audit['enabled'] is True
    assert sample['task_id']=='T_TEST' and sample['candidate_id']=='one-edit'
    assert sample['outcome']['score_before']==.2 and sample['outcome']['score_after']==.8
    assert sample['outcome']['label']=='improved'
    assert sample['attribution_assessment'] is None
    assert update['updated'] is True and update['attribution_truth_updated'] is False
    assert len(model.learned)==1 and model.learned[0][1]==1 and model.saved==1
    assert report['score']==summary['final_score']==.8


def test_vm_checkpoint_restores_host_user_simulator_context(tmp_path):
    class Provider:
        _checkpoint_state_dir = tmp_path

        def save_state(self, path, name):
            self.saved = name

        def revert_to_snapshot(self, path, name):
            self.restored = name

        def _wait_for_vm_api(self):
            pass

        def _monitor_command(self, command, timeout=180):
            pass

    provider = Provider()
    simulator = SimpleNamespace(history=[{'question': 'before', 'answer': 'yes'}],
                                messages=[{'role': 'user', 'content': 'before'}],
                                _relay=object())
    simulator.close = lambda: setattr(simulator, '_relay', None)
    vm = SimpleNamespace(env=SimpleNamespace(provider=provider, path_to_vm='guest',
                                              user_simulator=simulator),
                         run_script=lambda *args, **kwargs: SimpleNamespace(exit_code=0,
                                                                              infra_fail=False))
    registry = tmp_path / 'registry.json'
    atomic_json(registry, {'skill': None, 'memory': None})
    store = SimpleNamespace(registry=registry, active=lambda: {'skill': None, 'memory': None})
    controller = SimpleNamespace(store=store, post_score_history=[], events=[],
                                 action_evidence=SimpleNamespace(recent=[]), activation_iters=[],
                                 verification_history=[], pending=None, pending_direct_trial=None)
    session = {'runtime_state': {'active_history': ['before']}}
    checkpoint = VMTaskCheckpoint(vm, controller, session)
    checkpoint._read = lambda: {'marker': 'saved', 'desktop_sha256': 'same'}
    token = checkpoint.capture()
    simulator.history.append({'question': 'trial', 'answer': 'no'})
    simulator.messages.append({'role': 'user', 'content': 'trial'})
    session['runtime_state']['active_history'].append('trial')
    assert not checkpoint.matches(token)
    checkpoint.restore(token)
    assert checkpoint.matches(token)
    assert simulator.history == [{'question': 'before', 'answer': 'yes'}]
    assert simulator.messages == [{'role': 'user', 'content': 'before'}]
    assert simulator._relay is None
    assert session['runtime_state']['active_history'] == ['before']


@pytest.mark.parametrize('already_applied', [False, True])
def test_three_candidates_use_actor_scoring_keep_best_and_do_not_repeat_attribution(tmp_path, already_applied):
    vm = BatchVM()
    if already_applied:
        vm.field = 'a'
    cfg = Config(model='scripted', max_iters=40, independent_verify=True,
                 strict_one_action=False, split_done_gate=False, done_witness_gates=False)
    c = Controller('Save the result.', vm, cfg, tmp_path/'mam',
                   MAMConfig(post_score_candidate_direct_score=True))
    c.evidence = SimpleNamespace(anchor=Mock(return_value=[{'verified': True}]),
                                 last_rejected_quotes=[])
    c.post_score_history = [{'kind': 'program', 'iters': 4,
                             'stdout': DIRECT_PROBE['source_basis'][0]}]
    queue = [dict(id=x, statement='Test observed choice ' + x,
                  hypothesis_status='UNRESOLVED', validation_priority=i)
             for i, x in enumerate(['a','b','c'], 1)]
    # An old audit label must not skip an admitted candidate before replanning.
    queue[1]['trial_priority'] = dict(evidence_basis='audit_only',
        trial_mode='audit', fact_dependency='none', intervention='')
    attribution = {'attribution_result': 'Compare the observed choices.', 'source_basis': []}

    def plan(data, attributed, selected_queue):
        selected = selected_queue[0]
        return dict(layer='none', confidence=.8, reason='A reversible one-value trial.',
                    prediction='The selected field changes.', actor_feedback='Apply the selected value.',
                    candidate_trial=True, trial_route='direct_edit',
                    selected_hypothesis=selected, hypothesis_queue=queue,
                    attribution_result=selected['statement'], attribution=attributed,
                    direct_edit_plan=dict(target='/tmp/result', current_value=vm.field,
                        alternative_value=selected['id'], edit_instruction='Apply ' + selected['id'],
                        source_basis=DIRECT_PROBE['source_basis'],
                        effect_probe={**DIRECT_PROBE, 'alternative_value': selected['id']}))

    first = plan({}, attribution, queue)
    if already_applied:
        first['effect_probe'] = {**DIRECT_PROBE, 'alternative_value': 'a'}
    empty = dict(layer='none', confidence=0., reason='No remaining candidate.',
                 attribution_result='', hypothesis_queue=[])
    c.model = SimpleNamespace(staged_attribution=True,
        route_attribution=Mock(side_effect=[(first, attribution),(empty, attribution)]),
        classify_candidate_hypothesis=Mock(side_effect=plan))
    session = dict(controller=c, config=cfg, verifier_sessions={},
                   runtime_state=dict(active_cfg=cfg, active_history=[]))
    checkpoint = session['candidate_checkpoint'] = Checkpoint(vm, c, session)
    initial = LoopResult(status='done', iters=5, turns=5, inspections=[(5,'pass')])
    observed = []

    def evaluate():
        assert current_budget() is None
        observed.append(vm.field)
        return {'score': {'a':.1,'b':.8,'c':.7}[vm.field],
                'private': 'EXPECTED_VALUES_MUST_NOT_REACH_ACTOR'}

    attempted = ['b','c'] if already_applied else ['a','b','c']
    replies = [value for x in attempted for value in [program('select:' + x), DONE]]
    with patch('core.loop.chat', side_effect=replies) as actor, \
            patch('core.loop.verify_independent', side_effect=AssertionError('Unexpected Verifier')):
        result, _, _, report, summary = run_post_score_repairs(
            'Save the result.', vm, cfg, ArtifactSink(str(tmp_path/'run')),
            initial, [], {'score':.2}, session, AgentBudget(None, 200), evaluate)
    assert observed == attempted
    assert vm.field == 'b' and checkpoint.restored == ['a' if already_applied else 'old','b']
    assert summary['final_score'] == report['score'] == .8
    assert summary['successful_evaluations'] == len(attempted) + 1
    assert summary['repair_rounds'] == len(attempted)
    assert c.model.route_attribution.call_count == 2  # only after exhausting the whole queue
    assert c.model.classify_candidate_hypothesis.call_count == 2  # a's plan already exists
    assert c.budget.completed_diagnoses == 2
    assert len(c.candidate_validation_history) == 3  # one row per actual trial
    assert [r['retained'] for r in c.candidate_validation_history] == [False,True,False]
    assert result.iters == 5 + 2 * len(attempted)  # no refund for attempted edits
    assert all('EXPECTED_VALUES_MUST_NOT_REACH_ACTOR' not in str(call)
               for call in actor.call_args_list)


def test_analysis_does_not_install_or_execute_the_classified_candidate(tmp_path):
    vm = BatchVM()
    c = Controller('Save the result.', vm, Config(model='scripted'), tmp_path/'mam',
                   MAMConfig(post_score_candidate_direct_score=True))
    selected = {'id':'x','statement':'A possible repair.','hypothesis_status':'UNRESOLVED'}
    raw = dict(layer='skill', confidence=.9, reason='Use a method.', prediction='A saved change.',
               candidate_trial=True, selected_hypothesis=selected, hypothesis_queue=[selected])
    c.model = SimpleNamespace(staged_attribution=True,
                             route_attribution=Mock(return_value=(raw, {})))
    with patch.object(c, '_generate_gated_candidate', side_effect=AssertionError('Generated during analysis')):
        result = c.review_score(.1, 30, analysis_only=True)
    assert result['action'] == 'ATTRIBUTED' and result['hypothesis_queue'] == [selected]
    assert c.store.active() == {'skill': None, 'memory': None}
    assert c.budget.completed_diagnoses == 1


@pytest.mark.parametrize('mode', ['inspect_existing', 'audit'])
def test_priority_label_does_not_veto_an_admitted_candidate_before_planning(tmp_path, mode):
    vm = BatchVM()
    c = Controller('Save the result.', vm, Config(model='scripted'), tmp_path/'mam',
                   MAMConfig(post_score_candidate_direct_score=True))
    c.evidence = SimpleNamespace(anchor=Mock(return_value=[{'verified': True}]),
                                 last_rejected_quotes=[])
    selected = dict(id='x', statement='An existing source supports a different value.',
                    hypothesis_status='UNRESOLVED', trial_priority={'trial_mode':mode})
    raw = dict(layer='none', confidence=.8, reason='Test the observed alternative.',
               prediction='The saved field changes.', candidate_trial=True,
               trial_route='direct_edit', selected_hypothesis=selected,
               attribution_result=selected['statement'], direct_edit_plan={
                   'target':'/tmp/result','current_value':'old','alternative_value':'new',
                   'edit_instruction':'Apply only the alternative.',
                   'source_basis':DIRECT_PROBE['source_basis'],'effect_probe':DIRECT_PROBE})
    planner = Mock(return_value=raw)
    c.model = SimpleNamespace(staged_attribution=True, classify_candidate_hypothesis=planner)
    decision = c.review_score(.1, 30, selection={'candidate':selected,'attribution':{}})
    planner.assert_called_once()
    assert decision['action'] == 'DIRECT_EDIT'
    assert c.pending_direct_trial['selected_hypothesis']['id'] == 'x'
    assert c.budget.completed_diagnoses == 0  # planning does not rerun attribution
