"""Only an opted-in isolated candidate bypasses verification before host grading."""
import json
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace

import pytest

from config.settings import Config
from core.loop import LoopResult, run_attempt
from core.run_budget import AgentBudget, current_budget
from core.trace import ArtifactSink
from core.verifier import Findings
from env.vm import Trace
from mam.adapters import ModelAdapter
from mam.budget import BudgetController
from mam.controller import Controller
from mam.runtime import post_score_execution_feedback, run_post_score_repairs
from mam.smoke import FakeInstaller, FakeVM
from mam.types import Diagnosis, MAMConfig
from mam.store import atomic_json


EFFECT_PROBE = {'lang': 'python', 'code': 'inspect-current-result',
                'purpose': 'Observe the selected change on the original result.',
                'change_path': ['selected_step_applied'], 'alternative_value': True,
                'source_basis': ['The current result is saved at /tmp/result.']}


class TrialVM(FakeVM):
    def __init__(self):
        super().__init__()
        self.result_applied = False
        self.target = '/tmp/result'

    def run_script(self, lang, code, **kwargs):
        if code == EFFECT_PROBE['code']:
            return Trace(stdout=json.dumps({'target': self.target,
                'state': {'selected_step_applied': self.result_applied},
                'applied': self.result_applied}), exit_code=0, secs=.01)
        if code in {'save-result', 'partial-result'}:
            self.result_applied = True
        return super().run_script(lang, code, **kwargs)


DIRECT_PROBE = {'lang': 'bash', 'code': 'inspect-direct',
                'purpose': 'Read the one selected value and all other content.',
                'change_path': ['field'], 'alternative_value': 'new',
                'source_basis': ['The current result is saved at /tmp/result.']}


class DirectEditVM(TrialVM):
    def __init__(self):
        super().__init__()
        self.field = 'old'
        self.other_changed = False

    def run_script(self, lang, code, **kwargs):
        if code == 'inspect-direct':
            return Trace(stdout=json.dumps({'target': '/tmp/result',
                'state': {'field': self.field},
                'invariant_fingerprint': 'different' if self.other_changed else 'original'}),
                exit_code=0, secs=.01)
        if code in {'set-alternative', 'set-alternative-and-other'}:
            self.field = 'new'
            self.other_changed = code.endswith('and-other')
            return Trace(stdout='changed', exit_code=0, secs=.01)
        return super().run_script(lang, code, **kwargs)


def prepare_direct_edit(c):
    selected = {'id': 'one_value', 'statement': 'The current value may be wrong.',
                'hypothesis_status': 'UNRESOLVED'}
    c.pending_direct_trial = {'selected_hypothesis': selected,
        'attribution_result': selected['statement'], 'plan': {
            'target': '/tmp/result', 'current_value': 'old',
            'alternative_value': 'new',
            'edit_instruction': 'Change only the selected value from old to new.',
            'source_basis': ['The current result is saved at /tmp/result.'],
            'effect_probe': DIRECT_PROBE}}
    c.review_score = Mock(return_value={'action': 'DIRECT_EDIT',
        'feedback': 'Change only the selected value.'})


def test_component_handoff_leaves_changed_artifact_for_host_scoring(tmp_path):
    from mam.trial_execution import ISOLATED_SUBMISSION_POLICY
    c, *_ = fixture(tmp_path)
    feedback = post_score_execution_feedback(c, {
        'feedback': 'An old candidate plan says restore after local comparison.'},
        direct_score=True)
    assert feedback.endswith(ISOLATED_SUBMISSION_POLICY)
    assert 'Do not restore the checkpoint' in feedback
    assert 'The Actor must not call the evaluator' in feedback
    assert 'candidate plan or component' in feedback


@pytest.mark.parametrize('command,applied', [
    ('set-alternative', True), ('set-alternative-and-other', False)])
def test_direct_edit_uses_scoring_without_generating_component(tmp_path, command, applied):
    c, vm, cfg, session, sink, old = fixture(
        tmp_path, candidate=False, vm=DirectEditVM())
    prepare_direct_edit(c)
    evaluate = Mock(return_value=.8)
    with patch('core.loop.chat', side_effect=[program(command), DONE]), \
            patch('core.loop.verify_independent', side_effect=AssertionError('Unexpected Verifier')):
        result, _, _, _, summary = run_post_score_repairs(
            'Save the result.', vm, cfg, sink, old, [], .1, session,
            AgentBudget(None, 100), evaluate)
    evaluate.assert_called_once()
    assert summary['direct_score_branches'] == 1
    assert c.budget.candidates_generated == 0
    assert c.store.active() == {'memory': None, 'skill': None}
    assert c.pending_direct_trial is None
    trial = c.candidate_validation_history[-1]
    assert trial['trial_route'] == 'direct_edit'
    assert trial['component_generated'] is False
    assert trial['validation_performed'] is applied
    assert trial['aggregate_score_improved'] is applied
    assert trial['score_effect_status'] == (
        'positive_aggregate_change' if applied else 'invalid_application')
    assert result.status == ('candidate_submitted' if applied else 'candidate_not_applied')


def test_direct_edit_with_unchanged_score_remains_inconclusive(tmp_path):
    c, vm, cfg, session, sink, old = fixture(
        tmp_path, candidate=False, vm=DirectEditVM())
    prepare_direct_edit(c)
    with patch('core.loop.chat', side_effect=[program('set-alternative'), DONE]), \
            patch('core.loop.verify_independent', side_effect=AssertionError('Unexpected Verifier')):
        _, _, _, _, summary = run_post_score_repairs(
            'Save the result.', vm, cfg, sink, old, [], .1, session,
            AgentBudget(None, 100), Mock(return_value=.1))
    trial = c.candidate_validation_history[-1]
    assert summary['direct_score_branches'] == 1
    assert trial['validation_performed'] is True
    assert trial['aggregate_score_improved'] is False
    assert trial['score_effect_status'] == 'no_detectable_aggregate_change'
    assert c.store.active() == {'memory': None, 'skill': None}


def test_persistence_failure_skips_evaluator(tmp_path):
    c, vm, cfg, session, sink, old = fixture(
        tmp_path, candidate=False, vm=DirectEditVM())
    prepare_direct_edit(c)
    session['candidate_artifact_sync'] = lambda **kwargs: {
        'ok': False, 'error': 'Final saved file cannot be reopened'}
    evaluate = Mock(side_effect=AssertionError('Must not score an unverified artifact'))
    with patch('core.loop.chat', side_effect=[program('set-alternative'), DONE]):
        _, _, _, _, summary = run_post_score_repairs(
            'Save the result.', vm, cfg, sink, old, [], .1, session,
            AgentBudget(None, 100), evaluate)
    evaluate.assert_not_called()
    assert summary['successful_evaluations'] == 1
    assert c.candidate_validation_history[-1]['validation_performed'] is False


def test_direct_submission_archives_before_failed_sync_without_scoring(tmp_path):
    c, vm, cfg, session, sink, old = fixture(
        tmp_path, candidate=False, vm=DirectEditVM())
    prepare_direct_edit(c)
    session.update(candidate_artifact_paths=['/tmp/result'],
                   candidate_artifact_reader=lambda path: vm.field.encode())

    def broken_sync(**kwargs):
        copies = list(Path(sink.root).rglob('objects/*/result'))
        assert any(p.read_bytes() == b'new' for p in copies)
        raise ConnectionRefusedError('Actor changed the Office listener')

    session['candidate_artifact_sync'] = broken_sync
    evaluate = Mock(side_effect=AssertionError('Must not score an unverified artifact'))
    with patch('core.loop.chat', side_effect=[program('set-alternative'), DONE]):
        run_post_score_repairs('Save the result.', vm, cfg, sink, old, [], .1,
                              session, AgentBudget(None, 100), evaluate)
    evaluate.assert_not_called()
    persistence = json.loads(next(Path(sink.root).rglob('persistence_sync.json')).read_text())
    assert not persistence['ok']
    for record in persistence['artifact_archives']:
        archived = record['files'][0]
        assert Path(archived['host_path']).read_bytes() == b'new'


def test_final_save_during_scoring_cannot_validate_an_overwritten_edit(tmp_path):
    c, vm, cfg, session, sink, old = fixture(
        tmp_path, candidate=False, vm=DirectEditVM())
    prepare_direct_edit(c)

    def evaluate():
        # Reproduce an application saving its stale in-memory value at handoff.
        vm.field = 'old'
        return .8

    with patch('core.loop.chat', side_effect=[program('set-alternative'), DONE]):
        result, _, _, _, _ = run_post_score_repairs(
            'Save the result.', vm, cfg, sink, old, [], .1, session,
            AgentBudget(None, 100), evaluate)
    trial = c.candidate_validation_history[-1]
    assert result.status == 'candidate_not_persisted'
    assert trial['validation_performed'] is False
    assert trial['aggregate_score_improved'] is False
    assert trial['intervention_application']['status'] == 'persistence_changed_during_scoring'


def test_direct_edit_accepts_stable_target_description_when_probe_uses_runtime_id(tmp_path):
    c, vm, cfg, session, sink, old = fixture(
        tmp_path, candidate=False, vm=DirectEditVM())
    prepare_direct_edit(c)
    c.pending_direct_trial['plan']['target'] = 'The saved result in the current VM'
    with patch('core.loop.chat', side_effect=[program('set-alternative'), DONE]), \
            patch('core.loop.verify_independent', side_effect=AssertionError('Unexpected Verifier')):
        _, _, _, _, summary = run_post_score_repairs(
            'Save the result.', vm, cfg, sink, old, [], .1, session,
            AgentBudget(None, 100), Mock(return_value=.8))
    assert summary['direct_score_branches'] == 1
    assert c.candidate_validation_history[-1]['validation_performed'] is True
    assert vm.field == 'new'


def test_post_score_controller_admits_direct_edit_without_memory_or_skill(tmp_path):
    c, _, _, _, _, _ = fixture(tmp_path, candidate=False)
    c.review_score = Controller.review_score.__get__(c)
    c.evidence = SimpleNamespace(anchor=Mock(return_value=[{'verified': True}]),
                                 last_rejected_quotes=[])
    selected = {'id': 'one_value', 'statement': 'The current value may be wrong.',
                'hypothesis_status': 'UNRESOLVED'}
    plan = {'target': '/tmp/result', 'current_value': 'old',
            'alternative_value': 'new',
            'edit_instruction': 'Change only the selected value from old to new.',
            'source_basis': ['The current result is saved at /tmp/result.'],
            'effect_probe': DIRECT_PROBE}
    raw = {'route': 'direct_edit', 'effect_probe': DIRECT_PROBE,
           'layer': 'none', 'confidence': .7, 'reason': 'Test one value.',
           'prediction': 'The original result contains the new value.',
           'candidate_trial': True, 'trial_route': 'direct_edit',
           'direct_edit_plan': plan, 'selected_hypothesis': selected,
           'attribution_result': selected['statement']}
    c.model = Mock(staged_attribution=True,
                   route_attribution=Mock(return_value=(raw, {'source_basis': plan['source_basis']})))
    c.post_score_history = [{'kind': 'program', 'iters': 4,
                             'stdout': plan['source_basis'][0]}]
    decision = c.review_score(.1, 35)
    assert decision['action'] == 'DIRECT_EDIT'
    assert c.pending_direct_trial['plan'] == plan
    assert c.budget.candidates_generated == 0
    assert c.store.active() == {'memory': None, 'skill': None}


def test_classifier_accepts_a_single_edit_probe_outside_plan_without_component():
    selected = {'id': 'one_value', 'statement': 'The existing value may be wrong.',
                'hypothesis_status': 'UNRESOLVED',
                'expected_decision_change': 'Change one value.',
                'evidence': ['The current result is saved at /tmp/result.']}
    plan = {'target': '/tmp/result', 'current_value': 'old',
            'alternative_value': 'new', 'edit_instruction': 'Change only old to new.',
            'source_basis': ['The current result is saved at /tmp/result.']}
    response = {'selected_candidate_id': selected['id'], 'route': 'direct_edit',
                'layer': 'none', 'confidence': .8, 'reason': 'One reversible edit.',
                'prediction': 'The selected value changes.',
                'direct_edit_plan': plan, 'effect_probe': DIRECT_PROBE}
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    model.json = Mock(return_value=response)
    routed = model.classify_candidate_hypothesis(
        {'isolated_execution_trial': True}, {'attribution_result': ''}, [selected])
    assert routed['trial_route'] == 'direct_edit'
    assert routed['layer'] == 'none'
    assert routed['direct_edit_plan']['effect_probe'] == DIRECT_PROBE
    assert routed['selected_hypothesis'] is selected


def test_direct_edit_instruction_does_not_require_proving_alternative_first():
    selected = {'id': 'one_value', 'statement': 'The saved answer may be wrong.',
                'hypothesis_status': 'UNRESOLVED',
                'expected_decision_change': 'Change one answer.',
                'evidence': ['The current result is saved at /tmp/result.']}
    plan = {'target': '/tmp/result', 'current_value': 'old',
            'alternative_value': 'new',
            'edit_instruction': 'First inspect another PDF to prove new is correct; then edit.',
            'source_basis': ['The current result is saved at /tmp/result.'],
            'effect_probe': DIRECT_PROBE}
    response = {'selected_candidate_id': selected['id'], 'route': 'direct_edit',
                'layer': 'none', 'confidence': .8, 'reason': 'One reversible edit.',
                'prediction': 'The selected value changes.', 'direct_edit_plan': plan}
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    model.json = Mock(return_value=response)
    routed = model.classify_candidate_hypothesis(
        {'isolated_execution_trial': True}, {'attribution_result': ''}, [selected])
    instruction = routed['direct_edit_plan']['edit_instruction']
    assert 'First inspect another PDF' not in instruction
    assert 'Change ONLY' in instruction
    assert 'effect_probe before the edit' in instruction


def fixture(tmp_path, *, direct=True, candidate=True, vm=None):
    vm = vm or TrialVM()
    cfg = Config(model='scripted', max_iters=30, wall_clock_secs=3600,
                 independent_verify=True, strict_one_action=False,
                 split_done_gate=False, done_witness_gates=False)
    config = MAMConfig(post_score_candidate_direct_score=direct,
                       repeat_threshold=1, failure_threshold=1)
    c = Controller('Save the result.', vm, cfg, tmp_path / 'mam', config)
    c.model = Mock()
    c.review_score = Mock(return_value={'action': 'EVOLVE_SKILL',
        'feedback': 'Apply the selected conditional method.'})
    if candidate:
        selected = {'id': 'selected', 'statement': 'The previous method may omit a necessary step.',
                    'hypothesis_status': 'UNRESOLVED'}
        record = c.store.candidate('skill', {'SKILL.md': 'Inspect and test the selected step.'}, {
            'diagnosis': {'candidate_trial': True, 'selected_hypothesis': selected,
                          'attribution_result': selected['statement']}})
        record['receipt'] = FakeInstaller(vm, c.store).install(record)
        atomic_json(Path(record['path']) / 'gate.json',
                    {'accepted': True, 'effect_probe': EFFECT_PROBE})
        c._activate(record, None)
    old_verifier = object()
    session = {'controller': c, 'config': cfg, 'verifier_sessions': {'original': old_verifier},
               'runtime_state': {'active_cfg': cfg, 'active_history': [],
                                 'active_verifier_identity': 'original'}}
    sink = ArtifactSink(str(tmp_path / 'run'))
    old = LoopResult(status='done', iters=5, turns=5, inspections=[(5, 'pass')])
    return c, vm, cfg, session, sink, old


def program(code):
    return json.dumps({'program': {'lang': 'bash', 'code': code}})


DONE = json.dumps({'done': {'checks': [
    {'desc': 'Result saved', 'probe': 'test -f /tmp/result && echo PASS'}]}})


def test_clarification_phase_stops_after_one_actual_task_user_answer(tmp_path):
    vm = DirectEditVM()
    cfg = Config(model='scripted', max_iters=3, wall_clock_secs=60,
                 independent_verify=False, strict_one_action=False)
    sink = ArtifactSink(str(tmp_path / 'clarification'))
    asks = []
    with patch('core.loop.chat', return_value=json.dumps(
            {'ask': {'question': 'Which value should this field use?'}})) as chat:
        result, _ = run_attempt('Complete the form.', vm, cfg, sink,
                                ask_user=lambda question: asks.append(question) or '60000',
                                stop_after_successful_ask=True)
    assert result.status == 'clarified'
    assert result.asks == result.iters == 1
    assert asks == ['Which value should this field use?']
    assert chat.call_count == 1
    assert json.loads((tmp_path / 'clarification' / 'iter_01' / 'ask.json').read_text())['answer'] == '60000'


def setup_skill_reuse_trial(c, vm, *, active=True, gate='accepted'):
    files = {'apply-step/SKILL.md': 'Apply the selected step and inspect the saved original result.'}
    previous = c.store.candidate('skill', files, {'seed': True})
    previous['receipt'] = {'guest_path': '/home/user/.mam/baseline-skill'}
    c.store.activate(previous)
    c.installer = FakeInstaller(vm, c.store)
    c.evidence = SimpleNamespace(anchor=Mock(return_value=[{'verified': True}]),
                                 last_rejected_quotes=[])
    c.skill = SimpleNamespace(revise=Mock(side_effect=AssertionError('Reuse must not generate text')))
    selected = {'id': 'apply_selected_step', 'statement': 'The original result needs the selected step.',
                'hypothesis_status': 'UNRESOLVED'}
    diagnosis = Diagnosis('skill', .9, 'The method exists but needs execution.',
        [EFFECT_PROBE['source_basis'][0]], 'The original result contains the selected step.',
        'Apply the selected step on the original result.', candidate_trial=True,
        attribution_result=selected['statement'], selected_hypothesis=selected)
    match = {'selected_id': 'active:' + previous['version'] if active else '/library/apply-step/SKILL.md',
             'files': files, 'guidance': 'Use the existing procedure on /tmp/result.'}

    def validate(system, data, role):
        assert role == 'mam_gate'
        assert data['candidate'] == files
        assert 'Apply the selected step on the original result.' in data['execution_guidance']
        assert match['guidance'] in data['execution_guidance']
        response = dict(accepted=gate != 'rejected', grounded=True, reusable=True,
                        constraints_preserved=True, executes_selected_trial=True,
                        blocking_prerequisites=[])
        if gate != 'missing_probe':
            response['effect_probe'] = EFFECT_PROBE
        return response

    c.model.json.side_effect = validate
    c.review_score = Mock(side_effect=lambda score, remaining: c._reuse_matched_skill(
        match, diagnosis, previous, 'post_score_below_threshold', diagnosis.actor_feedback))
    return previous, files


@pytest.mark.parametrize('active', [True, False])
def test_reused_skill_and_current_guidance_reach_actor_and_direct_score(tmp_path, active):
    c, vm, cfg, session, sink, old = fixture(tmp_path, candidate=False)
    previous, files = setup_skill_reuse_trial(c, vm, active=active)
    evaluate = Mock(return_value=1.0)
    seen = []

    def actor(model, system, user, **kwargs):
        seen.append(user)
        return program('save-result') if len(seen) == 1 else DONE

    with patch('core.loop.chat', side_effect=actor), \
            patch('core.loop.verify_independent', side_effect=AssertionError('Unexpected Verifier')):
        result, _, _, _, summary = run_post_score_repairs(
            'Save the result.', vm, cfg, sink, old, [], .8, session,
            AgentBudget(None, 100), evaluate)
    assert 'Apply the selected step on the original result.' in seen[0]
    assert 'Use the existing procedure on /tmp/result.' in seen[0]
    assert files['apply-step/SKILL.md'] in seen[0]
    evaluate.assert_called_once()
    assert result.status == 'candidate_submitted'
    assert summary['direct_score_branches'] == summary['repair_rounds'] == 1
    trial = c.candidate_validation_history[-1]
    assert trial['candidate_id'] == 'apply_selected_step' and trial['validation_performed'] is True
    assert c.budget.evolutions == c.budget.candidates_generated == 0
    c.skill.revise.assert_not_called()
    assert c.store.content(previous) == files
    assert c.store.active()['skill']['version'] == previous['version']
    assert c.pending is None


@pytest.mark.parametrize('gate', ['rejected', 'missing_probe'])
def test_reuse_cannot_bypass_gate_or_required_intervention_probe(tmp_path, gate):
    c, vm, cfg, session, sink, old = fixture(tmp_path, candidate=False)
    previous, files = setup_skill_reuse_trial(c, vm, gate=gate)
    evaluate = Mock()
    with patch('core.loop.chat', side_effect=AssertionError('Unadmitted trial reached Actor')):
        _, _, _, _, summary = run_post_score_repairs(
            'Save the result.', vm, cfg, sink, old, [], .8, session,
            AgentBudget(None, 100), evaluate)
    evaluate.assert_not_called()
    assert summary['repair_rounds'] == 0
    assert c.store.active()['skill']['version'] == previous['version']
    assert c.store.content(previous) == files
    assert not c.candidate_validation_history
    c.skill.revise.assert_not_called()


def test_actor_submission_reaches_grading_without_verifier_or_fake_confirmation(tmp_path):
    c, vm, cfg, session, sink, old = fixture(tmp_path)
    old_verifier = session['verifier_sessions']['original']
    evaluate = Mock(side_effect=lambda: (
        pytest.fail('Grading overlapped Agent work') if current_budget() else .8))
    with patch('core.loop.chat', side_effect=[program('save-result'), DONE]), \
            patch('core.loop.verify_independent', side_effect=AssertionError('Unexpected Verifier')) as verify:
        result, _, _, _, summary = run_post_score_repairs(
            'Save the result.', vm, cfg, sink, old, [], .1, session,
            AgentBudget(None, 100), evaluate)
    verify.assert_not_called()
    evaluate.assert_called_once()
    c.review_score.assert_called_once()
    assert cfg.independent_verify is True
    assert session['runtime_state']['active_cfg'] is cfg
    assert session['verifier_sessions']['original'] is old_verifier
    assert result.status == 'candidate_submitted'
    assert result.inspections == [(5, 'pass')]  # Earlier report remains historical.
    assert summary['direct_score_branches'] == 1
    assert summary['final_score'] == .8
    assert c.budget.behavior_confirmations == 0
    assert c.store.active()['skill'] is None
    assert not c.isolated_trial_execution
    c.model.json.assert_not_called()
    submission = json.loads((tmp_path / 'run/post_score/repair_001/submission.json').read_text())
    assert submission['actor_submitted'] is True
    assert submission['verifier_invoked'] is False
    assert submission['verifier_verdict'] is None
    assert c.candidate_validation_history[-1]['task_confirmed'] is False
    assert c.candidate_validation_history[-1]['aggregate_score_improved'] is True
    assert c.candidate_validation_history[-1]['validation_performed'] is True
    assert submission['intervention_application']['applied'] is True
    assert not list((tmp_path / 'run').rglob('verify2.json'))


@pytest.mark.parametrize('reason', ['round_limit', 'timeout'])
def test_partial_candidate_keeps_budget_stop_status_and_is_scored(tmp_path, reason):
    c, vm, cfg, session, sink, old = fixture(tmp_path)
    budget = AgentBudget(None, 100)
    calls = 0

    def actor(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return program('partial-result')
        budget.request_stop(reason)

    evaluate = Mock(return_value=.2)
    with patch('core.loop.chat', side_effect=actor), \
            patch('core.loop.verify_independent', side_effect=AssertionError('Unexpected Verifier')):
        result, _, _, _, summary = run_post_score_repairs(
            'Save the result.', vm, cfg, sink, old, [], .1, session, budget, evaluate)
    assert result.status == reason
    evaluate.assert_called_once()
    assert summary['final_score'] == .2
    assert summary['repair_rounds'] == 1
    submission = json.loads((tmp_path / 'run/post_score/repair_001/submission.json').read_text())
    assert submission['actor_submitted'] is False
    assert submission['actor_status'] == reason
    assert c.candidate_validation_history[-1]['task_confirmed'] is False
    assert not c.isolated_trial_execution


def test_failed_program_does_not_launch_a_verifier_or_another_hypothesis(tmp_path):
    class FailingVM(TrialVM):
        def run_script(self, lang, code, **kwargs):
            if code == EFFECT_PROBE['code']:
                return super().run_script(lang, code, **kwargs)
            self.programs.append(code)
            return Trace(stdout='operation failed', exit_code=1, secs=.01)

    c, vm, cfg, session, sink, old = fixture(tmp_path, vm=FailingVM())
    evaluate = Mock(return_value=.1)
    with patch('core.loop.chat', side_effect=[program('failed-operation'), DONE]), \
            patch('core.loop.verify_independent', side_effect=AssertionError('Unexpected Verifier')):
        result, _, _, _, summary = run_post_score_repairs(
            'Save the result.', vm, cfg, sink, old, [], .1, session,
            AgentBudget(None, 100), evaluate)
    assert result.status == 'candidate_not_applied'
    assert summary['final_score'] == .1
    evaluate.assert_called_once()
    c.review_score.assert_called_once()
    c.model.json.assert_not_called()
    trace = json.loads((tmp_path / 'run/post_score/repair_001/iter_01/trace_meta.json').read_text())
    assert trace['exit_code'] == 1
    assert c.candidate_validation_history[-1]['aggregate_score_improved'] is False
    assert c.candidate_validation_history[-1]['validation_performed'] is False


def test_separate_draft_does_not_count_as_applying_the_selected_intervention(tmp_path):
    from mam.attribution import candidate_validation_queue
    c, vm, cfg, session, sink, old = fixture(tmp_path)
    evaluate = Mock(return_value=.1)
    with patch('core.loop.chat', side_effect=[program('save-separate-draft'), DONE]), \
            patch('core.loop.verify_independent', side_effect=AssertionError('Unexpected Verifier')):
        result, _, _, _, _ = run_post_score_repairs(
            'Save the result.', vm, cfg, sink, old, [], .1, session,
            AgentBudget(None, 100), evaluate)
    trial = c.candidate_validation_history[-1]
    assert result.status == 'candidate_not_applied'
    assert trial['execution_started'] is True
    assert trial['status'] == 'not_applied'
    assert trial['validation_performed'] is False
    assert trial['aggregate_score_improved'] is False
    candidate = {'id': trial['candidate_id'], 'statement': trial['statement'],
        'hypothesis_status': 'SUPPORTED', 'expected_decision_change': 'Apply the selected step.',
        'evidence': ['The original result is unchanged.']}
    queue = candidate_validation_queue({'candidate_hypotheses': [candidate]}, [trial])
    assert queue[0]['prior_validation_count'] == 0
    assert queue[0]['prior_trial_ids'] == []


def test_missing_effect_contract_cannot_start_an_unmeasurable_trial(tmp_path):
    from pathlib import Path
    c, vm, cfg, session, sink, old = fixture(tmp_path)
    record = c.store.active()['skill']
    (Path(record['path']) / 'gate.json').unlink()
    evaluate = Mock()
    with patch('core.loop.run_attempt') as actor:
        _, _, _, _, summary = run_post_score_repairs(
            'Save the result.', vm, cfg, sink, old, [], .1, session,
            AgentBudget(None, 100), evaluate)
    actor.assert_not_called()
    evaluate.assert_not_called()
    assert summary['repair_rounds'] == 0
    assert not c.candidate_validation_history


def test_default_mode_still_uses_original_verifier(tmp_path):
    c, vm, cfg, session, sink, old = fixture(tmp_path, direct=False)
    c.config.repeat_threshold = 99
    evaluate = Mock(return_value=1.0)
    with patch('core.loop.chat', side_effect=[program('save-result'), DONE]), \
            patch('core.loop.verify_independent', return_value=('pass', Findings('Confirmed'))) as verify:
        result, _, _, _, summary = run_post_score_repairs(
            'Save the result.', vm, cfg, sink, old, [], .1, session,
            AgentBudget(None, 100), evaluate)
    verify.assert_called_once()
    assert result.status == 'done'
    assert summary['direct_score_branches'] == 0
    assert c.budget.behavior_confirmations == 1
    assert cfg.independent_verify is True
    assert not (tmp_path / 'run/post_score/repair_001/submission.json').exists()


def test_direct_mode_without_admitted_candidate_does_not_run_an_unrelated_repair(tmp_path):
    c, vm, cfg, session, sink, old = fixture(tmp_path, candidate=False)
    evaluate = Mock()
    with patch('core.loop.run_attempt') as run:
        _, _, _, _, summary = run_post_score_repairs(
            'Save the result.', vm, cfg, sink, old, [], .1, session,
            AgentBudget(None, 100), evaluate)
    run.assert_not_called()
    evaluate.assert_not_called()
    assert summary['successful_evaluations'] == 1
    assert cfg.independent_verify is True
    with pytest.raises(ValueError, match='active admitted candidate'):
        post_score_execution_feedback(c, {}, direct_score=True)


@pytest.mark.parametrize('invalid', [1, 'true', None])
def test_direct_score_flag_requires_an_explicit_boolean(tmp_path, invalid):
    path = tmp_path / 'config.json'
    path.write_text(json.dumps({'post_score_candidate_direct_score': invalid}))
    with pytest.raises(ValueError, match='must be boolean'):
        MAMConfig.load(path)


def test_direct_score_flag_defaults_off_and_example_config_explicitly_enables_it():
    from pathlib import Path
    assert MAMConfig.load().post_score_candidate_direct_score is False
    example = Path(__file__).resolve().parents[1] / 'config/osworld/mam.candidate_trial.json'
    assert MAMConfig.load(example).post_score_candidate_direct_score is True


def test_gate_rejection_revision_then_one_actor_execution_and_grade(tmp_path):
    c, vm, cfg, session, sink, old = fixture(tmp_path, candidate=False)
    c.review_score = Controller.review_score.__get__(c)
    c.model = Mock(staged_attribution=False)
    c.evidence = Mock(last_rejected_quotes=[], anchor=Mock(return_value=[{'verified': True}]))
    c.installer = FakeInstaller(vm, c.store)
    c.post_score_history = [{'kind': 'program', 'iters': 4,
        'stdout': 'The current result is saved at /tmp/result.'}]
    c.skill = Mock()
    c.skill.revise.side_effect = [{'SKILL.md': 'Confirm the trial will succeed before changing.'},
                                 {'SKILL.md': 'Apply the selected change, then inspect.'}]
    routed = 0
    gated = 0

    def model(system, data, role):
        nonlocal routed, gated
        if role == 'mam_router':
            routed += 1
            return {'layer': 'skill', 'confidence': .9, 'reason': 'The selected method may help.',
                'evidence': ['The current result is saved at /tmp/result.'],
                'prediction': 'A missing step is applied to the original result.',
                'attribution_result': 'An alternative method may help.',
                'candidate_trial': True, 'selected_hypothesis': {'id': 'selected',
                    'statement': 'An alternative method may help.', 'hypothesis_status': 'UNRESOLVED'}}
        assert role == 'mam_gate'
        gated += 1
        return {'accepted': gated == 2, 'grounded': True, 'reusable': True,
            'constraints_preserved': True, 'executes_selected_trial': gated == 2,
            'blocking_prerequisites': [] if gated == 2 else ['Proof before modification'],
            'effect_probe': EFFECT_PROBE, 'reason': 'Apply before evaluating.'}

    c.model.json.side_effect = model
    evaluate = Mock(return_value=.8)
    with patch('core.loop.chat', side_effect=[program('save-result'), DONE]), \
            patch('core.loop.verify_independent', side_effect=AssertionError('Unexpected Verifier')):
        result, _, _, _, summary = run_post_score_repairs(
            'Save the result.', vm, cfg, sink, old, [], .1, session,
            AgentBudget(None, 100), evaluate)
    assert routed == 1 and gated == 2
    assert c.budget.completed_diagnoses == 1
    assert c.budget.candidates_generated == 2
    assert summary['repair_rounds'] == 1
    assert c.candidate_validation_history[-1]['validation_performed'] is True
    assert result.status == 'candidate_submitted'
    evaluate.assert_called_once()
