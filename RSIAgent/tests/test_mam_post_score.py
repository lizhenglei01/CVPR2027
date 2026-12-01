"""Aggregate-score repair preserves verdicts, evidence boundaries and run budgets."""
import copy
import json
from unittest.mock import Mock, patch

import pytest

from config.settings import Config
from core.loop import LoopResult
from core.run_budget import AgentBudget, current_budget
from core.trace import ArtifactSink
from mam.controller import Controller
from mam.runtime import post_score_execution_feedback, run_post_score_repairs
from mam.smoke import FakeInstaller, FakeVM, ScriptedModel
from mam.types import MAMConfig


def controller(tmp_path):
    cfg = Config(model='scripted', max_iters=40, wall_clock_secs=3600)
    vm = FakeVM()
    c = Controller('Open the dialog.', vm, cfg, tmp_path / 'mam',
                   MAMConfig(repeat_threshold=99, evidence_window=2),
                   evidence=Mock(anchor=Mock(return_value=[{'verified': True}]),
                                 last_rejected_quotes=[]))

    class RecordingModel(ScriptedModel):
        inputs = []

        def json(self, system, data, role):
            self.inputs.append((role, copy.deepcopy(data)))
            return super().json(system, data, role)

    c.model = RecordingModel(c.budget)
    c.memory.model = c.model
    c.installer = FakeInstaller(vm, c.store)
    return c, vm, cfg


def observe(c, iters, text='dialog still closed'):
    return c(dict(kind='program', iters=iters, remaining=35, code='inspect_dialog()',
                  stdout=text, exit_code=0, infra_fail=False))


def test_low_score_triggers_after_pass_and_retains_early_full_evidence(tmp_path):
    c, _, _ = controller(tmp_path)
    original = 'early source observation ' + 'x' * 7000
    observe(c, 1, original)
    observe(c, 2, 'another actual source observation')
    observe(c, 3)
    decision = c(dict(kind='verification', iters=4, remaining=35,
                      verdict='pass', findings='The dialog is complete.', items=[]))
    assert decision['action'] == 'CONTINUE'
    assert c.budget.calls == 0
    assert len(c._skill_generation_events()) == 4  # exceeds the two-event prompt window
    assert c._skill_generation_events()[0]['stdout'] == original
    decision = c.review_score(.1, 35)
    assert decision['action'] == 'EVOLVE_MEMORY'
    routed = next(data for role, data in c.model.inputs if role == 'mam_router')
    assert routed['trigger'] == 'post_score_below_threshold'
    assert routed['events'][0]['stdout'] == original
    assert routed['events'][-1]['verdict'] == 'pass'
    assert 'external_aggregate_feedback' in routed
    assert 'score' not in routed
    assert c.post_score_events is None


def test_large_guest_output_is_bounded_only_in_model_request(tmp_path):
    c, _, _ = controller(tmp_path)
    source_start = 'The source says to check the approved period.'
    source_end = 'The saved document used the observed period.'
    huge_output = source_start + 'x' * 2_540_000 + source_end
    observe(c, 1, huge_output)
    c.post_score_events = list(c.post_score_history)
    routed_events = c._model_diagnosis_events()
    assert len(json.dumps(routed_events, ensure_ascii=False)) < 700_000
    assert source_start in routed_events[0]['stdout']
    assert source_end in routed_events[0]['stdout']
    assert c.post_score_history[0]['stdout'] == huge_output
    assert c._skill_generation_events()[0]['stdout'] == huge_output
    assert c._skill_generation_events()[0]['code'] == 'inspect_dialog()'


def test_look_observation_archives_every_supplied_image(tmp_path):
    c, _, _ = controller(tmp_path)
    images = [f'view-{i}'.encode() for i in range(4)]

    c(dict(kind='look', iters=1, remaining=35, path='/viewer',
           question='Count unique items across views.',
           observation='The model inspected the supplied views.', images=images))

    saved = c.post_score_history[-1]['image_paths']
    assert len(saved) == len(images)
    assert c._skill_generation_events()[-1]['image_paths'] == saved
    assert [__import__('pathlib').Path(path).read_bytes() for path in saved] == images
    assert c.post_score_history[-1]['source_observation'] == (
        'The model inspected the supplied views.')
    from mam.attribution import source_only_attribution_input
    source = source_only_attribution_input({
        'instruction': 'Count unique items.', 'events': c.post_score_history})
    assert source['events'][-1]['source_observation'] == (
        'The model inspected the supplied views.')
    assert 'observation' not in source['events'][-1]


@pytest.mark.parametrize('score', [0.0, .5, .7978696007388463, .999999])
def test_every_incomplete_score_triggers_by_default(tmp_path, score):
    c, _, _ = controller(tmp_path)
    observe(c, 1)
    assert c.review_score(score, 35)['action'] == 'EVOLVE_MEMORY'
    routed = next(data for role, data in c.model.inputs if role == 'mam_router')
    assert routed['trigger'] == 'post_score_below_threshold'
    assert 'score' not in routed


def test_full_score_does_not_trigger(tmp_path):
    c, _, _ = controller(tmp_path)
    observe(c, 1)
    assert c.review_score(1.0, 35)['action'] == 'CONTINUE'
    assert c.budget.calls == 0


def test_explicit_custom_threshold_is_preserved(tmp_path):
    c, _, _ = controller(tmp_path)
    c.config.post_score_threshold = .5
    observe(c, 1)
    assert c.review_score(.5, 35)['action'] == 'CONTINUE'
    assert c.budget.calls == 0


@pytest.mark.parametrize('score', [float('nan'), float('inf'), -.1, 1.1, True])
def test_non_scores_do_not_trigger_attribution(tmp_path, score):
    c, _, _ = controller(tmp_path)
    with pytest.raises(ValueError, match='finite number'):
        c.review_score(score, 35)
    assert c.budget.calls == 0


def test_score_repair_reuses_vm_and_budget_and_keeps_hidden_details_private(tmp_path):
    c, vm, cfg = controller(tmp_path)
    observe(c, 1)
    old = LoopResult(status='done', iters=5, turns=6, inspections=[(6, 'pass')])
    history = [{'role': 'user', 'content': 'original evidence'},
               {'role': 'assistant', 'content': 'original answer'}]
    verifier = object()
    session = dict(controller=c, config=cfg,
                   verifier_sessions={'same-verifier': verifier},
                   runtime_state=dict(active_history=history, active_cfg=cfg,
                                      active_verifier_identity='same-verifier'))
    budget = AgentBudget(None, 80)
    budget.turns = 10
    sink = ArtifactSink(str(tmp_path / 'run'))

    def attempt(instruction, same_vm, active_cfg, stage, **kwargs):
        assert same_vm is vm
        assert kwargs['verifier_session'] is verifier
        assert kwargs['initial_history'] == history
        assert kwargs['iter_offset'] == 5
        assert kwargs['iters_budget'] == 35
        assert 'MAM active memory' in kwargs['opening_extra']
        assert 'PRIVATE_EXPECTED_ANSWER' not in kwargs['opening_extra']
        assert current_budget() is budget
        current_budget().turns += 2
        c(dict(kind='verification', iters=7, remaining=33,
               verdict='pass', findings='Confirmed revised dialog.', items=[]))
        return LoopResult(status='done', iters=2, turns=2,
                          inspections=[(2, 'pass')]), history + [
                              {'role': 'user', 'content': 'new evidence'},
                              {'role': 'assistant', 'content': 'new answer'}]

    def evaluate():
        assert current_budget() is None
        return {'score': 1.0, 'details': 'PRIVATE_EXPECTED_ANSWER'}

    prepare = Mock()
    with patch('core.loop.run_attempt', side_effect=attempt) as run:
        res, _, _, report, summary = run_post_score_repairs(
            'Open the dialog.', vm, cfg, sink, old, history,
            {'score': .1, 'details': 'PRIVATE_EXPECTED_ANSWER'}, session,
            budget, evaluate, prepare_actor=prepare)
    assert run.call_count == 1
    prepare.assert_called_once()
    assert budget.turns == 15  # existing 10 + router/generator/gate 3 + follow-up 2
    assert res.iters == 7 and res.turns == 8
    assert res.inspections == [(6, 'pass'), (8, 'pass')]
    assert report['score'] == 1.0
    assert summary['initial_score'] == .1 and summary['final_score'] == 1
    assert summary['repair_rounds'] == 1 and summary['successful_evaluations'] == 2
    assert 'PRIVATE_EXPECTED_ANSWER' not in json.dumps(c.model.inputs)
    scores = json.loads((tmp_path / 'run/post_score/score_history.json').read_text())
    assert [row['score'] for row in scores] == [.1, 1]


def test_exhausted_original_budget_does_not_create_a_new_budget(tmp_path):
    c, vm, cfg = controller(tmp_path)
    budget = AgentBudget(None, 10)
    budget.turns = 10
    evaluate = Mock()
    result = LoopResult(status='done', iters=5, inspections=[(5, 'pass')])
    _, _, _, _, summary = run_post_score_repairs(
        'Open the dialog.', vm, cfg, ArtifactSink(str(tmp_path / 'run')),
        result, [], .1, {'controller': c}, budget, evaluate)
    assert summary['repair_rounds'] == 0
    assert c.budget.calls == 0
    evaluate.assert_not_called()


def test_admitted_trial_forwards_its_actual_working_premise_without_a_target_answer(tmp_path):
    c, _, _ = controller(tmp_path)
    premise = 'An observed alternative may satisfy the requirement without the added condition.'
    record = c.store.candidate('memory', {'MEMORY.txt': 'A conditional transferable lesson.'}, {
        'diagnosis': {'candidate_trial': True, 'attribution_result': premise}})
    c.store.activate(record)
    feedback = post_score_execution_feedback(c, {'feedback': 'Apply the admitted lesson.'})
    assert 'Admitted working premise: ' + premise in feedback
    assert 'actual task environment' in feedback
    assert 'separate session' in feedback
    assert 'Preserve explicit user constraints' in feedback
    assert 'instruction to the Verifier to accept' in feedback
    assert 'PRIVATE_EXPECTED_ANSWER' not in feedback


def test_regular_repair_does_not_receive_an_admitted_trial_instruction(tmp_path):
    c, _, _ = controller(tmp_path)
    feedback = post_score_execution_feedback(c, {'feedback': 'Inspect the source.'})
    assert 'Admitted working premise:' not in feedback
    assert 'Inspect the source.' in feedback


def test_unresolved_selected_trial_preserves_uncertainty_and_defers_other_causes(tmp_path):
    c, _, _ = controller(tmp_path)
    selected = {'id': 'untried', 'statement': 'The observed equipment may not meet the conditions.',
                'hypothesis_status': 'UNRESOLVED'}
    record = c.store.candidate('skill', {'candidate.txt': 'A conditional validation method.'}, {
        'diagnosis': {'candidate_trial': True, 'attribution_result': selected['statement'],
                      'selected_hypothesis': selected}})
    c.store.activate(record)
    feedback = post_score_execution_feedback(c, {'feedback': 'Inspect the operating specification.'})
    assert 'Selected validation hypothesis: ' + selected['statement'] in feedback
    assert 'Original status: UNRESOLVED' in feedback
    assert 'Previously tested hypotheses remain deferred' in feedback
    assert 'never override a concrete counterexample' in feedback.lower()
    assert 'original Verifier' in feedback


def test_selected_trial_history_requires_execution_and_records_only_aggregate_outcome(tmp_path):
    c, vm, cfg = controller(tmp_path)
    selected = {'id': 'operating_limit', 'statement': 'The operating limit may be insufficient.',
                'hypothesis_status': 'UNRESOLVED'}
    record = c.store.candidate('skill', {'candidate.txt': 'Inspect the operating limit.'}, {
        'diagnosis': {'candidate_trial': True, 'attribution_result': selected['statement'],
                      'selected_hypothesis': selected}})
    c.store.activate(record)
    c.review_score = Mock(return_value={'action': 'EVOLVE_SKILL', 'feedback': 'Test the operating limit.'})
    state = {'controller': c, 'config': cfg, 'verifier_sessions': {},
             'runtime_state': {'active_cfg': cfg, 'active_history': []}}
    result = LoopResult(status='done', iters=5, programs_run=2)
    with patch('core.loop.run_attempt', return_value=(
            LoopResult(status='done', iters=2, programs_run=1), [])):
        run_post_score_repairs('Open the dialog.', vm, cfg, ArtifactSink(str(tmp_path / 'run')),
            result, [], .1, state, AgentBudget(None, 100),
            lambda: {'score': 1.0, 'details': 'PRIVATE_EXPECTED_ANSWER'})
    history = c.candidate_validation_history
    assert len(history) == 1
    assert history[0]['execution_started'] is True
    assert history[0]['candidate_id'] == selected['id']
    assert history[0]['hypothesis_status'] == 'UNRESOLVED'
    assert history[0]['aggregate_score_improved'] is True
    assert history[0]['status'] == 'completed'
    assert 'PRIVATE_EXPECTED_ANSWER' not in json.dumps(history)
    assert json.loads((c.store.root / 'state.json').read_text())['candidate_validation_history'] == history


def test_distinct_hypotheses_cannot_be_combined_in_one_actor_trial(tmp_path):
    c, _, _ = controller(tmp_path)
    for layer, premise in [('memory', 'Test rule A.'), ('skill', 'Test method B.')]:
        record = c.store.candidate(layer, {'candidate.txt': 'A branch-specific candidate.'}, {
            'diagnosis': {'candidate_trial': True, 'attribution_result': premise}})
        c.store.activate(record)
    with pytest.raises(ValueError, match='separate checkpoint trials'):
        post_score_execution_feedback(c, {'feedback': 'Do not mix these branches.'})
