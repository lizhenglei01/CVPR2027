"""Applying one intervention is distinct from completing or grading a task."""
from unittest.mock import Mock

import pytest

from config.settings import Config
from mam.adapters import ModelAdapter
from mam.controller import Controller
from mam.smoke import FakeVM
from mam.trial_execution import (compare_effect, observe_effect,
                                 sync_candidate_artifact, validate_direct_edit_plan,
                                 validate_actor_action_plan, validate_effect_probe)
from mam.types import Diagnosis, MAMConfig


def test_candidate_artifact_sync_is_optional_but_rejects_failed_readback():
    assert sync_candidate_artifact({}, candidate={'id': 'x'})['ok'] is True
    result = sync_candidate_artifact(
        {'candidate_artifact_sync': lambda **kwargs: {
            'ok': False, 'error': 'disk value differs'}}, candidate={'id': 'x'})
    assert result['status'] == 'sync_failed'


def observed(state, *, target='/original/result', applied=False):
    return {'ok': True, 'observation': {'target': target, 'state': state, 'applied': applied}}


@pytest.mark.parametrize('after,status', [
    (observed('new', applied=True), 'applied'),
    (observed('old'), 'not_applied'),
    (observed('unrelated-change'), 'not_applied'),
    (observed('old', applied=True), 'not_applied'),
    (observed('new', target='/copy/result', applied=True), 'not_applied'),
    ({'ok': False, 'error': 'read unavailable'}, 'application_unknown'),
])
def test_effect_requires_the_selected_change_on_the_same_original_target(after, status):
    result = compare_effect(observed('old'), after)
    assert result['status'] == status
    assert result['applied'] is (status == 'applied')


def test_already_present_condition_does_not_prove_this_intervention_changed_it():
    result = compare_effect(observed('new', applied=True), observed('new', applied=True))
    assert result['status'] == 'application_unknown'
    assert result['applied'] is False


def test_actor_action_plan_requires_observable_preconditions_and_derived_probe():
    plan = {
        'target': 'the current scored system setting',
        'action': 'Apply the selected reversible state change.',
        'preconditions': ['A separate authorized access path is available.'],
        'source_basis': ['The current system setting is recorded in the task trace.'],
        'effect_probe': {'lang': 'bash', 'code': 'read-current-setting',
            'purpose': 'Read the selected setting and non-target state.',
            'change_path': ['setting'], 'expected_change': 'different_from_checkpoint',
            'source_basis': ['The current system setting is recorded in the task trace.']}}
    assert validate_actor_action_plan(plan) is plan
    with pytest.raises(ValueError, match='preconditions'):
        validate_actor_action_plan({**plan, 'preconditions': []})
    with pytest.raises(ValueError, match='derived state change'):
        validate_actor_action_plan({**plan, 'effect_probe': {
            **plan['effect_probe'], 'expected_change': None, 'alternative_value': 'off'}})


def test_actor_action_plan_reuses_plan_evidence_when_probe_omits_duplicate_basis():
    basis = ['The current system setting is recorded in the task trace.']
    plan = {
        'target': 'the current scored system setting',
        'action': 'Apply the selected reversible state change.',
        'preconditions': ['A separate authorized access path is available.'],
        'source_basis': basis,
        'effect_probe': {'lang': 'bash', 'code': 'read-current-setting',
            'purpose': 'Read the selected setting and non-target state.',
            'change_path': ['setting'], 'expected_change': 'different_from_checkpoint'}}

    normalized = validate_actor_action_plan(plan)

    assert normalized['effect_probe']['source_basis'] == basis


def test_environment_state_trial_requires_same_non_target_fingerprint():
    before = {'ok': True, 'expected_change': 'different_from_checkpoint',
        'observation': {'target': 'system-A', 'state': {'setting': 'on'},
                        'selected_value': 'on', 'applied': None,
                        'invariant_fingerprint': 'stable'}}
    after = {'ok': True, 'expected_change': 'different_from_checkpoint',
        'observation': {'target': 'system-A', 'state': {'setting': 'off'},
                        'selected_value': 'off', 'applied': None,
                        'invariant_fingerprint': 'stable'}}
    assert compare_effect(before, after, require_invariant=True)['applied'] is True
    changed_other_state = {**after, 'observation': {
        **after['observation'], 'invariant_fingerprint': 'changed'}}
    result = compare_effect(before, changed_other_state, require_invariant=True)
    assert result['status'] == 'application_unknown'
    assert result['applied'] is False


def test_candidate_planner_routes_checkable_state_change_to_actor_without_component():
    selected = {'id': 'state_change',
        'statement': 'A current operational setting may need a bounded change.',
        'hypothesis_status': 'UNRESOLVED',
        'expected_decision_change': 'Test the selected alternative on the same target.',
        'unresolved_facts': ['Whether the state change is needed.'],
        'target_field': 'active service setting',
        'trial_priority': {'intervention_target': 'operational_state',
                           'trial_mode': 'multistep'}}
    probe = {'lang': 'bash', 'code': 'read-state',
        'purpose': 'Read selected and non-target state.',
        'change_path': ['setting'], 'expected_change': 'different_from_checkpoint',
        'source_basis': ['The recorded system setting is in the source trace.']}
    route = {'selected_candidate_id': selected['id'], 'route': 'actor_action',
        'layer': 'none', 'precondition_scope': 'environment_observable',
        'actor_action_plan': {'target': 'the current scored system setting',
            'action': 'Apply the bounded selected state change.',
            'preconditions': ['The alternate management path is observed to work.'],
            'source_basis': ['The recorded system setting is in the source trace.'],
            'effect_probe': probe}}
    model = ModelAdapter.__new__(ModelAdapter)
    model.json = Mock(return_value=route)
    result = model.classify_candidate_hypothesis(
        {'isolated_execution_trial': True}, {'attribution_result': 'candidate remains unresolved'},
        [selected])
    assert result['trial_route'] == 'actor_action'
    assert result['candidate_trial'] is True
    assert result['layer'] == 'none'
    assert result['trial_effect_probe'] == probe
    assert 'do not stop after checking' in result['actor_feedback'].lower()
    assert 'memory' not in result and 'skill' not in result


def test_candidate_planner_rejects_actor_action_when_user_fact_is_required():
    selected = {'id': 'state_change', 'statement': 'A setting may need a change.',
        'hypothesis_status': 'UNRESOLVED', 'target_field': 'active service setting',
        'trial_priority': {'intervention_target': 'operational_state', 'trial_mode': 'multistep'}}
    route = {'selected_candidate_id': selected['id'], 'route': 'actor_action',
        'layer': 'none', 'precondition_scope': 'external_user_input',
        'actor_action_plan': {}}
    model = ModelAdapter.__new__(ModelAdapter)
    model.json = Mock(return_value=route)
    with pytest.raises(ValueError, match='external or unknown fact'):
        model.classify_candidate_hypothesis(
            {'isolated_execution_trial': True}, {'attribution_result': 'candidate'}, [selected])


def test_bounded_full_field_direct_edit_is_admitted():
    old = 'old content ' * 250
    new = 'source section ' * 130
    plan = {
        'target': 'The saved browser record', 'current_value': old,
        'alternative_value': new,
        'edit_instruction': 'Replace only the selected field. ' + old + new,
        'source_basis': ['The saved browser record contains the field.'],
        'effect_probe': {'lang': 'python', 'code': 'read_saved_record()',
                         'purpose': 'Read the saved field.',
                         'change_path': ['field'], 'alternative_value': new,
                         'source_basis': ['The saved browser record contains the field.']},
    }
    assert len(plan['edit_instruction']) > 4000
    assert validate_direct_edit_plan(plan) is plan


@pytest.mark.parametrize('probe', [None, {}, {'lang': 'python', 'code': 'print("PASS")'}])
def test_unbound_completion_claim_is_not_an_effect_probe(probe):
    with pytest.raises(ValueError, match='effect_probe'):
        validate_effect_probe(probe)


@pytest.mark.parametrize('suffix,valid', [('\n[exit 0]', True), ('', True),
                                         ('\nextra chatter\n[exit 0]', False)])
def test_effect_read_understands_only_the_native_transport_envelope(suffix, valid):
    import json
    from env.vm import Trace
    vm = Mock()
    vm.run_script.return_value = Trace(stdout=json.dumps(
        observed({'selected': 'old'})['observation']) + suffix,
                                       exit_code=0, secs=.01)
    probe = {'lang': 'python', 'code': 'read_current_target()',
             'purpose': 'Read the current result.', 'source_basis': ['The current result exists.'],
             'change_path': ['selected'], 'alternative_value': 'new'}
    result = observe_effect(vm, probe)
    assert result['ok'] is valid
    if valid:
        assert result['observation']['target'] == '/original/result'
    vm.run_script.assert_called_once_with('python', probe['code'], timeout=30)


@pytest.mark.parametrize('blocking,faithful', [(['Confirm the disputed premise first.'], True),
                                               ([], False), ([], True)])
def test_gate_requires_executable_application_in_the_authorized_trial(tmp_path, blocking, faithful):
    c = Controller('Update the result.', FakeVM(), Config(), tmp_path / 'mam',
                   MAMConfig(post_score_candidate_direct_score=True))
    c.model = Mock()
    c.evidence = Mock(last_rejected_quotes=[])
    c.model.json.return_value = {'accepted': True, 'grounded': True, 'reusable': True,
        'constraints_preserved': True, 'executes_selected_trial': faithful,
        'blocking_prerequisites': blocking, 'effect_probe': {'lang': 'python',
            'code': 'print("observation")', 'purpose': 'Read the current result.',
            'change_path': ['selected'], 'alternative_value': 'new',
            'source_basis': ['The existing result is available.']}}
    accepted, gate = c._gate({'SKILL.md': 'Apply the conditional alternative.'},
        Diagnosis(layer='skill', confidence=.8, reason='Test the selected method.',
                  candidate_trial=True), isolated_trial=True)
    assert accepted is (faithful and not blocking)
    assert gate['accepted'] is accepted


def test_gate_allows_a_skill_to_derive_its_trial_value_from_observations(tmp_path):
    c = Controller('Count visible motifs and update the answer.', FakeVM(), Config(),
                   tmp_path / 'mam', MAMConfig(post_score_candidate_direct_score=True))
    c.model = Mock()
    c.evidence = Mock(last_rejected_quotes=[], anchor=Mock(return_value=[]))
    c.model.json.return_value = {
        'accepted': True, 'grounded': True, 'reusable': True,
        'constraints_preserved': True, 'executes_selected_trial': True,
        'blocking_prerequisites': [],
        'effect_probe': {
            'lang': 'python', 'code': 'read_count_vector()',
            'purpose': 'Read the current count vector from the scored workbook.',
            'change_path': ['counts'],
            'expected_change': 'different_from_checkpoint'},
        'source_basis': ['The task asks for three observed section counts.']}
    accepted, gate = c._gate(
        {'SKILL.md': 'Observe each section, derive the count vector, then update the workbook.'},
        Diagnosis(layer='skill', confidence=.8, reason='The counting method must derive the values.',
                  candidate_trial=True), isolated_trial=True)
    assert accepted is True
    prompt = c.model.json.call_args.args[0]
    assert 'A value the Skill is designed to compute is an output' in prompt
    assert gate['effect_probe']['expected_change'] == 'different_from_checkpoint'


def test_effect_probe_supports_method_derived_output_without_known_value():
    from env.vm import Trace
    from mam.trial_execution import observe_effect, compare_effect, validate_effect_probe
    vm = Mock()
    probe = {'lang': 'python', 'code': 'read_count_vector()',
             'purpose': 'Read the selected answer vector.',
             'change_path': ['counts'],
             'expected_change': 'different_from_checkpoint',
             'source_basis': ['The task requests a count for each section.']}
    validate_effect_probe(probe)
    vm.run_script.side_effect = [
        Trace(stdout='{"target":"answers.xlsx","state":{"counts":[2,4,2]},"invariant_fingerprint":"same"}\n[exit 0]', exit_code=0, secs=.01),
        Trace(stdout='{"target":"answers.xlsx","state":{"counts":[2,3,3]},"invariant_fingerprint":"same"}\n[exit 0]', exit_code=0, secs=.01)]
    before = observe_effect(vm, probe)
    after = observe_effect(vm, probe)
    assert before['ok'] and before['observation']['applied'] is None
    assert after['ok'] and after['observation']['applied'] is None
    assert compare_effect(before, after)['applied'] is True


def test_ordinary_gate_does_not_authorize_a_hypothetical_intervention(tmp_path):
    c = Controller('Update the result.', FakeVM(), Config(), tmp_path / 'mam',
                   MAMConfig(post_score_candidate_direct_score=True))
    c.model = Mock()
    c.model.json.return_value = {'accepted': True, 'grounded': True,
        'reusable': True, 'constraints_preserved': True}
    accepted, _ = c._gate({'SKILL.md': 'Check the source requirements.'},
        Diagnosis(layer='skill', confidence=.8, reason='Check a method.', candidate_trial=True))
    assert accepted is True
    assert 'ISOLATED EXECUTION TRIAL' not in c.model.json.call_args.args[0]


def test_application_uses_the_locked_decision_property_not_a_model_written_verdict():
    import json
    from env.vm import Trace
    vm = Mock()
    probe = {'lang': 'python', 'code': 'read_current_target()', 'purpose': 'Read the selected mode.',
             'source_basis': ['The current result has a selected mode.'],
             'change_path': ['selected_mode'], 'alternative_value': 'alternative'}
    vm.run_script.side_effect = [
        Trace(stdout=json.dumps({'target': '/original/result',
            'state': {'selected_mode': 'original', 'heading': 'Preview'},
            'applied': True}) + '\n[exit 0]', exit_code=0, secs=.01),
        Trace(stdout=json.dumps({'target': '/original/result',
            'state': {'selected_mode': 'alternative', 'heading': 'Preview'},
            'applied': False}) + '\n[exit 0]', exit_code=0, secs=.01)]
    before = observe_effect(vm, probe)
    after = observe_effect(vm, probe)
    assert before['observation']['applied'] is False
    assert after['observation']['applied'] is True
    assert compare_effect(before, after)['applied'] is True


@pytest.mark.parametrize('rejected,accepted', [([], True), (['Unmatched summary.'], True),
    (['The current result is available.', 'Unmatched summary.'], False)])
def test_probe_preserves_grounded_evidence_without_claiming_unmatched_quotes(tmp_path, rejected, accepted):
    c = Controller('Update the result.', FakeVM(), Config(), tmp_path / 'mam', MAMConfig())
    c.model = Mock()
    c.evidence = Mock(last_rejected_quotes=rejected)
    c.model.json.return_value = {'accepted': True, 'grounded': True, 'reusable': True,
        'constraints_preserved': True, 'executes_selected_trial': True,
        'blocking_prerequisites': [], 'effect_probe': {'lang': 'python', 'code': 'read_target()',
            'purpose': 'Read the current result.', 'change_path': ['selected'],
            'alternative_value': 'new',
            'source_basis': ['The current result is available.', 'Unmatched summary.']}}
    result, gate = c._gate({'SKILL.md': 'Apply the selected alternative.'},
        Diagnosis(layer='skill', confidence=.8, reason='Test the selected method.',
                  candidate_trial=True), isolated_trial=True)
    assert result is accepted
    assert not set(rejected) & set(gate['effect_probe']['source_basis'])
    if rejected:
        assert gate['effect_probe_rejected_quotes'] == rejected


@pytest.mark.parametrize('direct,accept_revision,max_evolutions,expected_generations', [
    (True, True, 3, 2), (True, False, 2, 2), (True, True, 1, 1),
    (False, True, 3, 1),
])
def test_rejected_trial_is_revised_with_feedback_without_another_attribution(
        tmp_path, direct, accept_revision, max_evolutions, expected_generations):
    import json
    from mam.smoke import FakeInstaller
    c = Controller('Update the existing result.', FakeVM(), Config(max_iters=40),
        tmp_path / 'mam', MAMConfig(post_score_candidate_direct_score=direct,
            max_evolutions=max_evolutions, repeat_threshold=99))
    c.evidence = Mock(last_rejected_quotes=[], anchor=Mock(return_value=[{"verified": True}]))
    c.installer = FakeInstaller(c.installer.vm, c.store)
    c.skill = Mock()
    c.skill.revise.side_effect = [
        {'method/SKILL.md': 'Wait for proof of improvement before changing the result.'},
        {'method/SKILL.md': 'Apply the selected alternative on the existing result, then inspect.'}]
    hypothesis = {'id': 'alternative', 'statement': 'The existing method may reject a valid route.',
                  'hypothesis_status': 'UNRESOLVED'}
    rejection = {'accepted': False, 'grounded': True, 'reusable': False,
        'constraints_preserved': False, 'executes_selected_trial': False,
        'reason': 'Proof of the trial outcome must not be a prerequisite to the trial.'}
    acceptance = {'accepted': True, 'grounded': True, 'reusable': True,
        'constraints_preserved': True, 'executes_selected_trial': True,
        'blocking_prerequisites': [], 'effect_probe': {'lang': 'python', 'code': 'read_result()',
            'purpose': 'Read the selected mode.', 'source_basis': ['Existing result uses the old mode.'],
            'change_path': ['mode'], 'alternative_value': 'new'}}
    routed = 0
    gated = 0

    def model(system, data, role):
        nonlocal routed, gated
        if role == 'mam_router':
            routed += 1
            return {'layer': 'skill', 'confidence': .9, 'reason': 'Test the alternative method.',
                'evidence': ['Existing result uses the old mode.'],
                'prediction': 'The existing result uses the alternative mode.',
                'candidate_trial': True, 'selected_hypothesis': hypothesis}
        assert role == 'mam_gate'
        gated += 1
        return dict(acceptance if gated > 1 and accept_revision else rejection)

    c.model = Mock(staged_attribution=False)
    c.model.json.side_effect = model
    c(dict(kind='program', iters=1, remaining=39, code='read_result()',
           stdout='Existing result uses the old mode.', exit_code=0))
    decision = c.review_score(.1, 39)
    assert routed == 1
    assert c.budget.completed_diagnoses == 1
    assert c.skill.revise.call_count == expected_generations
    assert c.budget.evolutions == expected_generations
    assert c.budget.candidates_generated == expected_generations
    assert c.candidate_validation_history == []  # generation is not an executed trial
    events = [json.loads(line) for line in (c.store.root / 'events.jsonl').read_text().splitlines()]
    rejected = next(row for row in events if row['kind'] == 'candidate_rejected')
    original = json.loads((c.store.root / 'versions/skill' / rejected['version'] / 'candidate.json').read_text())
    assert c.store.content(original)['method/SKILL.md'].startswith('Wait for proof')
    if expected_generations > 1:
        call = c.skill.revise.call_args_list[1]
        assert call.args[2]['version'] == rejected['version']
        revised_diagnosis = call.kwargs['diagnosis']
        assert revised_diagnosis['selected_hypothesis'] == hypothesis
        assert revised_diagnosis['candidate_revision_feedback']['gate'] == rejection
    if direct and accept_revision and expected_generations > 1:
        assert decision['action'] == 'EVOLVE_SKILL'
        active = c.store.active()['skill']
        assert active['metadata']['revises_rejected_version'] == original['version']
        assert original['version'] not in c.installer.vm.components
        assert list(c.installer.vm.components) == [active['version']]
    else:
        assert c.store.active()['skill'] is None
        assert not c.installer.vm.components


@pytest.mark.parametrize('budget,gate_accepts', [(1, True), (3, True), (2, False)])
def test_format_failure_retries_same_hypothesis_and_never_installs_an_unchecked_draft(
        tmp_path, budget, gate_accepts):
    import json
    from mam.skill_schema import SkillFormatError
    from mam.smoke import FakeInstaller
    c = Controller('Update the existing result.', FakeVM(), Config(max_iters=40),
        tmp_path / 'mam', MAMConfig(post_score_candidate_direct_score=True,
            max_evolutions=budget, repeat_threshold=99))
    c.evidence = Mock(last_rejected_quotes=[], anchor=Mock(return_value=[{'verified': True}]))
    c.installer = FakeInstaller(c.installer.vm, c.store)
    c.skill = Mock()
    c.skill.revise.side_effect = SkillFormatError('test-method',
                                               ['applicability (nested under procedure)'])
    c.skill.repair_format.return_value = {'test-method/SKILL.md': 'Apply the alternative method.'}
    hypothesis = {'id': 'alternative', 'statement': 'The existing method may reject a valid route.',
                  'hypothesis_status': 'UNRESOLVED'}
    roles = []

    def model(system, data, role):
        roles.append(role)
        if role == 'mam_router':
            return {'layer': 'skill', 'confidence': .9, 'reason': 'Test the alternative method.',
                'evidence': ['Existing result uses the old mode.'],
                'prediction': 'The existing result uses the alternative mode.',
                'candidate_trial': True, 'selected_hypothesis': hypothesis}
        assert role == 'mam_gate'
        return {'accepted': gate_accepts, 'grounded': True, 'reusable': True,
            'constraints_preserved': True, 'executes_selected_trial': True,
            'blocking_prerequisites': [], 'effect_probe': {'lang': 'python',
                'code': 'read_result()', 'purpose': 'Read the selected mode.',
                'source_basis': ['Existing result uses the old mode.'],
                'change_path': ['mode'], 'alternative_value': 'new'}}

    c.model = Mock(staged_attribution=False)
    c.model.json.side_effect = model
    c(dict(kind='program', iters=1, remaining=39, code='read_result()',
           stdout='Existing result uses the old mode.', exit_code=0))
    c.review_score(.1, 39)
    assert roles.count('mam_router') == 1
    assert c.budget.completed_diagnoses == 1
    c.skill.revise.assert_called_once()
    assert c.skill.repair_format.call_count == int(budget > 1)
    assert roles.count('mam_gate') == int(budget > 1)
    assert c.budget.candidates_generated == int(budget > 1)
    feedback = json.loads((c.store.root / 'analysis/1/format_rejection.json').read_text())
    assert feedback['selected_hypothesis'] == hypothesis
    assert feedback['missing_fields'] == ['applicability (nested under procedure)']
    assert not c.candidate_validation_history  # no Actor or behavior validation in this test
    assert bool(c.store.active()['skill']) == (budget > 1 and gate_accepts)
    assert bool(c.installer.vm.components) == (budget > 1 and gate_accepts)


def test_repeated_format_failures_stop_at_existing_budget_without_a_candidate(tmp_path):
    from mam.skill_schema import SkillFormatError
    c = Controller('Update the existing result.', FakeVM(), Config(), tmp_path / 'mam',
                   MAMConfig(max_evolutions=3))
    c.skill = Mock()
    c.skill.revise.side_effect = SkillFormatError('test-method', ['procedure'])
    c.skill.repair_format.side_effect = SkillFormatError('test-method', ['validation'])
    c._gate = Mock()
    diagnosis = Diagnosis(layer='skill', confidence=.9, reason='Fix the evidenced method.')
    candidate = c._generate_gated_candidate(diagnosis, {}, [], None, None, 'create_new', 40)
    assert candidate is None
    assert c.budget.evolutions == 3  # inherited evolution budget; no new retry/call cap
    assert c.skill.revise.call_count == 1
    assert c.skill.repair_format.call_count == 2
    c._gate.assert_not_called()
    assert c.budget.candidates_generated == 0
    assert c.store.active()['skill'] is None
    assert all((c.store.root / f'analysis/{i}/format_rejection.json').exists()
               for i in (1, 2, 3))


def test_transport_failure_is_not_retried_as_a_skill_format_repair(tmp_path):
    c = Controller('Update the existing result.', FakeVM(), Config(), tmp_path / 'mam', MAMConfig())
    c.skill = Mock()
    c.skill.revise.side_effect = RuntimeError('model connection unavailable')
    with pytest.raises(RuntimeError, match='model connection unavailable'):
        c._generate_gated_candidate(
            Diagnosis(layer='skill', confidence=.9, reason='Fix method.'), {}, [],
            None, None, 'create_new', 40)
    c.skill.repair_format.assert_not_called()
