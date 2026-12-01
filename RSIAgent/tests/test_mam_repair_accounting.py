"""Count real, independently rechecked repairs without merging different defects."""
import copy
import json
import shlex
from pathlib import Path
from unittest.mock import Mock

import pytest

from config.settings import Config
from core.run_budget import AgentBudget
from mam.action_evidence import ActionEvidenceRecorder
from mam.budget import BudgetController
from mam.controller import Controller
from mam.event_progress import EventProgressLedger
from mam.monitor import OnlineMonitor
from mam.progress import ProgressTracker
from mam.repair_evidence import captured_changes
from mam.types import MAMConfig
from test_mam_action_validation import LocalArtifactVM

TASK = 'Preserve formatting in note.txt.'


def claim(text, prop='bold=false', indices=None, **extra):
    row = dict(goal_id='G1', instruction_quote=TASK, status='unsatisfied',
               category='task', report_quote=text)
    if indices is not None:
        row['repair_review'] = dict(action_indices=indices, is_repair=True,
            inspection_fresh=True, distinct_from_previous=True,
            method='apply a different formatting mechanism',
            reason='The selected recorded edit repairs the inspected formatting defect.',
            problem_binding=dict(target_quote='note.txt', property_quote=prop), **extra)
    return row


def check(ledger, step, prop='bold=false', indices=None, **extra):
    text = f'Inspection {step}: note.txt has {prop} after inspecting the saved edit.'
    event = dict(kind='verification', iters=step, remaining=100, verdict='wrong', findings=text)
    ref = ledger.observe(event)
    ledger.update(ref, [claim(text, prop, indices, **extra)])
    return event, ref


def action(ledger, step, code, exit_code=0, **extra):
    return ledger.observe(dict(kind='program', iters=step, remaining=100,
                               code=code, stdout='', exit_code=exit_code, **extra))


def test_no_modifications_repeated_checks_never_count_repairs():
    ledger = EventProgressLedger(TASK, MAMConfig(trigger_policy='event'))
    check(ledger, 1)
    check(ledger, 2, indices=[0])
    event, _ = check(ledger, 3, indices=[0])
    assert ledger.goals['G1']['failed_repairs'] == 0
    assert not ledger.risk(event)['goal_ids']


def test_different_problems_of_same_goal_never_combine():
    ledger = EventProgressLedger(TASK, MAMConfig(trigger_policy='event'))
    check(ledger, 1)
    action(ledger, 2, 'repair_bold()')
    check(ledger, 3, indices=[0])
    action(ledger, 4, 'repair_italic()')
    event, _ = check(ledger, 5, prop='italic=false', indices=[0])
    assert ledger.goals['G1']['failed_repairs'] == 1
    assert len(ledger.goals['G1']['failure_history']) == 0
    assert 'prior Verifier' in ledger.current_attempt['associations'][0]['reason']
    assert not ledger.risk(event)['goal_ids']
    action(ledger, 6, 'repair_italic_again()')
    event, _ = check(ledger, 7, prop='italic=false', indices=[0])
    assert ledger.goals['G1']['failed_repairs'] == 1
    assert len(ledger.goals['G1']['failure_history']) == 1
    assert not ledger.risk(event)['goal_ids']


def test_two_repairs_have_separate_post_action_verifications_and_no_double_count():
    ledger = EventProgressLedger(TASK, MAMConfig(trigger_policy='event'))
    check(ledger, 1)
    first = action(ledger, 2, 'repair_with_style()')
    _, first_report = check(ledger, 3, indices=[0])
    second = action(ledger, 4, 'repair_with_direct_formatting()')
    event, second_report = check(ledger, 5, indices=[0])
    assert ledger.risk(event)['goal_ids'] == ['G1']
    assert [(a['action_event_ids'], a['verifier_event_id'])
            for a in ledger.goals['G1']['failed_attempts']] == [
                ([first], first_report), ([second], second_report)]
    ledger.update(second_report, [claim(event['findings'], indices=[0])])
    assert ledger.goals['G1']['failed_repairs'] == 2


@pytest.mark.parametrize('mapping', ['same_problem', 'enclosing_quote', 'different_problem', 'unmatched_quote'])
def test_changed_report_wording_needs_both_grounded_problem_bindings(mapping):
    ledger = EventProgressLedger(TASK, MAMConfig(trigger_policy='event'))
    check(ledger, 1)
    first = action(ledger, 2, 'repair_bold_with_style()')
    _, first_report = check(ledger, 3, indices=[0])
    second = action(ledger, 4, 'repair_bold_with_direct_formatting()')
    text = 'Inspection 5: The delivered text document has no bold formatting.'
    event = dict(kind='verification', iters=5, remaining=100, verdict='wrong', findings=text)
    ref = ledger.observe(event)
    row = claim(text, indices=[0])
    row['repair_review'].update(
        problem_binding=dict(target_quote='delivered text document', property_quote='bold formatting'),
        previous_problem_binding=dict(target_quote='note.txt',
            property_quote='invented property' if mapping=='unmatched_quote' else 'bold=false'),
        same_problem_as_previous=mapping!='different_problem',
        problem_comparison_reason='Both reports inspect the saved note and its missing bold formatting; '
                                  'the object and failed property have different wording.')
    if mapping=='enclosing_quote':
        row['repair_review']['previous_problem_binding']['property_quote'] = ledger.events[first_report]['findings']
    ledger.update(ref, [row])
    matched = mapping in ('same_problem','enclosing_quote')
    assert ledger.goals['G1']['failed_repairs'] == (2 if matched else 1)
    assert bool(ledger.risk(event)['goal_ids']) == matched
    if matched:
        assert [(a['action_event_ids'],a['verifier_event_id']) for a in ledger.goals['G1']['failed_attempts']] == [
            ([first],first_report),([second],ref)]
        assert ledger.goals['G1']['failed_attempts'][-1]['problem_key'] == ['note.txt','bold=false']


@pytest.mark.parametrize('is_repair', [True, False])
def test_real_write_before_failed_probe_preserved_but_not_automatically_a_repair(tmp_path, is_repair):
    note = tmp_path / 'note.txt'
    note.write_text('original')
    vm = LocalArtifactVM()
    recorder = ActionEvidenceRecorder(tmp_path / 'capture', vm)
    code = 'printf changed > ' + shlex.quote(str(note)) + '\nfalse'
    action_id = recorder.start(dict(action_type='program', iters=2, code=code))
    trace = vm.run_script('bash', code)
    assert trace.exit_code != 0 and note.read_text() == 'changed'
    recorder.complete(dict(action_event_id=action_id, iters=2, code=code,
                           stdout=trace.stdout, exit_code=trace.exit_code))
    ledger = EventProgressLedger(TASK, MAMConfig(trigger_policy='event'))
    check(ledger, 1)
    ref = action(ledger, 2, code, trace.exit_code,
                 artifact_changes=captured_changes(recorder.recent[-1]))
    text = 'Inspection 3: note.txt has bold=false after inspecting the saved edit.'
    report = ledger.observe(dict(kind='verification', iters=3, verdict='wrong', findings=text))
    row = claim(text, indices=[0]); row['repair_review']['is_repair'] = is_repair
    ledger.update(report, [row])
    assert ledger.events[ref]['execution_status'] == 'failed'
    assert ledger.events[ref]['artifact_effect_recorded'] is True
    assert ledger.goals['G1']['failed_repairs'] == int(is_repair)


@pytest.mark.parametrize('witness', ['none', 'actor_stdout', 'current_verifier'])
def test_historical_nonzero_action_needs_original_verifier_effect_witness(witness):
    ledger = EventProgressLedger(TASK, MAMConfig(trigger_policy='event'))
    check(ledger, 1)
    ref = action(ledger, 2, 'write_then_failed_probe()', 127)
    ledger.events[ref]['stdout'] = 'I definitely changed the file'
    quote = {'none': '', 'actor_stdout': 'I definitely changed the file',
             'current_verifier': 'note.txt has bold=false after inspecting the saved edit.'}[witness]
    check(ledger, 3, indices=[0], effect_report_quotes=[dict(action_index=0, quote=quote)])
    assert ledger.goals['G1']['failed_repairs'] == (1 if witness == 'current_verifier' else 0)


def test_original_t056_partial_render_can_count_with_current_verifier_witness():
    data = json.loads((Path(__file__).parent / 'fixtures/mam/task056_partial_write_real.json').read_text())
    ledger = EventProgressLedger(data['instruction'], MAMConfig(trigger_policy='event'))
    for item in data['events']:
        ledger.sequence = int(item['ref'][1:])-1
        ref = ledger.observe(item['event'])
        assert ref == item['ref']
        if item['event']['kind'] != 'verification':
            continue
        text = 'the exported video does not replicate the reference with frame-level accuracy.'
        if ref == 'E140': text = 'The exported video does not replicate the reference with frame-level accuracy.'
        row = dict(goal_id='G1', instruction_quote=data['instruction'], status='unsatisfied',
                   category='task', report_quote=text)
        if ref == 'E140':
            row['repair_review'] = dict(action_indices=[0], is_repair=True,
                inspection_fresh=True, distinct_from_previous=True,
                method='Edit Shotcut title filters and render generation 3 before the probe failed.',
                reason='E134 writes the project and renders the current export; E135 reads it, and the '
                       'original E140 Verifier explicitly inspects generation 3 and finds a frame-level mismatch.',
                problem_binding=dict(target_quote='OSWorld.mp4', property_quote='frame-level accuracy'),
                effect_report_quotes=[dict(action_index=0, quote='This verdict concerns the current generation-3 export; '
                                          'it does not rely on prior-generation observations.')])
        ledger.update(ref, [row])
    assert ledger.events['E134']['execution_status'] == 'failed'
    assert ledger.events['E134']['exit_code'] == 127
    assert ledger.goals['G1']['failed_repairs'] == 1
    attempt = ledger.goals['G1']['failed_attempts'][0]
    assert attempt['action_event_ids'] == ['E134'] and attempt['verifier_event_id'] == 'E140'


@pytest.mark.parametrize('result', ['valid', 'transport_error', 'changed_status', 'invented_action'])
def test_bounded_completion_does_not_invent_actions_or_replace_valid_first_mapping(tmp_path, result):
    cfg = MAMConfig(trigger_policy='event', progress_parse_reports=True)
    budget = BudgetController(cfg); requests = []; model = Mock()
    tracker = ProgressTracker(TASK, cfg, tmp_path, model, budget)
    text = 'Inspection 1: note.txt has bold=false after inspecting the saved edit.'
    tracker.observe(dict(kind='verification', iters=1, remaining=100, verdict='wrong',
                         findings=text, goal_annotations=[claim(text)]))
    tracker.observe(dict(kind='program', iters=2, remaining=100, code='repair_bold()', stdout='saved', exit_code=0))
    current = 'Inspection 3: note.txt has bold=false after inspecting the saved edit.'
    def respond(system, payload, role):
        budget.charge_call(); requests.append(copy.deepcopy(payload))
        if len(requests) == 1:
            return dict(annotations=[claim(current)])
        if result == 'transport_error':
            raise TimeoutError('completion unavailable')
        row = claim(current, indices=[99] if result == 'invented_action' else [0])
        if result == 'changed_status': row['status'] = 'satisfied'
        return dict(annotations=[row])
    model.json.side_effect = respond
    tracker.observe(dict(kind='verification', iters=3, remaining=100, verdict='wrong', findings=current))
    assert tracker.calls == budget.calls == len(requests) == 2
    assert requests[1]['association_completion']['goal_ids'] == ['G1']
    assert tracker.ledger.events['E3']['verdict'] == 'wrong'
    assert tracker.ledger.goals['G1']['status'] == 'unsatisfied'
    assert tracker.ledger.goals['G1']['failed_repairs'] == (1 if result == 'valid' else 0)


def test_issue_id_alone_cannot_merge_properties(tmp_path):
    model = Mock()
    model.json.return_value = dict(layer='none', confidence=0.95, reason='Ordinary correction.',
        evidence=[], prediction='Inspect the corrected formatting.', actor_feedback='Repair the formatting.')
    controller = Controller(TASK, None, Config(), tmp_path,
                            MAMConfig(evidence_aware_verifier=True), model=model)
    def report(step, prop):
        return controller(dict(kind='verification', iters=step, remaining=100,
            verdict='wrong', findings=f'note.txt {prop}', requirement_evidence={'requirements': [
                dict(issue_id='same-id', instruction_quote=TASK, target='note.txt', property=prop, status='VIOLATED')]}))
    report(1, 'bold')
    controller(dict(kind='program', iters=2, remaining=100, code='fix_bold()', stdout='saved', exit_code=0))
    report(3, 'bold')
    controller(dict(kind='program', iters=4, remaining=100, code='fix_italic()', stdout='saved', exit_code=0))
    report(5, 'italic')
    assert sorted(controller.violation_counts.values()) == [0, 1]
    assert model.json.call_count == 3
    assert controller.budget.evolutions == 0


def test_exhausted_shared_budget_preserves_existing_confirmed_repair(tmp_path):
    cfg = MAMConfig(trigger_policy='event', progress_parse_reports=True)
    tracker = ProgressTracker(TASK, cfg, tmp_path, Mock(), BudgetController(cfg))
    check(tracker.ledger, 1); action(tracker.ledger, 2, 'repair_bold()'); check(tracker.ledger, 3, indices=[0])
    with AgentBudget(None, rounds=1):
        review = tracker.observe(dict(kind='verification', iters=4, remaining=100,
                                      verdict='wrong', findings='note.txt still has bold=false'))
    assert tracker.ledger.goals['G1']['failed_repairs'] == 1
    assert not review['goal_ids'] and not review['fallback_diagnosis']
    tracker.model.json.assert_not_called()


def test_seventh_and_later_reports_are_parsed_without_a_separate_call_cap(tmp_path):
    cfg = MAMConfig(trigger_policy='event', progress_parse_reports=True)
    budget = BudgetController(cfg)
    model = Mock()
    model.json.side_effect = lambda *args: (budget.charge_call() or dict(annotations=[]))
    tracker = ProgressTracker(TASK, cfg, tmp_path, model, budget)
    for step in range(1, 26):
        tracker.observe(dict(kind='verification', iters=step, remaining=100,
                             verdict='wrong', findings=f'Inspection {step}: note.txt has bold=false.'))
    assert tracker.calls == budget.calls == model.json.call_count == 25
    assert not tracker.skipped


def test_old_parser_cap_in_configuration_is_ignored(tmp_path):
    path = tmp_path / 'mam.json'
    path.write_text('{"max_progress_calls": 1, "max_llm_calls": 16, "trigger_policy": "event"}')
    cfg = MAMConfig.load(path)
    assert not hasattr(cfg, 'max_progress_calls')
    assert not hasattr(cfg, 'max_llm_calls')


def test_observation_only_programs_cannot_trigger_when_mapping_is_unavailable(tmp_path):
    cfg = MAMConfig(trigger_policy='event', progress_parse_reports=False)
    tracker = ProgressTracker(TASK, cfg, tmp_path, Mock(), BudgetController(cfg))
    monitor = OnlineMonitor(cfg)
    note = tmp_path / 'note.txt'
    note.write_text('unchanged')
    vm = LocalArtifactVM()
    for step in (1, 3, 5):
        code = f'cat {shlex.quote(str(note))}\nprintf " inspection {step}"'
        trace = vm.run_script('bash', code)
        event = dict(kind='program', iters=step, remaining=100,
                     code=code, stdout=trace.stdout, exit_code=trace.exit_code)
        assert not monitor.observe(event, tracker.observe(event))
        event = dict(kind='verification', iters=step+1, remaining=100,
                     verdict='wrong', findings=f'Inspection {step}: note.txt still has bold=false.')
        assert not monitor.observe(event, tracker.observe(event))
    assert note.read_text() == 'unchanged'
    assert tracker.ledger.goals['G1']['failed_repairs'] == 0
    tracker.model.json.assert_not_called()


def test_two_semantically_bound_repairs_reach_router_without_forcing_skill_generation(tmp_path):
    cfg = MAMConfig(trigger_policy='event', progress_parse_reports=False,
                    evidence_aware_verifier=True)
    model = Mock()
    model.json.return_value = dict(layer='none', confidence=0.95,
        reason='Ordinary formatting repair is sufficient.', evidence=['note.txt has bold=false'],
        prediction='The saved note will show the requested formatting.', actor_feedback='Repair the note formatting.')
    controller = Controller(TASK, None, Config(), tmp_path, cfg, model=model)
    for step in (1, 3, 5):
        if step > 1:
            controller(dict(kind='program', iters=step-1, remaining=100,
                code=f'repair_method_{step}()', stdout='saved', exit_code=0))
        text = f'Inspection {step}: note.txt has bold=false after inspecting the saved edit.'
        controller(dict(kind='verification', iters=step, remaining=100, verdict='wrong', findings=text,
            goal_annotations=[claim(text, indices=[0] if step > 1 else None)],
            requirement_evidence={'requirements': [dict(instruction_quote=TASK, issue_id='formatting',
                target=f'note.txt described differently at inspection {step}',
                property='bold formatting', status='VIOLATED')]}))
    assert model.json.call_count == 3
    assert model.json.call_args.args[2] == 'mam_router'
    assert controller.progress.ledger.goals['G1']['failed_repairs'] == 2
    assert controller.store.active() == {'memory': None, 'skill': None}
    assert controller.budget.diagnoses == 3
    assert controller.budget.evolutions == 0
