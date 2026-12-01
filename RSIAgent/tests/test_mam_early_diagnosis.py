"""A failure permits analysis; reusable components need separate evidence and gates."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from config.settings import Config
from core.run_budget import AgentBudget, AgentBudgetStop
from mam.budget import BudgetController
from mam.controller import Controller
from mam.smoke import FakeInstaller, FakeVM, ScriptedModel
from mam.types import MAMConfig


TASK = 'Preserve formatting in note.txt.'


def ordinary_model(budget):
    requests = []

    def inspect(system, data, role):
        assert role == 'mam_router'
        budget.charge_call()
        requests.append((system, data))
        return dict(layer='none', confidence=.9, reason='An ordinary formatting omission.',
                    evidence=[], prediction='The saved formatting will match the requirement.',
                    actor_feedback='Correct the reported property and check the saved file.')

    return SimpleNamespace(json=inspect), requests


def wrong(step, findings='note.txt has bold=false', **extra):
    return dict(kind='verification', iters=step, remaining=100,
                verdict='wrong', findings=findings, **extra)


@pytest.mark.parametrize('policy', ['legacy', 'goal', 'event'])
@pytest.mark.parametrize('notes', [False, True])
def test_first_wrong_diagnoses_without_failed_repairs_or_automatic_generation(tmp_path, policy, notes):
    c = Controller(TASK, FakeVM(), Config(), tmp_path,
                   MAMConfig(trigger_policy=policy, evidence_aware_verifier=notes), model=Mock())
    c.model, requests = ordinary_model(c.budget)
    event = wrong(1)
    if notes:
        event['requirement_evidence'] = {'requirements': [dict(status='VIOLATED',
            instruction_quote=TASK, target='note.txt', property='bold', reason=event['findings'])]}
    result = c(event)
    assert result['action'] == 'RETRY'
    assert len(requests) == c.budget.diagnoses == c.budget.completed_diagnoses == 1
    assert c.budget.evolutions == c.budget.candidates_generated == 0
    assert c.store.active() == {'memory': None, 'skill': None}
    if c.progress:
        assert not c.progress.ledger.goals['G1']['failed_attempts']
        assert c.progress.ledger.events['E1']['verdict'] == 'wrong'


def test_repeated_checks_without_execution_do_not_repeat_analysis_or_count_repairs(tmp_path):
    c = Controller(TASK, FakeVM(), Config(), tmp_path,
                   MAMConfig(trigger_policy='event', progress_parse_reports=True), model=Mock())
    c.model, requests = ordinary_model(c.budget)
    # Use supplied annotations so this test isolates diagnosis from extraction.
    for step in range(1, 4):
        c(wrong(step, goal_annotations=[]))
    assert len(requests) == c.budget.diagnoses == 1
    assert c.progress.ledger.raw_wrong_count == 3
    assert c.progress.ledger.goals['G1']['failed_repairs'] == 0
    assert c.budget.evolutions == 0
    assert len(c.progress.ledger.reports) == 3


def test_different_defects_retain_prior_reports_for_common_cause_without_merging(tmp_path):
    c = Controller(TASK, FakeVM(), Config(), tmp_path,
                   MAMConfig(trigger_policy='event', evidence_window=2), model=Mock())
    c.model, requests = ordinary_model(c.budget)
    c(wrong(1))
    for step in (2, 3, 4):
        c(dict(kind='program', iters=step, remaining=100, code=f'read_page_{step}()',
               stdout='Observed existing page', exit_code=0))
    c(wrong(5, 'note.txt has italic=false; the previous bold defect is corrected'))
    system, data = requests[-1]
    assert 'different local defects can still reveal one reusable method gap' in system
    assert [(e['iters'], e['findings']) for e in data['events'] if e['kind'] == 'verification'] == [
        (1, 'note.txt has bold=false'),
        (5, 'note.txt has italic=false; the previous bold defect is corrected')]
    assert data['previous_diagnoses'][0]['assessment'] == 'hypothesis_not_verified_root_cause'
    assert c.progress.ledger.goals['G1']['failed_repairs'] == 0
    assert c.budget.diagnoses == 2 and c.budget.evolutions == 0


def test_shared_method_hypothesis_routes_distinct_wrong_reports_to_skill(tmp_path):
    vm = FakeVM()
    evidence = Mock()
    evidence.anchor.return_value = [{'verified': True}]
    evidence.last_rejected_quotes = []
    c = Controller(TASK, vm, Config(), tmp_path,
                   MAMConfig(trigger_policy='event'), model=Mock(), evidence=evidence)
    first_quote = 'frame boundary chosen at 5952 without checking banner onset'
    second_quote = 'respawn frame 6634 selected without comparing adjacent source frames'
    common = dict(
        layer='none', confidence=.9, reason='Each edit was locally repaired, but both reports show the same missing source-check method.',
        evidence=[first_quote, second_quote],
        prediction='Future edit boundaries will be chosen from consecutive source frames.',
        actor_feedback='Check consecutive source frames before changing a boundary.',
        reusable_layer='skill',
        reusable_hypothesis='Confirm each requested video boundary against consecutive source frames before editing.',
        supporting_report_iters=[1, 3])

    class Model:
        def json(self, system, data, role):
            c.budget.charge_call()
            if role == 'mam_router':
                return common
            assert role == 'mam_gate'
            return dict(accepted=True, grounded=True, reusable=True,
                        constraints_preserved=True, reason='Grounded reusable boundary-check procedure.')

    c.model = Model()
    c.skill = SimpleNamespace(revise=lambda *args, **kwargs: {'SKILL.md': 'Check adjacent source frames.'})
    c.installer = FakeInstaller(vm, c.store)
    c(wrong(1, first_quote))
    c(dict(kind='program', iters=2, remaining=100,
           code='adjust_death_cut()', stdout='Saved edit', exit_code=0))
    result = c(wrong(3, second_quote))

    assert result['action'] == 'EVOLVE_SKILL'
    events = [json.loads(line) for line in (c.store.root / 'events.jsonl').read_text().splitlines()]
    accepted = next(row for row in events if row['kind'] == 'shared_method_hypothesis_accepted')
    assert accepted['supporting_report_iters'] == [1, 3]
    assert accepted['local_layer'] == 'none' and accepted['layer'] == 'skill'
    assert c.progress.ledger.raw_wrong_count == 2
    assert all(goal['failed_repairs'] == 0 for goal in c.progress.ledger.goals.values())


def test_diagnosis_has_no_sixteen_call_cap_and_generation_limit_does_not_block_it(tmp_path):
    c = Controller(TASK, FakeVM(), Config(), tmp_path, MAMConfig(), model=Mock())
    c.model, requests = ordinary_model(c.budget)
    c.budget.evolutions = c.config.max_evolutions
    with AgentBudget(None, rounds=100) as active:
        for step in range(1, 26):
            c(wrong(step, f'Current inspection reports missing formatting field {step}'))
        assert active.turns == 25
    assert len(requests) == c.budget.calls == c.budget.diagnoses == 25
    assert c.budget.evolutions == c.config.max_evolutions
    assert c.budget.candidates_generated == 0


def test_diagnosis_needs_only_one_round_even_if_generation_does_not_fit(tmp_path):
    c = Controller('Open the application dialog', FakeVM(), Config(), tmp_path,
                   MAMConfig(), model=Mock())
    c.model = ScriptedModel(c.budget, 'memory')
    c.memory.model = c.model
    with AgentBudget(None, rounds=c.config.min_actor_remaining + 1) as active:
        result = c(wrong(1, 'dialog still closed'))
        assert active.turns == 1
    assert result['action'] == 'RETRY'
    assert c.budget.diagnoses == 1 and c.budget.evolutions == 0
    assert c.budget.candidates_generated == 0


@pytest.mark.parametrize('layer,expected_calls', [('memory', 3), ('skill', 4)])
def test_first_wrong_can_generate_grounded_component_and_counts_each_stage(tmp_path, layer, expected_calls):
    vm = FakeVM()
    c = Controller('Open the application dialog', vm, Config(), tmp_path,
                   MAMConfig(), model=Mock())
    c.model = ScriptedModel(c.budget, layer)
    c.memory.model = c.skill.model = c.model
    c.installer = FakeInstaller(vm, c.store)
    result = c(wrong(1, 'dialog still closed', observation='dialog still closed'))
    assert result['action'] == 'EVOLVE_' + layer.upper()
    assert c.budget.calls == expected_calls
    summary = c.budget.summary()
    assert summary['diagnosis_attempts'] == summary['diagnoses_completed'] == 1
    assert summary['evolution_attempts'] == summary['candidates_generated'] == 1
    assert summary['candidates_gate_accepted'] == summary['candidate_activations'] == 1
    assert summary['candidate_context_deliveries'] == summary['behavior_confirmations'] == 0
    # Actual delivery is distinct from installation, and is counted once per version.
    for step in (2, 3):
        c(dict(kind='actor_request', iters=step, user=c.feedback()))
    assert c.budget.candidate_context_deliveries == 1
    assert c.budget.summary()['semantic_component_use_proven'] is False
    c(dict(kind='verification', iters=4, remaining=100, verdict='pass', findings='Dialog visible'))
    assert c.budget.behavior_confirmations == 1


def test_unsupported_reusable_diagnosis_cannot_start_generation(tmp_path):
    c = Controller(TASK, FakeVM(), Config(), tmp_path, MAMConfig(), model=Mock())
    c.model = ScriptedModel(c.budget, 'memory')  # Its dialog quote is absent from this report.
    c.memory.model = c.model
    c(wrong(1))
    assert c.budget.completed_diagnoses == 1
    assert c.budget.evolutions == c.budget.candidates_generated == 0
    assert c.store.active() == {'memory': None, 'skill': None}


@pytest.mark.parametrize('offline,accepted', [(False, False), (True, True)])
def test_generated_and_accepted_candidates_do_not_imply_activation(tmp_path, offline, accepted):
    vm = FakeVM()
    c = Controller('Open the application dialog', vm, Config(), tmp_path,
                   MAMConfig(), model=Mock(), offline_validation_only=offline)
    c.model = ScriptedModel(c.budget, 'memory', accepted)
    c.memory.model = c.model
    c.installer = FakeInstaller(vm, c.store)
    c(wrong(1, 'dialog still closed', observation='dialog still closed'))
    assert c.budget.evolutions == c.budget.candidates_generated == 1
    assert c.budget.candidates_accepted == int(accepted)
    assert c.budget.candidate_activations == c.budget.candidate_context_deliveries == 0
    assert not vm.components


def test_original_task_round_limit_still_stops_model_calls():
    budget = BudgetController(MAMConfig())
    with AgentBudget(None, rounds=2):
        budget.charge_call()
        budget.charge_call()
        with pytest.raises(AgentBudgetStop, match='round_limit'):
            budget.charge_call()
    assert budget.calls == 2


def test_old_call_limit_is_ignored_in_default_configuration(tmp_path):
    path = tmp_path / 'mam.json'
    path.write_text(json.dumps({'max_llm_calls': 1, 'max_progress_calls': 1}))
    cfg = MAMConfig.load(path)
    budget = BudgetController(cfg)
    for _ in range(25):
        budget.charge_call()
    assert budget.calls == 25
    assert not hasattr(cfg, 'max_llm_calls')
