"""Generation revisions belong to the selected hypothesis, not the whole run."""
import json
from collections import Counter
from unittest.mock import Mock

import pytest

from config.settings import Config
from core.run_budget import AgentBudget
from mam.budget import BudgetController
from mam.controller import Controller
from mam.skill_schema import SkillFormatError
from mam.smoke import FakeVM
from mam.types import Diagnosis, MAMConfig


@pytest.mark.parametrize('layer', ['skill', 'memory'])
def test_rejected_candidate_does_not_spend_the_next_candidates_revisions(tmp_path, layer):
    c = Controller('Repair the existing document.', FakeVM(), Config(), tmp_path / 'mam',
                   MAMConfig(max_evolutions=3))
    # Prior work stays in the aggregate accounting, but cannot block a new ID.
    c.budget.evolutions = 3
    generated, gated = Counter(), Counter()
    c.skill = Mock()
    c.memory = Mock()

    def generate(instruction, *args, **kwargs):
        diagnosis = kwargs.get('diagnosis', args[0] if layer == 'memory' else {})
        candidate_id = diagnosis['selected_hypothesis']['id']
        generated[candidate_id] += 1
        name = 'method/SKILL.md' if layer == 'skill' else 'MEMORY.txt'
        return {name: f'{candidate_id}: revision {generated[candidate_id]}'}

    c.skill.revise.side_effect = generate
    c.memory.revise.side_effect = generate

    def gate(files, diagnosis, **kwargs):
        candidate_id = diagnosis.selected_hypothesis['id']
        gated[candidate_id] += 1
        accepted = candidate_id == 'second' and gated[candidate_id] == 3
        return accepted, {'accepted': accepted, 'reason': 'Check the repair procedure.'}

    c._gate = Mock(side_effect=gate)

    def run(candidate_id):
        diagnosis = Diagnosis(layer=layer, confidence=.9, reason='Repair the selected gap.',
            candidate_trial=True, selected_hypothesis={'id': candidate_id})
        return c._generate_gated_candidate(diagnosis, {}, [], None, None, 'create_new',
                                           40, isolated_trial=True)

    assert run('first') is None
    assert c.budget.evolutions == 6
    accepted = run('second')
    assert accepted is not None
    assert generated == gated == {'first': 3, 'second': 3}
    assert c.budget.evolutions == 9
    assert c.budget.summary()['candidate_evolution_attempts'] == {'first': 3, 'second': 3}
    # Revisiting an exhausted ID does not silently grant another three attempts.
    assert run('first') is None
    assert generated == {'first': 3, 'second': 3}
    assert c.store.active()[layer] is None  # acceptance is not Actor execution
    events = [json.loads(line) for line in (c.store.root / 'events.jsonl').read_text().splitlines()]
    starts = [row for row in events if row['kind'] == 'candidate_generation_started']
    assert [row['generation_attempt'] for row in starts] == [1, 2, 3, 1, 2, 3]
    assert [row['total_generation_attempts'] for row in starts] == list(range(4, 10))


def test_format_retries_use_only_their_candidates_allowance(tmp_path):
    c = Controller('Repair the document.', FakeVM(), Config(), tmp_path / 'mam', MAMConfig())
    c.skill = Mock()
    c.skill.revise.side_effect = SkillFormatError('method', ['procedure'])
    c.skill.repair_format.side_effect = SkillFormatError('method', ['validation'])
    c._gate = Mock()
    for candidate_id in ('first', 'second'):
        diagnosis = Diagnosis(layer='skill', confidence=.9, reason='Repair a method.',
            candidate_trial=True, selected_hypothesis={'id': candidate_id})
        assert c._generate_gated_candidate(diagnosis, {}, [], None, None, 'create_new',
                                           40, isolated_trial=True) is None
    assert c.skill.revise.call_count == 2
    assert c.skill.repair_format.call_count == 4
    assert c.budget.evolutions == 6
    assert c.budget.candidate_evolutions == {'first': 3, 'second': 3}
    assert all((c.store.root / f'analysis/{i}/format_rejection.json').is_file()
               for i in range(1, 7))
    c._gate.assert_not_called()


def test_independent_generation_allowances_still_share_the_original_run_budget():
    cfg = MAMConfig()
    budget = BudgetController(cfg)
    for _ in range(3):
        budget.charge_evolution(candidate_id='first')
    assert not budget.can_evolve(40, candidate_id='first')
    assert budget.can_evolve(40, candidate_id='second')
    assert not budget.can_evolve(cfg.min_actor_remaining - 1, candidate_id='second')
    with AgentBudget(None, rounds=cfg.min_actor_remaining + 2):
        assert not budget.can_evolve(40, required_calls=3, candidate_id='second')
        assert budget.can_evolve(40, required_calls=2, candidate_id='second')
    assert budget.candidate_evolutions == {'first': 3}
