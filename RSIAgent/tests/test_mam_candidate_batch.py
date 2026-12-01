import pytest

from mam.candidate_batch import TrialDeferred, TrialResult, evaluate_ranked_candidates
from mam.attribution import candidate_validation_queue


class Checkpoint:
    def __init__(self):
        self.state = []
        self.restores = []

    def capture(self):
        return tuple(self.state)

    def restore(self, token):
        self.state = list(token)
        self.restores.append(token)

    def matches(self, token):
        return tuple(self.state) == token

    def discard(self, token):
        pass


def test_batch_retains_only_improvements_and_next_trial_uses_retained_state():
    checkpoint = Checkpoint()
    seen = []
    candidates = [{'id': key, 'statement': key} for key in 'abc']

    def execute(candidate):
        seen.append((candidate['id'], tuple(checkpoint.state)))
        checkpoint.state.append(candidate['id'])
        return TrialResult({'a': .6, 'b': .5, 'c': .8}[candidate['id']], True)

    result = evaluate_ranked_candidates(candidates, .5, checkpoint, execute)
    assert seen == [('a', ()), ('b', ('a',)), ('c', ('a',))]
    assert checkpoint.state == ['a', 'c']
    assert checkpoint.restores == [('a',)]
    assert [row['retained'] for row in result['trials']] == [True, False, True]
    assert result['final_score'] == .8
    assert result['trials'][1]['validation_performed'] is True
    assert all(row['status'] == 'completed' and row['trial_id']
               for row in result['trials'])
    excluded = []
    assert candidate_validation_queue({'candidate_hypotheses': [
        {'id': row['id'], 'statement': row['statement'],
         'hypothesis_status': 'SUPPORTED', 'evidence': ['observed source'],
         'expected_decision_change': 'Apply selected edit'}
        for row in candidates]}, result['trials'], skipped=excluded) == []
    assert {row['candidate_id'] for row in excluded} == {'a', 'b', 'c'}


def test_batch_stops_at_target_without_trying_remaining_candidates():
    checkpoint = Checkpoint()
    candidates = [{'id': key, 'statement': key} for key in 'abc']

    def execute(candidate):
        checkpoint.state.append(candidate['id'])
        return TrialResult(1.0, True)

    result = evaluate_ranked_candidates(candidates, .5, checkpoint, execute)
    assert result['target_reached'] is True
    assert result['remaining_candidate_ids'] == ['b', 'c']
    assert checkpoint.state == ['a']


def test_batch_refuses_to_continue_when_rollback_cannot_be_verified():
    checkpoint = Checkpoint()
    checkpoint.matches = lambda token: tuple(checkpoint.state) == token and bool(checkpoint.state)
    candidates = [{'id': 'a', 'statement': 'a'}]
    with pytest.raises(RuntimeError, match='before execution'):
        evaluate_ranked_candidates(candidates, .5, checkpoint,
                                   lambda candidate: TrialResult(.6, True))
    assert checkpoint.state == []


def test_batch_restores_non_applied_trial_even_if_score_is_higher():
    checkpoint = Checkpoint()

    def execute(candidate):
        checkpoint.state.append('incidental mutation')
        return TrialResult(.9, False)

    result = evaluate_ranked_candidates([{'id': 'a', 'statement': 'a'}],
                                        .5, checkpoint, execute)
    assert result['final_score'] == .5
    assert checkpoint.state == []
    assert result['trials'][0]['score_effect_status'] == 'not_applied'


def test_deferred_candidate_does_not_block_following_candidate_or_count_as_validated():
    checkpoint = Checkpoint()
    delivered = []
    candidates = [{'id': key, 'statement': key,
                   'hypothesis_status': 'SUPPORTED', 'evidence': ['observed source'],
                   'expected_decision_change': 'Apply the selected edit'} for key in 'ab']

    def execute(candidate):
        checkpoint.state.append(candidate['id'])
        if candidate['id'] == 'a':
            raise TrialDeferred('No source-supported replacement is available')
        assert checkpoint.state == ['b']
        return TrialResult(.8, True)

    result = evaluate_ranked_candidates(candidates, .5, checkpoint, execute,
                                        on_trial=delivered.append)
    assert checkpoint.state == ['b']
    assert result['final_score'] == .8
    assert result['trials'][0]['score_after_trial'] is None
    assert result['trials'][0]['validation_performed'] is False
    assert delivered == result['trials']
    pending = candidate_validation_queue({'candidate_hypotheses': candidates}, delivered)
    assert [candidate['id'] for candidate in pending] == ['a']


def test_trial_observer_sees_restored_state_before_the_next_candidate():
    checkpoint = Checkpoint()
    observed = []

    def execute(candidate):
        checkpoint.state.append(candidate['id'])
        return TrialResult(.4, True)

    result = evaluate_ranked_candidates([{'id': 'a', 'statement': 'a'}], .5,
        checkpoint, execute, on_trial=lambda row: observed.append((row, list(checkpoint.state))))
    assert observed == [(result['trials'][0], [])]


def test_budget_stop_restores_task_state_before_unwinding():
    from core.run_budget import AgentBudgetStop
    checkpoint = Checkpoint()

    def execute(candidate):
        checkpoint.state.append('partial edit')
        raise AgentBudgetStop('original_run_budget_exhausted')

    with pytest.raises(AgentBudgetStop):
        evaluate_ranked_candidates([{'id':'a','statement':'a'}], .5, checkpoint, execute)
    assert checkpoint.state == []
    assert checkpoint.restores == [()]
