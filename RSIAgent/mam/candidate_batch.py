"""Evaluate one attribution's ranked candidates against a restorable task state.

The caller owns the VM checkpoint implementation and sealed official evaluator.
This module never assumes a component-pointer rollback restores task artifacts.
"""
from dataclasses import dataclass
import math
from uuid import uuid4
from mam.artifact_archive import ArtifactPreservationError


@dataclass(frozen=True)
class TrialResult:
    score: float
    applied: bool


class TrialDeferred(Exception):
    """The selected trial has no executable intervention; it was not validated."""


def _score(value):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('Candidate score must be a finite number between zero and one')
    return float(value)


def evaluate_ranked_candidates(candidates, initial_score, checkpoint, execute,
                               *, target_score=1.0, on_trial=None, pass_checkpoint=False,
                               problem_progress=None, completion_observer=None,
                               trial_observations=None):
    """Keep positive score changes; restore and verify every other trial.

    checkpoint must implement capture(), restore(token), matches(token), and
    discard(token). A capture is taken immediately before each candidate, so
    later trials begin from the best retained state. No candidate is executed
    without a restorable checkpoint. `execute` must return TrialResult after a
    sealed evaluation. A non-applied or non-improving trial is not called false;
    it merely did not improve this checkpoint.
    With pass_checkpoint, execute receives the current baseline token as its
    second argument and may restore it between method revisions of that candidate.
    """
    current = _score(initial_score)
    target = _score(target_score)
    rows = list(candidates)
    ids = [row['id'] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Ranked candidate ids must be unique')
    history = []
    skipped, processed = [], set()

    def record_progress(candidate, row):
        if problem_progress is None:
            return
        certificate = None
        if callable(completion_observer) and row.get('retained'):
            try:
                certificate = completion_observer(candidate, dict(row))
            except Exception:
                # Failure to certify is not completion and must not veto other
                # alternatives. The saved improvement remains retained.
                certificate = None
        observations = trial_observations(candidate) if callable(trial_observations) else ()
        problem_progress.record(candidate, row, certificate=certificate, observations=observations)

    for candidate in rows:
        if current >= target:
            break
        if problem_progress is not None and problem_progress.solved(candidate):
            skipped.append({'candidate_id': candidate['id'],
                            'reason': 'problem_outputs_verified_complete',
                            'problem_group_id': candidate['problem_group']['id'],
                            'validation_performed': False})
            processed.add(candidate['id'])
            continue
        before = current
        token = checkpoint.capture()
        if token is None or not checkpoint.matches(token):
            raise RuntimeError('Cannot verify candidate checkpoint before execution')
        try:
            trial = execute(candidate, token) if pass_checkpoint else execute(candidate)
            if not isinstance(trial, TrialResult) or type(trial.applied) is not bool:
                raise ValueError('Executor must return TrialResult with applied boolean')
            observed = _score(trial.score)
        except ArtifactPreservationError:
            # The only remaining copy may be in the live VM. Neither restore
            # nor snapshot deletion is safe until a host backup succeeds.
            raise
        except TrialDeferred as error:
            checkpoint.restore(token)
            if not checkpoint.matches(token):
                raise RuntimeError('Deferred candidate checkpoint restoration is unverified')
            checkpoint.discard(token)
            row = {
                'trial_id': 'candidate_batch_' + uuid4().hex,
                'candidate_id': candidate['id'], 'statement': candidate['statement'],
                'status': 'deferred', 'execution_started': False,
                'validation_performed': False, 'retained': False,
                'score_before': before, 'score_after_trial': None,
                'score_after_decision': current,
                'score_effect_status': 'not_scored', 'reason': str(error),
            }
            history.append(row)
            processed.add(candidate['id'])
            record_progress(candidate, row)
            if on_trial is not None:
                on_trial(dict(row))
            continue
        except BaseException:
            checkpoint.restore(token)
            if not checkpoint.matches(token):
                raise RuntimeError('Candidate failed and checkpoint restoration is unverified')
            checkpoint.discard(token)
            raise
        retained = trial.applied and observed > before
        if retained:
            current = observed
        else:
            checkpoint.restore(token)
            if not checkpoint.matches(token):
                raise RuntimeError('Non-improving candidate was not fully restored')
        checkpoint.discard(token)
        history.append({
            'trial_id': 'candidate_batch_' + uuid4().hex,
            'candidate_id': candidate['id'],
            'statement': candidate['statement'],
            'status': 'completed',
            'execution_started': True,
            'score_before': before,
            'score_after_trial': observed,
            'score_after_decision': current,
            'validation_performed': trial.applied,
            'retained': retained,
            'score_effect_status': ('positive_aggregate_change' if retained else
                                    'not_applied' if not trial.applied else
                                    'no_detectable_aggregate_change' if observed == before else
                                    'negative_aggregate_change'),
            'interpretation': ('Improvement observed at this checkpoint' if retained else
                               'No improvement retained; the hypothesis is not proved false'),
        })
        priority = candidate.get('trial_priority') or {}
        history[-1]['target_field'] = candidate.get('target_field')
        history[-1]['intervention'] = (priority.get('intervention')
                                        or (candidate.get('validation_plan') or {}).get('action'))
        processed.add(candidate['id'])
        record_progress(candidate, history[-1])
        if on_trial is not None:
            on_trial(dict(history[-1]))
    return {'initial_score': _score(initial_score), 'final_score': current,
            'target_reached': current >= target, 'trials': history,
            **({'problem_progress': problem_progress.snapshot(), 'skipped_candidates': skipped}
               if problem_progress is not None else {}),
            'remaining_candidate_ids': [identity for identity in ids if identity not in processed]}
