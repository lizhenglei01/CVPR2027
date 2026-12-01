"""Full online task from the beginning, with sequential aggregate-low-score repairs.

Uses native run_online without historical events, checkpoint actions, saved
attribution responses or prewritten components. Only post-score continuation is
wrapped to review each newly failed state with the shared original budget.
"""
from pathlib import Path
import os
from core.trace import ArtifactSink
from mam.store import atomic_json
import mam.runtime
WORK = Path(os.environ['RSIAGENT_ONLINE_WORK'])
native_online = mam.runtime.run_online
native_repairs = mam.runtime.run_post_score_repairs

def fresh_chain(instruction, vm, cfg, sink, result, history, report,
                session_state, agent_budget, evaluate, ask_user=None, prepare_actor=None):
    """Continue on a newly failed state, never reuse a cached diagnosis."""
    controller = session_state['controller']
    scores = [float(report.get('score', report) if isinstance(report, dict) else report)]
    cycles = []
    stopped_reason = ''
    summary = controller.finish(result)
    while scores[-1] < controller.config.post_score_threshold:
        index = len(cycles) + 1
        folder = Path(sink.root) / 'fresh_chain' / f'cycle_{index:03d}'
        folder.mkdir(parents=True, exist_ok=True)
        atomic_json(folder / 'input_boundary.json', {
            'cycle': index, 'actor_iters': result.iters,
            'raw_event_count': len(controller.post_score_history),
            'completed_diagnoses': controller.budget.completed_diagnoses,
            'actual_trial_history': list(controller.candidate_validation_history),
            'state_from_current_full_online_run': True,
            'attribution_cache_loaded': False,
            'all_prior_candidates_generated_in_this_experiment': True})
        print('FRESH_CYCLE_START', index, 'score', scores[-1], flush=True)
        diagnoses_before = controller.budget.completed_diagnoses
        result, history, summary, report, cycle = native_repairs(
            instruction, vm, cfg, ArtifactSink(str(folder)), result, history, report,
            session_state, agent_budget, evaluate, ask_user=ask_user,
            prepare_actor=prepare_actor)
        cycle['cycle'] = index
        cycle['new_completed_diagnoses'] = controller.budget.completed_diagnoses - diagnoses_before
        cycles.append(cycle)
        if cycle['successful_evaluations'] > 1:
            scores.append(cycle['final_score'])
        atomic_json(WORK / 'chain_progress.json', {
            'scores': scores, 'cycles': cycles,
            'completed_diagnoses': controller.budget.completed_diagnoses,
            'actual_trial_history': list(controller.candidate_validation_history),
            'candidate_verifier_invocations': 0, 'previous_saved_attributions_reused': False})
        print('FRESH_CYCLE_END', index, 'score', cycle['final_score'],
              'repairs', cycle['repair_rounds'], flush=True)
        # The Docker VM provider cannot restore a running checkpoint. Reusing
        # a non-improving trial's modified VM would contaminate the next cause
        # analysis, so stop until an actual task-state restoration exists.
        if (cycle['direct_score_branches']
                and len(scores) > 1 and scores[-1] <= scores[-2]):
            stopped_reason = 'non_improving_trial_requires_verified_task_restore'
            controller.store.event({'kind': 'fresh_chain_stopped',
                                    'reason': stopped_reason,
                                    'score_before': scores[-2],
                                    'score_after': scores[-1]})
            break
        if not cycle['repair_rounds'] or cycle['successful_evaluations'] <= 1:
            break
    aggregate = {
        'enabled': True, 'threshold': controller.config.post_score_threshold,
        'initial_score': scores[0], 'final_score': scores[-1],
        'successful_evaluations': len(scores),
        'repair_rounds': sum(row['repair_rounds'] for row in cycles),
        'direct_score_branches': sum(row['direct_score_branches'] for row in cycles),
        'aggregate_feedback_entered_attribution': bool(cycles),
        'item_level_feedback_entered_agent': False, 'same_live_vm': True,
        'shared_original_budget': True, 'sequential_new_failure_reviews': True,
        'cycles': cycles, 'scores': scores,
        'completed_diagnoses_in_run': controller.budget.completed_diagnoses,
        'previous_saved_attributions_reused': False,
        'previous_generated_candidates_reused': False,
        'candidate_verifier_invocations': 0}
    if stopped_reason:
        aggregate['stopped_reason'] = stopped_reason
    atomic_json(Path(sink.root) / 'fresh_chain/summary.json', aggregate)
    atomic_json(WORK / 'chain_result.json', aggregate)
    return result, history, summary, report, aggregate

assert mam.runtime.run_online is native_online
mam.runtime.run_post_score_repairs = fresh_chain
print('FULL_ONLINE_NATIVE_ACTOR_START_NO_CHECKPOINT', flush=True)
from benchmarks.osworld.task import main
raise SystemExit(main())
