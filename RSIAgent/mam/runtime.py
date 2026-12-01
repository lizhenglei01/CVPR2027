from dataclasses import replace
from pathlib import Path
import json
import math
import time

from llm.usage import observe_requests, observe_turns
from mam.controller import Controller
from mam.types import MAMConfig
from mam.store import atomic_json
from mam.trial_execution import (ISOLATED_EXECUTION_POLICY, compare_effect,
                                 observe_effect, sync_candidate_artifact,
                                 validate_effect_probe)


def _current_trial_records(controller):
    """Kept older components are context, not the hypothesis currently on trial."""
    pending = getattr(controller, 'pending', None)
    if pending:
        return [pending[0]]
    return [record for record in controller.store.active().values() if record
            and record.get('metadata', {}).get('diagnosis', {}).get('candidate_trial')]


def post_score_execution_feedback(controller, decision, *, direct_score=False):
    """Seal the Actor handoff with the host-owned submission lifecycle."""
    feedback = _post_score_execution_feedback(controller, decision, direct_score=direct_score)
    if direct_score:
        from mam.trial_execution import ISOLATED_SUBMISSION_POLICY
        feedback += '\nHost submission protocol:\n' + ISOLATED_SUBMISSION_POLICY
    return feedback


def _post_score_execution_feedback(controller, decision, *, direct_score=False):
    """An admitted trial executes its working premise, rather than re-voting it."""
    direct_trial = controller.pending_direct_trial
    actor_trial = getattr(controller, 'pending_actor_trial', None)
    if direct_trial is not None:
        if not direct_score:
            raise ValueError('Direct edit requires isolated scoring')
        return (ISOLATED_EXECUTION_POLICY +
                'Apply only the admitted single-value edit on the existing scored target. '
                'Keep every other logical property unchanged; inspect the actual target '
                'before submitting done. This is a working-assumption experiment, not '
                'established task knowledge or a generated Memory/Skill. The host will '
                'read the same target before and after, then score it without a Verifier. '
                'Selected hypothesis: ' + direct_trial['selected_hypothesis']['statement'] +
                '\nEdit: ' + direct_trial['plan']['edit_instruction'])
    if actor_trial is not None:
        if not direct_score:
            raise ValueError('Actor action requires isolated scoring')
        plan = actor_trial['plan']
        return (ISOLATED_EXECUTION_POLICY +
                'This is an admitted Direct state-change trial, not a Memory or Skill. '
                'On the SAME scored target, check each listed precondition using only '
                'the current task environment. If every condition is directly observed '
                'to hold, perform the named action, persist it, and inspect the changed '
                'target. Do not stop after reading, describing, or documenting the state. '
                'If a condition fails or cannot be observed, leave the target unchanged '
                'and report exactly which condition blocked execution. Do not invent facts, '
                'alter unrelated state, claim the candidate is proven, or call the evaluator. '
                'The host will independently read the same target before and after and '
                'submit it for official scoring.\nSelected hypothesis: '
                + actor_trial['selected_hypothesis']['statement']
                + '\nTarget: ' + plan['target'] + '\nAction: ' + plan['action']
                + '\nPreconditions: ' + json.dumps(plan['preconditions'], ensure_ascii=False))
    if actor_trial is not None:
        if not direct_score:
            raise ValueError('Actor action requires isolated scoring')
        plan = actor_trial['plan']
        return (ISOLATED_EXECUTION_POLICY +
                'This is an admitted Direct state-change trial, not a Memory or Skill. '
                'On the SAME scored target, check each listed precondition using only '
                'the current task environment. If every condition is directly observed '
                'to hold, perform the named action, persist it, and inspect the changed '
                'target. Do not stop after reading, describing, or documenting the state. '
                'If a condition fails or cannot be observed, leave the target unchanged '
                'and report exactly which condition blocked execution. Do not invent facts, '
                'alter unrelated state, claim the candidate is proven, or call the evaluator. '
                'The host will independently read the same target before and after and '
                'submit it for official scoring.\nSelected hypothesis: '
                + actor_trial['selected_hypothesis']['statement']
                + '\nTarget: ' + plan['target'] + '\nAction: ' + plan['action']
                + '\nPreconditions: ' + json.dumps(plan['preconditions'], ensure_ascii=False))
    trials = [record['metadata']['diagnosis']
              for record in _current_trial_records(controller) if record
              and record.get('metadata', {}).get('diagnosis', {}).get('candidate_trial')]
    if len({trial['attribution_result'] for trial in trials}) > 1:
        raise ValueError('Distinct admitted hypotheses require separate checkpoint trials')
    if direct_score and not trials:
        raise ValueError('Direct scoring requires an active admitted candidate trial')
    submission = (
        ISOLATED_EXECUTION_POLICY +
        'When the candidate is ready, submit done with your normal self-checks. '
        'This isolated branch goes directly to host-owned official evaluation; '
        'no independent Verifier will inspect it. Do not wait for or invent an '
        'approval verdict. Neither the hypothesis nor the component is proof of '
        'correctness or a guarantee of a better score. '
        if direct_score else
        'Submit the resulting candidate to the original Verifier, which retains '
        'its own judgment; neither the hypothesis nor a component is completion '
        'evidence or a guarantee of a better score. ')
    if trials:
        selected = [trial.get('selected_hypothesis') for trial in trials
                    if trial.get('selected_hypothesis')]
        if selected:
            return (
                'Execute only the prioritized candidate as an isolated validation trial '
                'on the current task environment. Previously tested hypotheses remain '
                'deferred; do not replace this trial with them or combine their changes. '
                'Hold non-target decisions at their checkpoint values unless the selected '
                'test directly requires changing them; report independent concerns as '
                'deferred rather than silently fixing them in this branch. '
                'Apply the generated component, inspect the selected hypothesis\'s named '
                'unknowns, and cite contrary observations if found. If evidence remains '
                'incomplete, test the selected alternative as an explicit branch working '
                'assumption and perform its observable decision change; do not assert '
                'that it is proven. Preserve source facts, explicit user constraints, '
                'and action permissions. Never override a concrete counterexample. '
                + submission + '\n'
                + '\n'.join('Selected validation hypothesis: ' + row['statement']
                            + '\nOriginal status: ' + row['hypothesis_status']
                            for row in selected)
                + '\n' + decision.get('feedback', ''))
        return (
            'Execute the admitted candidate as a controlled trial on the current task. '
            'For this branch, adopt its alternative decision premise as the working '
            'assumption and carry out the resulting decision change in the actual task '
            'environment. Merely calculating an alternative, rehearsing it in a separate '
            'session, or retaining the old choice by repeating the challenged premise '
            'does not test this branch. Compare suitable observed options under the '
            'admitted premise. ' + submission +
            'Preserve explicit user constraints, source facts and action permissions. '
            'If a concrete source fact contradicts the trial premise, cite it and report '
            'the branch as blocked or refuted. The recorded interpretation uncertainty '
            'is a limitation of this experiment, not a requirement to decide the premise '
            'again before trying it. The working assumption is not a proven general fact, '
            'a guarantee of a better score, or an instruction to the Verifier to accept.\n'
            + '\n'.join('Admitted working premise: ' + trial['attribution_result']
                        for trial in trials)
            + '\n' + decision.get('feedback', ''))
    return (
        'Continue the original task on the existing environment. An external '
        'aggregate outcome indicates the completed attempt needs reconsideration; '
        'it does not identify a correct answer or add a user requirement. '
        'Treat the following causal analysis as a hypothesis to check against '
        'the original request and visible sources. Preserve the original '
        'constraints and submit the revised candidate to the original Verifier.\n'
        + decision.get('feedback', ''))


def run_online(instruction, vm, cfg, sink, config_path=None, opening_extra='', ask_user=None,
               recorder=None, session_state=None):
    from core.loop import run_with_resume
    if not cfg.independent_verify or cfg.practice_mode:
        raise ValueError('Online MAM requires the original task Verifier, not practice mode')
    config = MAMConfig.load(config_path)
    controller = Controller(instruction, vm, cfg, Path(sink.root) / 'mam', config)
    # The Actor ceiling is shared by every segment. Legacy repair extensions must
    # not turn a MAM 500-iteration run into a larger-budget experiment.
    online_cfg = replace(cfg, inspect_extension=0, max_inspect_extensions=0,
                         verifier_requirement_evidence=config.evidence_aware_verifier,
                         verifier_private_paths=tuple(dict.fromkeys(
                             tuple(cfg.verifier_private_paths) + ('/home/user/.mam',))))
    if config.evidence_aware_verifier:
        if cfg.verifier_evolve_route and not cfg.verifier_local_verdict_only:
            raise ValueError('MAM evidence-aware verification requires local verdicts')
        online_cfg = replace(online_cfg, verifier_unverified_evidence=True,
                             verifier_items=True, verifier_continuity=True)
    def record_request(value):
        controller.budget.record(value)
        if recorder:
            recorder.record(value)
    def record_completed_turn(role):
        controller.budget.record_turn(role)
        if recorder:
            recorder.record_turn(role)
    with observe_requests(record_request), observe_turns(record_completed_turn):
        try:
            sessions = {} if session_state is not None else None
            runtime_state = {} if session_state is not None else None
            result, history = run_with_resume(
                instruction, vm, online_cfg, sink, opening_extra=opening_extra,
                ask_user=ask_user, event_handler=controller,
                **({'verifier_sessions': sessions, 'runtime_state': runtime_state}
                   if session_state is not None else {}))
            if session_state is not None:
                session_state.update(controller=controller, config=online_cfg,
                                     verifier_sessions=sessions, runtime_state=runtime_state)
            summary = controller.finish(result)
            return result, history, summary
        finally:
            controller.save()


def run_post_score_repairs(instruction, vm, cfg, sink, result, history, report,
                           session_state, agent_budget, evaluate, ask_user=None,
                           prepare_actor=None):
    """Use the batch scheduler when real task-state restoration is available.

    Ordinary Verifier-driven repairs and isolated single-branch callers retain
    their existing behavior. A batch never substitutes a component-pointer
    rollback for task-state restoration.
    """
    controller = session_state['controller']
    if (controller.config.post_score_candidate_direct_score
            and getattr(controller.model, 'staged_attribution', False) is True):
        from mam.checkpoint import VMTaskCheckpoint
        checkpoint = session_state.get('candidate_checkpoint')
        if (checkpoint is None
                and session_state.get('candidate_checkpoint_scope') == 'guest_local'
                and VMTaskCheckpoint.available(vm)):
            checkpoint = VMTaskCheckpoint(vm, controller, session_state)
        if (checkpoint is None
                and session_state.get('candidate_checkpoint_scope') == 'guest_local'):
            raise RuntimeError('Guest-local candidate checkpoint was requested but the VM cannot save and restore task state')
        if checkpoint is not None:
            from mam.post_score_batch import run_candidate_batches
            return run_candidate_batches(
                instruction, vm, cfg, sink, result, history, report, session_state,
                agent_budget, evaluate, checkpoint, ask_user=ask_user,
                prepare_actor=prepare_actor)
    return _run_post_score_single(
        instruction, vm, cfg, sink, result, history, report, session_state,
        agent_budget, evaluate, ask_user=ask_user, prepare_actor=prepare_actor)


def _run_post_score_single(instruction, vm, cfg, sink, result, history, report,
                           session_state, agent_budget, evaluate, ask_user=None,
                           prepare_actor=None, prepare_candidate=None):
    """Score-feedback experiment on the same VM, sharing the original run budget.

    ``evaluate`` is host-owned and called only outside Agent work. Only a low
    aggregate outcome enters attribution, never the report or grading details.
    Original scores and Verifier reports are archived separately from repairs.
    """
    from core.loop import run_attempt
    from core.run_budget import AgentBudgetStop
    from core.trace import ArtifactSink

    controller = session_state['controller']
    config = controller.config
    folder = Path(sink.root) / 'post_score'
    folder.mkdir(exist_ok=True)
    evaluations = []
    repairs = []
    direct_score_branches = 0

    def record_evaluation(value):
        score = value.get('score', value) if isinstance(value, dict) else value
        if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Official score must be a finite number between zero and one')
        index = len(evaluations)
        atomic_json(folder / f'evaluation_{index:03d}.json', {
            'score': score, 'report': value, 'agent_result': {
                'status': result.status, 'iters': result.iters,
                'inspections': result.inspections}})
        evaluations.append({'index': index, 'score': score,
                            'agent_status': result.status, 'actor_iters': result.iters,
                            'evaluation_skipped': bool(isinstance(value, dict)
                                                       and value.get('evaluation_skipped'))})
        atomic_json(folder / 'score_history.json', evaluations)
        return float(score)

    score = record_evaluation(report)
    try:
        while config.post_score_diagnosis_enabled and score < config.post_score_threshold:
            remaining = cfg.max_iters - result.iters
            seconds_left = (agent_budget.deadline - time.time()
                            if agent_budget.deadline is not None else math.inf)
            rounds_left = (agent_budget.rounds - agent_budget.turns
                           if agent_budget.rounds is not None else math.inf)
            if (agent_budget.reason or remaining < config.min_actor_remaining
                    or seconds_left <= 0 or rounds_left < config.min_actor_remaining + 2):
                controller.store.event({'kind': 'post_score_repair_skipped',
                                        'reason': 'original_run_budget_exhausted'})
                break
            index = len(repairs) + 1
            stage = ArtifactSink(str(folder / f'repair_{index:03d}'))
            # Grading may perform host-owned probes. Re-establish the existing
            # evaluator isolation boundary before giving the VM back to an Agent.
            if prepare_actor is not None:
                prepare_actor()
            controller.store.event({'kind': 'post_score_repair_started',
                                    'repair_index': index, 'prior_score': score,
                                    'historical_verdicts_changed': False})
            with agent_budget, observe_requests(controller.budget.record), \
                    observe_turns(controller.budget.record_turn):
                decision = (prepare_candidate(remaining) if prepare_candidate is not None
                            else controller.review_score(score, remaining))
                atomic_json(Path(stage.root) / 'decision.json', decision)
                if agent_budget.reason:
                    break
                direct_score = config.post_score_candidate_direct_score
                direct_trial = controller.pending_direct_trial if direct_score else None
                actor_trial = getattr(controller, 'pending_actor_trial', None) if direct_score else None
                records = (_current_trial_records(controller)
                           if prepare_candidate is None or controller.pending else [])
                admitted = bool(direct_trial or actor_trial) or any(
                    record and record.get('metadata', {}).get('diagnosis', {}).get('candidate_trial')
                    for record in records)
                if direct_score and not admitted:
                    controller.store.event({'kind': 'direct_score_trial_skipped',
                                            'reason': 'no_active_admitted_candidate'})
                    break
                probe = None
                before_effect = None
                if direct_score:
                    try:
                        if direct_trial:
                            probe = validate_effect_probe(direct_trial['plan']['effect_probe'])
                        elif actor_trial:
                            probe = validate_effect_probe(actor_trial['plan']['effect_probe'])
                        else:
                            record = next(record for record in records
                                          if record and record.get('metadata', {}).get('diagnosis', {}).get('candidate_trial'))
                            gate = json.loads((Path(record['path']) / 'gate.json').read_text())
                            probe = validate_effect_probe(gate.get('effect_probe'))
                        before_effect = observe_effect(vm, probe)
                    except (OSError, ValueError) as error:
                        before_effect = {'ok': False, 'error': str(error)}
                    atomic_json(Path(stage.root) / 'effect_before.json', before_effect)
                    # The plan may describe a browser record by its stable URL,
                    # while the read-only probe identifies that same record by a
                    # runtime tab ID. Bind the trial to the probe's observed
                    # target, then require that identity and all non-target
                    # content to remain unchanged in compare_effect below.
                    baseline_matches = (not direct_trial or (
                        before_effect.get('ok')
                        and before_effect['observation']['selected_value'] == direct_trial['plan']['current_value']
                        and bool(before_effect['observation'].get('invariant_fingerprint'))))
                    if actor_trial:
                        baseline_matches = (before_effect.get('ok') is True
                            and bool(before_effect['observation'].get('invariant_fingerprint')))
                    if (not before_effect.get('ok') or before_effect['observation']['applied'] is True
                            or not baseline_matches):
                        controller.store.event({'kind': 'direct_score_trial_skipped',
                            'reason': 'no_valid_unapplied_target_baseline', 'baseline': before_effect})
                        controller._rollback('Isolated intervention baseline unavailable or already applied')
                        controller.pending_direct_trial = None
                        controller.pending_actor_trial = None
                        break
                feedback = post_score_execution_feedback(controller, decision, direct_score=direct_score)
                # Only opt-in grouped batches set this public, host-owned
                # handoff. It survives context rollback without changing legacy.
                feedback += session_state.get('candidate_problem_context', '')
                if direct_score:
                    feedback += ('\nHost-bound intervention read (the same code will run after submission):\n'
                                 + json.dumps(probe, ensure_ascii=False)
                                 + '\nOriginal target observation:\n'
                                 + json.dumps(before_effect['observation'], ensure_ascii=False)
                                 + '\nApply the selected change to this original target. A separate '
                                 'comparison or unchanged target will be recorded as not applied, '
                                 'not as a test disproving the hypothesis. This read checks only '
                                 'intervention application; official evaluation judges the result.')
                selected = next((record['metadata']['diagnosis'].get('selected_hypothesis')
                                 for record in records if record
                                 and record.get('metadata', {}).get('diagnosis', {}).get('selected_hypothesis')), None)
                if direct_trial:
                    selected = direct_trial['selected_hypothesis']
                if actor_trial:
                    selected = actor_trial['selected_hypothesis']
                trial = None
                if selected:
                    selected_priority = selected.get('trial_priority') or {}
                    trial = {'trial_id': 'post_score_' + str(time.time_ns()),
                             'candidate_id': selected['id'], 'statement': selected['statement'],
                             'hypothesis_status': selected['hypothesis_status'],
                             'target_field': selected.get('target_field'),
                             'intervention': (selected_priority.get('intervention')
                                              or (selected.get('validation_plan') or {}).get('action')),
                             'execution_started': False, 'status': 'prepared',
                             'actor_iters_before': result.iters,
                             'programs_before': result.programs_run,
                             'looks_before': result.looks,
                             'verification_mode': 'direct_score' if direct_score else 'verifier'}
                    if direct_trial:
                        trial['trial_route'] = 'direct_edit'
                        trial['component_generated'] = False
                    elif actor_trial:
                        trial['trial_route'] = 'actor_action'
                        trial['component_generated'] = False
                        trial['precondition_scope'] = actor_trial['precondition_scope']
                    if direct_score:
                        trial['validation_performed'] = False
                    controller.candidate_validation_history.append(trial)
                    controller.store.event({'kind': 'candidate_trial_prepared', 'trial': dict(trial)})
                runtime = session_state['runtime_state']
                active_cfg = runtime.get('active_cfg', session_state['config'])
                verifier = session_state['verifier_sessions'].get(
                    runtime.get('active_verifier_identity'))
                execution_cfg = replace(active_cfg, independent_verify=False) if direct_score else active_cfg
                started = time.monotonic()
                controller.isolated_trial_execution = direct_score
                try:
                    followup, followup_history = run_attempt(
                        instruction, vm, execution_cfg, stage, iters_budget=remaining,
                        wall_budget=seconds_left, opening_extra=feedback,
                        initial_history=runtime.get('active_history', history),
                        continue_context=True, allow_noop_done=True,
                        verifier_session=None if direct_score else verifier, ask_user=ask_user,
                        event_handler=controller, iter_offset=result.iters)
                finally:
                    controller.isolated_trial_execution = False
                actor_submitted = followup.status == 'done'
                if direct_score:
                    submission_record = {'mode': 'isolated_candidate_direct_score',
                        'actor_status': followup.status, 'actor_submitted': actor_submitted,
                        'verifier_invoked': False, 'verifier_verdict': None,
                        'checks_passed': followup.checks_passed,
                        'prior_verifier_reports_changed': False,
                        'next_step': 'sealed_intervention_read_and_official_evaluation'}
                    if actor_submitted:
                        followup.status = 'candidate_submitted'
                    atomic_json(Path(stage.root) / 'submission.json', submission_record)
                    controller.store.event({'kind': 'candidate_direct_score_submission', **submission_record})
                    if controller.pending:
                        controller._rollback('Isolated candidate branch sealed for scoring; Verifier confirmation not requested')
                previous_turns = result.turns
                followup.inspections = (list(result.inspections or []) + [
                    (turn + previous_turns, verdict)
                    for turn, verdict in followup.inspections or []])
                for name in ('iters', 'turns', 'programs_run', 'looks', 'asks',
                             'infra_pause_secs', 'infra_pauses'):
                    setattr(followup, name, getattr(followup, name) + getattr(result, name))
                followup.wall_secs += result.wall_secs
                followup.resumes += result.resumes
                result, history = followup, followup_history
                if trial is not None:
                    trial.update(execution_started=(followup.programs_run > trial['programs_before']
                                                    or followup.looks > trial['looks_before']),
                                 status='executed', actor_iters_after=followup.iters)
                    if direct_score:
                        trial.update(actor_submitted=actor_submitted, verifier_invoked=False)
                runtime['active_history'] = followup_history
                controller.finish(result)
                stage.save_transcript('', history)
                repairs.append({'index': index, 'decision': decision,
                                'seconds': time.monotonic() - started,
                                'actor_iters_after': result.iters,
                                'verification_mode': 'direct_score' if direct_score else 'verifier'})
            # A fixed host-owned read inspects the sealed candidate, including
            # partial candidates after a budget stop. It never calls a model or
            # changes the target and is not a task-verdict check.
            if direct_score:
                persistence = sync_candidate_artifact(
                    session_state, stage=Path(stage.root), candidate=selected, vm=vm)
                atomic_json(Path(stage.root) / 'persistence_sync.json', persistence)
                after_effect = observe_effect(vm, probe) if persistence.get('ok') else {
                    'ok': False, 'error': 'Candidate persistence/readback was not verified'}
                application = (compare_effect(
                    before_effect, after_effect,
                    direct_edit_plan=direct_trial['plan'] if direct_trial else None,
                    require_invariant=bool(actor_trial))
                    if persistence.get('ok') else {
                        'status': 'persistence_unknown', 'applied': False,
                        'reason': persistence.get('error',
                                'Candidate persistence/readback was not verified')})
                atomic_json(Path(stage.root) / 'effect_after.json', after_effect)
                atomic_json(Path(stage.root) / 'intervention_application.json', application)
                submission_record['intervention_application'] = application
                submission_record['next_step'] = 'sealed_official_evaluation'
                atomic_json(Path(stage.root) / 'submission.json', submission_record)
                if actor_submitted and not application['applied']:
                    result.status = 'candidate_not_applied'
                if trial is not None:
                    trial.update(validation_performed=application['applied'],
                                 intervention_application=application)
                controller.store.event({'kind': 'candidate_intervention_observed',
                                        'iters': result.iters, **application})
            # No Agent is running and no Agent budget timer can interrupt grading.
            # A configured persistence failure must not grade a stale artifact.
            if direct_score and not persistence.get('ok'):
                report = {'score': score, 'persistence_sync': persistence,
                          'evaluation_skipped': True}
            else:
                report = evaluate()
                if direct_score:
                    handoff_effect = observe_effect(vm, probe)
                    handoff_stable = (handoff_effect.get('ok') is True
                        and after_effect.get('ok') is True
                        and handoff_effect['observation'] == after_effect['observation'])
                    atomic_json(Path(stage.root) / 'effect_after_evaluation.json', handoff_effect)
                    atomic_json(Path(stage.root) / 'scoring_handoff.json', {
                        'stable': handoff_stable,
                        'reason': ('The observed target survived the scoring handoff'
                                   if handoff_stable else
                                   'The observed target changed or became unreadable during scoring')})
                    if not handoff_stable:
                        application = {'status': 'persistence_changed_during_scoring',
                            'applied': False,
                            'reason': 'The sealed intervention did not survive the final scoring handoff'}
                        atomic_json(Path(stage.root) / 'intervention_application.json', application)
                        submission_record['intervention_application'] = application
                        atomic_json(Path(stage.root) / 'submission.json', submission_record)
                        result.status = 'candidate_not_persisted'
                        if trial is not None:
                            trial.update(validation_performed=False,
                                         intervention_application=application)
            previous_score = score
            score = record_evaluation(report)
            if trial is not None:
                attributable_improvement = (score > previous_score
                    and (not direct_score or application['applied']))
                trial.update(status=(application['status'] if direct_score and not application['applied']
                                     else 'completed'),
                             aggregate_score_improved=attributable_improvement,
                             score_effect_status=(
                                 'invalid_application' if direct_score and not application['applied']
                                 else 'positive_aggregate_change' if attributable_improvement
                                 else 'no_detectable_aggregate_change' if score == previous_score
                                 else 'negative_aggregate_change'),
                             task_confirmed=not direct_score and result.status == 'done')
                controller.store.event({'kind': 'candidate_trial_evaluated', 'trial': dict(trial)})
            if direct_score:
                direct_score_branches += 1
                controller.pending_direct_trial = None
                controller.pending_actor_trial = None
                # A different hypothesis needs a fresh copy of this checkpoint,
                # not the state just modified by the previous branch.
                controller.store.event({'kind': 'isolated_candidate_trial_completed',
                                        'aggregate_score_improved': score > previous_score,
                                        'next_candidate_requires_fresh_checkpoint': True})
                break
    except AgentBudgetStop:
        controller.store.event({'kind': 'post_score_repair_stopped',
                                'reason': agent_budget.reason or 'run_budget'})
        # A stop during attribution changes no candidate. A stop during an
        # Actor action is handled by run_attempt and reaches normal regrading.
    finally:
        atomic_json(folder / 'repairs.json', repairs)
        controller.save()
    return result, history, controller.finish(result), report, {
        'enabled': config.post_score_diagnosis_enabled,
        'threshold': config.post_score_threshold,
        'initial_score': evaluations[0]['score'], 'final_score': score,
        'successful_evaluations': sum(not row['evaluation_skipped'] for row in evaluations),
        'repair_rounds': len(repairs),
        'direct_score_branches': direct_score_branches,
        'aggregate_feedback_entered_attribution': bool(repairs),
        'item_level_feedback_entered_agent': False,
        'same_live_vm': True, 'shared_original_budget': True}
