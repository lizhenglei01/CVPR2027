"""Connect ranked candidates to the existing native Actor and sealed scoring.

One attribution supplies a whole queue. Only after that queue is exhausted can
a new attribution inspect the retained state. No task answers or task-specific
repair procedures are defined here.
"""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import time

from core.run_budget import AgentBudgetStop
from core.trace import ArtifactSink
from llm.usage import observe_requests, observe_turns
from mam.candidate_batch import TrialDeferred, TrialResult, evaluate_ranked_candidates
from mam.counterfactual_learning import (append_jsonl, make_trial_sample,
                                         rank_candidate_queue, update_river_model)
from mam.artifact_archive import ArtifactPreservingCheckpoint, artifact_paths
from mam.store import atomic_json
from mam.problem_schedule import ProblemProgress
from mam.item_completion import SealedItemCompletion
from mam.trial_execution import (observe_effect, sync_candidate_artifact,
                                  REVERSIBLE_INSPECTION_POLICY,
                                  validate_effect_probe)


def existing_artifact_trial_prompt(candidate):
    """Ask Actor to test one bounded, source-grounded edit on a restorable VM.

    An unresolved attribution is a lead, not a finding. The checkpoint and
    sealed score make it possible to try a plausible variant without telling
    Actor that the variant is correct or exposing item-level grading.
    """
    plan = candidate.get('validation_plan') or {}
    evidence = candidate.get('evidence') or []
    lines = [
        'This is an isolated, reversible candidate trial on the existing task VM.',
        REVERSIBLE_INSPECTION_POLICY,
        'The attribution is UNRESOLVED. It identifies a place to investigate, '
        'not a known correction. Use only supplied task inputs, current outputs, '
        'and your own observations; do not access hidden references, prior '
        'successful candidates, or grading details.',
        'First locate the disputed part of the selected target in the source '
        'and saved artifact. Check the supports-if and refutes-if conditions. '
        'Before deciding, map every recorded observation to the source or saved '
        'artifact when possible. For component counts, dimensions, or aggregate '
        'measurements, identify the corresponding region or explicitly mark the '
        'mapping unresolved; do not imply that a nearby region is the same candidate '
        'without checking. Inspect the relevant span and neighboring context in '
        'available views, not just one slice. Record the concrete location, current '
        'state, proposed alternative, and source observation supporting it.',
        'Treat recorded alternatives as leads, not a complete list. Inventory the '
        'public source artifacts relevant to the disputed target, including any '
        'original or intermediate candidate artifact that is supplied. Enumerate '
        'plausible target values or regions present there, and check whether the '
        'current output or historical notes omitted a materially different '
        'alternative. Compare the full relevant source span before choosing one; '
        'do not infer correctness from size, rank, or a historical label alone. '
        'Keep this inventory scoped to the selected target and record which '
        'alternatives were inspected or could not be inspected.',
        'If a previously observed intermediate artifact is missing, use the '
        'available original source to reconstruct a new bounded candidate with '
        'a repeatable selection procedure. The new candidate need not reproduce '
        'the unavailable intermediate exactly. Verify its location and extent '
        'against the task requirement and current output, and record the source '
        'observations, procedure, boundary, and any concrete contradiction. '
        'Do not treat a missing convenience artifact, lack of a perfect boundary, '
        'or inability to prove improvement as proof that no trial is possible. '
        'If a plausible bounded candidate remains after those checks, save one '
        'reversible edit to the scored target for host evaluation.',
        'For a spatial or multipart target, compare the current output with '
        'every supplied source candidate over the whole selected field. Check '
        'all major components and regions for both omitted and extra parts; '
        'estimate the size and location of each discrepancy before choosing '
        'one evidence-supported trial. A local observation in the attribution '
        'does not establish that the rest of the selected field is complete. '
        'If an earlier trial already addressed that local observation, inspect '
        'the remaining discrepancies instead of repeating the same edit.',
        'A supplied source artifact that explicitly assigns a different value '
        'to the selected target is evidence for a bounded alternative trial, '
        'not proof that the source is correct. After checking the governing '
        'requirements and any concrete contradictions, do not treat remaining '
        'uncertainty or an imperfect visual boundary as a decisive refutation. '
        'If one alternative remains plausible and the edit is reversible, '
        'submit that single trial for host scoring. Record contrary task '
        'interpretations for the host, rather than using them to veto an '
        'authorized trial of a source-defined alternative. A refutes-if '
        'assessment is an observation to report, not authority to cancel '
        'the host experiment.',
        'If the available source supports a specific plausible alternative, '
        'make ONE scoped candidate edit, even if the alternative is uncertain. '
        'The host will independently score it and restore the checkpoint if '
        'it does not improve the result. Do not demand certainty before a '
        'reversible trial, but do not invent unsupported content or change '
        'unrelated fields to chase the score.',
        'Update measurements or dependent fields from the saved candidate. '
        'Use one authoritative writer: if editing through the application, save there; '
        'if writing the file through another tool, save and close the application '
        'before that write. After an external write, never save an older editor copy '
        'over the new file; discard the stale copy and reload the scored deliverable. '
        'If both the file and editor have independent changes, stop and report the '
        'conflict. Reopen the same deliverable from disk and read the target back '
        'before submitting. Verify that the intended target changed and the output '
        'remains valid. A self-reported update or intermediate render is not '
        'persistence evidence. If you cannot identify '
        'any source-grounded alternative after a focused check, preserve the '
        'deliverables and state the precise missing observation or capability '
        'as an execution block, not successful completion.',
        'Submit Done after the edit and verification. If execution is genuinely '
        'blocked, record execution_blocked and its concrete missing input or '
        'mechanical cause. Do not ask the task user to identify information '
        'already present in supplied artifacts. Save a candidate_review.json in '
        'the task workspace with: candidate_id, mapping_status (mapped, partial, '
        'or unresolved), evidence_mapping (each attribution observation and its '
        'source location or why it could not be mapped), locations_inspected, '
        'decision, edit_summary, evidence_limit, and verification. Keep the '
        'deliverable unchanged only when no source-grounded alternative can be '
        'constructed or a genuine execution limit prevents writing it; state '
        'exactly what information or capability is missing. Disagreement with '
        'the trial hypothesis is not itself an execution limit.',
        'Selected hypothesis: ' + str(candidate.get('statement', '')),
        'Selected target: ' + str(candidate.get('target_field', '')),
        'Expected decision change: ' + str(candidate.get('expected_decision_change', '')),
        'Distinguishing check: ' + str(plan.get('action', '')),
        'Supports if: ' + str(plan.get('supports_if', '')),
        'Refutes if: ' + str(plan.get('refutes_if', '')),
        'Recorded observations: ' + '; '.join(str(item) for item in evidence[:8]),
        'The attribution and its validation plan are unresolved investigation '
        'material. Any wording there that requires confirming correctness '
        'before trying the alternative does not override this host-authorized '
        'reversible execution policy. Evaluate and report those conditions; '
        'the host decides whether to retain the saved trial.',
    ]
    return '\n'.join(lines)


def run_candidate_batches(instruction, vm, cfg, sink, result, history, report,
                          session, budget, evaluate, checkpoint, *, ask_user=None,
                          prepare_actor=None):
    from mam.runtime import _run_post_score_single

    c = session['controller']
    c.task_checkpoint_scope = getattr(checkpoint, 'scope', 'caller_defined_task_state')
    root = Path(sink.root) / 'candidate_batches'
    root.mkdir(parents=True, exist_ok=True)
    learning = session.get('counterfactual_learning')
    learning = learning if isinstance(learning, dict) else {}
    learning_model = learning.get('model')
    if learning.get('ranker_approved') is True and learning_model is None:
        raise ValueError('Approved outcome ranking requires an explicitly loaded trained model')
    if learning.get('online_update_approved') is True and learning_model is None:
        raise ValueError('Online outcome updates require an explicitly loaded trained model')
    if (learning.get('online_update_approved') is True
            and learning.get('record_trials') is not True):
        raise ValueError('Online outcome updates require trial recording to be enabled')
    if learning.get('record_trials') is True:
        required = ('task_id', 'evaluator_id', 'evaluator_kind')
        missing = [name for name in required if not isinstance(learning.get(name), str)
                   or not learning[name].strip()]
        if missing:
            raise ValueError('Counterfactual trial recording needs provenance: '
                             + ', '.join(missing))
        if learning.get('evaluator_kind') not in {
                'official_task_evaluator', 'model_based_proxy', 'unknown'}:
            raise ValueError('Unsupported counterfactual evaluator kind')
    if artifact_paths(session):
        checkpoint = ArtifactPreservingCheckpoint(checkpoint, vm, session, root)

    def score_of(value):
        return float(value.get('score', value) if isinstance(value, dict) else value)

    initial = current = score_of(report)
    best_report = deepcopy(report)
    batches, cycles = [], []
    stopped = ''
    evaluated = 0
    # Host progress lives outside checkpointed Actor context. Legacy mode has
    # neither new grouping nor changed scheduling behavior.
    grouped = getattr(c.config, 'attribution_mode', 'legacy') in (
        'parallel_experts', 'compact_single', 'cognition_first')
    progress = session.setdefault('problem_group_progress', ProblemProgress()) if grouped else None
    sealed_completion = None
    completion_flags_delivered = False
    if grouped and not callable(session.get('candidate_group_completion_observer')):
        sealed_completion = SealedItemCompletion(
            instruction, list(c.post_score_history), session.get('candidate_artifact_observer'))
        official_evaluate = evaluate

        def evaluate():
            return sealed_completion.evaluate(official_evaluate)

    def refresh_item_progress():
        if sealed_completion is not None:
            status = sealed_completion.refresh(progress, best_report)
            atomic_json(root / 'sealed_item_progress.json', {
                'binding': sealed_completion.audit, 'refresh': status,
                'report_text_or_expected_values_exposed': False})

    def available():
        return (not budget.reason and cfg.max_iters - result.iters >= c.config.min_actor_remaining
                and (budget.deadline is None or time.time() < budget.deadline)
                and (budget.rounds is None
                     or budget.rounds - budget.turns >= c.config.min_actor_remaining + 2))

    try:
        while current < c.config.post_score_threshold:
            if not available():
                stopped = 'original_run_budget_exhausted'
                break
            folder = root / f'batch_{len(batches) + 1:03d}'
            folder.mkdir(exist_ok=True)
            # A caller resuming this very experiment may supply its just-finished
            # attribution. This is consumed once; no older diagnosis is retrieved.
            analysis = session.pop('candidate_batch_analysis', None)
            if analysis is None:
                if prepare_actor is not None:
                    prepare_actor()
                with budget, observe_requests(c.budget.record), observe_turns(c.budget.record_turn):
                    analysis = c.review_score(current, cfg.max_iters - result.iters,
                                              analysis_only=True)
            atomic_json(folder / 'analysis.json', analysis)
            queue = analysis.get('hypothesis_queue') or []
            attribution = analysis.get('attribution') or {}
            if not queue:
                stopped = 'no_unvalidated_executable_candidates'
                break
            # The four-expert order remains authoritative until a separately
            # validated outcome model is explicitly injected by the host.
            ranker = (learning_model if learning.get('ranker_approved') is True else None)
            ranked_queue, ranker_audit = rank_candidate_queue(
                queue, ranker, execution_mode=learning.get('execution_mode', 'actor'))
            atomic_json(folder / 'queue_from_attribution.json', queue)
            queue = ranked_queue
            atomic_json(folder / 'counterfactual_ranker.json', ranker_audit)
            atomic_json(folder / 'queue.json', queue)
            if progress is not None:
                progress.register(queue)
            if sealed_completion is not None:
                sealed_completion.packet['events'] = list(c.post_score_history)
                sealed_completion.bind(queue, best_report)
                if not batches:
                    # The caller supplied the current checkpoint's baseline
                    # report. Subsequent reports are sealed around evaluation.
                    try:
                        fingerprint = sealed_completion.fingerprint()
                    except Exception:
                        fingerprint = None
                    sealed_completion.seal(best_report, fingerprint, fingerprint)
                refresh_item_progress()
            native_trials = {}
            public_trial_observations = {}

            def group_context(candidate, stage):
                nonlocal completion_flags_delivered
                if progress is None or not candidate.get('problem_group'):
                    return ''
                context = progress.context(candidate)
                if not context.get('trials') and not context.get('completed_output_ids'):
                    return ''
                if context.get('completed_output_ids'):
                    completion_flags_delivered = True
                path = stage / 'problem_group_context.json'
                atomic_json(path, context)
                destination = '/tmp/mam_problem_groups/' + candidate['problem_group']['id'] + '.json'
                note = ('\nPrior trials for the SAME output problem already exist. '
                        'Reuse their source observations when still applicable, verify current '
                        'state, and focus on unresolved outputs instead of restarting the whole '
                        'investigation. Rolled-back mutations are not current facts. '
                        'Prior aggregate improvement does not prove the whole problem solved. '
                        'Preserve the completed_targets at their current saved values and '
                        'focus this trial on pending_targets. The host will recheck completion '
                        'after saving; a later regression reopens the output.\n')
                if callable(getattr(vm, 'push_file', None)):
                    try:
                        ok, reason = vm.push_file(str(path), destination, timeout=60)
                    except Exception:
                        ok = False
                    if ok:
                        return note + 'Full public observations and trial history: ' + destination
                # Missing transfer must not silently erase the fact that there
                # were prior trials. Keep a compact status-only handoff.
                return note + json.dumps({'completed_targets':context.get('completed_targets', []),
                    'pending_targets':context.get('pending_targets', []), 'trials':[{
                    k: t.get(k) for k in ('candidate_id', 'retained', 'score_after_decision',
                                         'score_effect_status')}
                    for t in context.get('trials', [])]}, ensure_ascii=False)

            def acquire_candidate_fact(candidate, stage):
                """Let the real Actor ask the task user before planning an edit.

                The clarification phase cannot run programs or alter the target.
                Its answer is an observation, not a replacement value supplied by
                the attribution model or by the host runner.
                """
                nonlocal result, history
                if ask_user is None:
                    raise TrialDeferred('No task user-response channel is configured')
                from core.loop import run_attempt
                from env.vm import Trace

                def read_only_program(lang, code, timeout):
                    return Trace(stdout='Clarification phase permits only an ask action.\n[exit 1]',
                                 exit_code=1, secs=0)

                inquiry = stage / 'clarification'
                remaining_time = (budget.deadline - time.time()
                                  if budget.deadline is not None else 240)
                action = (candidate.get('validation_plan') or {}).get('action', '')
                prompt = (
                    'Resolve only this selected attribution candidate before editing: '
                    + candidate['statement'] + '\nOriginal validation action: ' + action
                    + '\nUse the task ask_user action to ask one neutral question for the '
                    'specific missing fact. Do not suggest an answer, modify the '
                    'artifact, or declare the fact known without the response. '
                    'After the response, stop this clarification phase.'
                )
                with budget, observe_requests(c.budget.record), observe_turns(c.budget.record_turn):
                    followup, followup_history = run_attempt(
                        instruction, vm, cfg, ArtifactSink(str(inquiry)),
                        iters_budget=min(3, cfg.max_iters - result.iters),
                        wall_budget=min(240, remaining_time), opening_extra=prompt,
                        initial_history=session.get('runtime_state', {}).get('active_history', history),
                        continue_context=True, allow_noop_done=True,
                        verifier_session=None, ask_user=ask_user,
                        program_executor=read_only_program, event_handler=c,
                        iter_offset=result.iters,
                        stop_after_successful_ask=True)
                answers = [json.loads(path.read_text())
                           for path in sorted(inquiry.glob('iter_*/ask.json'))]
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
                session.setdefault('runtime_state', {})['active_history'] = followup_history
                if len(answers) != 1 or not answers[0].get('ok'):
                    raise TrialDeferred('Actor did not obtain one usable task-user clarification')
                clarification = {
                    'candidate_id': candidate['id'],
                    'question': answers[0]['question'],
                    'answer': answers[0]['answer'],
                }
                event = {'kind': 'ask', 'iters': result.iters,
                         'question': clarification['question'],
                         'observation': clarification['answer'],
                         'status': 'answered'}
                c.events.append(event)
                c.post_score_history.append(event)
                c.store.event({'kind': 'task_user_clarification_observed',
                               'candidate_id': candidate['id'],
                               'question': clarification['question'],
                               'answer': clarification['answer'],
                               'iters': result.iters})
                atomic_json(stage / 'clarification.json', clarification)
                c.finish(result)
                return clarification

            def execute_native(candidate, baseline):
                nonlocal result, history, best_report, evaluated
                if not available():
                    raise AgentBudgetStop('original_run_budget_exhausted')
                stage = folder / ('trial_' + str(queue.index(candidate) + 1))
                stage.mkdir(exist_ok=True)
                priority = candidate.get('trial_priority') or {}
                clarification = None
                existing_artifact_inspection = (
                    candidate.get('hypothesis_status') == 'UNRESOLVED'
                    and priority.get('trial_mode') == 'inspect_existing'
                    and priority.get('fact_dependency') == 'existing_artifact')
                if existing_artifact_inspection:
                    observer = session.get('candidate_artifact_observer')
                    if not callable(observer):
                        raise TrialDeferred(
                            'Existing-artifact inspection requires a host-owned '
                            'target observer; it must not be sent to task-user clarification')
                    if prepare_actor is not None:
                        prepare_actor()
                    before = observer(candidate)
                    if not isinstance(before, str) or not before:
                        raise TrialDeferred('Selected target could not be observed before Actor work')
                    atomic_json(stage / 'target_before.json', {
                        'candidate_id': candidate['id'], 'fingerprint': before})
                    feedback = existing_artifact_trial_prompt(candidate)
                    feedback += session.get('candidate_problem_context', '')
                    historical_observations = session.get('historical_actor_observations')
                    if historical_observations:
                        feedback += (
                            '\nThe original Actor observation records are available at '
                            + str(historical_observations) + '. Search the original trace '
                            'and program records for locations and methods behind the '
                            'attribution before treating them as missing. These records '
                            'are leads to check against the current task source and saved '
                            'deliverables, not ground truth. An old screenshot path does '
                            'not mean the image file is present.\n')
                    atomic_json(stage / 'actor_trial_brief.json', {
                        'candidate_id': candidate['id'],
                        'selected_target': candidate.get('target_field'),
                        'prompt': feedback,
                    })
                    from core.loop import run_attempt
                    active_cfg = session.get('runtime_state', {}).get('active_cfg', cfg)
                    max_attempts = (1 if session.get('candidate_noop_retry') is False else
                                    max(1, int(session.get(
                                        'existing_artifact_max_variants', 3))))
                    attempts = []
                    after = before
                    applied = False
                    best_score = current
                    best_token = None
                    base_token = checkpoint.capture()
                    if base_token is None or not checkpoint.matches(base_token):
                        raise TrialDeferred('Cannot verify an isolated candidate-variant checkpoint')
                    for attempt in range(max_attempts):
                        if attempt:
                            checkpoint.restore(base_token)
                            if not checkpoint.matches(base_token):
                                raise RuntimeError('Candidate variant did not restore its common baseline')
                            after = observer(candidate)
                            if after != before:
                                raise RuntimeError('Candidate observer changed after baseline restoration')
                        remaining = cfg.max_iters - result.iters
                        cap_key = ('existing_artifact_trial_max_iters' if attempt == 0
                                   else 'existing_artifact_retry_max_iters')
                        cap = session.get(cap_key)
                        if type(cap) is int and cap > 0:
                            remaining = min(remaining, cap)
                        if remaining <= 0 or (budget.deadline is not None
                                              and time.time() >= budget.deadline):
                            break
                        seconds_left = (budget.deadline - time.time()
                                        if budget.deadline is not None else cfg.wall_clock_secs)
                        prior_results = '\n'.join(
                            f"Variant {index + 1}: changed={row['target_changed']}; "
                            f"official aggregate score={row.get('score', 'not scored')}. "
                            f"This candidate was rolled back to the common baseline."
                            for index, row in enumerate(attempts))
                        if attempt == 0:
                            retry_note = ''
                        elif not attempts[-1]['target_changed']:
                            retry_note = (
                                '\nThe prior attempt did not edit the scored target, so it '
                                'was not an evaluated alternative and did not refute this '
                                'hypothesis. Recheck the available original source across '
                                'the selected target, including materially different '
                                'alternatives. If an old intermediate is unavailable, '
                                'reconstruct a bounded candidate with a repeatable method '
                                'from the available source; do not require exact recovery '
                                'of the old artifact. Submit a plausible scoped edit even '
                                'when its result is uncertain. If no candidate survives, '
                                'name the concrete source contradiction or truly missing '
                                'input, and record what search was actually completed. '
                                'This attempt starts from the same checkpoint.\n'
                                + prior_results)
                        else:
                            retry_note = (
                                '\nThe prior candidate edit did not improve the retained '
                                'aggregate score. Use the recorded observations and score '
                                'to propose a materially different, source-grounded variant. '
                                'This attempt starts from the same original candidate checkpoint; '
                                'the earlier variant has been rolled back. Do not expose or infer '
                                'item-level grading details.\n' + prior_results)
                        phase = ('inspection_actor' if attempt == 0 else
                                 f'inspection_actor_variant_{attempt + 1}')
                        with budget, observe_requests(c.budget.record), observe_turns(c.budget.record_turn):
                            followup, followup_history = run_attempt(
                                instruction, vm, replace(active_cfg, independent_verify=False),
                                ArtifactSink(str(stage / phase)),
                                iters_budget=remaining, wall_budget=seconds_left,
                                opening_extra=feedback + retry_note,
                                initial_history=session.get('runtime_state', {}).get('active_history', history),
                                continue_context=True, allow_noop_done=True,
                                ask_user=ask_user, event_handler=c,
                                iter_offset=result.iters)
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
                        session.setdefault('runtime_state', {})['active_history'] = history
                        persistence = sync_candidate_artifact(
                            session, stage=stage / phase, candidate=candidate, vm=vm)
                        atomic_json(stage / (phase + '_persistence_sync.json'), persistence)
                        after = observer(candidate) if persistence.get('ok') else before
                        applied = isinstance(after, str) and bool(after) and after != before
                        row = {'phase': phase, 'target_changed': applied,
                               'execution_status': ('edited' if applied else 'not_executed'),
                               'execution_completed': applied,
                               'target_fingerprint': after,
                               'actor_iters_after': result.iters,
                               'persistence_sync': persistence}
                        if applied:
                            observed_report = evaluate()
                            observed = score_of(observed_report)
                            row['score'] = observed
                            evaluated += 1
                            scored_target = observer(candidate)
                            row['scored_target_fingerprint'] = scored_target
                            row['scoring_handoff_stable'] = (
                                isinstance(scored_target, str) and bool(scored_target)
                                and scored_target == after)
                            if observed > best_score and row['scoring_handoff_stable']:
                                best_score = observed
                                best_report = deepcopy(observed_report)
                                if best_token is not None:
                                    checkpoint.discard(best_token)
                                best_token = checkpoint.capture()
                                if best_token is None or not checkpoint.matches(best_token):
                                    raise RuntimeError('Improving variant checkpoint is unverifiable')
                            checkpoint.restore(base_token)
                            if not checkpoint.matches(base_token):
                                raise RuntimeError('Scored candidate variant rollback is unverifiable')
                            after = observer(candidate)
                            if after != before:
                                raise RuntimeError('Candidate target changed after variant rollback')
                        attempts.append(row)
                        atomic_json(stage / 'actor_trial_attempts.json', attempts)
                        if (remaining <= 0 or (budget.deadline is not None
                                               and time.time() >= budget.deadline)):
                            break
                    applied = False
                    if best_token is not None:
                        checkpoint.restore(best_token)
                        if not checkpoint.matches(best_token):
                            raise RuntimeError('Best-scoring candidate variant could not be restored')
                        after = observer(candidate)
                        applied = isinstance(after, str) and bool(after) and after != before
                    checkpoint.discard(base_token)
                    if best_token is not None:
                        checkpoint.discard(best_token)
                    execution_completed = any(row['target_changed'] for row in attempts)
                    atomic_json(stage / 'target_after.json', {
                        'candidate_id': candidate['id'], 'fingerprint': after,
                        'selected_target_changed': applied,
                        'execution_completed': execution_completed,
                        'actor_status': result.status,
                        'actor_iters_after': result.iters})
                    observed_report = best_report if applied else report
                    observed = score_of(observed_report)
                    atomic_json(stage / 'evaluation.json', {
                        'score': observed, 'selected_target_changed': applied,
                        'execution_completed': execution_completed,
                        'actor_status': result.status})
                    cycles.append({'repair_rounds': len(attempts), 'direct_score_branches': 0,
                                   'successful_evaluations': 1 + sum(
                                       'score' in row for row in attempts),
                                   'mode': 'existing_artifact_actor_inspection'})
                    if not execution_completed:
                        raise TrialDeferred(
                            'Actor did not execute a saved alternative within the trial '
                            'budget. Inspection or refusal is not a completed edit trial; '
                            'see actor_trial_attempts.json for the unexecuted attempts.')
                    return TrialResult(best_score if applied else current, applied)
                if (candidate.get('hypothesis_status') == 'UNRESOLVED'
                        and priority.get('precondition_scope') == 'external_user_input'):
                    clarification = acquire_candidate_fact(candidate, stage)
                prepared_component = []
                prior_plan = analysis.get('diagnosis') or {}
                if (prior_plan.get('selected_hypothesis', {}).get('id') == candidate['id']
                        and isinstance(prior_plan.get('effect_probe'), dict)):
                    try:
                        probe = validate_effect_probe(prior_plan['effect_probe'])
                        observation = observe_effect(vm, probe)
                    except ValueError as error:
                        observation = {'ok': False, 'error': str(error)}
                    atomic_json(stage / 'preparation_effect.json', observation)
                    if observation.get('ok') and observation['observation']['applied']:
                        raise TrialDeferred('The existing target already contains the proposed intervention')

                revision = None
                revision_feedback = None
                revision_events = None

                def prepare(remaining):
                    if revision is not None:
                        decision = c.revise_executed_skill(
                            revision, revision_feedback, remaining, revision_events)
                    else:
                        decision = c.review_score(current, remaining, selection={
                        'candidate': candidate, 'attribution': attribution,
                        **({'candidate_clarification': clarification}
                           if clarification is not None else {}),
                        **({'diagnosis': analysis['diagnosis']}
                           if analysis.get('diagnosis', {}).get('candidate_trial') is True
                           and analysis.get('diagnosis', {}).get('selected_hypothesis', {}).get('id')
                           == candidate['id'] else {})})
                    if c.pending:
                        prepared_component.append(c.pending[0])
                    return decision

                method_attempts = []
                while True:
                    previous_trials = len(c.candidate_validation_history)
                    previous_components = len(prepared_component)
                    run_stage = stage if not method_attempts else stage / f'method_{len(method_attempts) + 1:03d}'
                    result, history, _, observed_report, cycle = _run_post_score_single(
                        instruction, vm, cfg, ArtifactSink(str(run_stage)), result, history,
                        best_report, session, budget, evaluate, ask_user=ask_user,
                        prepare_actor=prepare_actor, prepare_candidate=prepare)
                    cycles.append(cycle)
                    evaluated += cycle['successful_evaluations'] - 1
                    trials = c.candidate_validation_history[previous_trials:]
                    trial = next((row for row in reversed(trials)
                                  if row.get('candidate_id') == candidate['id']), None)
                    component = (prepared_component[-1]
                                 if len(prepared_component) > previous_components else None)
                    applied = bool(trial and trial.get('validation_performed') is True)
                    scored = cycle['successful_evaluations'] > 1
                    improved = scored and applied and score_of(observed_report) > current
                    method_attempts.append({'version': component['version'] if component else None,
                        'scored': scored, 'applied': applied, 'improved': improved,
                        'aggregate_score': score_of(observed_report) if scored else None,
                        'actor_status': result.status, 'stage': str(run_stage)})
                    atomic_json(stage / 'method_attempts.json', method_attempts)
                    # This loop refines an executed method, not a new hypothesis.
                    # Keep the same checkpoint and original budget, and never pass
                    # the evaluator report or per-field answers into generation.
                    if (improved or not component or component['layer'] != 'skill'
                            or not trial or not trial.get('execution_started')
                            or not available() or not c.budget.can_evolve(
                                cfg.max_iters - result.iters, candidate_id=candidate['id'])):
                        break
                    revision = component
                    revision_feedback = {
                        'candidate_id': candidate['id'], 'source_version': component['version'],
                        'actor_status': result.status, 'applied': applied,
                        'aggregate_score_before': current,
                        'aggregate_score_after': score_of(observed_report) if scored else None,
                        'intervention_application': trial.get('intervention_application'),
                        'task_success_confirmed': False, 'prior_attempts': method_attempts,
                        'checkpoint_will_be_restored': True,
                    }
                    revision_events = deepcopy(c.post_score_history)
                    atomic_json(run_stage / 'skill_execution_feedback.json', revision_feedback)
                    checkpoint.restore(baseline)
                    if not checkpoint.matches(baseline):
                        raise RuntimeError('Skill revision baseline restoration is unverified')
                    history = session.get('runtime_state', {}).get('active_history', history)
                    c.last_iters = result.iters
                if cycle['successful_evaluations'] <= 1:
                    raise TrialDeferred('No admitted, unapplied intervention with a valid target baseline')
                if trial is not None:
                    native_trials[candidate['id']] = trial
                applied = bool(trial and trial.get('validation_performed') is True)
                observed = score_of(observed_report)
                if applied and observed > current:
                    best_report = deepcopy(observed_report)
                    # Native single-branch execution seals and deactivates its
                    # experimental component before grading. Keep the component
                    # only after its actual intervention improved this checkpoint;
                    # this is not Verifier confirmation or global promotion.
                    if prepared_component:
                        c.store.activate(prepared_component[-1])
                    c.pending = c.pending_direct_trial = None
                return TrialResult(observed, applied)

            def execute(candidate, baseline):
                if progress is None:
                    return execute_native(candidate, baseline)
                stage = folder / ('trial_' + str(queue.index(candidate) + 1))
                stage.mkdir(exist_ok=True)
                session['candidate_problem_context'] = group_context(candidate, stage)
                try:
                    return execute_native(candidate, baseline)
                finally:
                    # Only Actor tool observations are shared. Evaluation files,
                    # hidden item scores, source answers and host certificates
                    # never enter this cache or the next Actor's prompt.
                    observations = []
                    for path in sorted(stage.rglob('iter_*/trace.txt')):
                        observations.append({'kind': 'program_observation',
                                             'path': str(path.relative_to(stage)),
                                             'stdout': path.read_text(errors='replace')})
                    for path in sorted(stage.rglob('iter_*/look.json')):
                        try:
                            report = json.loads(path.read_text())
                        except (OSError, ValueError):
                            continue
                        observations.append({'kind': 'fallible_visual_report',
                                             'path': str(path.relative_to(stage)), 'report': report})
                    public_trial_observations[candidate['id']] = observations
                    session.pop('candidate_problem_context', None)

            def completed(row):
                nonlocal current, best_report, history
                current = row['score_after_decision']
                # The scheduler restores task state before this callback. The
                # next Actor must also start from that restored context.
                history = session.get('runtime_state', {}).get('active_history', history)
                native = native_trials.get(row['candidate_id'])
                selected_candidate = next((item for item in queue
                                           if item.get('id') == row['candidate_id']), None)
                if selected_candidate is not None:
                    priority = selected_candidate.get('trial_priority') or {}
                    row.setdefault('target_field', selected_candidate.get('target_field'))
                    row.setdefault('intervention', priority.get('intervention')
                                   or (selected_candidate.get('validation_plan') or {}).get('action'))
                if native is not None:
                    native.update({key: value for key, value in row.items()
                                   if key not in {'trial_id', 'status', 'execution_started'}})
                    native['batch_trial_id'] = row['trial_id']
                else:
                    c.candidate_validation_history.append(deepcopy(row))
                if learning.get('record_trials') is True:
                    if selected_candidate is None:
                        raise RuntimeError('Scored trial does not match its attribution candidate')
                    run_id = learning.get('run_id') or Path(sink.root).name
                    checkpoint_id = (str(learning.get('checkpoint_namespace') or run_id)
                                     + ':' + folder.name + ':' + row['trial_id'])
                    sample = make_trial_sample(
                        task_id=learning['task_id'], run_id=run_id,
                        candidate=selected_candidate,
                        trial={**row, 'candidate_count': 1},
                        checkpoint_id=checkpoint_id,
                        evaluator_id=learning['evaluator_id'],
                        evaluator_kind=learning['evaluator_kind'],
                        execution_mode=learning.get('execution_mode', 'actor'),
                        improvement_epsilon=learning.get('improvement_epsilon', 0.0))
                    dataset_path = root / 'counterfactual_outcomes.jsonl'
                    added = append_jsonl(dataset_path, [sample])
                    atomic_json(folder / (row['trial_id'] + '_outcome_sample.json'), sample)
                    update = {'updated': False, 'reason': 'online_update_not_approved'}
                    if learning.get('online_update_approved') is True:
                        update = update_river_model(learning_model, sample)
                        if update.get('updated'):
                            save_model = learning.get('save_model')
                            if callable(save_model):
                                save_model(learning_model)
                    atomic_json(folder / (row['trial_id'] + '_river_update.json'),
                                {**update, 'sample_added_to_dataset': bool(added),
                                 'attribution_truth_updated': False})
                refresh_item_progress()
                c.store.event({'kind': 'candidate_batch_trial_completed', 'trial': row})
                atomic_json(folder / 'progress.json', {
                    'retained_score': current,
                    'trials': c.candidate_validation_history})
                c.save()
                if progress is not None:
                    atomic_json(root / 'problem_progress.json', progress.snapshot())

            batch = evaluate_ranked_candidates(
                queue, current, checkpoint, execute,
                target_score=c.config.post_score_threshold, on_trial=completed,
                pass_checkpoint=True, problem_progress=progress,
                completion_observer=session.get('candidate_group_completion_observer') if grouped else None,
                trial_observations=lambda candidate: public_trial_observations.get(candidate['id'], []))
            batches.append(batch)
            current = batch['final_score']
            atomic_json(folder / 'result.json', batch)
            atomic_json(root / 'progress.json', {'batches': batches, 'final_score': current})
            batch_limit = session.get('candidate_batch_max_batches')
            if type(batch_limit) is int and batch_limit > 0 and len(batches) >= batch_limit:
                stopped = 'candidate_batch_limit_reached'
                break
            if not any(row['validation_performed'] for row in batch['trials']):
                stopped = 'no_candidate_could_be_applied_and_scored'
                break
    except AgentBudgetStop:
        stopped = budget.reason or 'original_run_budget_exhausted'
    finally:
        c.pending_direct_trial = None
        c.pending_actor_trial = None
        c.save()

    summary = {
        'enabled': True, 'threshold': c.config.post_score_threshold,
        'initial_score': initial, 'final_score': current,
        'successful_evaluations': evaluated + 1,
        'repair_rounds': sum(row['repair_rounds'] for row in cycles),
        'direct_score_branches': sum(row['direct_score_branches'] for row in cycles),
        'aggregate_feedback_entered_attribution': bool(batches),
        'item_level_feedback_entered_agent': completion_flags_delivered,
        'item_level_completion_flags_entered_agent': completion_flags_delivered,
        'item_score_values_or_descriptions_entered_agent': False, 'same_live_vm': True,
        'shared_original_budget': True, 'ranked_candidate_batches': batches,
        'candidate_batches_exhausted': bool(stopped), 'stopped_reason': stopped,
        'environment_rollback_supported': True,
        'rollback_scope': getattr(checkpoint, 'scope', 'caller_defined_task_state'),
        'completed_diagnoses_in_run': c.budget.completed_diagnoses,
    }
    atomic_json(root / 'summary.json', summary)
    return result, history, c.finish(result), best_report, summary
