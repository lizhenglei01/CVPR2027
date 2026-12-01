"""Narrow evidence of applying an isolated intervention, never a task verdict."""
import json
import re


ARTIFACT_PERSISTENCE_POLICY = (
    ' Before submitting this trial, persist the change through the application, '
    'service, or configuration mechanism that owns the scored target. For a '
    'file-backed target, save and close the editor before writing through a different '
    'tool. If the disk artifact changed outside the editor, discard the stale copy; '
    'if both copies have independent changes, stop and report a conflict. Reopen the '
    'same file and read the selected target back. For environment state, reread the '
    'same live target through its owning interface. Verify that the intended '
    'change and the non-target invariants survived. A self-reported update, an '
    'intermediate render, or a separate draft is not persistence evidence. Do not '
    'submit until the relevant target readback confirms persistence; report a concrete '
    'persistence failure instead of claiming completion. '
)


ISOLATED_SUBMISSION_POLICY = (
    'The host owns evaluation, retention and rollback. Leave the changed scored '
    'artifact persisted when submitting this trial. Do not restore the checkpoint '
    'before the host has scored it, including after a local readback or evidence '
    'comparison. The Actor must not call the evaluator. An unavailable score is '
    'not a failed result or a reason to undo the edit. Host trial lifecycle '
    'instructions take precedence over a candidate plan or component asking the '
    'Actor to restore after comparison. Only the host decides whether to keep or '
    'restore after scoring. '
)


ISOLATED_EXECUTION_POLICY = (
    'This is an explicitly authorized ISOLATED EXECUTION TRIAL. The current task '
    'environment is already the experimental copy; its current scored target is the '
    'deliverable or explicitly scored task-environment property. Adopt the selected alternative only as this trial\'s '
    'working assumption and implement its consequential change on that object. '
    'Do not substitute a separate draft, session, calculation, or report for '
    'changing the scored object. Keep independent non-target choices unchanged. '
    'Missing confirmation of the disputed premise is what the experiment tests; '
    'do not add user confirmation, proof of success, or prior completion of this '
    'experiment as prerequisites. A source fact that the selected candidate '
    'explicitly requires to choose the new value is different: obtain that fact '
    'before editing, and never substitute an empty, deleted, or guessed value. '
    'Unknowns remain unknown in reusable knowledge. '
    'Concrete contrary source evidence and genuine action permissions still apply; '
    'report such a block explicitly rather than fabricating facts. Observation and '
    'inspection may support an actionable repair; a candidate that only observes, '
    'rereads, asks questions, records uncertainty, or insists on preserving the '
    'challenged outcome does not implement this trial and must not be generated '
    'as its repair component. Separate enduring knowledge boundaries from the authorized '
    'conditional experiment. This trial neither establishes a general fact nor '
    'instructs a Verifier to accept. '
    + ARTIFACT_PERSISTENCE_POLICY + ISOLATED_SUBMISSION_POLICY
)

SKILL_TRIAL_DRAFTING_POLICY = (
    '\nBEFORE DRAFTING THE SKILL: use the supplied execution intent to organize '
    'the procedure, not merely as a warning appended to an observation-only skill. '
    'Preconditions describe the observed starting state, genuine permissions, '
    'and concrete source constraints. The selected disputed premise is a declared '
    'trial assumption; proving that premise or a beneficial outcome is not a '
    'precondition. In Procedure, name the existing scored target and include a '
    'consequential operation implementing required_change on that target. '
    'Follow the selected candidate\'s required_validation_action exactly. '
    'Preparation may read necessary state, but must lead to that operation unless '
    'a concrete source contradiction, a missing required input value, or missing '
    'genuine permission blocks it. Never replace the selected action with a '
    'different edit merely to make a trial executable. '
    'Keep outcome comparisons and unresolved result measurements in Validation '
    'AFTER the change. Do not make them a reason to preserve the challenged '
    'decision, ask for confirmation of the trial premise, or create only a '
    'separate comparison. Unknown facts remain unknown; the conditional experiment '
    'does not turn them into permanent knowledge. Before returning the Skill, '
    'check that its actual steps follow preparation -> intervention -> outcome '
    'inspection, not a circular requirement to prove the result before acting. '
    'Use the existing Skill output schema; no additional planning call is needed.\n'
    + ISOLATED_SUBMISSION_POLICY
)


REVERSIBLE_INSPECTION_POLICY = (
    'This is a host-authorized REVERSIBLE INSPECTION TRIAL, not a known correction. '
    'Map the supplied current and historical observations to the actual source and '
    'existing scored target before choosing an alternative. Recover available '
    'locations, intermediate observations and reproducible methods; historical '
    'predictions are leads, not truth. Never invent missing source values. '
    'If a historical intermediate is unavailable but the original source is '
    'available, try to reconstruct a bounded alternative from that source with '
    'a repeatable method. The missing intermediate alone is not a refutation or '
    'a reason to stop; a reconstructed alternative need not reproduce its exact '
    'bytes or be called the historical candidate. Record the source observations, '
    'selection method, candidate boundary, and concrete contrary evidence. '
    'Before rejecting an alternative, separate the observed property from the '
    'conclusion it is being used to justify. Record the governing requirement, '
    'the direct source observation, and the supported relation between them. '
    'A diagnostic proxy or preferred appearance is not a mandatory condition '
    'unless the requirement or available source justifies that condition. '
    'Check the evidence both for and against a prior refusal; a previous Actor '
    'or Verifier conclusion is not independent confirmation. If the observation '
    'only leaves eligibility uncertain, keep that uncertainty explicit rather '
    'than treating it as a demonstrated exclusion. This does not create evidence '
    'for an alternative: a bounded edit still needs a concrete source basis. '
    'The host has authorized testing a source-defined alternative, not adopting '
    'it as correct. When a supplied observation defines an alternative value, '
    'location, extent, or repeatable selection method, that can ground the '
    'experiment even while its task eligibility is disputed. Report contrary '
    'interpretations, but do not veto this authorized experiment merely because '
    'you prefer the current answer or predict the alternative will fail. '
    'If inspection identifies a specific source-supported plausible alternative, '
    'apply one bounded edit to the actual scored deliverable, save it and read it '
    'back. Uncertainty about correctness or benefit does not prohibit submitting '
    'that edit for scoring. Do not require confirmation of the disputed premise '
    'or proof of improvement first, and do not confine the trial to an unscored '
    'scratch copy. The host owns scoring and retention: it keeps an improvement '
    'and otherwise restores the checkpoint. Submitting an experimental artifact '
    'does not establish an enduring fact or authorize retaining it permanently. '
    'Do not fabricate unavailable values, violate permissions, or overwrite '
    'conflicting independent edits. If the alternative cannot be constructed '
    'from available sources or cannot be written, identify the exact missing '
    'input or mechanical failure and record execution_blocked. An unchanged '
    'target is not a completed edit trial; a refusal or inspection alone does '
    'not discharge this execution request. '
    'Keep non-target decisions unchanged except directly required dependencies. '
    'Write these branches into Preconditions, Procedure AND Validation without '
    'reintroducing a certainty requirement in a later section. Keep case-specific '
    'observations in the separate evidence handoff, not as reusable skill constants. '
    + ARTIFACT_PERSISTENCE_POLICY
)

# Each claim needs a literal procedure quote, not just the ordinary gate's
# blanket acceptance. Semantic interpretation remains the independent gate's job.
REVERSIBLE_CONTRACT_CHECKS = (
    'maps_observations_to_target', 'requires_source_supported_alternative',
    'permits_uncertain_scored_edit', 'writes_scored_artifact',
    'host_owns_keep_or_rollback', 'distinguishes_noop_from_trial',
)
REVERSIBLE_CONTRACT_SCHEMA = (
    'Inspect every section for conflicts, including preservation/confirmation '
    'requirements that would block the conditional experiment. Return '
    'reversible_execution_contract:object with invalid_prerequisites:list[string] '
    '(list any certainty-before-trial, scratch-only or other conflicting rules), '
    'and each of these keys: ' + ', '.join(REVERSIBLE_CONTRACT_CHECKS) + '. '
    'Each key is an object {satisfied:boolean, quote:string}; quote must be an '
    'exact nonempty substring of the candidate or supplied execution guidance '
    'supporting that check. All checks must hold and invalid_prerequisites must '
    'be empty. A documented no-alternative branch is legitimate, but must not '
    'forbid trying an identifiable source-supported uncertain alternative. '
)


def validate_reversible_execution_contract(contract, files, guidance=None):
    if not isinstance(contract, dict) or contract.get('invalid_prerequisites') != []:
        raise ValueError('Reversible inspection has conflicting or missing execution prerequisites')
    texts = list(files.values()) + ([guidance] if guidance is not None else [])
    for key in REVERSIBLE_CONTRACT_CHECKS:
        check = contract.get(key)
        if (not isinstance(check, dict) or check.get('satisfied') is not True
                or not isinstance(check.get('quote'), str) or not check['quote'].strip()
                or not any(check['quote'] in text for text in texts)):
            raise ValueError('Reversible inspection lacks a grounded procedure check: ' + key)
    return contract


def skill_trial_execution_intent(diagnosis):
    """Forward the already selected change before native analysis and drafting."""
    if diagnosis and diagnosis.get('reversible_inspection_trial'):
        selected = diagnosis.get('selected_hypothesis') or {}
        return {
            'scope': 'authorized_reversible_inspection_only',
            'selected_hypothesis_id': selected.get('id'),
            'target': 'the existing deliverable that the host will score',
            'execution_order': ['map_historical_and_current_evidence_to_target',
                                'locate_source_supported_alternative',
                                'apply_bounded_edit_to_scored_artifact_if_available',
                                'save_and_read_back', 'host_score_then_keep_or_rollback'],
            'unknown_facts': selected.get('unresolved_facts', []),
            'proof_of_benefit_required_before_change': False,
            'no_supported_alternative': 'report missing evidence; inspection only, no edit trial',
            'retention_owner': 'host',
        }
    if not diagnosis or not diagnosis.get('isolated_execution_trial'):
        return None
    selected = diagnosis.get('selected_hypothesis') or {}
    return {
        'scope': 'authorized_isolated_trial_only',
        'selected_hypothesis_id': selected.get('id'),
        'working_assumption': selected.get('statement') or diagnosis.get('attribution_result', ''),
        'required_change': selected.get('expected_decision_change') or diagnosis.get('prediction', ''),
        'required_validation_action': (selected.get('validation_plan') or {}).get('action', ''),
        'target': 'the existing deliverable that will be scored, not a separate copy or session',
        'execution_order': ['prepare_from_observed_state', 'apply_selected_change',
                            'inspect_changed_target_and_outcome'],
        'unknown_facts': selected.get('unresolved_facts', []),
        'proof_of_benefit_required_before_change': False,
        'preserve_concrete_source_constraints_and_genuine_permissions': True,
    }

EFFECT_PROBE_SCHEMA = (
    'effect_probe:object with lang:python|bash, code:string, purpose:string, '
    'change_path:list[string|integer] selecting the decision property in state, '
    'and exactly one expected outcome: alternative_value:JSON for a value fixed '
    'before execution, OR expected_change:"different_from_checkpoint" when the '
    'candidate procedure itself derives the value from observations unavailable '
    'before execution. For derived outputs, the probe must read the full selected '
    'output (it may be a vector such as several related answer cells) and the host '
    'checks that it changed from the checkpoint; do not invent an expected value. '
    'source_basis:list[string] of exact quotes grounding the existing target and '
    'inspection method. The code must only READ the current scored target, which '
    'may be a task deliverable or an explicitly scored task-environment property, '
    'using an observed access method and bounded I/O, and print exactly one JSON '
    'object {"target":string,"state":JSON,"invariant_fingerprint":string} when '
    'the selected target is mutable environment state; the fingerprint must be '
    'stable and cover relevant non-target state. '
    'target is its stable identity (such as the original file path or task-session '
    'ID, not an item ID expected to change). state contains only decision-relevant '
    'observations. The host, not the inspection code, checks change_path against '
    'alternative_value. Select the challenged decision property only; do not add '
    'incidental display text, formatting, or independent task-completion conditions '
    'to an intervention test that does not change those properties. This is not '
    'task correctness or a score. Do not use a cooked all-checks-passed flag. '
    'The selected property must not be mere file changes, '
    'self-reported completion, a receipt written by the Actor, a copy, or another '
    'session. The identical code runs before and after execution. Do not mutate '
    'anything, create a test target, read private evaluators, guess a target answer, '
    'or output credentials. For mutable environment state, state must also include '
    'invariant_fingerprint: a stable digest of relevant non-target state, so the '
    'host can verify that only the selected property changed. '
)


def validate_effect_probe(probe):
    fixed_value = isinstance(probe, dict) and 'alternative_value' in probe
    derived_value = (isinstance(probe, dict)
                     and probe.get('expected_change') == 'different_from_checkpoint')
    if (not isinstance(probe, dict) or probe.get('lang') not in {'python', 'bash'}
            or not isinstance(probe.get('code'), str) or not probe['code'].strip()
            or len(probe['code']) > 16000
            or not isinstance(probe.get('purpose'), str) or not probe['purpose'].strip()
            or not isinstance(probe.get('change_path'), list) or not probe['change_path']
            or not all((isinstance(p, str) and p) or (type(p) is int and p >= 0)
                       for p in probe['change_path'])
            or fixed_value == derived_value
            or not isinstance(probe.get('source_basis'), list) or not probe['source_basis']
            or not all(isinstance(q, str) and len(q.strip()) >= 8
                       for q in probe['source_basis'])):
        raise ValueError('Isolated trial requires a grounded executable effect_probe')
    return probe


def validate_direct_edit_plan(plan):
    """Admit one observable value change without creating a reusable component."""
    if (not isinstance(plan, dict)
            or not isinstance(plan.get('target'), str) or not plan['target'].strip()
            or not isinstance(plan.get('edit_instruction'), str)
            or not plan['edit_instruction'].strip()
            or len(plan['edit_instruction']) > 16000
            or 'current_value' not in plan or 'alternative_value' not in plan
            or plan['current_value'] == plan['alternative_value']
            or not isinstance(plan.get('source_basis'), list)
            or not plan['source_basis']
            or not all(isinstance(q, str) and len(q.strip()) >= 8
                       for q in plan['source_basis'])):
        raise ValueError('Direct edit requires one concrete target and distinct values')
    probe = validate_effect_probe(plan.get('effect_probe'))
    if probe['alternative_value'] != plan['alternative_value']:
        raise ValueError('Direct edit and effect probe disagree on the alternative value')
    return plan


def validate_actor_action_plan(plan):
    """Admit one bounded, conditional state change without creating a component."""
    if (not isinstance(plan, dict)
            or not isinstance(plan.get('target'), str) or not plan['target'].strip()
            or not isinstance(plan.get('action'), str) or not plan['action'].strip()
            or len(plan['action']) > 16000
            or not isinstance(plan.get('preconditions'), list) or not plan['preconditions']
            or not all(isinstance(item, str) and item.strip() for item in plan['preconditions'])
            or not isinstance(plan.get('source_basis'), list) or not plan['source_basis']
            or not all(isinstance(q, str) and len(q.strip()) >= 8 for q in plan['source_basis'])):
        raise ValueError('Actor action requires a concrete target, action, preconditions and sources')
    # The plan and its read-only probe share the same cited evidence. Models
    # sometimes place the quotes only at plan level despite the nested schema.
    probe_data = plan.get('effect_probe')
    if isinstance(probe_data, dict) and not probe_data.get('source_basis'):
        plan = {**plan, 'effect_probe': {
            **probe_data, 'source_basis': list(plan['source_basis'])}}
    probe = validate_effect_probe(plan.get('effect_probe'))
    if probe.get('expected_change') != 'different_from_checkpoint':
        raise ValueError('Actor action requires a probe for a derived state change')
    return plan


def direct_edit_execution_instruction(plan, selected):
    """Execute the selected trial without turning interpretation into a prerequisite."""
    return (
        'This is an isolated single-value trial on the existing scored artifact. '
        'Selected hypothesis: ' + str(selected.get('statement', '')) + '\n'
        'Target: ' + plan['target'] + '\n'
        'Locate the selected value using these already observed source anchors: '
        + json.dumps(plan['source_basis'], ensure_ascii=False) + '\n'
        'Run the supplied read-only effect_probe before the edit. Change ONLY '
        + json.dumps(plan['current_value'], ensure_ascii=False) + ' to '
        + json.dumps(plan['alternative_value'], ensure_ascii=False)
        + ' at that uniquely identified field in the target. Do not inspect other '
        'supporting documents to prove the alternative before this experiment; '
        'the subsequent score comparison tests it. Run the SAME effect_probe after '
        'the edit and preserve all non-target logical content. If the field cannot '
        'be identified uniquely, the target value differs, or the probe cannot '
        'verify the invariant, report the concrete block instead of guessing. '
        + ARTIFACT_PERSISTENCE_POLICY
    )


def sync_candidate_artifact(session_state, *, stage=None, candidate=None, vm=None):
    """Run an optional host-owned persistence/readback check before scoring.

    The callback is supplied by a task harness because only that harness knows
    how to close the native editor and reopen the task's artifact. Keeping it
    optional preserves existing callers while making a configured failure block
    grading instead of silently grading a stale in-memory version.
    """
    session_state = session_state or {}
    callback = session_state.get('candidate_artifact_sync')
    archives = []
    from mam.artifact_archive import archive_candidate_artifacts, artifact_paths
    if artifact_paths(session_state):
        if vm is None:
            vm = getattr(getattr(callback, '__self__', None), 'vm', None)
        archives.append(archive_candidate_artifacts(
            vm, session_state, stage=stage, phase='before_persistence_sync', candidate=candidate))
    if callback is None:
        return {'configured': False, 'ok': True,
                'status': 'actor_readback_required', **({'artifact_archives': archives} if archives else {})}
    try:
        value = callback(stage=stage, candidate=candidate)
    except Exception as error:
        value = {'configured': True, 'ok': False,
                 'status': 'sync_error', 'error_type': type(error).__name__,
                 'error': str(error)}
    if archives:
        archives.append(archive_candidate_artifacts(
            vm, session_state, stage=stage, phase='after_persistence_sync', candidate=candidate))
    if isinstance(value, bool):
        return {'configured': True, 'ok': value,
                'status': 'verified' if value else 'sync_failed',
                **({'artifact_archives': archives} if archives else {})}
    if not isinstance(value, dict):
        return {'configured': True, 'ok': False,
                'status': 'sync_failed',
                'error': 'Persistence callback must return a dict or bool',
                **({'artifact_archives': archives} if archives else {})}
    result = dict(value)
    result['configured'] = True
    result['ok'] = result.get('ok') is True
    result.setdefault('status', 'verified' if result['ok'] else 'sync_failed')
    if archives:
        result['artifact_archives'] = archives
    return result


def observe_effect(vm, probe):
    """Run the same bounded read before/after; malformed evidence is not success."""
    validate_effect_probe(probe)
    try:
        trace = vm.run_script(probe['lang'], probe['code'], timeout=30)
    except Exception as error:
        return {'ok': False, 'error_type': type(error).__name__, 'error': str(error)}
    record = {'stdout': trace.stdout, 'exit_code': trace.exit_code,
              'expected_change': probe.get('expected_change'),
              'infra_fail': bool(getattr(trace, 'infra_fail', False))}
    try:
        # VM.run_script appends its transport status marker to stdout. Remove
        # only that exact terminal envelope; arbitrary extra output stays invalid.
        payload = re.sub(r'\n?\[exit ' + re.escape(str(trace.exit_code)) + r'\]\s*$',
                         '', trace.stdout).strip()
        value = json.loads(payload)
        if (trace.exit_code != 0 or record['infra_fail'] or not isinstance(value, dict)
                or not isinstance(value.get('target'), str) or not value['target'].strip()
                or 'state' not in value):
            raise ValueError('Missing successful target/state observation')
        selected = value['state']
        for part in probe['change_path']:
            if (isinstance(part, str) and isinstance(selected, dict)
                    or type(part) is int and isinstance(selected, list)):
                selected = selected[part]
            else:
                raise ValueError('The selected decision property is unavailable')
        applied = (None if probe.get('expected_change') == 'different_from_checkpoint'
                   else json.dumps(selected, sort_keys=True, allow_nan=False)
                   == json.dumps(probe['alternative_value'], sort_keys=True, allow_nan=False))
        record.update(ok=True, observation={'target': value['target'], 'state': value['state'],
                                           'selected_value': selected, 'applied': applied,
                                           'invariant_fingerprint': value.get('invariant_fingerprint')})
    except (ValueError, TypeError, KeyError, IndexError) as error:
        record.update(ok=False, error=str(error))
    return record


def compare_effect(before, after, *, direct_edit_plan=None, require_invariant=False):
    if not before.get('ok') or not after.get('ok'):
        return {'status': 'application_unknown', 'applied': False,
                'reason': 'The before/after read did not establish the intervention'}
    old, new = before['observation'], after['observation']
    if old['target'] != new['target']:
        return {'status': 'not_applied', 'applied': False,
                'reason': 'The observed target changed; a separate object is not this trial'}
    derived_output = before.get('expected_change') == 'different_from_checkpoint'
    if old['applied'] is True:
        return {'status': 'application_unknown', 'applied': False,
                'reason': 'The claimed intervention was already present before this trial'}
    if (derived_output and old['selected_value'] == new['selected_value']
            or not derived_output and not new['applied']
            or old['state'] == new['state']):
        return {'status': 'not_applied', 'applied': False,
                'reason': 'The selected effect was not established on the original target'}
    if direct_edit_plan is not None:
        expected = direct_edit_plan['current_value']
        if old['selected_value'] != expected:
            return {'status': 'application_unknown', 'applied': False,
                    'reason': 'The original target value did not match the admitted edit plan'}
        before_fingerprint = old.get('invariant_fingerprint')
        after_fingerprint = new.get('invariant_fingerprint')
        if (not isinstance(before_fingerprint, str) or not before_fingerprint
                or before_fingerprint != after_fingerprint):
            return {'status': 'application_unknown', 'applied': False,
                    'reason': 'Non-target content was not proven unchanged'}
    if require_invariant:
        before_fingerprint = old.get('invariant_fingerprint')
        after_fingerprint = new.get('invariant_fingerprint')
        if (not isinstance(before_fingerprint, str) or not before_fingerprint
                or before_fingerprint != after_fingerprint):
            return {'status': 'application_unknown', 'applied': False,
                    'reason': 'Non-target state was not proven unchanged'}
    return {'status': 'applied', 'applied': True,
            'reason': 'The same target changed to the selected intervention condition'}
