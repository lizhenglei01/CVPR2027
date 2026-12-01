"""Evidence-based opposite-premise audit and independent trial selection."""

from copy import deepcopy
import re


def source_only_attribution_input(data):
    """Keep observed tools/actions but withhold agent verdict prose from causal evidence.

    A Verifier's file-read output can be independently inspected; its findings,
    requirement statuses, and visual-reader descriptions are model judgments.
    Attribution must derive conclusions from the former, not quote the latter.
    """
    packet = {key: data[key] for key in
              ('instruction', 'trigger', 'remaining', 'external_aggregate_feedback',
               'isolated_execution_trial', 'candidate_clarification',
               'candidate_output_constraints','hypothesis_generation_policy') if key in data}
    events = []
    for event in data.get('events', []):
        if not isinstance(event, dict):
            continue
        kind = event.get('kind')
        if kind == 'verification':
            kept = {key: event[key] for key in
                    ('kind', 'iters', 'investigation_observations')
                    if key in event}
        elif kind == 'look':
            kept = {key: event[key] for key in
                    ('kind', 'iters', 'path', 'question', 'image_paths',
                     'source_observation')
                    if key in event}
        elif kind == 'program':
            kept = {key: event[key] for key in
                    ('kind', 'iters', 'code', 'stdout', 'exit_code', 'infra_fail',
                     'artifact_changes', 'observed_file_change') if key in event}
        elif kind == 'ask':
            kept = {key: event[key] for key in
                    ('kind', 'iters', 'question', 'observation', 'stdout', 'status')
                    if key in event}
        elif kind == 'inspection_attribution':
            kept={key:deepcopy(event[key]) for key in
                  ('kind','iters','inspection_run_id','inspection_leads','inspection_source_observations')
                  if key in event}
        else:
            kept = {key: event[key] for key in ('kind', 'iters', 'status')
                    if key in event}
        events.append(kept)
    packet['events'] = events
    if any(event.get('kind')=='inspection_attribution' for event in events):
        packet.setdefault('hypothesis_generation_policy','EXPLORE_BEFORE_EXECUTION')
    history = data.get('candidate_validation_history', [])
    if isinstance(history, list):
        # Execution history schedules work; it does not establish a source fact
        # or turn the previously tested premise into a task requirement.
        packet['candidate_validation_history'] = [
            {key: row[key] for key in
             ('trial_id', 'candidate_id', 'statement', 'validation_performed',
              'execution_started', 'status', 'score_effect_status',
              'target_field', 'intervention') if key in row}
            for row in history if isinstance(row, dict)
            and row.get('validation_performed') is True]
    packet['evidence_boundary'] = (
        'Task instruction and actual tool outputs can establish source facts. '
        'Actor code records actions, not authority. Verifier findings, verdicts, '
        'requirement judgments, prior '
        'diagnoses, and unclassified visual-reader interpretations are withheld from this '
        'source-only attribution input. Quote source facts only from the task '
        'instruction, program stdout, or Verifier tool observations; then reason '
        'independently about what those facts do and do not establish. '
        'An explicitly retained source_observation is a source-reading tool report, '
        'not a verified fact or a task judgment. Treat it as a fallible reported '
        'observation, keep that provenance visible, and cross-check it against '
        'available source images or other independent evidence. It must not '
        'supply a reviewer verdict or independently establish a refutation. '
        'Candidate validation history is scheduling metadata only: an executed '
        'test is not proof of its premise. Do not use it as source evidence or '
        'repeat the same intervention under a new hypothesis id. A completed '
        'no-gain trial does not close its issue; a materially different, feasible '
        'intervention on that same unresolved issue may be proposed. '
        'inspection_leads are fallible inspection judgments, not new source '
        'requirements or confirmed failures. Only inspection_source_observations '
        'provide literally bound source quotations; their source_kind identifies '
        'agent claims versus task rules, artifacts and tool observations. An '
        'unresolved inspection does not establish a Memory or Skill defect.')
    return packet


def _primary_observed_text(data):
    """Literal tool-output corpus eligible for an observed_source quote."""
    values = []
    for event in data.get('events', []):
        if not isinstance(event, dict):
            continue
        if event.get('kind') == 'verification':
            observations = event.get('investigation_observations', [])
            if isinstance(observations, list):
                values.extend(value for value in observations if isinstance(value, str))
        elif event.get('kind')=='inspection_attribution':
            values.extend(r['quote'] for r in event.get('inspection_source_observations',[])
                          if isinstance(r,dict) and isinstance(r.get('quote'),str)
                          and r.get('source_kind') in {'task_instruction','initial_asset','final_artifact','tool_observation'})
        elif isinstance(event.get('stdout'), str):
            values.append(event['stdout'])
    return '\n'.join(values)


def _source_contains_quote(source, quote):
    """Match the same words across harmless formatting whitespace changes."""
    if not isinstance(source, str) or not isinstance(quote, str) or not quote.strip():
        return False
    if quote in source:
        return True
    # Tool output often pretty-prints a JSON object whose candidate quote was
    # serialized on one line. Only whitespace may differ; punctuation, values,
    # and word order must remain identical.
    pieces = re.split(r'\s+', quote.strip())
    return bool(re.search(r'\s+'.join(re.escape(piece) for piece in pieces), source))


def _task_requirement_quote_anchored(quote, instruction, observed, evidence_link=None):
    """Accept direct instructions or criteria in a source the task designates."""
    if _source_contains_quote(instruction, quote):
        return True
    if not isinstance(evidence_link, dict):
        return False
    if evidence_link.get('criterion_source_kind') != 'task_referenced_source':
        return False
    designation = evidence_link.get('source_designation_quote')
    criterion = evidence_link.get('criterion_quote')
    if (not isinstance(designation, str) or not designation.strip()
            or not _source_contains_quote(instruction, designation)
            or not isinstance(criterion, str) or not criterion.strip()
            or not _source_contains_quote(observed, criterion)
            or not _source_contains_quote(observed, quote)):
        return False
    # The quoted criterion must be the same source span, not merely another
    # requirement found somewhere in the same attachment or tool output.
    normalize = lambda value: re.sub(r'\s+', ' ', value.strip())
    return normalize(quote) == normalize(criterion)


_LAYOUT_OBJECT_PATTERNS = {
    'text_box': re.compile(r'\btext[ -]?box(?:es)?\b'),
    'title': re.compile(r'\btitles?\b'),
    'subtitle': re.compile(r'\bsubtitles?\b'),
    'caption': re.compile(r'\bcaptions?\b'),
    'image': re.compile(r'\bimages?\b'),
    'chart': re.compile(r'\bcharts?\b'),
    'icon': re.compile(r'\b(?:sensor )?icons?\b'),
    'marker': re.compile(r'\bmarkers?\b'),
    'bullet': re.compile(r'\bbullets?\b'),
}
_LAYOUT_PROPERTY_PATTERNS = {
    'position': re.compile(r'\b(?:position|positioned|placement|place|move|align|aligned|center)\w*\b'),
    'separation': re.compile(r'\b(?:space|spacing|gap|block|overlap|clearance|crowd)\w*\b'),
    'visibility': re.compile(r'\b(?:visible|visibility|readable|legible|clip|clipped)\w*\b'),
}


def _fallback_layout_relation_tier(candidate, verified_sources):
    """Use exact object/property overlap when legacy candidates lack relation tags.

    This is a conservative compatibility path for older archived candidates.
    It gives a direct-relation boost only when a cited source and the actual
    target both name the same layout object and property; adjacency alone is
    not enough.
    """
    target = str(candidate.get('target_field', '')).casefold().replace('_', ' ')
    if not target.strip():
        return None
    for source in verified_sources:
        source = str(source).casefold()
        objects = {name for name, pattern in _LAYOUT_OBJECT_PATTERNS.items()
                   if pattern.search(source)}
        properties = {name for name, pattern in _LAYOUT_PROPERTY_PATTERNS.items()
                      if pattern.search(source)}
        if not objects or not properties:
            continue
        target_objects = {name for name, pattern in _LAYOUT_OBJECT_PATTERNS.items()
                          if pattern.search(target)}
        target_properties = {name for name, pattern in _LAYOUT_PROPERTY_PATTERNS.items()
                             if pattern.search(target)}
        if objects & target_objects and properties & target_properties:
            return 0
        if objects & target_objects or properties & target_properties:
            return 1
    return None


def validate_refutations(attribution, data):
    """Check refutation provenance/consistency, not the task's verdict or answer.

    This is a structural evidence guard, not a semantic proof checker. An
    incomplete refutation becomes unresolved, never automatically supported.
    """
    reviews = attribution.get('decision_reviews', [])
    reviews = reviews if isinstance(reviews, list) else []
    candidates = attribution.get('candidate_hypotheses', [])
    candidates = candidates if isinstance(candidates, list) else []
    opposites = [r['opposite_hypothesis'] for r in reviews if isinstance(r, dict)
                 and isinstance(r.get('opposite_hypothesis'), dict)]
    hypotheses = [*opposites, *[c for c in candidates if isinstance(c, dict)]]
    if not any(h.get('hypothesis_status') == 'REFUTED' for h in hypotheses):
        return attribution
    result = deepcopy(attribution)

    sources = {'task_requirement': str(data.get('instruction', '')),
               'observed_source': _primary_observed_text(data)}

    def anchored_primary_quotes(entries):
        if not isinstance(entries, list) or not entries:
            return False
        for entry in entries:
            quote = entry.get('quote') if isinstance(entry, dict) else None
            kind = entry.get('source_kind') if isinstance(entry, dict) else None
            source = sources.get(kind) if isinstance(kind, str) else None
            if (not isinstance(quote, str) or len(quote.strip()) < 8
                    or not source or quote not in source):
                return False
        return True
    reviews = result.get('decision_reviews', [])
    reviews = reviews if isinstance(reviews, list) else []
    candidates = result.get('candidate_hypotheses', [])
    candidates = candidates if isinstance(candidates, list) else []
    opposites = [r['opposite_hypothesis'] for r in reviews if isinstance(r, dict)
                 and isinstance(r.get('opposite_hypothesis'), dict)]
    by_id = {h['id']: h for h in opposites if isinstance(h.get('id'), str) and h['id']}
    review_by_id = {r['opposite_hypothesis']['id']: r for r in reviews
                    if isinstance(r, dict) and isinstance(r.get('opposite_hypothesis'), dict)
                    and isinstance(r['opposite_hypothesis'].get('id'), str)
                    and r['opposite_hypothesis']['id']}
    changes = {}
    confirmed = set()
    audit = []
    for hypothesis in [*opposites, *[c for c in candidates if isinstance(c, dict)]]:
        if hypothesis.get('hypothesis_status') != 'REFUTED':
            continue
        identity = hypothesis.get('id')
        reviewed = by_id.get(identity, hypothesis) if isinstance(identity, str) else hypothesis
        check = reviewed.get('refutation_check')
        errors = []
        if not isinstance(check, dict):
            errors.append('missing_refutation_check')
        else:
            if check.get('coexistence_possible') is not False:
                errors.append('coexistence_not_excluded')
            if check.get('relies_on_disputed_premise') is not False:
                errors.append('independence_not_established')
            for field in ('coexistence_analysis', 'exclusion_reason'):
                if not isinstance(check.get(field), str) or not check[field].strip():
                    errors.append('missing_' + field)
            counterevidence = check.get('decisive_counterevidence')
            if not counterevidence:
                errors.append('missing_decisive_counterevidence')
            elif not anchored_primary_quotes(counterevidence):
                errors.append('counterevidence_not_anchored_in_primary_input')
            basis = check.get('exclusion_basis')
            if not isinstance(basis, dict):
                errors.append('missing_exclusion_basis')
            else:
                if basis.get('kind') not in {
                        'explicit_source_rule', 'observed_counterexample',
                        'necessary_consequence'}:
                    errors.append('no_positive_exclusion_basis')
                if basis.get('depends_on_silence') is not False:
                    errors.append('exclusion_depends_on_silence')
                if not anchored_primary_quotes(basis.get('source_quotes')):
                    errors.append('exclusion_basis_not_anchored_in_primary_input')
                if (not isinstance(basis.get('implication'), str)
                        or not basis['implication'].strip()):
                    errors.append('missing_exclusion_implication')
                applicability = check.get('rule_applicability')
                if (basis.get('kind') in {'explicit_source_rule', 'necessary_consequence'}
                        or applicability is not None):
                    if not isinstance(applicability, dict):
                        errors.append('missing_rule_applicability')
                    elif type(applicability.get('conditional')) is not bool:
                        errors.append('rule_conditionality_not_established')
                    else:
                        conditions = applicability.get('conditions')
                        if not isinstance(conditions, list):
                            errors.append('missing_rule_conditions')
                        elif applicability['conditional']:
                            rule_quotes = applicability.get('rule_quotes')
                            if not anchored_primary_quotes(rule_quotes):
                                errors.append('conditional_rule_not_anchored')
                            if not conditions:
                                errors.append('missing_applicability_conditions')
                            for condition in conditions:
                                if (not isinstance(condition, dict)
                                        or condition.get('status') != 'established'
                                        or condition.get('basis') not in {
                                            'explicit_statement', 'observed_state',
                                            'necessary_consequence'}
                                        or condition.get('can_be_false_with_same_observations') is not False):
                                    errors.append('condition_not_independently_established')
                                    continue
                                evidence = condition.get('evidence')
                                if not anchored_primary_quotes(evidence):
                                    errors.append('condition_evidence_not_anchored')
                                elif (isinstance(rule_quotes, list)
                                      and not any(entry not in rule_quotes for entry in evidence)):
                                    errors.append('rule_text_alone_does_not_establish_condition')
                                if not all(isinstance(condition.get(key), str)
                                           and condition[key].strip()
                                           for key in ('statement', 'reason')):
                                    errors.append('missing_condition_reasoning')
                        elif conditions:
                            errors.append('unconditional_rule_has_conditions')
            premise_test = check.get('premise_boundary_check')
            if not isinstance(premise_test, dict):
                errors.append('missing_premise_boundary_check')
            else:
                original = review_by_id.get(identity, {}).get('original_premise')
                alternative = premise_test.get('alternative_premise')
                if (not isinstance(original, str) or not original.strip()
                        or not isinstance(alternative, str) or not alternative.strip()
                        or original.strip().casefold() == alternative.strip().casefold()):
                    errors.append('alternative_premise_not_distinct')
                if premise_test.get('same_observations_retained') is not True:
                    errors.append('observations_changed_in_premise_test')
                if premise_test.get('result') != 'excluded':
                    errors.append('alternative_premise_not_excluded')
                if (not isinstance(premise_test.get('exclusion_reason'), str)
                        or not premise_test['exclusion_reason'].strip()):
                    errors.append('missing_premise_exclusion_reason')
                if not anchored_primary_quotes(premise_test.get('boundary_evidence')):
                    errors.append('premise_boundary_not_anchored_in_primary_input')
        if errors:
            hypothesis['hypothesis_status'] = 'UNRESOLVED'
            if not hypothesis.get('unresolved_facts'):
                hypothesis['unresolved_facts'] = [
                    'Whether the current source evidence excludes this alternative '
                    'without assuming the disputed premise.']
            if isinstance(identity, str) and identity:
                changes[identity] = hypothesis['unresolved_facts']
        elif isinstance(identity, str) and identity:
            confirmed.add(identity)
        audit.append({'hypothesis_id': identity, 'refutation_contract_satisfied': not errors,
                      'errors': list(dict.fromkeys(errors)),
                      'resulting_status': hypothesis['hypothesis_status']})
    for candidate in candidates:
        if (isinstance(candidate, dict) and isinstance(candidate.get('id'), str)
                and candidate['id'] in changes):
            candidate['hypothesis_status'] = 'UNRESOLVED'
            if not candidate.get('unresolved_facts'):
                candidate['unresolved_facts'] = list(changes[candidate['id']])
        elif (isinstance(candidate, dict) and isinstance(candidate.get('id'), str)
              and candidate['id'] in confirmed):
            candidate['hypothesis_status'] = 'REFUTED'
    result['refutation_validation'] = audit
    return result


def _intervention_target(candidate):
    """Read the declared target class, with a conservative legacy fallback."""
    priority = candidate.get('trial_priority') or {}
    declared = priority.get('intervention_target')
    allowed = {'operational_state', 'final_artifact', 'delivery_content',
               'supporting_state', 'observation_only'}
    if declared in allowed:
        return declared, 'declared'

    # Older archived candidates lack the target-class field. Infer only broad
    # surface classes from the named target; leave ambiguous targets unknown.
    target = str(candidate.get('target_field', '')).casefold()
    if re.search(r'\b(reply|email|message|letter|notification|report wording)\b', target):
        return 'delivery_content', 'legacy_target_label'
    if re.search(r'\b(effective|configuration|setting|permission|route|capability|'
                 r'system state|service state|account state|resource state)\b', target):
        return 'operational_state', 'legacy_target_label'
    if target.strip():
        return 'final_artifact', 'legacy_target_label'
    return 'observation_only', 'unknown'


def _priority_assessment(candidate, data):
    """Validate ranking provenance, without deciding the hypothesis's truth.

    Semantic assessments come from the existing attribution call. Unanchored or
    missing assessments receive no evidence-based priority boost.
    """
    assessment = candidate.get('trial_priority')
    fallback = {'tier': 3, 'category': 'unassessed',
                'reason': 'No complete primary-source priority assessment.',
                'verified_source_quotes': []}
    if not isinstance(assessment, dict) or not isinstance(data, dict):
        return fallback
    basis = assessment.get('evidence_basis')
    dependency = assessment.get('fact_dependency')
    if (basis not in ('observed_conflict', 'observed_tradeoff', 'interpretation_only',
                      'missing_fact_only', 'audit_only')
            or dependency not in ('none', 'test_outcome', 'existing_artifact',
                                  'external_state', 'unknown')
            or type(assessment.get('current_target')) is not bool
            or not isinstance(assessment.get('reason'), str)
            or not assessment['reason'].strip()):
        return fallback

    sources = {'task_requirement': str(data.get('instruction', '')),
               'observed_source': _primary_observed_text(data)}
    quotes = assessment.get('source_quotes')
    verified = []
    if isinstance(quotes, list):
        for entry in quotes:
            if not isinstance(entry, dict):
                continue
            kind, quote = entry.get('source_kind'), entry.get('quote')
            if (isinstance(kind, str) and isinstance(quote, str) and quote.strip()
                    and _source_contains_quote(sources.get(kind, ''), quote)):
                verified.append(entry)
    goal = assessment.get('goal_impact')
    goal_tier = 2
    goal_kind = 'unassessed'
    if isinstance(goal, dict):
        kind = goal.get('kind')
        quote = goal.get('requirement_quote')
        if (kind in ('required_result', 'explicit_presentation',
                     'incidental_presentation', 'unclear')
                and isinstance(quote, str) and quote.strip()
                and _task_requirement_quote_anchored(
                    quote, sources['task_requirement'], sources['observed_source'],
                    assessment.get('evidence_link'))):
            goal_kind = kind
            goal_tier = {'required_result': 0, 'explicit_presentation': 1,
                         'unclear': 2, 'incidental_presentation': 3}[kind]
    if not verified:
        # A faulty observation citation must not erase an independently
        # anchored task requirement. It still receives no evidence/action boost.
        return {**fallback, 'reason': 'Priority evidence not anchored in primary input.',
                'goal_tier': goal_tier, 'goal_kind': goal_kind}
    trial_mode = assessment.get('trial_mode')
    change_quote = assessment.get('change_quote')
    intervention = assessment.get('intervention')
    if (trial_mode == 'single_value_edit'
            and assessment['current_target']
            and isinstance(intervention, str) and intervention.strip()):
        # Ranking describes how focused and testable the hypothesis is. Whether
        # an isolated edit is currently authorized belongs to the later executor
        # gate; evidence/fact readiness is ranked separately below.
        action_tier = 0
    elif (trial_mode == 'multistep'
            and dependency in ('none', 'test_outcome')
            and basis not in ('missing_fact_only', 'audit_only')
            and assessment['current_target']
            and isinstance(intervention, str) and intervention.strip()):
        action_tier = 1
    elif trial_mode == 'inspect_existing':
        action_tier = 2
    elif trial_mode in ('single_value_edit', 'multistep'):
        # A repair needing invented or uninspected inputs is not ready merely
        # because the model labeled it an action.
        action_tier = 3
    else:
        action_tier = 4
    if basis == 'audit_only':
        tier, category = 4, 'audit_only'
    elif dependency == 'external_state' or basis == 'missing_fact_only':
        tier, category = 3, 'requires_external_facts'
    elif dependency == 'existing_artifact':
        tier, category = 2, 'inspect_existing_artifact'
    elif (basis in ('observed_conflict', 'observed_tradeoff')
            and dependency in ('none', 'test_outcome')
            and isinstance(intervention, str) and intervention.strip()):
        tier, category = 0, 'observed_mechanism_test'
    elif basis == 'interpretation_only' and dependency in ('none', 'test_outcome'):
        tier, category = 1, 'interpretation_test'
    else:
        tier, category = 3, 'unassessed'
    # The existing attribution call supplies the semantic link. Check its
    # provenance here; literal matching alone cannot prove semantic correctness.
    # Missing/invalid metadata must not win a tie through an asserted label.
    link = assessment.get('evidence_link')
    link_tier, verified_link = 1, None
    criterion_strength_tier, intervention_relation_tier = 2, 1
    if isinstance(link, dict):
        required = ('requested_property', 'observed_property', 'criterion_quote',
                    'observation_quote', 'relation_reason')
        criterion_source_kind = link.get('criterion_source_kind')
        if criterion_source_kind == 'task_instruction':
            criterion_is_anchored = _source_contains_quote(
                sources['task_requirement'], link.get('criterion_quote'))
        elif criterion_source_kind == 'task_referenced_source':
            designation = link.get('source_designation_quote')
            criterion_is_anchored = (
                isinstance(designation, str) and bool(designation.strip())
                and _source_contains_quote(sources['task_requirement'], designation)
                and _source_contains_quote(sources['observed_source'],
                                           link.get('criterion_quote')))
        elif criterion_source_kind is None:
            # Backwards compatibility for older candidates: accept a criterion
            # quote from either primary source under the previous schema.
            criterion_is_anchored = any(_source_contains_quote(source, link.get('criterion_quote'))
                                        for source in sources.values())
        else:
            criterion_is_anchored = False
        if (all(isinstance(link.get(key), str) and link[key].strip() for key in required)
                and criterion_is_anchored
                and _source_contains_quote(sources['observed_source'],
                                           link['observation_quote'])
                and link.get('kind') in ('direct_property', 'indirect_proxy',
                                         'missing_necessary_fact')):
            verified_link = dict(link)
            if (link['kind'] == 'direct_property'
                    and (criterion_source_kind in (None, 'task_instruction')
                         or criterion_source_kind == 'task_referenced_source')
                    and dependency in ('none', 'test_outcome')):
                link_tier = 0
            elif link['kind'] == 'missing_necessary_fact':
                link_tier = 2
            strength = link.get('criterion_strength')
            criterion_strength_tier = {
                'explicit_constraint': 0,
                'named_presentation_goal': 1,
                'inferred_quality': 2,
            }.get(strength, 2)
            intervention_relation_tier = {
                'advances': 0,
                'uncertain': 1,
                'reverses': 2,
            }.get(link.get('intervention_relation'), 1)
    # Older archived candidates predate the explicit evidence_link schema.
    # Recover a narrow, auditable relation from their already-anchored
    # requirement/source quotes and target label; do not trust a model-declared
    # relationship. This lets a direct target outrank adjacent polish while
    # keeping the old candidate text and evidence unchanged.
    if verified_link is None and goal_tier < 2:
        observed_quotes = [entry.get('quote') for entry in verified
                           if entry.get('source_kind') == 'observed_source']
        fallback_relation = _fallback_layout_relation_tier(candidate, observed_quotes)
        if fallback_relation is not None:
            link_tier = min(link_tier, fallback_relation)
    # Scope is a tie breaker only when the model identifies separate required
    # outputs, quotes each requirement, and names those outputs in its proposed
    # edit. An asserted number of affected fields is never accepted directly.
    impacts = assessment.get('affected_required_outputs')
    described_edit = ' '.join(str(candidate.get(key, '')) for key in
                              ('target_field', 'expected_decision_change'))
    plan = candidate.get('validation_plan')
    described_edit += ' ' + str(plan.get('action', '')) if isinstance(plan, dict) else ''
    verified_impacts = []
    if isinstance(impacts, list):
        for item in impacts:
            if not isinstance(item, dict):
                continue
            quote, field, relation = (item.get(key) for key in
                                      ('requirement_quote', 'artifact_field', 'relation'))
            if (all(isinstance(value, str) and value.strip()
                    for value in (quote, field, relation))
                    and _source_contains_quote(sources['task_requirement'], quote)
                    and field in described_edit
                    and quote not in verified_impacts):
                verified_impacts.append(quote)
    scope_tier = 0 if len(verified_impacts) >= 2 else 1
    intervention_target, intervention_target_source = _intervention_target(candidate)
    intervention_surface_tier = {
        'operational_state': 0,
        'final_artifact': 1,
        'delivery_content': 2,
        'supporting_state': 3,
        'observation_only': 4,
    }.get(intervention_target, 5)
    if not verified or not assessment['current_target']:
        intervention_surface_tier = 5
    return {'tier': tier, 'category': category, 'evidence_basis': basis,
            'fact_dependency': dependency, 'reason': assessment['reason'],
            'verified_source_quotes': verified,
            'current_target': assessment['current_target'],
            'goal_tier': goal_tier, 'goal_kind': goal_kind,
            'intervention_target': intervention_target,
            'intervention_target_source': intervention_target_source,
            'intervention_surface_tier': intervention_surface_tier,
            'action_tier': action_tier,
            'scope_tier': scope_tier,
            'verified_required_impacts': verified_impacts,
            'evidence_link_tier': link_tier,
            'requirement_relation_tier': link_tier,
            'criterion_strength_tier': criterion_strength_tier,
            'intervention_relation_tier': intervention_relation_tier,
            'verified_evidence_link': verified_link}


def candidate_validation_queue(attribution, history, *, data=None, skipped=None,
                               deferred=None):
    """Exclude performed tests, then order the remaining conditional candidates.

    ``skipped`` optionally collects exclusion records for audit. Original
    hypotheses and history remain intact, including unresolved trial premises.
    Existing analyses without priority metadata retain their input order.
    No candidate is admitted, refuted or promoted to truth by its ranking.
    """
    history = [row for row in history if isinstance(row, dict)
               and (row.get('validation_performed') is True
                    if 'validation_performed' in row else
                    row.get('execution_started') is True and row.get('status') == 'completed')]
    candidates = attribution.get('candidate_hypotheses')
    queue = []
    for candidate in candidates if isinstance(candidates, list) else []:
        if (not isinstance(candidate, dict)
                or candidate.get('hypothesis_status') not in {'SUPPORTED', 'UNRESOLVED'}
                or not all(isinstance(candidate.get(key), str) and candidate[key].strip()
                           for key in ('id', 'statement', 'expected_decision_change'))
                or not isinstance(candidate.get('evidence'), list)
                or not candidate['evidence']
                or not all(isinstance(quote, str) and quote.strip()
                           for quote in candidate['evidence'])):
            continue
        if candidate['hypothesis_status'] == 'UNRESOLVED':
            plan = candidate.get('validation_plan')
            if (not candidate.get('unresolved_facts') or not isinstance(plan, dict)
                    or not all(isinstance(plan.get(key), str) and plan[key].strip()
                               for key in ('action', 'supports_if', 'refutes_if'))):
                continue
        references = candidate.get('prior_trial_ids', [])
        references = references if isinstance(references, list) else []
        origins = candidate.get('origins', [])
        origin_ids = {row.get('original_id') for row in origins if isinstance(row, dict)
                      and isinstance(row.get('original_id'), str)}
        prior = [row for row in history if (
            row.get('candidate_id') == candidate['id']
            or row.get('candidate_id') in origin_ids
            or row.get('statement', '').strip().casefold() == candidate['statement'].strip().casefold()
            or row.get('trial_id') in references)]
        intervention = ((candidate.get('trial_priority') or {}).get('intervention')
                        or (candidate.get('validation_plan') or {}).get('action'))

        def norm_action(value):
            return re.sub(r'\s+', ' ', value.strip()).casefold() if isinstance(value, str) else ''

        blocking_prior = []
        for row in prior:
            prior_intervention = row.get('intervention')
            identity_link = (row.get('candidate_id') == candidate['id']
                             or row.get('candidate_id') in origin_ids)
            no_gain = (row.get('score_effect_status') in {
                'no_detectable_aggregate_change', 'negative_aggregate_change'}
                or row.get('aggregate_score_improved') is False)
            different_test = (no_gain and norm_action(intervention)
                              and norm_action(prior_intervention)
                              and norm_action(intervention) != norm_action(prior_intervention)
                              and (identity_link or not row.get('target_field')
                                   or not candidate.get('target_field')
                                   or row.get('target_field') == candidate.get('target_field')))
            if not different_test:
                blocking_prior.append(row)
        if blocking_prior:
            if skipped is not None:
                skipped.append({
                    'candidate_id': candidate['id'], 'statement': candidate['statement'],
                    'hypothesis_status': candidate['hypothesis_status'],
                    'reason': 'same_intervention_already_validated',
                    'prior_validation_count': len(blocking_prior),
                    'prior_trial_ids': list(dict.fromkeys(
                        row['trial_id'] for row in blocking_prior if row.get('trial_id')))})
            continue
        queue.append({**candidate, 'priority_assessment': _priority_assessment(candidate, data),
            'prior_trial_ids': list(dict.fromkeys(
            row['trial_id'] for row in prior if row.get('trial_id'))),
            'prior_validation_count': len(prior)})
    # An isolated score on one text field cannot distinguish a useful partial
    # deletion when another disputed addition remains in that field. Keep its
    # hypothesis for audit and for later rounds, but try an explicitly bundled
    # complete-field alternative first. Only model-declared members are deferred;
    # a similar-looking field name or a mere whole-field label is insufficient.
    by_id = {row['id']: row for row in queue}
    deferred_ids = set()
    for whole in queue:
        if whole.get('intervention_scope') != 'whole_field':
            continue
        field = whole.get('target_field')
        members = whole.get('subsumes_candidate_ids')
        if not isinstance(field, str) or not field.strip() or not isinstance(members, list):
            continue
        for member_id in members:
            partial = by_id.get(member_id)
            if (partial is None or partial is whole
                    or partial.get('intervention_scope') != 'partial_field'
                    or partial.get('target_field') != field):
                continue
            deferred_ids.add(member_id)
            if deferred is not None:
                deferred.append({'candidate_id': member_id,
                                 'reason': 'covered_by_whole_field_trial',
                                 'whole_field_candidate_id': whole['id'],
                                 'target_field': field})
    queue = [row for row in queue if row['id'] not in deferred_ids]
    # Missing external facts must not erase the difference between a disclosed
    # limitation and an unsupported possible configuration. These are ranking
    # categories, not numerical confidence or a verdict about either hypothesis.
    evidence_order = {'observed_conflict': 0, 'observed_tradeoff': 1,
                      'interpretation_only': 2, 'missing_fact_only': 3, 'audit_only': 4}
    def concrete_edit_tier(candidate):
        """Prefer a grounded, concrete one-field trial over open-ended inspection.

        This only orders hypotheses for validation.  It does not mark an
        alternative as correct or bypass the later single-edit execution gate.
        """
        assessment = candidate.get('priority_assessment') or {}
        priority = candidate.get('trial_priority') or {}
        alternative = candidate.get('alternative_value')
        return 0 if (
            priority.get('trial_mode') == 'single_value_edit'
            and isinstance(candidate.get('target_field'), str)
            and candidate['target_field'].strip()
            and isinstance(alternative, (str, int, float, bool))
            and str(alternative).strip()
            and assessment.get('current_target') is True
            and assessment.get('goal_tier') == 0
            and assessment.get('fact_dependency') in ('none', 'test_outcome')
            and assessment.get('verified_source_quotes')
        ) else 1

    def multi_output_check_tier(candidate):
        """Prioritize grounded checks that can resolve several required outputs.

        This is a test-order signal only. It does not promote the hypothesis to
        SUPPORTED or treat the observed tradeoff as a proven defect.
        """
        assessment = candidate.get('priority_assessment') or {}
        priority = candidate.get('trial_priority') or {}
        group = candidate.get('problem_group') or {}
        outputs = group.get('candidate_output_ids') or group.get('output_ids') or []
        return 0 if (
            group.get('role') == 'answer'
            and isinstance(outputs, list) and len(set(outputs)) >= 2
            and assessment.get('current_target') is True
            and assessment.get('evidence_basis') in ('observed_conflict', 'observed_tradeoff')
            and assessment.get('fact_dependency') == 'existing_artifact'
            and priority.get('trial_mode') in ('inspect_existing', 'multistep')
        ) else 1

    def state_change_trial_tier(candidate):
        """Prefer a grounded change test over a read-only proposal for the same gap.

        This is only a queue-order signal. It does not establish that the
        proposed state is required, safe, or causally responsible for failure.
        """
        assessment = candidate.get('priority_assessment') or {}
        priority = candidate.get('trial_priority') or {}
        mode = priority.get('trial_mode')
        intervention = priority.get('intervention')
        actionable = (
            mode in ('single_value_edit', 'multistep')
            and isinstance(intervention, str) and bool(intervention.strip())
            and assessment.get('current_target') is True
            and assessment.get('evidence_basis') in ('observed_conflict', 'observed_tradeoff')
            and assessment.get('requirement_relation_tier') == 0
            and assessment.get('intervention_relation_tier') != 2
            and assessment.get('verified_source_quotes')
        )
        if not actionable:
            return 2 if mode == 'inspect_existing' else 3
        dependency = assessment.get('fact_dependency')
        if dependency in ('none', 'test_outcome'):
            return 0
        if dependency == 'existing_artifact':
            # A conditional readback can be a legitimate prerequisite to a
            # concrete, bounded change; absent external facts cannot.
            return 1
        return 3

    queue.sort(key=lambda candidate: (
        candidate['priority_assessment'].get('goal_tier', 2),
        # Directly addressing the property named by the task (or a source the
        # task explicitly asks us to use) outranks adjacent presentation polish.
        candidate['priority_assessment'].get('requirement_relation_tier', 1),
        candidate['priority_assessment'].get('criterion_strength_tier', 2),
        candidate['priority_assessment'].get('intervention_surface_tier', 5),
        state_change_trial_tier(candidate),
        candidate['priority_assessment'].get('intervention_relation_tier', 1),
        candidate['hypothesis_status'] != 'SUPPORTED',
        concrete_edit_tier(candidate),
        multi_output_check_tier(candidate),
        not candidate['priority_assessment'].get('current_target', False),
        candidate['priority_assessment']['tier'],
        evidence_order.get(candidate['priority_assessment'].get('evidence_basis'), 5),
        candidate['priority_assessment'].get('action_tier', 4),
        candidate['priority_assessment'].get('scope_tier', 1)))
    return [{**candidate, 'validation_priority': i} for i, candidate in enumerate(queue, 1)]


def selected_generation_diagnosis(diagnosis):
    """Select one trial while retaining source-to-artifact observations for method learning."""
    selected = diagnosis.get('selected_hypothesis')
    if not selected:
        return diagnosis
    # The coverage ledger is observational context, not a second attribution or
    # permission to edit deferred fields. Keep only source/artifact comparisons;
    # candidate claims and suggested repairs remain confined to the selected trial.
    coverage = diagnosis.get('attribution', {}).get('coverage_checks', [])
    observations = [
        {key: row[key] for key in
         ('field_or_section', 'source_quote', 'artifact_quote', 'status', 'reason')
         if key in row}
        for row in coverage if isinstance(row, dict)
    ]
    return {**diagnosis,
            'attribution': {'attribution_result': selected['statement'],
                            'attribution_status': selected['hypothesis_status'],
                            'source_basis': selected.get('evidence', []),
                            'unresolved_facts': selected.get('unresolved_facts', []),
                            'candidate_hypotheses': [selected]},
            'source_to_artifact_coverage': observations,
            'hypothesis_queue': [selected],
            'deferred_hypothesis_ids': [row['id'] for row in diagnosis.get('hypothesis_queue', [])
                                        if row['id'] != selected['id']]}

CRITERION_EVIDENCE_PROMPT = """Before grouping recorded results as matching, distinguish observed facts from the decision rule applied to them. A saved status, computed pass/fail flag, conjunction of checks, failure note, or the agent's own explanation is a recorded judgment, not an independently authoritative definition of the requested property. For each consequential judgment that uses a proxy, combines multiple conditions, or transfers a defect from one property to another, identify the EXACT requested property, the actually observed property, and the rule linking them. Trace that rule to an applicable instruction, source rule, or independently established necessary consequence; label an agent-inferred link as an inference, not a source fact.

Holding the observations fixed, examine whether the requested property could still hold under a context-consistent interpretation even though the related defect is real. Observing one defect does not automatically fail every related requirement. To exclude the opposite, explain why those same observations make the alternative impossible under the applicable rule; repeating the original judgment or its computed flag is circular. If the property link remains unsettled and the record supplies a concrete reversible alternative, retain it as UNRESOLVED in candidate_hypotheses. Do not silently omit it by grouping it among supported failures or by saying no additional conflict was established. A defensible original choice or local_decision:matches does not itself refute an alternative based on a genuinely different rule. Preserve a consequential REFUTED opposite for the existing refutation audit when positive evidence really excludes it. Do not invent an alternative merely because no rule is quoted, require verbatim definitions for ordinary necessary inferences, or change an explicit requirement.

Return compact criterion_reviews for these nontrivial property links: target, requested_property, observed_property, observation_quotes, applied_condition, condition_origin (explicit_requirement, observed_rule, necessary_consequence, agent_inference, or unknown), condition_basis_quotes (literal primary quotes only), property_link_established:boolean, reason, and opposite_candidate_id matching the corresponding decision review and candidate_hypotheses entry. Keep unsettled links separate from routine matches. Return an empty list when no such consequential link is found. This is an audit of the recorded decision premise, not another task Verifier or proof that an alternative improves the score.
"""

GOAL_RELEVANCE_PROMPT = """The purpose of executable attribution candidates is to test deviations that could prevent the user's requested result and thereby improve the aggregate outcome. For EACH candidate, state the causal chain: exact task requirement -> observed current artifact or decision deviation -> the required result the proposed intervention changes -> why an isolated test could be informative. A real but incidental change is not a failure cause merely because it is easy to repair. If an altered artifact element is not requested and there is no observed reason that it blocks the required content from being read, used, or evaluated, retain it only as an incidental audit observation; do not put it in candidate_hypotheses or prioritize a trial for it. In a form-filling task, alteration of surrounding template cells does not by itself establish an effect on requested answer fields when those fields remain readable. A parser failure or lost required content can make a structural defect relevant, but cite that observed mechanism. Do not infer hidden scoring fields from the aggregate score. A relevant candidate with an uncertain effect remains UNRESOLVED until isolated validation; a supported incidental artifact discrepancy is not a supported cause of the low outcome.
"""

DISCRETE_VALUE_PROMPT = """When the task requests an exact, finite discrete answer such as a count and current observations support more than one plausible value, do not force one asserted value. First identify the latest observed saved value of the actual deliverable; an earlier draft or intermediate readback cannot override a later final readback. If no final value has been observed, mark the current value unknown and request a bounded readback rather than claiming an earlier value is current. For each distinct alternative supported by a concrete observation, counting boundary, grouping rule, or deduplication interpretation, return a separate UNRESOLVED candidate for the same target field. State the proposed value and the observation or interpretation supporting and opposing it, and specify a reversible, isolated one-field replacement with all non-target content fixed. Include the current value as the comparison baseline, not as a duplicate replacement candidate. Do not invent alternatives from the low score or private evaluator answers, and do not enumerate integers without a defensible observation-based range or distinction. A score trial may establish evaluation utility, not that the visual count or underlying factual interpretation is independently correct. Keep different fields and different values as separate trials; preserve executed-test history to avoid repeats.
"""

TRIAL_PRIORITY_PROMPT = """For each candidate, assess priority for an informative intervention using CURRENT primary observations, not confidence, output order, a desired answer, or the low score. FIRST rank by causal relevance to the user's requested result: a candidate changing required content, a required decision, or a required artifact precedes incidental presentation polish. Presentation is a required result only if the request explicitly requires it or observed layout damage hides, clips, or loses required content. A page break alone is not evidence that a content-completion task failed. Among candidates with comparable goal impact, prioritize an executable change to the current artifact or decision over observation-only work. Prefer a reversible, isolated single-value edit when both existing and alternative values are explicit and an independent score trial is available. Next prefer a grounded multistep repair using available inputs over a candidate that only reads, inspects, or requests more evidence. Do not rank inspection first merely because it is shorter or has fewer steps. A multistep repair must state an actual observable change and must not require invented external facts or an inspection needed to discover the repair inputs; such unready plans stay pending behind available inspections. An uncertain interpretation or unknown trial outcome can remain a working assumption without inventing a source fact. This tests a hypothesis; it does not establish the alternative as correct. Do not postpone such an edit merely because interpreting a nearby existing file is uncertain, if the edit itself needs no unobserved source fact. Inspecting an existing file is not dependence on external state; external_state means a fact absent from the available task environment. Distinguish prerequisites the Actor can inspect in the current task environment from facts requiring a new user response; mark trial_priority.precondition_scope environment_observable, external_user_input, none, or unknown. A machine state, current configuration, or availability of an alternative access path is environment_observable when directly checkable with task tools; do not make the user answer for it. Only a genuinely missing user fact or policy/authorization choice needed to permit the action is external_user_input; an unresolved hypothesis or unknown trial benefit is tested by the trial and does not itself require user confirmation. Do not invent an alternative value or change unrelated content.

When the latest observation already establishes a material gap in a requested property, rank a bounded state-changing test of that same property ahead of a candidate that only re-reads, explains, or reports it. The action may be conditional on a concrete safety or validity prerequisite: state the prerequisite, make the change only if it is observed to hold, and otherwise stop unchanged. A prerequisite check that is part of such a conditional repair does not turn the candidate into inspection-only. Keep the candidate UNRESOLVED when the evidence does not settle whether the proposed state is required; test priority is not a verdict. Prefer inspection-only when the missing fact is necessary to choose or safely scope any grounded change, or when no evidence-supported intervention exists. Never promote a speculative best-practice change over an observed gap, and never infer that a state change is safe merely because it is reversible.

Return intervention_target on each candidate as one of operational_state, final_artifact, delivery_content, supporting_state, or observation_only, with a short reason tied to the candidate's target. When a task requests both a target state and a description/report of that state, a directly observed, materially unresolved gap in the target state takes priority over optional refinement of its description. Keep a report candidate ahead only when the current report is demonstrably false, the instruction specifically prioritizes that report property, or no evidence-grounded safe state intervention is available. Safety prerequisites remain mandatory gates; they do not by themselves demote a conditional target-state candidate below a report-only edit.

After goal impact and trial scope, prefer a concrete observed conflict or tradeoff with an observable intervention over a merely possible improvement requiring unobserved external facts. Distinguish an unknown outcome the trial can measure from unknown external state that must be assigned invented values to select a configuration: mechanical execution of an invented scenario does not establish applicability to the actual task. Keep such external-state candidates pending and rank them later rather than asserting their invented values. A source's disclosed limitation can ground a conditional test without proving that the limitation actually caused failure. Even when candidates share a missing-fact dependency, retain their different evidence bases: an observed conflict or limitation has a more concrete basis than a configuration conjecture supported only by missing information. For equally grounded candidates, prefer relevance to the current target. Already performed validations are excluded from future execution, not merely demoted; retain their hypotheses and outcomes for audit without promoting them to facts. Ambiguous interpretation candidates remain hypotheses, not facts. Prior trial assumptions and choices are not independent requirements or confirmed knowledge; identify what the current scored state actually is. Do not convert already applied facts or mere citation bookkeeping problems into new corrective interventions.

For candidates with comparable goal impact, hypothesis status, executable scope, and evidence basis, break ties by how directly the observations address the EXACT requested property. Prefer a direct measurement or observation of that property over a related outcome or proxy that needs an additional, unsettled implication. In particular, distinguish what the original rule adds from what the request actually requires; a related defect does not establish failure of a different property. Conversely, an additional condition may be a real instruction or necessary consequence: check its provenance before calling it unsupported. Next rank indirect but evidence-grounded interpretations, then candidates requiring absent necessary facts. Do not call evidence direct just because the candidate repeats a saved verdict, names the requested property, or proposes an easy edit. For each candidate give the chain: primary observation -> actually observed property -> relation to the requested criterion -> proposed judgment change. This ranks tests only and must neither promote a hypothesis to fact nor refute a candidate.

For otherwise comparable candidates, identify the actual required outputs changed by the proposed edit and its necessary dependent updates. Return affected_required_outputs inside trial_priority as a list of objects with requirement_quote:string copied literally from the original task instruction, artifact_field:string naming a field explicitly present in the proposed edit, and relation:string explaining the dependency. Keep it empty when the task instruction does not establish the claimed dependency. Do not count the physical size of an edit, amount of work, model confidence, or expected score as impact breadth; do not duplicate one requirement under several names.

Return evidence_link inside trial_priority: kind:direct_property|indirect_proxy|missing_necessary_fact; requested_property:string; observed_property:string; criterion_quote:string exact literal primary quote stating the criterion; observation_quote:string exact literal observed-source quote; relation_reason:string explaining whether that observation itself tests the criterion or which additional inference or missing fact is needed. The program can check quote provenance but cannot certify this semantic assessment; be explicit about its limitations.

Return trial_priority on each candidate: goal_impact:object with kind:required_result|explicit_presentation|incidental_presentation|unclear, requirement_quote:string exact substring of original task instruction, reason:string explaining the link or lack of link to the requested outcome; intervention_target:operational_state|final_artifact|delivery_content|supporting_state|observation_only; trial_mode:single_value_edit|inspect_existing|multistep|audit; change_quote:string exact observed-source quote containing the existing value for single_value_edit, otherwise empty; evidence_basis:observed_conflict|observed_tradeoff|interpretation_only|missing_fact_only|audit_only; fact_dependency:none|test_outcome|existing_artifact|external_state|unknown; precondition_scope:none|environment_observable|external_user_input|unknown; current_target:boolean; intervention:string describing the observable change or an empty string for audit only; source_quotes:list[object with source_kind:task_requirement|observed_source and quote:string of exact literal primary text]; reason:string explaining the evidence and any missing facts. Mark single_value_edit only when the current value and alternative are both explicit and isolated execution can leave all other content unchanged. An explicitly requested inference can supply a concrete alternative from labeled general knowledge and observed features; that alternative remains UNRESOLVED and is not a primary-source quote. Give different proposed values for one field separate candidate IDs and isolated trials, preserving all other fields. Mark multistep only for a procedure that actually changes the current artifact or decision; a sequence of reads or an investigation without a specified change is inspect_existing or audit. If inspection must first establish the inputs for any modification, record fact_dependency:existing_artifact rather than test_outcome. The latter describes the unknown effect of an otherwise executable repair. observed_conflict requires an actual source-grounded conflict, not simply a plausible different reading. observed_tradeoff requires an observed relevant limitation or distinction, not just absence of information. Preserve each hypothesis's status and genuine source constraints. These fields explain ranking only; they do not establish a cause or a task verdict. Do not repeat an intervention already actually applied in the supplied history. Mere analysis, generation, or unapplied changes do not count. An applied trial with no aggregate gain is not a successful validation and does not close the issue: preserve the same unresolved hypothesis and permit a materially different, evidence-grounded intervention on the same target. Reuse its stable hypothesis id, include the earlier trial in prior_trial_ids, and make the new action observably different; do not bypass history with a renamed hypothesis or repeat the same action. Do not add a separate ranking model call.
"""

OPPOSITE_PREMISE_PROMPT = """This completed attempt received a low aggregate evaluation. The score does not identify an error, an expected answer, or a preferred repair. Analyze only the original task and actual recorded observations. Do not select Memory or Skill in this stage.

Audit the consequential decisions across the supplied attempt before settling on a cause. Respect an explicitly supplied local_scope: assess its disputed judgment first, and do not replace its conclusion with a separate issue outside that scope. For EACH key decision or exclusion in scope, record the actual choice, the stated rationale, and the premise the rationale relies on. Cite exact original request text and observed source facts separately from the agent's interpretations. Do not treat Actor/Verifier agreement or repeated wording as independent evidence.

CHECK APPLICABILITY BEFORE INTERNAL CONSISTENCY. Reconstruct what the decision must establish, which rule governs it, the rule's applicability conditions, and what each input actually represents. For a calculation or procedure, independently check selection of the governing version, category, inputs, and operation order against the observed sources before reproducing the result. Repeating the same arithmetic or procedure only establishes internal consistency conditional on those choices; it does not establish that the choices apply. Conversely, do not invent an alternative rule or declare a correct operation wrong merely because the score is low. In each relevant decision review, record premise_checks with claim, source_quote, applicability_evidence, status (established, contradicted, unresolved), and remaining_question. Use literal primary quotations; a quotation of a rule alone does not establish its applicability.

For every independently grounded unresolved issue, specify a distinguishing check in its validation_plan: the existing source or artifact and section to inspect, the precise rule or fact to establish, and the different outcomes that would support or refute the alternative. A generic instruction to recheck everything or get more evidence is not a distinguishing check. If the necessary fact is genuinely external, name that fact and the authorized clarification needed; do not invent its value. Keep that dependency local to the affected issue instead of blocking independent source-supported repairs. An unexplained value is not automatically a false value: distinguish an observed fact, a derived value, and a choice not to claim an optional benefit before proposing deletion. Insufficient confirmation warrants uncertainty unless a concrete source conflict is established. Do not clear valid content merely to remove uncertainty.

For EACH such decision, explicitly construct and examine an OPPOSITE-PREMISE HYPOTHESIS: suppose the premise that led to this selection or rejection is not necessary or is mistaken; what alternative judgment would follow? Testing the opposite premise is mandatory, accepting it is not. Do not merely repeat the original premise as a reason to reject its opposite. In particular, if the disputed premise interprets a requirement, investigate whether the stronger interpretation is necessary for the requested outcome; quoting the ambiguous requirement again is not proof of that necessity. Preserve genuine constraints and evaluate contrary evidence fairly. Distinguish a fact about a route's form or label from whether the route can satisfy the requested outcome. Do not rewrite an alternative into a stronger, easily refuted assertion about identity or equivalence that it need not make. A technical or policy constraint must come from observed evidence, not be invented.

Keep the observed facts FIXED while changing the decision premise. First state the agent's premise about what qualifies, counts, or satisfies the requirement. Then state the strongest context-consistent alternative premise that could change the outcome using those same facts. Do not equate an opposite answer with an opposite premise: the two answers may secretly rely on the same disputed definition. If a source establishes that a narrower kind of evidence is absent, that alone does not establish that the requirement excludes other available kinds. To reject the alternative premise, identify original source text that actually fixes the boundary, or a logically necessary contradiction between the unchanged facts and that alternative. A quotation that merely names the disputed category does not define its boundary. If the source context favors one premise, make that judgment explicitly; if it does not, preserve the genuinely disputed premise without treating a complete file inventory as a missing-file problem.

Keep the disputed judgment separate from a possible explanation for it. Refuting one proposed explanation does not refute the whole opposite hypothesis. Mark the whole hypothesis REFUTED only when the cited evidence rules out the alternative judgment itself within the requested scope. Evidence establishing one relevant property does not establish every property needed for the original conclusion. If a material part remains unsettled, keep the whole hypothesis UNRESOLVED, record the narrower explanation that was refuted separately, and name the remaining evidence-grounded question. Do not invent unobserved failure mechanisms merely to keep a hypothesis alive; a decisive contradiction still warrants REFUTED.

REFUTATION REQUIRES EXCLUSION, NOT FAILURE TO CONFIRM. Before rejecting an opposite, try to construct a concrete case in which the cited observations remain true and the alternative still achieves the requested outcome under a context-consistent interpretation. Evaluate the disputed interpretation as a hypothesis, not as an already established requirement. A difference between options is not by itself an incompatibility. If the facts and the alternative can coexist, or their incompatibility depends on assuming the very premise under investigation, mark UNRESOLVED. Missing confirmation, an untested effect, a preferred interpretation, the low score, and earlier Memory/Actor/Verifier/attribution conclusions are not decisive counterevidence. Genuine source constraints and logically necessary consequences of observed facts still apply. Do not turn absence of refutation into SUPPORTED or invent possibilities unsupported by current observations.

SILENCE IS NOT AN EXCLUSION RULE. "The request does not require X" neither establishes that X is necessary nor proves that the observed choice cannot fail without X. Do not impose an unstated condition as a requirement, but do not dismiss an evidence-grounded alternative merely because that condition is unstated. A general outcome requirement plus evidence of one compliant property does not independently exclude a possible failure of another material property. If the decisive argument is only the absence of a requirement, prohibition, confirmation, or definition, retain UNRESOLVED and state the concrete unresolved consequence and a distinguishing observation or authorized isolated test. Do not turn missing evidence into a mandatory new requirement. An actual bounded inspection can establish absence when its coverage is itself supported; distinguish that observation from mere silence in an instruction.

For every REFUTED opposite, also return refutation_check.exclusion_basis:object with kind:explicit_source_rule|observed_counterexample|necessary_consequence|absence_of_requirement|absence_of_observation|unresolved, depends_on_silence:boolean, source_quotes:list[object with source_kind:task_requirement|observed_source and quote:string], implication:string. Identify the positive source rule, counterexample, or necessary consequence that makes the minimal alternative impossible. Quote literal primary text and explain the incompatibility, not simply why you prefer the original choice. Only the first three kinds with depends_on_silence:false can support REFUTED. An absence-only argument must remain UNRESOLVED, even if its quotations are genuine. Classify the actual basis honestly; labeling silence an explicit rule does not create a rule. Keep a source-grounded conditional validation plan for unresolved alternatives; do not leave behind a plan whose only instruction is to discard the alternative. Do not invent a plan when no grounded, permitted distinguishing test is available.

RULE EXISTENCE IS NOT CASE APPLICABILITY. When refutation relies on a rule or a necessary consequence, return refutation_check.rule_applicability with conditional:boolean, rule_quotes:list of primary quote objects, and conditions:list. Each condition has statement:string, status:established|contradicted|unresolved, basis:explicit_statement|observed_state|necessary_consequence|interpretation, evidence:list of primary quote objects, can_be_false_with_same_observations:boolean|null, and reason:string. For a conditional rule, identify every material antecedent and establish it independently; repeating the rule's text is not evidence that the antecedent holds here. Distinguish a source statement, an observed current state, and an interpretation of intended future use. Test the minimal negation of the condition without inventing a stronger scenario. If the condition can remain false with the same observations, or its applicability relies on a reasonable but non-necessary interpretation, keep the candidate UNRESOLVED. A necessary consequence must explain why the condition's negation contradicts the unchanged primary observations. Do not label a preferred interpretation a necessary consequence. An unconditional rule has conditions:[]; do not declare a conditional rule unconditional to bypass the check. These checks preserve hypotheses for authorized validation; they do not authorize violating a real condition or change any task verdict.

For every opposite, assign a stable id and return refutation_check:object with coexistence_possible:boolean|null, coexistence_analysis:string, relies_on_disputed_premise:boolean, decisive_counterevidence:list[object with source_kind:task_requirement|observed_source|agent_inference|memory|prior_attribution and quote:string], exclusion_reason:string, premise_boundary_check:object with alternative_premise:string, same_observations_retained:boolean, result:excluded|coexists|unresolved, boundary_evidence:list[object with source_kind:task_requirement|observed_source and quote:string], exclusion_reason:string. The alternative_premise must differ from decision_reviews.original_premise and preserve the actual observations. REFUTED requires coexistence_possible:false, relies_on_disputed_premise:false, premise_boundary_check.result:excluded, and exact primary-source evidence that independently excludes the minimal alternative premise, not merely one proposed explanation for it. Explain precisely how the quoted source fixes the disputed boundary; a category label or an absent narrower subtype is insufficient. Quote literal substrings without wrappers or citation prefixes. Prior conclusions may identify claims to examine, but cannot establish the contradiction without independently observed source support. These fields document your reasoning in this same call; do not add another analysis model.

Write original_judgment as the decision's outcome claim, separate from its stated rationale. Write opposite_hypothesis.interpretation as the minimal negation of that outcome claim, WITHOUT adding a cause, condition, or stronger requirement. Put possible causal explanations in explanation_checks, each with its own status and evidence. Before marking that minimal opposite REFUTED, supply whole_hypothesis_refutation explaining how the observations establish the original judgment itself, rather than merely disprove one explanation. Leave that field empty when the whole opposite is not refuted. If the evidence only rules out a narrower explanation, mark that explanation REFUTED and reassess the minimal opposite independently.

When the original claim is that a choice meets the user's needs, distinguish proof of an individual property from proof of overall adequacy. Do not silently reduce a broad outcome requirement to the one property easiest to verify. An observed qualification or tradeoff can leave a material question open even when the user supplied no numeric threshold for it; explain why it could affect this user's stated need. Conversely, do not invent additional needs absent from both the request and observations. Absence of a numeric requirement is not by itself evidence that an observed tradeoff is irrelevant.

Check each opposite hypothesis against CURRENT evidence: cite supporting observations, contrary observations, any independent basis for the agent's original premise, and the specific consequence for the choice. Mark its hypothesis_status SUPPORTED, REFUTED, or UNRESOLVED. If an unobserved necessary fact could change the decision, say exactly what it is and how its different possible values would matter. A possible improvement that depends on unknown facts is UNRESOLVED, not an established cause. Do not let such a conjecture terminate the audit of other observed alternatives. Consider additional materially distinct, evidence-grounded alternatives where present, without inventing a required number beyond the mandatory opposite-premise check for each key decision.

Reconstruct what the agent ACTUALLY considered before attributing an omission. Distinguish an option or benefit that was observed, included in a comparison, later rejected, attempted unsuccessfully, or never considered. A final artifact's absence does not prove the agent overlooked it. If the record already shows an option was considered, investigate the actual rejection rationale rather than inventing a failure to discover or use it. Do not assume an unattempted action happened.

Only after reviewing these key decisions, summarize supported local causal findings, refuted hypotheses and unresolved conjectures separately. Do not stop after the first suspicion. No supported cause is acceptable. Supported alternative reasoning does not prove the final score or an unexecuted repair. A pending candidate is an opportunity for validation, not an established cause or permission to write a guessed fact into Memory/Skill. No external lookup, extra tool actions, target answers, grading details, domain-specific lessons, or mandatory additional model calls are supplied.

Return the existing schema below plus decision_reviews:list[object]. Each review must contain decision_iters, observed_choice, actual_consideration_history, original_judgment, stated_basis, original_premise, requirement_quotes, observation_quotes, opposite_hypothesis:object (id:string shared with its candidate entry, interpretation, refutation_check, hypothesis_status, supporting_evidence, contrary_evidence, independent_basis_for_original_premise, necessary_unknowns, decision_consequence, explanation_checks:list[object], whole_hypothesis_refutation:string), and any additional alternatives. Also return supported_findings:list[object] and unresolved_hypotheses:list[object]. Keep quotations concise and references precise. State analysis_level (1: direct requirement/decision conflict, 2: action/result linkage, 3: genuinely competing interpretations), attribution_status (SUPPORTED if any local causal finding is supported, otherwise UNRESOLVED), and stop_reason. If no cause is supported, leave attribution_result empty. The singular local_decision field summarizes the most consequential supported finding only after the complete audit; it does not replace the decision_reviews. Do not choose a learning layer.

An opposite must challenge what the original judgment actually asserted. Do not reverse a stronger claim that was never made. Once observations refute the whole opposite, record that outcome briefly and move on. Keep the analysis focused on decisions that could change the requested outcome; do not turn a merely possible qualification into a demonstrated failure. Candidate hypotheses must describe such a consequential change, not a fact that was already applied correctly.
Also return candidate_hypotheses:list[object], one per distinct SUPPORTED actionable opposite or evidence-grounded UNRESOLVED opposite worth validating, plus consequential REFUTED opposites retained for audit. Each has id:string, statement:string, hypothesis_status:SUPPORTED|UNRESOLVED|REFUTED, decision_iters:list[integer], evidence:list[string] of literal original observation quotes, expected_decision_change:string, unresolved_facts:list[string], validation_plan:object with action:string, supports_if:string, refutes_if:string. For an explicitly requested inference with multiple defensible short-answer alternatives, use one UNRESOLVED candidate per proposed value, name that value in expected_decision_change and validation_plan.action, and compare each with the recorded answer. First compare materially different answer categories when domain knowledge supports them, then consider variants within a category; do not fill the queue with near-variants while leaving a plausible different category unexamined. Separate observed evidence from general-prior reasoning, including contrary reasons. A candidate that only says to inspect or reconsider the inference does not test an available concrete alternative. Keep unsupported possibilities out of the queue. For a candidate that edits a structured output field, also return target_field:string identifying its actual artifact field, intervention_scope:whole_field|partial_field, and subsumes_candidate_ids:list[string] for the partial hypotheses it covers. A whole_field candidate must state the complete replacement boundary and cite the governing source; it may bundle multiple observed additions to that SAME field, never independent fields. Label an edit whole_field only if it tests the bounded source section as the complete field value (or a source-required combination); an edit that retains other appended sections is partial_field even if the entire string is rewritten. If there is no explicit merge instruction, a relevant appended section is not thereby permitted: preserve a bounded-section-only UNRESOLVED alternative for an isolated trial. Record a partial discrepancy separately for audit if useful, but prefer the complete-field candidate as the unit of an isolated score trial when a partial deletion would leave other disputed material in that field. Do not assume every task uses exact matching. If an explicit source instruction requires combining content, retain it; a narrower whole-field candidate contradicting that instruction is REFUTED, not executable. UNRESOLVED candidates must identify a material unanswered question grounded in those observations and a targeted observation or isolated test that could distinguish outcomes. Mere logical possibility, the low score alone, or a generic request for more evidence is not enough. Preserve these candidates for targeted validation even when no cause is confirmed or another supported cause exists; do not relabel them SUPPORTED to let them proceed. Supported premises and unresolved validation hypotheses must remain distinguishable during conditional candidate generation. REFUTED audit entries are excluded from the runtime validation queue. Do not include harmless observations or the same mechanism twice. An empty list is acceptable if no supported or evidence-grounded pending opposite remains.
If candidate_validation_history is supplied, associate each candidate with earlier executed tests of the same disputed decision or mechanism, including tests of the opposing interpretation. Reuse stable candidate ids for the same hypothesis; do not rename or rephrase it to evade its history. Return prior_trial_ids:list[string] containing only matching trial_id values from that history. Mere earlier analysis, classification, candidate generation, or an unapplied intervention is not an executed validation. Preserve executed hypotheses and outcomes for audit. Do not repeat an already applied intervention. A no-gain or negative-gain trial does not prove or disprove its hypothesis and does not close the issue; if the issue remains UNRESOLVED and a materially different feasible action can test it, return that follow-up under the same candidate id with the prior trial referenced. If no distinct grounded action is available, preserve the issue in audit notes rather than inventing one. Investigate other grounded alternatives as well. UNRESOLVED alternatives may enter conditional validation-first Memory/Skill trials without being promoted to SUPPORTED or to established knowledge.

For auditability, candidate_hypotheses must also retain each consequential REFUTED opposite with the SAME id as its decision review and status REFUTED; such entries are not executable candidates. Preserve its source-grounded alternative decision, expected_decision_change and a concise validation_plan (action, supports_if, refutes_if) where a targeted trial is meaningful, so an incomplete refutation can be returned to UNRESOLVED without losing the hypothesis. The runtime queue excludes genuine REFUTED entries. Do not create an executable plan for a forbidden or unsupported action. Do not restate the agent's disputed premise as an additional fact in these fields.
"""
