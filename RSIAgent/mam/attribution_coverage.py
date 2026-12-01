"""Check coverage of decision premises, without deciding task correctness.

An explicit checklist supplies independently identifiable criteria. Only criteria
actually invoked by the attribution are checked here: this is not another task
verification pass. Semantic entailment still belongs to the existing analyzer.
"""
from copy import deepcopy
from collections import Counter
import hashlib
import json
import re

from mam.attribution import _primary_observed_text, _source_contains_quote


COVERAGE_PROMPT = """Every explicit checklist criterion invoked anywhere in your analysis, including as a reason to dispose of another criterion, needs its own criterion_reviews entry. Do not audit one property and silently treat an adjacent property as already established. Distinguish the requested property, observed property, applied condition, and the provenance of their connection. This is coverage of your causal reasoning, not a fresh overall task verdict.

Use the literal criterion text as target and requested_property. Include observed_property, observation_quotes (literal tool-output substrings, not merely the saved marker), applied_condition, condition_origin (explicit_requirement|observed_rule|necessary_consequence|agent_inference|unknown), condition_basis_quotes, property_link_established:boolean, reason, and opposite_candidate_id. If no relevant observation exists, say so with no_trial_reason:{kind:missing_observation,reason:string}; do not invent evidence.

For necessary_consequence, agent_inference or unknown conditions also return alternative_rule_check:{alternative_rule:string,same_observations_retained:true,coexistence_possible:boolean|null,reason:string,exclusion_basis:explicit_source_rule|necessary_inference|none,source_quotes:list[string]}. The label necessary_consequence does not bypass this check. Ask whether the SAME facts permit a materially different relation between the observed and requested properties. Do not simply rename the original condition. Compare a context-consistent broader or narrower property boundary before claiming a necessary implication; restating your chosen definition is not independent support for that boundary. If an alternative can coexist, or this is unsettled, do not claim the property link is established. A saved judgment or the analyzer's own definition is not an independent rule. Ordinary necessary inferences are allowed; no verbatim definition is required, but explain why the alternative cannot coexist with the observations. An explicit applicable rule can exclude an alternative.

For an unsettled link with a concrete reversible alternative, reference a SUPPORTED or UNRESOLVED candidate; it remains a hypothesis, not a correct answer. Each candidate_hypotheses entry must preserve the existing executable schema: id:string, statement:string, hypothesis_status:SUPPORTED|UNRESOLVED, evidence:nonempty list[string], expected_decision_change:string, unresolved_facts:nonempty list[string] for UNRESOLVED, validation_plan:{action:string,supports_if:string,refutes_if:string}, and trial_priority. Do not omit unresolved_facts or replace it with a differently named field: otherwise the existing candidate queue cannot admit the hypothesis. If there is no concrete executable alternative, give no_trial_reason:{kind:missing_observation|no_concrete_intervention|no_material_alternative,reason:string}. Do not manufacture an opposite, force a candidate, or change a true explicit requirement just to complete this audit. No score or preferred answer identifies what the review should conclude.
"""


class AttributionCoverageError(ValueError):
    def __init__(self, issues, attribution):
        super().__init__('Attribution premise coverage incomplete; no classification admitted.')
        self.coverage_issues = issues
        self.partial_attribution = attribution


def explicit_criteria(data):
    """Use the latest observed checklist readout; never parse code or old verdicts."""
    latest = []
    for event in data.get('events', []):
        texts = (event.get('investigation_observations', []) if event.get('kind') == 'verification'
                 else [event.get('stdout', '')])
        for text in texts if isinstance(texts, list) else []:
            if not isinstance(text, str):
                continue
            items = re.findall(r'^\s*(?:[-*+]|\d+[.)])\s+\[([ pfPFxX])\]\s+([^\n]+)', text, re.M)
            if items:
                latest = [{'criterion_id': 'criterion_' + hashlib.sha256(label.strip().encode()).hexdigest()[:16],
                           'criterion_quote': label.strip(), 'recorded_marker': marker.lower()}
                          for marker, label in items]
    return list({item['criterion_id']: item for item in latest}.values())


def referenced_criteria(attribution, data):
    # Do not count a pasted complete deliverable or the completion audit itself
    # as the analyzer invoking every criterion in its causal reasoning.
    keys = ('coverage_checks', 'criterion_reviews', 'decision_reviews',
            'interpretation_checks', 'supported_findings', 'candidate_hypotheses')
    def strings(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, list):
            for row in value:
                yield from strings(row)
        elif isinstance(value, dict):
            for key, row in value.items():
                if key not in ('artifact_quote', 'actual_result'):
                    yield from strings(row)
    text = '\n'.join(strings({key: attribution.get(key, []) for key in keys})).casefold()
    criteria = explicit_criteria(data)
    tokens = lambda value: set(re.findall(r'[^\W\d_]{4,}', value.casefold()))
    counts = Counter(word for row in criteria for word in tokens(row['criterion_quote']))
    mentioned = tokens(text)
    # An analyzer may cite an item's distinctive word without copying its full
    # label. Such a reference merits a coverage check too. This lexical rule
    # only requests reasoning; it does not assign a verdict or create a trial.
    return [row for row in criteria if row['criterion_quote'].casefold() in text or
            any(counts[word] == 1 and word in mentioned for word in tokens(row['criterion_quote']))]


def coverage_issues(attribution, data, *, criteria=None):
    """Validate structure/provenance. Do not certify semantic entailment."""
    sources = str(data.get('instruction', '')) + '\n' + _primary_observed_text(data)
    observed = _primary_observed_text(data)
    reviews = attribution.get('criterion_reviews', [])
    reviews = reviews if isinstance(reviews, list) else []
    rows = attribution.get('candidate_hypotheses', [])
    rows = rows if isinstance(rows, list) else []
    candidates = {row.get('id'): row for row in rows
                  if isinstance(row, dict) and isinstance(row.get('id'), str)}
    issues = []
    for criterion in referenced_criteria(attribution, data) if criteria is None else criteria:
        label = criterion['criterion_quote']
        matches = [row for row in reviews if isinstance(row, dict) and
                   (row.get('criterion_id') == criterion['criterion_id'] or
                    (isinstance(row.get('requested_property'), str) and
                     row['requested_property'].strip().rstrip('.') == label.rstrip('.')))]
        errors = []
        invalid_quotes = []
        missing_candidate_fields = []
        if len(matches) != 1:
            errors.append('missing_or_duplicate_individual_criterion_review')
        else:
            row = matches[0]
            if not all(isinstance(row.get(k), str) and row[k].strip()
                       for k in ('observed_property', 'applied_condition', 'reason')):
                errors.append('missing_observation_condition_or_relation_explanation')
            if type(row.get('property_link_established')) is not bool:
                errors.append('missing_property_link_status')
            origin = row.get('condition_origin')
            if origin not in ('explicit_requirement', 'observed_rule', 'necessary_consequence',
                              'agent_inference', 'unknown'):
                errors.append('missing_condition_provenance')
            no_trial = row.get('no_trial_reason')
            no_trial_valid = (isinstance(no_trial, dict) and no_trial.get('kind') in (
                'missing_observation', 'no_concrete_intervention', 'no_material_alternative')
                and isinstance(no_trial.get('reason'), str) and no_trial['reason'].strip())
            quotes = row.get('observation_quotes', [])
            anchored = (isinstance(quotes, list) and bool(quotes) and all(
                isinstance(q, str) and q.strip() and _source_contains_quote(observed, q)
                for q in quotes))
            if isinstance(quotes, list):
                invalid_quotes = [q for q in quotes if not isinstance(q, str) or
                                  not q.strip() or not _source_contains_quote(observed, q)]
            if not anchored and not (no_trial_valid and no_trial['kind'] == 'missing_observation'
                                     and row.get('property_link_established') is False):
                errors.append('observation_not_anchored')
            if anchored and all(q.strip().lstrip('-*+ ').lower() in (
                    label.lower(), '[p] ' + label.lower(), '[f] ' + label.lower()) for q in quotes):
                errors.append('saved_judgment_is_not_independent_observation')
            if origin in ('explicit_requirement', 'observed_rule'):
                basis = row.get('condition_basis_quotes')
                if not isinstance(basis, list) or not basis or not all(
                        isinstance(q, str) and q.strip() and _source_contains_quote(sources, q)
                        for q in basis):
                    errors.append('source_rule_not_anchored')
            if origin in ('necessary_consequence', 'agent_inference', 'unknown'):
                check = row.get('alternative_rule_check')
                if not isinstance(check, dict) or not all(
                        isinstance(check.get(k), str) and check[k].strip()
                        for k in ('alternative_rule', 'reason')) or check.get('same_observations_retained') is not True:
                    errors.append('missing_same_observation_premise_check')
                elif row.get('property_link_established') is True:
                    if check.get('coexistence_possible') is not False:
                        errors.append('unsettled_alternative_cannot_establish_property_link')
                    kind = check.get('exclusion_basis')
                    if kind not in ('explicit_source_rule', 'necessary_inference'):
                        errors.append('no_explained_exclusion_basis')
                    if kind == 'explicit_source_rule' and not (
                            isinstance(check.get('source_quotes'), list) and check['source_quotes']
                            and all(isinstance(q, str) and q.strip() and _source_contains_quote(sources, q)
                                    for q in check['source_quotes'])):
                        errors.append('alternative_exclusion_rule_not_anchored')
            if row.get('property_link_established') is False:
                candidate = candidates.get(row.get('opposite_candidate_id'))
                if not (candidate and candidate.get('hypothesis_status') in ('SUPPORTED', 'UNRESOLVED')) and not no_trial_valid:
                    errors.append('unsettled_link_missing_candidate_or_non_trial_reason')
                elif candidate and candidate.get('hypothesis_status') in ('SUPPORTED', 'UNRESOLVED'):
                    missing_candidate_fields = [key for key in ('statement', 'expected_decision_change')
                        if not isinstance(candidate.get(key), str) or not candidate[key].strip()]
                    if not isinstance(candidate.get('evidence'), list) or not candidate['evidence']:
                        missing_candidate_fields.append('evidence')
                    if candidate['hypothesis_status'] == 'UNRESOLVED':
                        if not isinstance(candidate.get('unresolved_facts'), list) or not candidate['unresolved_facts']:
                            missing_candidate_fields.append('unresolved_facts')
                        plan = candidate.get('validation_plan')
                        for key in ('action', 'supports_if', 'refutes_if'):
                            if not isinstance(plan, dict) or not isinstance(plan.get(key), str) or not plan[key].strip():
                                missing_candidate_fields.append('validation_plan.' + key)
                    if missing_candidate_fields:
                        errors.append('pending_candidate_schema_incomplete')
        if errors:
            issues.append({**criterion, 'errors': errors,
                           **({'unanchored_observation_quotes': invalid_quotes} if invalid_quotes else {}),
                           **({'candidate_id': row.get('opposite_candidate_id'),
                               'candidate_missing_fields': missing_candidate_fields} if missing_candidate_fields else {})})
    return issues


def merge_coverage_patch(attribution, patch):
    """A completion may add analyses, but cannot silently discard earlier ones."""
    result = deepcopy(attribution)
    for field, identity in (('criterion_reviews', 'requested_property'),
                            ('candidate_hypotheses', 'id'), ('decision_reviews', 'observed_choice')):
        incoming = patch.get(field, [])
        if not isinstance(incoming, list):
            continue
        rows = result.setdefault(field, [])
        for row in incoming:
            if not isinstance(row, dict) or not isinstance(row.get(identity), str):
                continue
            key = row[identity].strip().rstrip('.')
            rows[:] = [old for old in rows if not isinstance(old, dict) or
                       str(old.get(identity, '')).strip().rstrip('.') != key]
            rows.append(deepcopy(row))
    return result


def complete_coverage(model, attribution, data, *, criteria=None):
    """Ask the same analyzer for missing reasoning only; use the existing budget."""
    scope = referenced_criteria(attribution, data) if criteria is None else criteria
    if not scope:
        return attribution
    result = attribution
    audit = []
    issues = coverage_issues(result, data, criteria=scope)
    seen_issues = {json.dumps(issues, sort_keys=True, ensure_ascii=False)}
    while issues:
        before = {row['criterion_id']: set(row['errors']) for row in issues}
        from mam.attribution import TRIAL_PRIORITY_PROMPT
        patch = model.json(COVERAGE_PROMPT + TRIAL_PRIORITY_PROMPT + '\nComplete only the listed coverage gaps. Return '
            'criterion_reviews plus any necessary candidate_hypotheses and decision_reviews. '
            'Preserve previous hypotheses as hypotheses. Do not select a learning layer. '
            'Do not drop earlier analyses. This is a repair of the same attribution, '
            'not a new task Verifier.',
            {**data, 'attribution_coverage_completion': {
                'missing_reviews': issues, 'previous_attribution': result}}, 'mam_attribution')
        result = merge_coverage_patch(result, patch)
        from mam.attribution import validate_refutations
        result = validate_refutations(result, data)
        remaining = coverage_issues(result, data, criteria=scope)
        audit.append({'requested_criterion_ids': list(before), 'remaining_issues': remaining})
        # Stop a non-progressing repair explicitly, rather than adding a hidden
        # call-count limit or admitting an incomplete causal analysis.
        after = {row['criterion_id']: set(row['errors']) for row in remaining}
        signature = json.dumps(remaining, sort_keys=True, ensure_ascii=False)
        progressed = (any(key not in after or errors - after[key] for key, errors in before.items())
                      or signature not in seen_issues)
        if remaining and not progressed:
            result['criterion_coverage_validation'] = {
                'complete': False, 'reviewed_criteria': scope, 'repairs': audit}
            raise AttributionCoverageError(remaining, result)
        seen_issues.add(signature)
        issues = remaining
    result = {**result, 'criterion_coverage_validation': {
        'complete': True, 'reviewed_criteria': scope, 'repairs': audit}}
    return result
