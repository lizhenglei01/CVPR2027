"""Causal coverage must not silently accept an unreviewed adjacent criterion."""
from copy import deepcopy
from unittest.mock import Mock

import pytest

from mam.attribution_coverage import (AttributionCoverageError, COVERAGE_PROMPT,
    complete_coverage, coverage_issues, explicit_criteria, merge_coverage_patch)


FORMAT = 'File format matches the requested format'
OPEN = 'File can be opened'
DATA = {'instruction': 'Required format is PDF. Review the saved deliverable.',
        'events': [{'kind': 'program', 'iters': 3, 'stdout':
                    'Detected file type: PNG. Opening succeeded.\n'
                    '- [f] ' + FORMAT + '\n- [p] ' + OPEN}]}


def review(label=FORMAT):
    row = {'target': label, 'requested_property': label,
            'observed_property': 'The saved file is PNG.' if label == FORMAT else 'Opening succeeded.',
            'observation_quotes': ['Detected file type: PNG.' if label == FORMAT else 'Opening succeeded.'],
            'applied_condition': 'Required PDF format.' if label == FORMAT else 'An actual open succeeds.',
            'condition_origin': 'explicit_requirement' if label == FORMAT else 'necessary_consequence',
            'condition_basis_quotes': ['Required format is PDF.'] if label == FORMAT else [],
            'property_link_established': True,
            'reason': 'The observed format differs from explicitly required PDF.' if label == FORMAT
                      else 'An actual successful open directly establishes openability.',
            'opposite_candidate_id': ''}
    if label == OPEN:
        row['alternative_rule_check'] = {
            'alternative_rule': 'The observed saved file cannot be opened.',
            'same_observations_retained': True, 'coexistence_possible': False,
            'reason': 'An actual successful open of this file contradicts its inability to open.',
            'exclusion_basis': 'necessary_inference', 'source_quotes': ['Opening succeeded.']}
    return row


def report():
    return {'attribution_result': '', 'attribution_status': 'UNRESOLVED',
            'source_basis': ['Detected file type: PNG.'],
            'coverage_checks': [{'source_quote': FORMAT, 'status': 'matches',
                                 'reason': 'Grouped with ' + OPEN}],
            'criterion_reviews': [], 'candidate_hypotheses': []}


def test_criteria_come_from_latest_observation_not_code_or_verifier_judgment():
    data = deepcopy(DATA)
    data['events'].insert(0, {'kind': 'program', 'stdout': '- [p] Old check',
                             'code': 'print("- [f] Invented criterion")'})
    data['events'].append({'kind': 'verification', 'findings': '- [f] Model judgment'})
    assert [x['criterion_quote'] for x in explicit_criteria(data)] == [FORMAT, OPEN]


def test_related_criterion_cited_in_grouped_reason_requires_its_own_review():
    original = report()
    issues = coverage_issues(original, DATA)
    assert {row['criterion_quote'] for row in issues} == {FORMAT, OPEN}
    assert all(row['errors'] == ['missing_or_duplicate_individual_criterion_review'] for row in issues)
    assert original['criterion_reviews'] == []


def test_a_distinctive_criterion_word_cannot_avoid_coverage_by_using_a_short_label():
    original = report()
    original['coverage_checks'] = [{'reason': 'The format was already treated as correct.'}]
    issues = coverage_issues(original, DATA)
    assert any(row['criterion_quote'] == FORMAT for row in issues)


def test_clear_explicit_rule_and_ordinary_necessary_inference_need_no_forced_candidates():
    original = report()
    original['criterion_reviews'] = [review(), review(OPEN)]
    checked = complete_coverage(Mock(), original, DATA)
    assert checked['criterion_coverage_validation']['complete'] is True
    assert checked['candidate_hypotheses'] == []
    assert checked['criterion_coverage_validation']['repairs'] == []


def test_saved_marker_alone_cannot_supply_independent_evidence():
    original = report()
    row = review()
    row['observation_quotes'] = ['- [f] ' + FORMAT]
    original['criterion_reviews'] = [row, review(OPEN)]
    assert 'saved_judgment_is_not_independent_observation' in coverage_issues(original, DATA)[0]['errors']


def test_an_inferred_rule_cannot_ignore_an_alternative_that_retains_the_facts():
    original = report()
    row = review()
    row.update(condition_origin='agent_inference', alternative_rule_check={
        'alternative_rule': 'Openability, rather than format, is the only condition.',
        'same_observations_retained': True, 'coexistence_possible': True,
        'reason': 'Opening can succeed for a different format.', 'exclusion_basis': 'none'})
    original['criterion_reviews'] = [row, review(OPEN)]
    errors = coverage_issues(original, DATA)[0]['errors']
    assert 'unsettled_alternative_cannot_establish_property_link' in errors


def test_labeling_a_premise_necessary_does_not_bypass_the_alternative_check():
    original = report()
    row = review()
    row['condition_origin'] = 'necessary_consequence'
    original['criterion_reviews'] = [row, review(OPEN)]
    assert 'missing_same_observation_premise_check' in coverage_issues(original, DATA)[0]['errors']


def test_unsettled_link_can_have_a_non_trial_reason_without_forcing_a_candidate():
    original = report()
    row = review()
    row.update(property_link_established=False,
               no_trial_reason={'kind': 'missing_observation', 'reason': 'No alternative value was observed.'})
    original['criterion_reviews'] = [row, review(OPEN)]
    assert coverage_issues(original, DATA) == []


def test_a_new_pending_candidate_cannot_silently_disappear_due_to_missing_queue_fields():
    original = report()
    row = review()
    row.update(property_link_established=False, opposite_candidate_id='format-alternative')
    original['criterion_reviews'] = [row, review(OPEN)]
    original['candidate_hypotheses'] = [{
        'id': 'format-alternative', 'statement': 'A different saved format might apply.',
        'hypothesis_status': 'UNRESOLVED', 'evidence': ['Detected file type: PNG.'],
        'expected_decision_change': 'Test a different marker in an isolated copy.',
        'validation_plan': {'action': 'Change the marker.', 'supports_if': 'The rule supports it.',
                            'refutes_if': 'The rule excludes it.'}}]
    issue = coverage_issues(original, DATA)[0]
    assert issue['candidate_missing_fields'] == ['unresolved_facts']
    assert 'pending_candidate_schema_incomplete' in issue['errors']


def test_missing_observation_does_not_admit_an_established_link():
    original = report()
    row = review()
    row.update(observation_quotes=[], no_trial_reason={'kind': 'missing_observation',
                                                       'reason': 'No observation available.'})
    original['criterion_reviews'] = [row, review(OPEN)]
    assert 'observation_not_anchored' in coverage_issues(original, DATA)[0]['errors']


def test_quote_repair_feedback_identifies_the_actual_unmatched_quote():
    original = report()
    row = review()
    row['observation_quotes'] = ['Detected format was PDF.']
    original['criterion_reviews'] = [row, review(OPEN)]
    issue = coverage_issues(original, DATA)[0]
    assert issue['unanchored_observation_quotes'] == ['Detected format was PDF.']
    assert 'observation_not_anchored' in issue['errors']


def test_missing_reviews_are_repaired_by_the_same_model_before_classification():
    model = Mock()
    model.json.return_value = {'criterion_reviews': [review(), review(OPEN)]}
    checked = complete_coverage(model, report(), DATA)
    assert checked['criterion_coverage_validation']['complete'] is True
    assert model.json.call_count == 1
    system, payload, role = model.json.call_args.args
    assert role == 'mam_attribution'
    assert {r['criterion_quote'] for r in payload['attribution_coverage_completion']['missing_reviews']} == {FORMAT, OPEN}
    assert 'not a new task Verifier' in system
    assert checked['candidate_hypotheses'] == []


def test_a_nonprogressing_completion_is_not_silently_admitted():
    model = Mock()
    model.json.return_value = {'criterion_reviews': []}
    with pytest.raises(AttributionCoverageError) as exc:
        complete_coverage(model, report(), DATA)
    assert exc.value.partial_attribution['criterion_coverage_validation']['complete'] is False
    assert model.json.call_count == 1


def test_completion_does_not_recursively_expand_scope_from_incidental_words_in_new_reviews():
    data = deepcopy(DATA)
    data['events'][0]['stdout'] += '\n- [p] Text is readable'
    rows = [review(), review(OPEN)]
    rows[0]['reason'] += ' This explanation is readable.'
    model = Mock()
    model.json.return_value = {'criterion_reviews': rows}
    result = complete_coverage(model, report(), data)
    assert model.json.call_count == 1
    assert len(result['criterion_coverage_validation']['reviewed_criteria']) == 2


def test_completion_merge_preserves_unrelated_candidates_and_reviews():
    original = {'candidate_hypotheses': [{'id': 'first', 'hypothesis_status': 'UNRESOLVED'}],
                'criterion_reviews': [review()], 'decision_reviews': []}
    before = deepcopy(original)
    merged = merge_coverage_patch(original, {'criterion_reviews': [review(OPEN)],
        'candidate_hypotheses': [{'id': 'new', 'hypothesis_status': 'UNRESOLVED'}]})
    assert [row['id'] for row in merged['candidate_hypotheses']] == ['first', 'new']
    assert len(merged['criterion_reviews']) == 2
    assert original == before


def test_non_checklist_tasks_do_not_acquire_an_extra_model_call():
    model = Mock()
    original = report()
    result = complete_coverage(model, original, {'instruction': 'Export a PDF.', 'events': []})
    assert result is original
    model.json.assert_not_called()


def test_real_adapter_completes_coverage_before_admitting_learning_classification():
    from mam.adapters import ModelAdapter
    from mam.budget import BudgetController
    from mam.types import MAMConfig
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    initial = report()
    initial.update(attribution_result='The saved format contradicts the required PDF format.',
                   attribution_status='SUPPORTED')
    model.json = Mock(side_effect=[initial, {'criterion_reviews': [review(), review(OPEN)]},
                                  {'layer': 'none', 'confidence': 0.0}])
    routed, checked = model.route_attribution('Classify only after source analysis.', DATA)
    assert model.json.call_count == 3
    assert 'attribution_coverage_completion' in model.json.call_args_list[1].args[1]
    assert model.json.call_args_list[2].args[2] == 'mam_router'
    assert model.json.call_args_list[2].args[1]['attribution']['criterion_coverage_validation']['complete'] is True
    assert checked['criterion_coverage_validation']['complete'] is True
    assert routed['layer'] == 'none'


def test_coverage_method_contains_no_task_answer_or_target_identifier():
    assert all(word not in COVERAGE_PROMPT for word in (
        'T029', 'QA_CHECKLIST', 'grid', 'overflow', '320px', 'equalRowEdges', '0.9697'))
