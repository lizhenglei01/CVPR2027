"""A disputed premise or missing confirmation cannot refute its alternative."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from mam.adapters import EvidenceAdapter, ModelAdapter
from mam.attribution import (candidate_validation_queue, source_only_attribution_input,
                             validate_refutations)
from mam.budget import BudgetController
from mam.types import MAMConfig


DATA = {'instruction': 'Export the final document as PDF.',
        'events': [{'kind': 'program', 'stdout': 'The only saved deliverable has PNG format.'}]}


def test_direct_trial_anchors_verifier_file_read_output():
    event = {'kind': 'verification', 'iters': 4,
             'investigation_observations': ['FILE /tmp/result.docx\nFIELD: No'],
             'findings': 'The reviewer thinks the answer is No.'}
    adapter = EvidenceAdapter(SimpleNamespace(harvest_root=''))
    with patch('mam.adapters.source_import', return_value=SimpleNamespace(
            locate_quote=lambda *_: None)):
        anchors = adapter.anchor(['FILE /tmp/result.docx', 'FIELD: No'], [event])
    assert len(anchors) == 2
    assert all(anchor['verified'] for anchor in anchors)
    assert adapter.last_rejected_quotes == []


def test_direct_trial_anchors_exact_task_requirement_without_accepting_invented_quote():
    instruction = 'Mark each checked result [p] or [f].'
    event = {'kind': 'program', 'iters': 4,
             'stdout': 'Saved checklist: - [f] Event card grid aligns properly'}
    adapter = EvidenceAdapter(SimpleNamespace(harvest_root=''))
    with patch('mam.adapters.source_import', return_value=SimpleNamespace(
            locate_quote=lambda *_: None)):
        anchors = adapter.anchor(
            ['- [f] Event card grid aligns properly', instruction], [event],
            instruction=instruction)
        assert len(anchors) == 2
        assert anchors[1]['source'] == 'original_task_instruction'
        assert adapter.last_rejected_quotes == []
        adapter.anchor([instruction, 'The task requires a paid subscription.'], [event],
                       instruction=instruction)
        assert adapter.last_rejected_quotes == [
            'The task requires a paid subscription.']
        with pytest.raises(ValueError, match='no verifiable trajectory evidence'):
            adapter.anchor(['The task requires a paid subscription.'], [event],
                           instruction=instruction)


def report():
    proof = {'coexistence_possible': False,
             'coexistence_analysis': 'An exclusively PNG deliverable cannot be the required PDF.',
             'relies_on_disputed_premise': False,
             'decisive_counterevidence': [
                 {'source_kind': 'task_requirement', 'quote': DATA['instruction']},
                 {'source_kind': 'observed_source', 'quote': DATA['events'][0]['stdout']}],
             'exclusion_basis': {
                 'kind': 'observed_counterexample', 'depends_on_silence': False,
                 'source_quotes': [
                     {'source_kind': 'task_requirement', 'quote': DATA['instruction']},
                     {'source_kind': 'observed_source', 'quote': DATA['events'][0]['stdout']}],
                 'implication': 'The sole PNG output cannot satisfy the explicit PDF requirement.'},
             'exclusion_reason': 'The required file format differs from the sole saved format.',
             'premise_boundary_check': {
                 'alternative_premise': 'A PNG-only export can satisfy an explicit PDF request.',
                 'same_observations_retained': True,
                 'result': 'excluded',
                 'boundary_evidence': [
                     {'source_kind': 'task_requirement', 'quote': DATA['instruction']},
                     {'source_kind': 'observed_source', 'quote': DATA['events'][0]['stdout']}],
                 'exclusion_reason': 'The request fixes PDF as the output format while the sole output is PNG.'}}
    opposite = {'id': 'format', 'interpretation': 'Keeping only the PNG would meet the request.',
                'hypothesis_status': 'REFUTED', 'refutation_check': proof}
    candidate = {'id': 'format', 'statement': opposite['interpretation'],
                 'hypothesis_status': 'REFUTED', 'unresolved_facts': [],
                 'evidence': [DATA['events'][0]['stdout']],
                 'expected_decision_change': 'Keep the PNG only if it can fulfill the required format.',
                 'validation_plan': {'action': 'Inspect the actual format of the saved deliverable.',
                                     'supports_if': 'The saved deliverable is actually PDF.',
                                     'refutes_if': 'The only saved deliverable remains PNG.'}}
    return {'attribution_result': '', 'attribution_status': 'UNRESOLVED',
            'source_basis': [DATA['instruction']],
            'decision_reviews': [{
                'original_premise': 'The requested format is mandatory for the deliverable.',
                'opposite_hypothesis': opposite}],
            'candidate_hypotheses': [candidate]}


def test_primary_requirement_and_actual_contradiction_can_still_refute():
    original = report()
    checked = validate_refutations(original, DATA)
    assert checked['candidate_hypotheses'][0]['hypothesis_status'] == 'REFUTED'
    assert candidate_validation_queue(checked, []) == []
    assert all(row['refutation_contract_satisfied'] for row in checked['refutation_validation'])
    assert 'refutation_validation' not in original


def test_grounded_refutation_also_excludes_an_inconsistently_pending_candidate():
    original = report()
    original['candidate_hypotheses'][0]['hypothesis_status'] = 'UNRESOLVED'
    checked = validate_refutations(original, DATA)
    assert checked['candidate_hypotheses'][0]['hypothesis_status'] == 'REFUTED'
    assert candidate_validation_queue(checked, []) == []


@pytest.mark.parametrize('basis_change', [
    {'kind': 'absence_of_requirement'},
    {'kind': 'absence_of_observation'},
    {'kind': 'unresolved'},
    {'depends_on_silence': True},
    {'source_quotes': [{'source_kind': 'observed_source', 'quote': 'A fabricated fact.'}]},
    {'implication': ''},
])
def test_anchored_quotes_cannot_hide_missing_positive_refutation(basis_change):
    original = report()
    proof = original['decision_reviews'][0]['opposite_hypothesis']['refutation_check']
    proof['exclusion_basis'].update(basis_change)
    checked = validate_refutations(original, DATA)
    assert checked['decision_reviews'][0]['opposite_hypothesis']['hypothesis_status'] == 'UNRESOLVED'
    assert checked['candidate_hypotheses'][0]['hypothesis_status'] == 'UNRESOLVED'
    assert candidate_validation_queue(checked, [])[0]['id'] == 'format'
    assert checked['refutation_validation'][0]['errors']


def test_legacy_refutation_without_positive_exclusion_evidence_stays_unresolved():
    original = report()
    del original['decision_reviews'][0]['opposite_hypothesis']['refutation_check']['exclusion_basis']
    checked = validate_refutations(original, DATA)
    assert checked['candidate_hypotheses'][0]['hypothesis_status'] == 'UNRESOLVED'
    assert 'missing_exclusion_basis' in checked['refutation_validation'][0]['errors']


def conditional_rule_report():
    rule = 'Leave the contact field blank only when the form is attached to the registered record.'
    fact = 'The current package contains the form attached to the registered record.'
    data = {'instruction': 'Prepare the form and the registered record.',
            'events': [{'kind': 'program', 'stdout': rule + '\n' + fact}]}
    original = report()
    review = original['decision_reviews'][0]
    review['original_premise'] = 'The current attached package makes the contact field inapplicable.'
    review['opposite_hypothesis'].update(
        id='contact', interpretation='The contact field must be filled in the current package.')
    original['candidate_hypotheses'][0].update(
        id='contact', statement='The contact field must be filled in the current package.',
        evidence=[rule, fact], expected_decision_change='Populate the contact field if applicable.')
    proof = review['opposite_hypothesis']['refutation_check']
    quotes = [{'source_kind': 'observed_source', 'quote': rule},
              {'source_kind': 'observed_source', 'quote': fact}]
    proof['decisive_counterevidence'] = quotes
    proof['premise_boundary_check']['alternative_premise'] = (
        'The contact field is required independently of the attachment state.')
    proof['premise_boundary_check']['boundary_evidence'] = quotes
    proof['exclusion_basis'] = {
        'kind': 'explicit_source_rule', 'depends_on_silence': False,
        'source_quotes': quotes, 'implication': 'The observed attachment makes the blank applicable.'}
    proof['rule_applicability'] = {
        'conditional': True, 'rule_quotes': quotes[:1],
        'conditions': [{
            'statement': 'The form is attached to the registered record.',
            'status': 'established', 'basis': 'observed_state',
            'evidence': quotes[1:], 'can_be_false_with_same_observations': False,
            'reason': 'The tool inspected the actual package and observed this attachment.'}]}
    return original, data


def test_observed_applicability_preserves_a_real_conditional_exception():
    original, data = conditional_rule_report()
    checked = validate_refutations(original, data)
    assert checked['candidate_hypotheses'][0]['hypothesis_status'] == 'REFUTED'
    assert candidate_validation_queue(checked, []) == []


@pytest.mark.parametrize('change', [
    {'basis': 'interpretation'},
    {'status': 'unresolved'},
    {'can_be_false_with_same_observations': True},
    {'can_be_false_with_same_observations': None},
    {'evidence': []},
    {'evidence': [{'source_kind': 'observed_source', 'quote': 'Unobserved package state.'}]},
])
def test_unproved_applicability_keeps_the_alternative_pending(change):
    original, data = conditional_rule_report()
    proof = original['decision_reviews'][0]['opposite_hypothesis']['refutation_check']
    proof['rule_applicability']['conditions'][0].update(change)
    checked = validate_refutations(original, data)
    assert checked['candidate_hypotheses'][0]['hypothesis_status'] == 'UNRESOLVED'
    assert candidate_validation_queue(checked, [])[0]['id'] == 'contact'
    assert original['candidate_hypotheses'][0]['hypothesis_status'] == 'REFUTED'


def test_quoting_the_conditional_rule_cannot_also_prove_its_antecedent():
    original, data = conditional_rule_report()
    applicability = original['decision_reviews'][0]['opposite_hypothesis'][
        'refutation_check']['rule_applicability']
    applicability['conditions'][0]['evidence'] = deepcopy(applicability['rule_quotes'])
    checked = validate_refutations(original, data)
    assert checked['candidate_hypotheses'][0]['hypothesis_status'] == 'UNRESOLVED'
    assert 'rule_text_alone_does_not_establish_condition' in checked['refutation_validation'][0]['errors']


def test_rule_based_refutation_without_applicability_check_stays_pending():
    original, data = conditional_rule_report()
    del original['decision_reviews'][0]['opposite_hypothesis']['refutation_check']['rule_applicability']
    checked = validate_refutations(original, data)
    assert checked['candidate_hypotheses'][0]['hypothesis_status'] == 'UNRESOLVED'
    assert 'missing_rule_applicability' in checked['refutation_validation'][0]['errors']


def test_unconditional_explicit_rule_needs_no_invented_condition():
    original = report()
    proof = original['decision_reviews'][0]['opposite_hypothesis']['refutation_check']
    proof['exclusion_basis']['kind'] = 'explicit_source_rule'
    proof['rule_applicability'] = {'conditional': False, 'conditions': []}
    checked = validate_refutations(original, DATA)
    assert checked['candidate_hypotheses'][0]['hypothesis_status'] == 'REFUTED'


def test_unspecified_delivery_condition_is_not_a_proven_refutation():
    data = {'instruction': 'Save the completed document in the workspace.',
            'events': [{'kind': 'program', 'stdout':
                        'Original document is empty; a completed copy exists in the workspace.'}]}
    original = report()
    review = original['decision_reviews'][0]
    review['original_premise'] = 'A completed copy always satisfies delivery.'
    proof = review['opposite_hypothesis']['refutation_check']
    quotes = [{'source_kind': 'task_requirement', 'quote': data['instruction']},
              {'source_kind': 'observed_source', 'quote': data['events'][0]['stdout']}]
    proof['decisive_counterevidence'] = quotes
    proof['premise_boundary_check']['boundary_evidence'] = quotes
    proof['exclusion_basis'] = {
        'kind': 'absence_of_requirement', 'depends_on_silence': True,
        'source_quotes': quotes,
        'implication': 'The task does not explicitly demand editing the original document.'}
    checked = validate_refutations(original, data)
    assert checked['candidate_hypotheses'][0]['hypothesis_status'] == 'UNRESOLVED'
    assert 'no_positive_exclusion_basis' in checked['refutation_validation'][0]['errors']
    assert 'exclusion_depends_on_silence' in checked['refutation_validation'][0]['errors']


def test_answer_only_reversal_cannot_refute_when_premise_was_not_challenged():
    original = report()
    check = original['decision_reviews'][0]['opposite_hypothesis']['refutation_check']
    del check['premise_boundary_check']
    checked = validate_refutations(original, DATA)
    assert checked['candidate_hypotheses'][0]['hypothesis_status'] == 'UNRESOLVED'
    assert 'missing_premise_boundary_check' in checked['refutation_validation'][0]['errors']


def test_same_premise_dressed_as_opposite_answer_cannot_refute():
    original = report()
    check = original['decision_reviews'][0]['opposite_hypothesis']['refutation_check']
    check['premise_boundary_check']['alternative_premise'] = (
        original['decision_reviews'][0]['original_premise'])
    checked = validate_refutations(original, DATA)
    assert checked['candidate_hypotheses'][0]['hypothesis_status'] == 'UNRESOLVED'
    assert 'alternative_premise_not_distinct' in checked['refutation_validation'][0]['errors']


@pytest.mark.parametrize('change', [
    {'coexistence_possible': True},
    {'coexistence_possible': None},
    {'relies_on_disputed_premise': True},
    {'decisive_counterevidence': []},
    {'decisive_counterevidence': [{'source_kind': 'observed_source', 'quote': 'No such source exists.'}]},
    {'decisive_counterevidence': [{'source_kind': 'memory', 'quote': DATA['instruction']}]},
    {'decisive_counterevidence': [{'source_kind': 'prior_attribution', 'quote': DATA['instruction']}]},
    {'decisive_counterevidence': [{'source_kind': 'agent_inference', 'quote': DATA['instruction']}]},
])
def test_incomplete_or_circular_refutation_stays_pending_not_supported(change):
    original = report()
    original['decision_reviews'][0]['opposite_hypothesis']['refutation_check'].update(change)
    checked = validate_refutations(original, DATA)
    opposite = checked['decision_reviews'][0]['opposite_hypothesis']
    queued = candidate_validation_queue(checked, [])
    assert opposite['hypothesis_status'] == 'UNRESOLVED'
    assert queued[0]['hypothesis_status'] == 'UNRESOLVED'
    assert queued[0]['unresolved_facts']
    assert original['candidate_hypotheses'][0]['hypothesis_status'] == 'REFUTED'


def test_verifier_agreement_alone_cannot_supply_primary_counterevidence():
    original = report()
    quote = 'The Verifier agrees that the preferred interpretation is mandatory.'
    original['decision_reviews'][0]['opposite_hypothesis']['refutation_check'][
        'decisive_counterevidence'] = [{'source_kind': 'observed_source', 'quote': quote}]
    data = {'instruction': DATA['instruction'],
            'events': [{'kind': 'verification', 'findings': quote, 'content': quote}]}
    checked = validate_refutations(original, data)
    assert checked['candidate_hypotheses'][0]['hypothesis_status'] == 'UNRESOLVED'


def test_attribution_model_sees_tool_output_but_not_verifier_judgments():
    data = {'instruction': DATA['instruction'], 'previous_diagnoses': [{'reason': 'Earlier guess'}],
            'events': [DATA['events'][0],
                       {'kind': 'look', 'observation': 'Visual reader thinks the PNG is fine.',
                        'path': '/tmp/output.png'},
                       {'kind': 'verification', 'verdict': 'pass',
                        'findings': 'The PNG meets the PDF request.',
                        'requirement_evidence': {'reason': 'The PNG meets the PDF request.'},
                        'investigation_observations': ['The only saved deliverable has PNG format.']}]}
    packet = source_only_attribution_input(data)
    assert 'previous_diagnoses' not in packet
    assert 'findings' not in packet['events'][2]
    assert 'requirement_evidence' not in packet['events'][2]
    assert 'observation' not in packet['events'][1]
    assert packet['events'][2]['investigation_observations'] == [DATA['events'][0]['stdout']]
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    model.json = Mock(return_value=report())
    model.route_attribution('Classify.', data)
    sent = model.json.call_args.args[1]
    assert sent['events'] == packet['events']


def test_visual_reader_or_verifier_prose_cannot_anchor_a_refutation():
    original = report()
    quote = 'The reviewer says a PNG is acceptable as a PDF.'
    check = original['decision_reviews'][0]['opposite_hypothesis']['refutation_check']
    check['decisive_counterevidence'] = [
        {'source_kind': 'observed_source', 'quote': quote}]
    data = {'instruction': DATA['instruction'], 'events': [
        {'kind': 'look', 'observation': quote},
        {'kind': 'verification', 'findings': quote,
         'investigation_observations': ['The only saved deliverable has PNG format.']}]}
    checked = validate_refutations(original, data)
    assert checked['candidate_hypotheses'][0]['hypothesis_status'] == 'UNRESOLVED'
    assert 'counterevidence_not_anchored_in_primary_input' in checked['refutation_validation'][0]['errors']


def test_explicit_source_reading_report_survives_filter_without_reviewer_verdict():
    event = {'kind': 'look', 'iters': 3, 'question': 'Read the source label.',
             'source_observation': 'The label appears to read: Example.',
             'observation': 'The output is correct.', 'verdict': 'pass'}
    packet = source_only_attribution_input({'instruction': 'Translate the source.', 'events': [event]})
    assert packet['events'][0]['source_observation'] == event['source_observation']
    assert 'observation' not in packet['events'][0]
    assert 'verdict' not in packet['events'][0]
    assert 'fallible reported observation' in packet['evidence_boundary']
    assert source_only_attribution_input(packet)['events'] == packet['events']


def test_source_reading_report_alone_cannot_supply_decisive_counterevidence():
    original = report()
    quote = 'The reader reports that the alternative is impossible.'
    original['decision_reviews'][0]['opposite_hypothesis']['refutation_check'][
        'decisive_counterevidence'] = [{'source_kind': 'observed_source', 'quote': quote}]
    packet = source_only_attribution_input({'instruction': DATA['instruction'],
        'events': [{'kind': 'look', 'source_observation': quote}]})
    checked = validate_refutations(original, packet)
    assert checked['candidate_hypotheses'][0]['hypothesis_status'] == 'UNRESOLVED'


def test_bare_refutation_with_no_proof_cannot_silently_remove_an_alternative():
    original = report()
    del original['decision_reviews'][0]['opposite_hypothesis']['refutation_check']
    checked = validate_refutations(original, DATA)
    assert candidate_validation_queue(checked, [])[0]['id'] == 'format'
    assert 'missing_refutation_check' in checked['refutation_validation'][0]['errors']


def test_unresolved_claim_without_a_trial_plan_does_not_get_an_invented_action():
    original = report()
    del original['decision_reviews'][0]['opposite_hypothesis']['refutation_check']
    del original['candidate_hypotheses'][0]['validation_plan']
    checked = validate_refutations(original, DATA)
    assert checked['candidate_hypotheses'][0]['hypothesis_status'] == 'UNRESOLVED'
    assert candidate_validation_queue(checked, []) == []


def test_downgraded_refutation_reaches_the_existing_generation_planner():
    original = report()
    original['decision_reviews'][0]['opposite_hypothesis']['refutation_check']['coexistence_possible'] = True
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    model.json = Mock(side_effect=[deepcopy(original), {'selected_candidate_id': 'format',
        'layer': 'skill', 'confidence': .8, 'prediction': 'Test the pending alternative.'}])
    routed, checked = model.route_attribution('Classify the selected method.', DATA)
    assert model.json.call_count == 2  # existing analysis + planning, no extra model
    assert routed['selected_hypothesis']['hypothesis_status'] == 'UNRESOLVED'
    assert checked['refutation_validation']
