"""Generated Memory must carry source-grounded knowledge, not free-floating advice."""
from unittest.mock import Mock

import pytest

from mam.adapters import MemoryAdapter, ModelAdapter
from mam.budget import BudgetController
from mam.debug_comparison import current_router_prompt
from mam.types import MAMConfig


EVENTS = [{'kind': 'observation', 'stdout': 'The award is calculated from the published rate.'}]
CANDIDATE = {
    'name': 'Use source-defined decision rules',
    'applicability': 'Forms with a source-defined award rule.',
    'lesson': 'An award based on a published rate is determined by its stated inputs.',
    'causal_model': 'The rate rule determines the award; assuming it follows unrelated costs changes the evidence needed.',
    'source_basis': ['The award is calculated from the published rate.'],
    'boundary': 'An actual-cost policy requires evidence of the actual cost instead.',
    'predicted_change': 'The reviewer checks the stated rate inputs before asking for cost evidence.',
    'procedure': ['Read the source rule and apply its named inputs.'],
    'checks': ['Check that the selected rule is the one governing this form.'],
    'avoid': ['Do not substitute a familiar payment workflow for the written rule.'],
}


def revise(value):
    model = Mock()
    model.json.return_value = value
    return MemoryAdapter(model).revise('Complete the form.',
                                       {'layer': 'memory'}, EVENTS, None)


def test_causal_memory_keeps_exact_source_basis():
    assert 'MEMORY.json' in revise(dict(CANDIDATE))


def test_memory_cannot_invent_source_quote():
    candidate = dict(CANDIDATE, source_basis=[
        'The award is calculated from the published rate.',
        'No such clause was observed.'])
    with pytest.raises(ValueError, match='source_basis'):
        revise(candidate)


def test_rendered_bold_quote_is_saved_as_the_exact_original_span():
    import json
    raw = 'The **award is calculated** from the published rate.'
    model = Mock()
    model.json.return_value = dict(CANDIDATE, source_basis=[EVENTS[0]['stdout']])
    files = MemoryAdapter(model).revise('Complete the form.', {'layer': 'memory'},
                                       [{'stdout': raw}], None)
    saved = json.loads(files['MEMORY.json'])
    assert saved['source_basis'] == [raw]
    assert saved['lesson'] == CANDIDATE['lesson']
    assert saved['source_quote_format_repairs'][0]['rendered_quote'] == EVENTS[0]['stdout']


def test_rendered_quote_matching_does_not_change_a_fact():
    model = Mock()
    model.json.return_value = dict(CANDIDATE, source_basis=[
        'The award is calculated from the annual rate.'])
    with pytest.raises(ValueError, match='unsupported quote'):
        MemoryAdapter(model).revise('Complete the form.', {'layer': 'memory'},
            [{'stdout': 'The **award is calculated** from the published rate.'}], None)


def test_original_instruction_is_an_authoritative_memory_source():
    model = Mock()
    model.json.return_value = dict(CANDIDATE)
    files = MemoryAdapter(model).revise(
        EVENTS[0]['stdout'], {'layer': 'memory'}, [], None)
    assert 'MEMORY.json' in files


def test_exact_source_quote_can_be_escaped_in_tool_json():
    import json
    quote = 'The award is calculated from the published rate.\nActual costs use another rule.'
    model = Mock()
    model.json.return_value = dict(CANDIDATE, source_basis=[quote])
    files = MemoryAdapter(model).revise('Complete the form.', {'layer': 'memory'},
        [{'stdout': json.dumps({'document_text': quote})}], None)
    assert json.loads(files['MEMORY.json'])['source_basis'] == [quote]


def test_verifier_conclusion_alone_is_not_memory_source_basis():
    model = Mock()
    model.json.return_value = dict(CANDIDATE,
                                   source_basis=['The verifier thinks the award was wrong.'])
    events = EVENTS + [{'kind': 'verification',
                        'findings': 'The verifier thinks the award was wrong.'}]
    with pytest.raises(ValueError, match='source_basis'):
        MemoryAdapter(model).revise('Complete the form.',
                                    {'layer': 'memory'}, events, None)


def test_memory_can_decline_unsupported_knowledge():
    with pytest.raises(ValueError, match='evidence insufficient'):
        revise({'status': 'insufficient_knowledge_evidence',
                'reason': 'Only an uninspected source remains.'})


def test_router_contract_is_mechanism_general():
    prompt = current_router_prompt()
    assert 'source-defined causal rule' in prompt
    assert 'Only when attribution remains unresolved' in prompt
    assert 'Classify EACH distinct conclusion' in prompt
    assert 'without giving any class automatic priority' in prompt
    assert 'Receipts Provided' not in prompt
    assert 'Lump-Sum' not in prompt


def test_attribution_is_output_before_its_layer_is_classified():
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    first = {'attribution_result': 'The award follows the published rate.',
             'source_basis': ['The award is calculated from the published rate.'],
             'unresolved_facts': [], 'candidate_application': 'Already applied.',
             'reason': 'The source specifies the rule.'}
    second = {'layer': 'memory', 'confidence': .9, 'reason': 'Business knowledge.',
              'evidence': first['source_basis'], 'prediction': 'Reuse the rule.'}
    model.json = Mock(side_effect=[first, second])
    result, attribution = model.route_attribution(current_router_prompt(),
        {'instruction': 'Complete the form.', 'events': EVENTS})
    assert attribution is first
    assert result['attribution_result'] == first['attribution_result']
    assert [call.args[2] for call in model.json.call_args_list] == [
        'mam_attribution', 'mam_router']
    assert model.json.call_args_list[1].args[1]['attribution'] is first
    assert result['attribution'] is first


def test_classifier_cannot_replace_the_attribution_forwarded_to_generation():
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    first = {'attribution_result': 'A local formatting choice was treated as mandatory.',
             'source_basis': ['The award is calculated from the published rate.'],
             'interpretation_checks': [{'support': 'unsupported'}]}
    model.json = Mock(side_effect=[first, {
        'layer': 'skill', 'attribution_result': 'A different cause invented at stage two.'}])
    routed, attribution = model.route_attribution('Classify the mechanism.', {'events': EVENTS})
    assert routed['attribution_result'] == first['attribution_result']
    assert routed['attribution'] is attribution is first


def test_unresolved_attribution_never_reaches_classification_or_learning():
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    first = {'attribution_status': 'UNRESOLVED', 'attribution_result': '',
             'source_basis': [], 'verification_plan': 'Inspect the named source.'}
    model.json = Mock(return_value=first)
    routed, attribution = model.route_attribution('Classify the mechanism.', {
        'events': EVENTS})
    assert attribution is first
    assert routed['layer'] == 'none'
    assert routed['confidence'] == 0.0
    assert routed['prediction'] == ''
    assert routed['actor_feedback'] == 'Inspect the named source.'
    model.json.assert_called_once()
    assert 'Decide whether the existing evidence settles the choice' in model.json.call_args.args[0]


def pending_candidate():
    return {
        'id': 'equipment_suitability',
        'statement': 'The selected equipment may not meet the requested operating conditions.',
        'hypothesis_status': 'UNRESOLVED',
        'decision_iters': [3],
        'evidence': ['The enclosure is water-resistant; temperature limits are not listed.'],
        'expected_decision_change': 'Keep the suitability decision open until the operating limit is checked.',
        'unresolved_facts': ['The approved operating temperature.'],
        'validation_plan': {
            'action': 'Read the operating-temperature specification for the selected model.',
            'supports_if': 'The approved range excludes the required temperature.',
            'refutes_if': 'The approved range covers the required temperature and the other requirements are met.',
        },
    }


def test_pending_candidate_enters_conditional_trial_without_becoming_confirmed_knowledge():
    candidate = pending_candidate()
    first = {'attribution_status': 'UNRESOLVED', 'attribution_result': '',
             'source_basis': candidate['evidence'], 'candidate_hypotheses': [candidate],
             'verification_plan': 'Inspect the relevant operating specification.'}
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    model.json = Mock(side_effect=[first, {
        'selected_candidate_id': candidate['id'], 'layer': 'skill', 'confidence': .8,
        'reason': 'Test the documented operating limit.',
        'prediction': 'Inspect the relevant specification before selecting equipment.',
        'actor_feedback': 'Test the operating limit; do not assume it is inadequate.'}])
    routed, attribution = model.route_attribution('Classify the mechanism.', {'events': EVENTS})
    assert routed['attribution'] is attribution is first
    assert attribution['candidate_hypotheses'][0] is candidate
    assert candidate['hypothesis_status'] == 'UNRESOLVED'
    assert routed['layer'] == 'skill'
    assert routed['candidate_trial']
    assert routed['selected_hypothesis']['hypothesis_status'] == 'UNRESOLVED'
    assert routed['attribution_result'] == candidate['statement']
    assert model.json.call_args_list[1].args[1]['selected_hypothesis']['id'] == candidate['id']
    assert 'not proof of a root cause' in model.json.call_args_list[1].args[0]


def test_supported_generation_does_not_discard_a_separate_pending_candidate():
    pending = pending_candidate()
    supported = {'id': 'explicit_rule_ignored', 'statement': 'An explicit rule was ignored.',
                 'hypothesis_status': 'SUPPORTED', 'expected_decision_change': 'Apply the explicit rule.',
                 'evidence': [EVENTS[0]['stdout']]}
    first = {'attribution_status': 'SUPPORTED',
             'attribution_result': supported['statement'],
             'source_basis': supported['evidence'],
             'candidate_hypotheses': [supported, pending]}
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    model.json = Mock(side_effect=[first, {'layer': 'memory', 'confidence': .9,
        'selected_candidate_id': supported['id'],
        'prediction': 'Apply the explicit rule.', 'actor_feedback': 'Test the supported correction.'}])
    routed, _ = model.route_attribution('Classify the mechanism.', {'events': EVENTS})
    assert routed['candidate_trial']
    assert routed['attribution'] is first
    assert routed['actor_feedback'].startswith('Selected attribution candidate: An explicit rule was ignored.')
    assert 'Required decision change: Apply the explicit rule.' in routed['actor_feedback']
    assert routed['hypothesis_queue'][1]['validation_plan'] == pending['validation_plan']
    assert pending['hypothesis_status'] == 'UNRESOLVED'
    assert 'Other queue entries remain deferred' in model.json.call_args_list[1].args[0]


def test_untried_pending_hypothesis_remains_when_previously_validated_supported_one_is_excluded():
    from mam.attribution import candidate_validation_queue
    pending = pending_candidate()
    old = {**pending_candidate(), 'id': 'previous_decision', 'hypothesis_status': 'SUPPORTED',
           'statement': 'An older interpretation might be wrong.'}
    first = {'attribution_status': 'SUPPORTED', 'attribution_result': old['statement'],
             'source_basis': old['evidence'], 'candidate_hypotheses': [old, pending]}
    history = [{'trial_id': 'earlier_trial', 'candidate_id': old['id'],
                'execution_started': True, 'status': 'completed'}]
    queue = candidate_validation_queue(first, history)
    assert [row['id'] for row in queue] == [pending['id']]
    assert [row['prior_validation_count'] for row in queue] == [0]
    assert first['candidate_hypotheses'][0] is old
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    model.json = Mock(side_effect=[first, {
        'selected_candidate_id': pending['id'], 'layer': 'skill', 'confidence': .7,
        'reason': 'Test the untried operating-limit question.',
        'prediction': 'Check the operating limit and change the selection if needed.'}])
    routed, attribution = model.route_attribution('Classify.', {
        'events': EVENTS, 'candidate_validation_history': history})
    assert routed['selected_hypothesis']['id'] == pending['id']
    assert routed['attribution_result'] == pending['statement']
    assert routed['attribution'] is attribution
    assert attribution['candidate_hypotheses'] is first['candidate_hypotheses']
    assert attribution['validation_history_exclusions'][0]['candidate_id'] == old['id']
    assert routed['selected_hypothesis']['hypothesis_status'] == 'UNRESOLVED'


def test_analysis_or_generation_alone_does_not_count_as_a_validation():
    from mam.attribution import candidate_validation_queue
    candidate = pending_candidate()
    first = {'candidate_hypotheses': [candidate]}
    history = [{'trial_id': 'analysis_only', 'candidate_id': candidate['id'],
                'status': 'generated', 'execution_started': False}]
    assert candidate_validation_queue(first, history)[0]['prior_validation_count'] == 0


def test_only_real_prior_trial_references_can_exclude_a_candidate():
    from mam.attribution import candidate_validation_queue
    candidate = {**pending_candidate(), 'prior_trial_ids': ['invented', 'real_test']}
    history = [{'trial_id': 'real_test', 'candidate_id': 'earlier_identifier',
                'validation_performed': True}]
    skipped = []
    assert candidate_validation_queue({'candidate_hypotheses': [candidate]}, history,
                                       skipped=skipped) == []
    assert skipped[0]['prior_trial_ids'] == ['real_test']
    assert skipped[0]['prior_validation_count'] == 1


def test_generation_planner_cannot_skip_to_an_already_tested_hypothesis():
    candidate = pending_candidate()
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    model.json = Mock(return_value={'selected_candidate_id': 'another_hypothesis',
        'layer': 'memory', 'prediction': 'Repeat an old test.'})
    with pytest.raises(ValueError, match='changed the prioritized hypothesis'):
        model.classify_candidate_hypothesis({}, {}, [candidate])


def test_generation_context_contains_only_the_selected_causal_interpretation():
    from mam.attribution import selected_generation_diagnosis
    selected = pending_candidate()
    deferred = {**pending_candidate(), 'id': 'deferred',
                'statement': 'An unrelated eligibility interpretation.'}
    original = {'selected_hypothesis': selected, 'hypothesis_queue': [selected, deferred],
                'attribution': {'attribution_result': deferred['statement']},
                'attribution_result': selected['statement']}
    scoped = selected_generation_diagnosis(original)
    assert scoped['attribution']['attribution_result'] == selected['statement']
    assert scoped['attribution']['attribution_status'] == 'UNRESOLVED'
    assert deferred['statement'] not in str(scoped)
    assert scoped['deferred_hypothesis_ids'] == ['deferred']
    assert original['attribution']['attribution_result'] == deferred['statement']


def test_generation_context_retains_coverage_without_deferred_repair_claims():
    from mam.attribution import selected_generation_diagnosis
    selected = pending_candidate()
    deferred = {**pending_candidate(), 'id': 'deferred',
                'statement': 'A second field has a particular correct answer.'}
    original = {'selected_hypothesis': selected, 'hypothesis_queue': [selected, deferred],
                'attribution': {
                    'candidate_hypotheses': [selected, deferred],
                    'coverage_checks': [
                        {'field_or_section': 'A field', 'source_quote': 'Source wording',
                         'artifact_quote': 'Saved wording', 'status': 'deviates',
                         'reason': 'The saved field adds another section.',
                         'suggested_repair': deferred['statement']}],
                }}
    scoped = selected_generation_diagnosis(original)
    assert scoped['source_to_artifact_coverage'] == [{
        'field_or_section': 'A field', 'source_quote': 'Source wording',
        'artifact_quote': 'Saved wording', 'status': 'deviates',
        'reason': 'The saved field adds another section.'}]
    assert deferred['statement'] not in str(scoped)


@pytest.mark.parametrize('alteration', [
    {'evidence': []},
    {'unresolved_facts': []},
    {'validation_plan': {}},
])
def test_rejected_or_ungrounded_candidate_does_not_request_a_validation_trial(alteration):
    first = {'attribution_status': 'UNRESOLVED', 'attribution_result': '',
             'source_basis': [], 'verification_plan': 'No further justified action.',
             'candidate_hypotheses': [{**pending_candidate(), **alteration}]}
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    model.json = Mock(return_value=first)
    routed, _ = model.route_attribution('Classify the mechanism.', {'events': EVENTS})
    assert routed['actor_feedback'] == first['verification_plan']
    assert not routed.get('candidate_trial')
    model.json.assert_called_once()


def test_claimed_decision_error_requires_an_explicit_supported_choice():
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    first = {
        'attribution_status': 'SUPPORTED',
        'attribution_result': 'The agent used an unsupported restriction.',
        'source_basis': ['The award is calculated from the published rate.'],
        'local_decision': {
            'question': 'Which option belongs in the field?',
            'observed_choice': 'No',
            'supported_choice': '',
            'comparison': 'differs',
            'supporting_evidence': [],
            'rejected_interpretation': 'An unrelated cost rule applies.',
        },
    }
    model.json = Mock(return_value=first)
    routed, _ = model.route_attribution('Classify the mechanism.', {
        'events': EVENTS})
    assert routed['layer'] == 'none'
    model.json.assert_called_once()
    prompt = model.json.call_args.args[0]
    assert 'explicitly state the supported choice' in prompt
    assert 'Do not use a possible future check in place of a judgment' in prompt


def test_supported_trial_uses_generation_planner_instead_of_old_root_veto():
    first = {'attribution_status': 'SUPPORTED',
             'attribution_result': 'An unrelated cost rule displaced the published rate.',
             'source_basis': [EVENTS[0]['stdout']]}
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    model.json = Mock(side_effect=[first, {
        'layer': 'memory', 'confidence': .4, 'reason': 'Test a rule distinction.',
        'evidence': first['source_basis'], 'prediction': 'Use the stated rate inputs.'}])
    routed, attribution = model.route_attribution('OLD ROOT VETO PROMPT', {'events': EVENTS})
    assert routed['candidate_trial'] is True
    assert routed['layer'] == 'memory'
    assert routed['confidence'] == .4
    assert routed['attribution'] is attribution is first
    assert 'OLD ROOT VETO PROMPT' not in model.json.call_args.args[0]


def test_generation_planner_cannot_silently_cancel_supported_trial():
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    model.json = Mock(return_value={'layer': 'none', 'confidence': .9})
    with pytest.raises(ValueError, match='cannot veto'):
        model.classify_supported_attribution({'events': EVENTS}, {
            'attribution_status': 'SUPPORTED',
            'attribution_result': 'An unrelated cost rule displaced the published rate.'})


def test_unresolved_premise_cannot_be_admitted_by_generation_planner():
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    model.json = Mock()
    with pytest.raises(ValueError, match='supported first-stage finding'):
        model.classify_supported_attribution({'events': EVENTS}, {
            'attribution_status': 'UNRESOLVED', 'attribution_result': 'An untested guess.'})
    model.json.assert_not_called()


def test_known_external_fault_without_an_admitted_alternative_stays_external():
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    first = {'attribution_status': 'SUPPORTED',
             'attribution_result': 'The service returned a documented outage response.',
             'source_basis': ['Service temporarily unavailable.'],
             'candidate_hypotheses': []}
    model.json = Mock(side_effect=[first, {'layer': 'environment', 'confidence': .9}])
    result, _ = model.route_attribution('Classify the external fault.', {'events': []})
    assert result['layer'] == 'environment'
    assert not result.get('candidate_trial')
