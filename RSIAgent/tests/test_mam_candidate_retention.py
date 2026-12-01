from copy import deepcopy

import pytest

from mam.compatibility_checks import retain_candidate_registry
from mam.expert_attribution import merge_candidates, prepare_evidence


def setup_case():
    task = 'Save a monthly sales summary.'
    observation = 'Saved title: Monthly Overview'
    packet = prepare_evidence({'instruction': task, 'events': [
        {'kind': 'program', 'iters': 1, 'stdout': observation}]})
    row = {'id': 'title', 'statement': 'The saved title could name the report type.',
           'mechanism': 'A descriptive alternative may clarify use without changing data.',
           'hypothesis_status': 'UNRESOLVED', 'target_field': 'report.title',
           'requirement_quote': task, 'decision_iters': [1], 'evidence': [observation],
           'contrary_evidence': [], 'alternative_value': 'Monthly Sales Summary',
           'expected_decision_change': 'Trial the descriptive title.',
           'unresolved_facts': ['Whether the alternative improves recognition.'],
           'validation_plan': {'action': 'Change title on a reversible copy.',
                               'supports_if': 'The report remains accurate and easier to identify.',
                               'refutes_if': 'Meaning changes or recognition does not improve.'},
           'trial_priority': {'goal_impact': {'kind': 'unclear', 'requirement_quote': task,
                                              'reason': 'Report identification.'},
                              'trial_mode': 'single_value_edit', 'change_quote': 'Monthly Overview',
                              'source_quotes': [{'source_kind': 'observed_source', 'quote': observation}]}}
    return packet, row


@pytest.mark.parametrize('basis', ['current_correct', 'readable', 'convention', 'unknown_reader'])
def test_nondiscriminating_exclusion_cannot_remove_registered_candidate(basis):
    packet, row = setup_case()
    output = {'candidate_hypotheses': [row], 'exclusion_proposals': [{
        'candidate_id': 'title', 'basis': basis, 'specific_loss': 'The current title is usable.',
        'source_quotes': [{'source_kind': 'observed_source', 'quote': row['evidence'][0]}]}]}
    before = deepcopy(output)
    result = {'expert_id': 'compatibility', 'status': 'completed', 'output': output}
    candidates, rejected = merge_candidates([result], packet)
    assert output == before and not rejected and len(candidates) == 1
    assert candidates[0]['hypothesis_status'] == 'UNRESOLVED'
    report = result['candidate_retention']
    assert report['exclusions'][0]['status'] == 'not_justified'
    assert report['auto_excluded_candidates'] == 0


def test_quoted_exclusion_is_not_mistaken_for_independent_semantic_validation():
    packet, row = setup_case()
    output = {'candidate_hypotheses': [row], 'exclusion_proposals': [{
        'candidate_id': 'title', 'basis': 'function_loss',
        'specific_loss': 'The model claims the replacement loses a distinction.',
        'source_quotes': [{'source_kind': 'task_requirement', 'quote': packet['instruction']}]}]}
    normalized = retain_candidate_registry(output, packet)
    report = normalized['candidate_retention']
    assert report['exclusions'][0]['status'] == 'requires_independent_validation'
    assert report['semantic_refutation_verified'] is False
    assert len(normalized['candidate_hypotheses']) == 1


def test_registry_does_not_bypass_source_guards_or_invent_missing_candidates():
    packet, row = setup_case()
    row['evidence'] = ['Invented saved title.']
    candidates, rejected = merge_candidates([
        {'expert_id': 'compatibility', 'status': 'completed',
         'output': {'candidate_hypotheses': [row]}}], packet)
    assert not candidates and 'observation_not_anchored' in rejected[0]['reasons']
    output = {'candidate_hypotheses': [], 'comparison_records': [
        {'check_id': 'C2', 'decision': 'not_retained', 'alternative': 'Monthly Sales Summary',
         'observed_quote': 'Monthly Overview', 'reason': 'Current title is readable.'}]}
    normalized = retain_candidate_registry(output, packet)
    assert not normalized['candidate_hypotheses']
    assert len(normalized['candidate_retention']['registration_gaps']) == 1
