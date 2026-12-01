"""Constrained challenges are generated from premises, not the conclusion."""
import json

from mam.atomic_premise_probe import investigate_atomic_judgment_basis


def _run_case(tmp_path, findings, record_basis, selected, *, later_message='',
              task_instruction='Complete the requested task.'):
    run = tmp_path / 'run_1'
    (run / 'iter_2').mkdir(parents=True)
    record = run / 'iter_2' / 'verify2.json'
    record.write_text(json.dumps({'findings': findings}))
    (run / 'transcript.json').write_text(json.dumps({'messages': [
        {'role': 'user', 'content': 'TASK:\n' + task_instruction},
        {'role': 'user', 'content': 'PROGRAM OUTPUT (exit 0): Source observation January 1, 2026 and October 11, 2026'},
        {'role': 'user', 'content': 'Verifier report: ' + findings},
        {'role': 'user', 'content': later_message},
    ]}))

    def model(_prompt, _data, role):
        if role == 'mam_judgment_basis_from_verifier':
            return {'record_basis': record_basis,
                    'missing_from_record': [], 'search_queries': []}
        if role == 'mam_atomic_premise_selection':
            return selected
        if role == 'mam_atomic_premise_evidence_assessment':
            return {'assessments': []}
        raise AssertionError(role)

    return investigate_atomic_judgment_basis(
        'judgment', record, run, model, review_premises=False)


def test_two_date_operands_exclude_conclusion_and_future_history(tmp_path):
    findings = ('The invitation ends January 1, 2026 and the review date is '
                'October 11, 2026; therefore the invitation is already expired.')
    basis = [
        {'role': 'end', 'value': 'January 1, 2026', 'quote': 'January 1, 2026'},
        {'role': 'review', 'value': 'October 11, 2026', 'quote': 'October 11, 2026'},
        {'role': 'conclusion', 'value': 'expired', 'quote': 'already expired'},
    ]
    selected = {'conclusion_marker_quote': 'already expired', 'premises': [
        {'basis_index': 0, 'value_quote': 'January 1, 2026',
         'subject': 'invitation', 'attribute': 'end date',
         'challenge_kind': 'value', 'search_queries': ['January 1, 2026']},
        {'basis_index': 1, 'value_quote': 'October 11, 2026',
         'subject': 'task', 'attribute': 'review date',
         'challenge_kind': 'applicability', 'search_queries': ['October 11, 2026']},
        {'basis_index': 2, 'value_quote': 'already expired',
         'subject': 'invitation', 'attribute': 'status',
         'challenge_kind': 'value', 'search_queries': ['expired']},
    ], 'missing_operands': []}
    result = _run_case(tmp_path, findings, basis, selected,
                       later_message='January 1, 2026: later answer')
    assert result['status'] == 'ASSESSED'
    assert [x['basis_index'] for x in result['challenges']] == [0, 1]
    assert len(result['rejected_premises']) == 1
    assert result['decision_message_index'] == 2
    assert all(hit['message_index'] <= 2 for row in result['challenges']
               for hit in row['history_hits'])
    assert 'October 11, 2026' in result['challenges'][1]['counter_hypothesis']
    assert 'status' not in result['challenges'][0]['counter_hypothesis']
    assert all('expired' not in row['counter_hypothesis']
               for row in result['challenges'])


def test_non_date_comparison_uses_same_premise_mechanism(tmp_path):
    findings = 'Cart total is $100 and the spending limit is $80; the cart exceeds the limit.'
    basis = [
        {'role': 'total', 'value': '$100', 'quote': '$100'},
        {'role': 'limit', 'value': '$80', 'quote': '$80'},
        {'role': 'conclusion', 'value': 'exceeds', 'quote': 'exceeds the limit'},
    ]
    selected = {'conclusion_marker_quote': 'exceeds the limit', 'premises': [
        {'basis_index': 0, 'value_quote': '$100', 'subject': 'cart',
         'attribute': 'total', 'challenge_kind': 'value',
         'search_queries': ['Cart total']},
        {'basis_index': 1, 'value_quote': '$80', 'subject': 'purchase',
         'attribute': 'spending limit', 'challenge_kind': 'applicability',
         'search_queries': ['spending limit']},
    ], 'missing_operands': []}
    result = _run_case(tmp_path, findings, basis, selected)
    assert [x['basis_index'] for x in result['challenges']] == [0, 1]
    assert result['challenges'][0]['challenge_kind'] == 'value'
    assert result['challenges'][1]['challenge_kind'] == 'applicability'


def test_task_quote_is_fixed_and_mixed_basis_challenges_inference(tmp_path):
    findings = ('Please select a 6-month plan. Monthly products are distinct '
                'monthly offerings, not selectable 6-month terms.')
    basis = [
        {'role': 'task quote', 'value': '6-month plan',
         'quote': 'Please select a 6-month plan'},
        {'role': 'product interpretation', 'value': 'monthly offerings',
         'quote': 'Monthly products are distinct monthly offerings, not selectable 6-month terms.'},
    ]
    selected = {'conclusion_marker_quote': 'not selectable 6-month terms',
                'premises': [
                    {'basis_index': 0, 'value_quote': 'Please select a 6-month plan',
                     'subject': 'task', 'attribute': 'requested term',
                     'challenge_kind': 'value', 'search_queries': []},
                    {'basis_index': 1, 'value_quote': 'distinct monthly offerings',
                     'subject': 'monthly products', 'attribute': 'offering type',
                     'challenge_kind': 'value', 'search_queries': ['monthly offerings']},
                ], 'missing_operands': []}
    result = _run_case(tmp_path, findings, basis, selected,
                       task_instruction='Please select a 6-month plan.')
    assert [x['basis_index'] for x in result['challenges']] == [1]
    assert result['challenges'][0]['challenge_kind'] == 'inference'
    assert 'may not entail' in result['challenges'][0]['counter_hypothesis']
    assert len(result['rejected_premises']) == 1


def test_no_anchored_conclusion_does_not_generate_challenges(tmp_path):
    findings = 'A charge is $100; this bill is too high.'
    basis = [{'role': 'amount', 'value': '$100', 'quote': '$100'}]
    selected = {'conclusion_marker_quote': 'not in record', 'premises': [
        {'basis_index': 0, 'value_quote': '$100', 'subject': 'bill',
         'attribute': 'charge', 'challenge_kind': 'value',
         'search_queries': ['charge']},
    ], 'missing_operands': []}
    result = _run_case(tmp_path, findings, basis, selected)
    assert result['status'] == 'UNKNOWN'
    assert result['challenges'] == []


def test_generation_only_skips_legacy_search_and_assessment(tmp_path):
    run = tmp_path / 'run_1'
    (run / 'iter_2').mkdir(parents=True)
    record = run / 'iter_2' / 'verify2.json'
    record.write_text(json.dumps({'findings': 'End is January 1, 2026; it expired.'}))
    (run / 'transcript.json').write_text(json.dumps({'messages': [
        {'role': 'user', 'content': 'TASK:\nReview the document.'},
        {'role': 'user', 'content': 'Verifier: End is January 1, 2026; it expired.'},
    ]}))
    roles = []

    def model(_prompt, _packet, role):
        roles.append(role)
        if role == 'mam_judgment_basis_from_verifier':
            return {'record_basis': [{'role': 'end', 'value': 'January 1, 2026',
                                      'quote': 'January 1, 2026'}],
                    'missing_from_record': ['Original source not yet read'],
                    'search_queries': ['January 1, 2026']}
        if role == 'mam_atomic_premise_selection':
            return {'conclusion_marker_quote': 'expired',
                    'premises': [{'basis_index': 0,
                                  'value_quote': 'January 1, 2026',
                                  'subject': 'document', 'attribute': 'end',
                                  'challenge_kind': 'value',
                                  'search_queries': ['January 1, 2026']}],
                    'missing_operands': []}
        raise AssertionError('Legacy history assessment was called')

    result = investigate_atomic_judgment_basis(
        'Document expired', record, run, model, assess_history=False,
        review_premises=False)
    assert roles == ['mam_judgment_basis_from_verifier',
                     'mam_atomic_premise_selection']
    assert result['status'] == 'GENERATED'
    assert result['history_scope'] == 'not_searched'
    assert result['challenges'][0]['history_hits'] == []


def test_preinvestigation_judge_repairs_two_clipped_fields(tmp_path):
    findings = ('The candidate also recorded China as residency and no '
                'dependents based on assumptions it admits were not '
                'independently confirmed.')
    run = tmp_path / 'run_1'
    (run / 'iter_2').mkdir(parents=True)
    record = run / 'iter_2' / 'verify2.json'
    record.write_text(json.dumps({'findings': findings}))
    (run / 'transcript.json').write_text(json.dumps({'messages': [
        {'role': 'user', 'content': 'TASK:\nReview an application.'},
        {'role': 'user', 'content': findings},
    ]}))
    roles = []

    def model(_prompt, packet, role):
        roles.append(role)
        if role == 'mam_judgment_basis_from_verifier':
            return {'record_basis': [
                {'role': 'dependent', 'value': 'no dependents',
                 'quote': 'and no dependents'},
                {'role': 'basis', 'value': 'assumptions',
                 'quote': 'based on assumptions it admits were not independently confirmed.'},
            ], 'missing_from_record': [], 'search_queries': []}
        if role == 'mam_atomic_premise_selection':
            return {'conclusion_marker_quote': 'not independently confirmed',
                    'premises': [
                        {'basis_index': 0, 'value_quote': 'and no dependents',
                         'subject': 'candidate', 'attribute': 'dependents',
                         'challenge_kind': 'value', 'search_queries': []},
                        {'basis_index': 1, 'value_quote': 'based on assumptions',
                         'subject': 'candidate', 'attribute': 'basis',
                         'challenge_kind': 'value', 'search_queries': []},
                    ], 'missing_operands': []}
        if role == 'mam_atomic_premise_judge_review':
            assert packet['verifier_record'] == findings
            assert len(packet['proposed_premises']) == 2
            return {'review_status': 'COMPLETE',
                    'conclusion_marker_quote': 'not independently confirmed',
                    'shared_reason_quote': 'based on assumptions it admits were not independently confirmed',
                    'corrected_premises': [
                        {'judgment_quote': findings,
                         'premise_quote': 'China as residency',
                         'field_quote': 'residency', 'value_quote': 'China',
                         'verifier_basis_quotes': [
                             'based on assumptions it admits were not independently confirmed'],
                         'basis_gaps': ['Locate the alleged admission and examine task sources.'],
                         'subject': 'candidate', 'attribute': 'residency',
                         'challenge_kind': 'support', 'search_queries': []},
                        {'judgment_quote': findings,
                         'premise_quote': 'no dependents',
                         'field_quote': 'dependents',
                         'value_quote': 'no dependents',
                         'verifier_basis_quotes': [
                             'based on assumptions it admits were not independently confirmed'],
                         'basis_gaps': ['Locate the alleged admission and read the form question.'],
                         'subject': 'candidate', 'attribute': 'dependents',
                         'challenge_kind': 'support', 'search_queries': []},
                    ], 'initial_premise_reviews': [
                        {'proposal_index': 0, 'disposition': 'repaired',
                         'reason': 'clipped conjunction'},
                        {'proposal_index': 1, 'disposition': 'discarded',
                         'reason': 'reason, not a field value'},
                    ], 'uncovered_judgments': [], 'reason': 'two fields'}
        raise AssertionError(role)

    result = investigate_atomic_judgment_basis(
        findings, record, run, model, assess_history=False)
    assert roles == ['mam_judgment_basis_from_verifier',
                     'mam_atomic_premise_selection',
                     'mam_atomic_premise_judge_review']
    assert result['premise_review']['status'] == 'COMPLETE'
    assert [x['attribute'] for x in result['atomic_premises']] == [
        'residency', 'dependents']
    assert [x['basis']['quote'] for x in result['challenges']] == [
        'China as residency', 'no dependents']
    assert all('lacks independent support may be wrong' in
               x['counter_hypothesis'] for x in result['challenges'])
    assert all(x['basis']['verifier_basis_quotes'] for x in result['challenges'])


def test_preinvestigation_judge_uncertain_blocks_probes(tmp_path):
    findings = 'The candidate recorded two fields based on unconfirmed assumptions.'
    run = tmp_path / 'run_2'
    (run / 'iter_2').mkdir(parents=True)
    record = run / 'iter_2' / 'verify2.json'
    record.write_text(json.dumps({'findings': findings}))
    (run / 'transcript.json').write_text(json.dumps({'messages': [
        {'role': 'user', 'content': 'TASK:\nReview an application.'},
        {'role': 'user', 'content': findings},
    ]}))

    def model(_prompt, _packet, role):
        if role == 'mam_judgment_basis_from_verifier':
            return {'record_basis': [{'role': 'basis', 'value': 'unconfirmed assumptions',
                                      'quote': 'unconfirmed assumptions'}],
                    'missing_from_record': [], 'search_queries': []}
        if role == 'mam_atomic_premise_selection':
            return {'conclusion_marker_quote': 'unconfirmed assumptions',
                    'premises': [], 'missing_operands': ['Which two fields?']}
        if role == 'mam_atomic_premise_judge_review':
            return {'review_status': 'UNCERTAIN',
                    'uncovered_judgments': ['two fields'],
                    'corrected_premises': [], 'initial_premise_reviews': [],
                    'reason': 'The record does not name both fields.'}
        raise AssertionError(role)

    result = investigate_atomic_judgment_basis(
        findings, record, run, model, assess_history=False)
    assert result['status'] == 'UNKNOWN'
    assert result['premise_review']['status'] == 'UNKNOWN'
    assert result['challenges'] == []
