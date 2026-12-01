"""Check coverage, supplemental calls and preservation without hidden answers."""
from copy import deepcopy
import json

import pytest

from mam.compatibility_checks import CHECKS, coverage, prepare_request, review_items
from mam.expert_attribution import (complete_compatibility_review, prepare_evidence,
                                   expert_prompt, ExpertAttributionAdapter, EXPERTS)
from mam.budget import BudgetController
from mam.types import MAMConfig


def table_data():
    def snapshot(saved):
        values = {'A1': 'Name', 'B1': 'Amount', 'A2': 'Equipment', 'B2': 20}
        if saved:
            values.update(C1='Review', C2='Accepted', A3='License', B3=10,
                          C3='Accepted', A4='A source-supported explanation.')
        rows = [[{'cell': f'{col}{row}', 'value': values.get(f'{col}{row}'),
                  'type': 's' if isinstance(values.get(f'{col}{row}'), str) else 'n'}
                 for col in 'ABC'] for row in range(1, 5)]
        return json.dumps({'artifact': '/work/orders.xlsx (' + ('saved' if saved else 'template') + ')',
            'sheets': [{'name': 'Orders', 'rows': rows}]})
    return prepare_evidence({'instruction': 'Review requests and fill the supplied form.',
        'remaining': 100, 'events': [
            {'kind': 'program', 'iters': 1, 'stdout': snapshot(False)},
            {'kind': 'program', 'iters': 2, 'stdout': snapshot(True)}]})


def request(data=None):
    return prepare_request({'expert_id': 'compatibility', 'model': 'unused',
        'reasoning_effort': 'high', 'system': expert_prompt('compatibility'),
        'data': data if data is not None else table_data()})


def records(req):
    return [dict(item_id=item['item_id'], check_id=check,
        requirement_quote=req['data']['instruction'],
        artifact_location=item['artifact_location'],
        observed_quote=item['observed_quotes'][-1] if item['observed_quotes'] else None,
        alternative=None, decision='not_retained' if item['observed_quotes'] else 'needs_observation',
        reason='The requested review can justify this change; no defect established.', candidate_id=None)
        for item in req['compatibility_review_items'] for check in item['required_check_ids']]


def completed(rows, candidates=None):
    return {'expert_id': 'compatibility', 'status': 'completed', 'usage': [],
            'output': {'candidate_hypotheses': candidates or [],
                       'comparison_records': rows, 'audit_notes': []}}


def test_same_change_gets_independent_content_and_template_checks():
    data = table_data()
    untouched = deepcopy(data)
    req = request(data)
    assert data == untouched and req['data'] == data
    column = next(i for i in req['compatibility_review_items'] if i['kind'] == 'column_added')
    assert column['required_check_ids'] == ['C1', 'C5', 'C7']
    original_row = next(i for i in req['compatibility_review_items']
                        if i['kind'] == 'existing_record_changed')
    assert original_row['required_check_ids'] == ['C1', 'C7']
    note = next(i for i in req['compatibility_review_items']
                if i['artifact_location'].endswith('row 4'))
    assert 'C8' in note['required_check_ids']
    assert all(q in '\n'.join(e['stdout'] for e in data['events'])
               for item in req['compatibility_review_items'] for q in item['observed_quotes'])


def test_no_structural_claim_from_missing_or_partial_snapshots():
    data = table_data()
    one = deepcopy(data)
    one['events'] = one['events'][-1:]
    assert len(review_items(one)) == 1
    partial = json.loads(data['events'][-1]['stdout'])
    partial['sheets'][0]['rows'].pop()
    data['events'][-1]['stdout'] = json.dumps(partial)
    assert len(review_items(data)) == 1
    assert len(review_items({'events': [{'kind': 'look', 'source_observation': 'A column changed.'}]})) == 1


def test_one_passed_check_cannot_cover_template_or_another_object():
    req = request()
    rows = records(req)
    item = next(i for i in req['compatibility_review_items'] if i['kind'] == 'column_added')
    pair = (item['item_id'], 'C7')
    rows = [r for r in rows if (r['item_id'], r['check_id']) != pair]
    report = coverage(completed(rows)['output'], req['data'], req['compatibility_review_items'])
    assert report['missing'] == [{'item_id': pair[0], 'check_id': 'C7'}]
    assert not report['complete']


@pytest.mark.parametrize('field,value', [
    ('check_id', 'Approval usefulness'), ('check_id', []),
    ('observed_quote', 'An invented structure change.'),
    ('requirement_quote', 'Do not add any columns.'), ('reason', ''),
    ('decision', 'not_applicable'), ('decision', []),
    ('decision', 'retained')])
def test_unanchored_or_mismatched_record_cannot_claim_coverage(field, value):
    req = request()
    rows = records(req)
    row = next(r for r in rows if r['item_id'] != 'submission' and r['check_id'] == 'C7')
    row[field] = value
    report = coverage(completed(rows)['output'], req['data'], req['compatibility_review_items'])
    assert report['missing'] and report['invalid_records']


def test_legitimate_structure_change_can_pass_without_a_candidate():
    req = request()
    report = coverage(completed(records(req))['output'], req['data'], req['compatibility_review_items'])
    assert report['complete'] and not report['invalid_records']
    assert report['semantic_correctness_verified'] is False


def test_pairing_can_quote_related_cell_in_same_readback():
    req = request()
    rows = records(req)
    item = next(i for i in req['compatibility_review_items'] if i['kind'] == 'column_added')
    row = next(r for r in rows if r['item_id'] == item['item_id'] and r['check_id'] == 'C5')
    row['observed_quote'] = '"cell": "C2", "value": "Accepted"'
    assert coverage(completed(rows)['output'], req['data'], req['compatibility_review_items'])['complete']
    req['data']['events'].append({'kind': 'program', 'stdout': 'Unrelated artifact assertion'})
    row['observed_quote'] = 'Unrelated artifact assertion'
    assert not coverage(completed(rows)['output'], req['data'], req['compatibility_review_items'])['complete']


def test_inapplicable_general_check_need_not_invent_a_task_requirement():
    req = request()
    rows = records(req)
    row = next(r for r in rows if r['item_id'] == 'submission' and r['check_id'] == 'C4')
    row.update(decision='not_applicable', requirement_quote=None, observed_quote=None,
               reason='No option or numbering requirement applies to this table.')
    assert coverage(completed(rows)['output'], req['data'], req['compatibility_review_items'])['complete']


def test_application_row_quote_links_only_to_equal_saved_row_values():
    req = request()
    rows = records(req)
    item = next(i for i in req['compatibility_review_items'] if i['artifact_location'].endswith('row 3'))
    row = next(r for r in rows if r['item_id'] == item['item_id'] and r['check_id'] == 'C5')
    req['data']['events'].append({'kind': 'program',
        'stdout': "Readback: ['License', 10, 'Accepted']\nOther: ['Other', 10, 'Accepted']"})
    row['observed_quote'] = "['License', 10, 'Accepted']"
    assert coverage(completed(rows)['output'], req['data'], req['compatibility_review_items'])['complete']
    row['observed_quote'] = "['Other', 10, 'Accepted']"
    assert not coverage(completed(rows)['output'], req['data'], req['compatibility_review_items'])['complete']


def test_only_missing_pair_is_supplemented_and_existing_candidates_survive(tmp_path):
    req = request()
    rows = records(req)
    missing = rows.pop()
    original_candidate = {'id': 'existing', 'statement': 'Previously grounded issue.'}
    initial = completed(rows, [original_candidate])
    untouched = deepcopy(initial)
    calls = []
    def worker(repair, timeout, root):
        calls.append(repair)
        assert repair['data']['coverage_completion']['missing_pairs'] == [
            {'item_id': missing['item_id'], 'check_id': missing['check_id']}]
        assert repair['data']['events'] == req['data']['events']
        assert repair['expert_id'] == 'compatibility'
        return completed([missing])
    budget = BudgetController(MAMConfig())
    budget.charge_call()
    result = complete_compatibility_review(req, initial, 30, tmp_path, worker=worker, budget=budget)
    assert initial == untouched and len(calls) == 1
    assert result['compatibility_coverage']['complete']
    assert result['output']['candidate_hypotheses'] == [original_candidate]
    assert budget.calls == 2 and len(budget.records) == 1


def test_completion_continues_while_progressing_without_a_fixed_retry_quota(tmp_path):
    req = request()
    rows = records(req)
    missing = rows[-4:]
    initial = completed(rows[:-4])
    calls = []
    def worker(repair, timeout, root):
        row = missing[len(calls)]
        calls.append(repair)
        return completed([row])
    result = complete_compatibility_review(req, initial, 30, tmp_path, worker=worker)
    assert len(calls) == 4 and result['compatibility_coverage']['complete']


@pytest.mark.parametrize('mode', ['no_progress', 'exception'])
def test_failed_completion_reports_incomplete_coverage_without_dropping_candidates(tmp_path, mode):
    req = request()
    old = {'id': 'keep', 'statement': 'A valid earlier candidate.'}
    calls = []
    def worker(repair, timeout, root):
        calls.append(repair)
        if mode == 'exception':
            raise RuntimeError('Transport failed')
        return completed([])
    result = complete_compatibility_review(req, completed([], [old]), 30, tmp_path, worker=worker)
    assert len(calls) == 1 and result['output']['candidate_hypotheses'] == [old]
    report = result['compatibility_coverage']
    assert not report['complete'] and report['stop_reason'] in (
        'completion_failed', 'no_coverage_progress')


def test_existing_budget_unavailable_does_not_start_completion(tmp_path):
    req = request()
    req['data']['remaining'] = 0
    def worker(*args):
        raise AssertionError('Must not start another call')
    result = complete_compatibility_review(req, completed([]), 30, tmp_path,
        worker=worker, budget=BudgetController(MAMConfig()))
    assert result['compatibility_coverage']['stop_reason'] == 'existing_budget_unavailable'


@pytest.mark.parametrize('missing_check', ['C7', 'C9'])
def test_production_adapter_only_recalls_fifth_expert_for_missing_pair(tmp_path, missing_check):
    from types import SimpleNamespace
    data = table_data()
    calls = []
    pending = []
    def worker(req, timeout, root):
        calls.append(deepcopy(req))
        if req['expert_id'] != 'compatibility':
            return {'expert_id': req['expert_id'], 'status': 'completed',
                    'usage': [], 'output': {'candidate_hypotheses': []}}
        if 'coverage_completion' in req['data']:
            assert req['data']['coverage_completion']['missing_pairs'] == [
                {'item_id': pending[0]['item_id'], 'check_id': missing_check}]
            return completed(pending)
        rows = records(req)
        kind = 'submission' if missing_check == 'C9' else 'column_added'
        item = next(i for i in req['compatibility_review_items'] if i['kind'] == kind)
        pending.append(next(r for r in rows if r['item_id'] == item['item_id']
                            and r['check_id'] == missing_check))
        return completed([r for r in rows if r is not pending[0]])
    settings = MAMConfig(attribution_mode='parallel_experts', attribution_compatibility_expert_enabled=True)
    budget = BudgetController(settings)
    model = ExpertAttributionAdapter('unused', SimpleNamespace(reasoning_effort='high'),
        budget, settings=settings, archive_root=tmp_path, worker=worker)
    _, attribution, queue = model.analyze(data)
    assert not queue and attribution['expert_analysis']['coverage_complete']
    assert len(calls) == budget.calls == 6
    assert all(sum(r['expert_id'] == expert for r in calls) == 1 for expert in EXPERTS)
    fifth = next(r for r in attribution['expert_analysis']['experts'] if r['expert_id'] == 'compatibility')
    assert fifth['compatibility_coverage']['complete']
    assert len(fifth['compatibility_coverage']['completion_requests']) == 1
