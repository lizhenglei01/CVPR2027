from copy import deepcopy
from hashlib import sha256

from mam.contextual_evidence_graph import make_source_bundle
from tools.run_summary_check_pipeline import validate_candidates, render_tree


def fixture():
    text = 'A reference object has property Z.'
    bundle = make_source_bundle('generic', 'same_run', 'Match the supplied reference.', {
        'material_001': {'role': 'initial_asset', 'sha256': sha256(text.encode()).hexdigest(),
                         'observed_text': text, 'elements': []}})
    item = {'id': 'c1', 'label': '属性是否需要匹配', 'scope': '修改对象',
            'requirement_kind': 'DERIVED', 'applicability': 'UNCERTAIN',
            'applicability_note': '匹配范围尚未确认', 'missing_evidence': [],
            'requirement_refs': [{'source_id': 'task_instruction', 'quote': 'Match the supplied reference.'}],
            'evidence_refs': [{'source_id': 'material_001', 'quote': text}]}
    raw = {'groups': [{'id': 'g', 'label': '修改成果', 'operation': 'EDIT',
            'requirement_refs': item['requirement_refs'],
            'subgroups': [{'id': 's', 'label': '参照属性', 'items': [item]}]}]}
    return bundle, raw


def test_all_candidates_are_retained_even_when_model_recommends_exclusion():
    bundle, raw = fixture()
    other = deepcopy(raw['groups'][0]['subgroups'][0]['items'][0])
    other.update(id='c2', applicability='EXCLUDED')
    raw['groups'][0]['subgroups'][0]['items'].append(other)
    result = validate_candidates(bundle, raw)
    assert result['leaves'] == 2
    assert result['retained_candidates'] == 2 and result['excluded_candidates'] == 0
    assert result['model_recommended_exclusions'] == 1
    assert result['candidate_retention_policy'] == 'KEEP_ALL'
    assert all(i['retained_for_checking'] for i in result['groups'][0]['subgroups'][0]['items'])
    assert 'UNCERTAIN' in render_tree(result) and 'EXCLUDED' in render_tree(result)


def test_bad_reference_does_not_delete_a_candidate_or_make_it_verified():
    bundle, raw = fixture()
    raw['groups'][0]['subgroups'][0]['items'][0]['evidence_refs'][0]['quote'] = 'not present'
    result = validate_candidates(bundle, raw)
    assert result['retained_candidates'] == 1 and len(result['validation_errors']) == 1
    item = result['groups'][0]['subgroups'][0]['items'][0]
    assert item['verdict'] == 'NOT_ASSESSED' and item['missing_evidence']


def test_generation_is_not_silently_limited_to_previous_forty_leaves():
    bundle, raw = fixture()
    base = raw['groups'][0]['subgroups'][0]['items'][0]
    raw['groups'][0]['subgroups'][0]['items'] = [dict(deepcopy(base), id=f'c{i}') for i in range(55)]
    result = validate_candidates(bundle, raw)
    assert result['retained_candidates'] == 55


def test_history_only_reuse_rechecks_quotes_before_avoiding_model_calls(tmp_path):
    import json
    import pytest
    from tools.run_summary_check_pipeline import reuse_history_summaries
    root = tmp_path/'run'; (root/'iter_01').mkdir(parents=True)
    text = 'Original output was saved.'
    (root/'iter_01/trace.txt').write_text(text)
    ledger = dict(run_path=str(root), steps=[dict(iteration=1, record_paths=['iter_01/trace.txt'])])
    rows = [dict(iteration=1, sentence='保存输出。', status='SUMMARY_WITH_BOUND_LOCATIONS',
        evidence=[dict(path='iter_01/trace.txt', start=0, end=len(text), quote=text,
                       sha256=sha256(text.encode()).hexdigest())])]
    saved = tmp_path/'saved'; saved.mkdir()
    (saved/'STEPS.json').write_text(json.dumps(rows))
    assert reuse_history_summaries(ledger, saved, tmp_path/'reused') == rows
    assert json.loads((tmp_path/'reused/execution.json').read_text())['model_calls'] == 0
    (root/'iter_01/trace.txt').write_text('A later output')
    with pytest.raises(ValueError, match='source changed'):
        reuse_history_summaries(ledger, saved, tmp_path/'invalid')
