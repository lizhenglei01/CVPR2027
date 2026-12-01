"""New attribution mode isolation, real concurrency and evidence boundaries."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mam.adapters import ModelAdapter
from mam.budget import BudgetController
from mam.controller import Controller
from mam.expert_attribution import (EXPERTS, OPTIONAL_EXPERTS, ExpertAttributionAdapter, _run_worker,
                                    digest, expert_prompt, merge_candidates, prepare_evidence)
from mam.types import MAMConfig


DATA = {'instruction': 'Save the computed total in the requested workbook.',
        'events': [{'kind': 'program', 'iters': 3,
                    'stdout': 'Saved total: 4. Sum of source entries: 5.'},
                   {'kind': 'verification', 'iters': 4, 'findings': 'SECRET reviewer assertion',
                    'investigation_observations': ['Workbook total is 4.']}],
        'previous_diagnoses': [{'reason': 'SECRET previous diagnosis'}]}


def candidate(*, total=5, status='UNRESOLVED'):
    quote = DATA['events'][0]['stdout']
    requirement = 'Save the computed total'
    return {'id': 'local', 'statement': 'The recorded sum differs from the saved total.',
            'mechanism': 'Source aggregation did not reach the saved total.',
            'hypothesis_status': status, 'target_field': 'workbook.total',
            'requirement_quote': requirement, 'decision_iters': [3], 'evidence': [quote],
            'contrary_evidence': [], 'alternative_value': total,
            'expected_decision_change': f'Set only workbook.total to {total}.',
            'unresolved_facts': ['Whether the isolated edit improves the result.'] if status == 'UNRESOLVED' else [],
            'validation_plan': {'action': f'Set only workbook.total to {total}.',
                                'supports_if': 'The required sum is saved.',
                                'refutes_if': 'The required sum is not saved.'},
            'trial_priority': {'goal_impact': {'kind': 'required_result',
                                              'requirement_quote': requirement, 'reason': 'Requested total.'},
                               'trial_mode': 'single_value_edit', 'change_quote': quote,
                               'evidence_basis': 'observed_conflict', 'fact_dependency': 'test_outcome',
                               'current_target': True, 'intervention': 'Change the saved total.',
                               'source_quotes': [{'source_kind': 'observed_source', 'quote': quote}],
                               'reason': 'Direct recorded difference.'}}


def result(identity, rows):
    output = {'candidate_hypotheses': rows, 'audit_notes': []}
    if identity == 'compatibility':
        from mam.compatibility_checks import CHECKS
        output['comparison_records'] = [dict(item_id='submission', check_id=check,
            requirement_quote='Save the computed total', artifact_location='workbook.total',
            observed_quote=DATA['events'][0]['stdout'], alternative=None,
            decision='not_retained', reason='No further grounded representation issue.',
            candidate_id=None) for check in CHECKS]
    return {'expert_id': identity, 'status': 'completed', 'output': output, 'usage': []}


def adapter(tmp_path, worker, mode='parallel_experts', compatibility=False):
    settings = MAMConfig(attribution_mode=mode,
                         attribution_compatibility_expert_enabled=compatibility)
    return ExpertAttributionAdapter('unused', SimpleNamespace(reasoning_effort='high'),
                                   BudgetController(settings), settings=settings,
                                   archive_root=tmp_path, worker=worker)


def test_formal_legacy_prompt_is_byte_for_byte_preserved():
    class Stop(Exception):
        pass
    m = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    prompts = []
    def capture(system, data, role):
        prompts.append(system)
        raise Stop()
    m.json = capture
    with pytest.raises(Stop):
        m.route_attribution('unused', {'instruction': 'Task.', 'events': []})
    assert len(prompts[0]) == 53678
    assert hashlib.sha256(prompts[0].encode()).hexdigest() == (
        '32e4afbe22a8e2e9edb775f986e72fd6cd611a7360feb4b502e465b5aca0b8d8')


def test_old_configs_and_default_controller_keep_original_adapter(tmp_path):
    cfg = MAMConfig.load()
    assert cfg.attribution_mode == 'legacy'
    actor = SimpleNamespace(model='unused', max_resumes=1)
    legacy = Controller('Task.', None, actor, tmp_path / 'legacy', cfg,
                        installer=Mock(), skill=Mock())
    assert type(legacy.model) is ModelAdapter
    newer = Controller('Task.', None, actor, tmp_path / 'new',
                       MAMConfig(attribution_mode='parallel_experts'), installer=Mock(), skill=Mock())
    assert type(newer.model) is ExpertAttributionAdapter
    assert ModelAdapter.route_attribution is not ExpertAttributionAdapter.route_attribution


def test_four_experts_start_concurrently_with_identical_formal_evidence(tmp_path):
    barrier = threading.Barrier(4, timeout=3)
    observed = []
    original = deepcopy(DATA)
    def worker(request, timeout, root):
        observed.append(deepcopy(request))
        barrier.wait()
        return result(request['expert_id'], [candidate()])
    m = adapter(tmp_path, worker)
    packet, attribution, queue = m.analyze(DATA)
    assert DATA == original
    assert len(observed) == 4
    assert {r['expert_id'] for r in observed} == set(EXPERTS)
    assert len({digest(r['data']) for r in observed}) == 1
    assert 'SECRET' not in json.dumps(packet)
    assert len(queue) == 1 and len(queue[0]['origins']) == 4
    assert queue[0]['hypothesis_status'] == 'UNRESOLVED'
    assert queue[0]['semantic_entailment_verified'] is False
    assert m.budget.calls == 4
    assert m.attribution_call_count == 4
    assert attribution['expert_analysis']['coverage_complete'] is True


def test_candidate_output_constraints_reach_all_experts(tmp_path):
    from mam.attribution import source_only_attribution_input
    constraints = ['Use Simplified Chinese for Chinese text candidates.']
    packet = source_only_attribution_input({
        'instruction': 'Infer the inscription.', 'events': [],
        'candidate_output_constraints': constraints,
    })
    assert packet['candidate_output_constraints'] == constraints
    assert 'Honor any candidate_output_constraints' in expert_prompt('requirements')


def test_all_experts_receive_generic_intervention_scale_and_feasibility_rule():
    for name in EXPERTS:
        prompt = expert_prompt(name)
        assert 'predicted after-value' in prompt
        assert 'content remains in bounds and readable' in prompt
        assert 'never infer a hidden evaluator threshold' in prompt
        assert 'Do not repeat a failed magnitude' in prompt
        assert 'Keep the same issue eligible' in prompt
        assert 'coordinated movement or size adjustments of both objects' in prompt
        assert 'treat that trial as inconclusive about the cause' in prompt
        assert 'remaining safe movement of each involved object' in prompt
        assert 'coordinated movement or size adjustments of both objects' in prompt
        assert 'each object\'s page margins' in prompt
        assert 'Every quote field must contain only an exact source span' in prompt


def test_dedup_only_reads_candidates_and_preserves_every_candidate_on_transport_error(tmp_path):
    m = adapter(tmp_path, lambda *args: None)
    a, b = candidate(), candidate()
    a['id'], b['id'] = 'a', 'b'
    b['mechanism'] = 'A paraphrased explanation.'
    packet = {**deepcopy(DATA), 'remaining': 100}
    saved = deepcopy([a, b])
    m.json = Mock(side_effect=RuntimeError('transport unavailable'))
    rows, audit = m._deduplicate([a, b], packet, tmp_path)
    assert rows == saved and [a, b] == saved
    assert audit['status'] == 'failed_preserved_candidates'
    request = m.json.call_args.args[1]
    assert set(request) == {'candidates', 'execution_context'}
    assert 'events' not in request and 'SECRET' not in json.dumps(request)


def test_dedup_uses_existing_budget_without_discarding_candidates(tmp_path):
    m = adapter(tmp_path, lambda *args: None)
    a, b = candidate(), candidate()
    a['id'], b['id'] = 'a', 'b'
    m.budget.can_diagnose = Mock(return_value=False)
    m.json = Mock(side_effect=AssertionError('No budget for another request'))
    rows, audit = m._deduplicate([a, b], {**DATA, 'remaining': 100}, tmp_path)
    assert len(rows) == 2 and audit['status'] == 'existing_budget_unavailable'
    m.json.assert_not_called()


def test_optional_fifth_expert_is_concurrent_and_receives_identical_evidence(tmp_path):
    barrier = threading.Barrier(5, timeout=3)
    observed = []
    def worker(request, timeout, root):
        observed.append(deepcopy(request))
        barrier.wait()
        return result(request['expert_id'], [candidate()])
    m = adapter(tmp_path, worker, compatibility=True)
    packet, attribution, queue = m.analyze(DATA)
    assert {r['expert_id'] for r in observed} == set(EXPERTS + OPTIONAL_EXPERTS)
    assert len({digest(r['data']) for r in observed}) == 1
    assert 'SECRET' not in json.dumps(packet)
    assert len(queue) == 1 and len(queue[0]['origins']) == 5
    assert m.budget.calls == m.attribution_call_count == 5
    assert attribution['expert_analysis']['expert_ids'] == list(EXPERTS + OPTIONAL_EXPERTS)
    assert attribution['expert_analysis']['coverage_complete'] is True
    ordinary = {r['expert_id']: r['system'] for r in observed if r['expert_id'] in EXPERTS}
    assert ordinary == {name: expert_prompt(name) for name in EXPERTS}


def test_optional_expert_timeout_preserves_original_experts_and_reports_incomplete_coverage(tmp_path):
    def worker(request, timeout, root):
        if request['expert_id'] == 'compatibility':
            return {'expert_id': 'compatibility', 'status': 'timeout', 'usage': []}
        return result(request['expert_id'], [candidate()])
    m = adapter(tmp_path, worker, compatibility=True)
    _, attribution, queue = m.analyze(DATA)
    assert len(queue) == 1 and len(queue[0]['origins']) == 4
    assert m.budget.calls == 5
    assert attribution['expert_analysis']['coverage_complete'] is False
    assert m.budget.summary()['token_usage_complete'] is False


@pytest.mark.parametrize('enabled,required_calls', [(False, 5), (True, 6)])
def test_controller_reserves_selected_experts_plus_router_before_diagnosis(tmp_path, enabled, required_calls):
    actor = SimpleNamespace(model='unused', max_resumes=1)
    c = Controller('Save the computed total.', None, actor, tmp_path,
                   MAMConfig(attribution_mode='parallel_experts',
                             attribution_compatibility_expert_enabled=enabled),
                   installer=Mock(), skill=Mock())
    c.budget.can_diagnose = Mock(return_value=False)
    c.model.json = Mock(side_effect=AssertionError('Insufficient budget must prevent inference'))
    c({'kind': 'verification', 'iters': 1, 'remaining': 100,
       'verdict': 'wrong', 'findings': 'Saved total differs from the requested total.'})
    c.budget.can_diagnose.assert_called_once_with(100, required_calls=required_calls)
    c.model.json.assert_not_called()


def test_conflicting_status_never_decided_by_majority():
    rows, rejected = merge_candidates([
        result('a', [candidate(status='SUPPORTED')]), result('b', [candidate(status='SUPPORTED')]),
        result('c', [candidate(status='SUPPORTED')]), result('d', [candidate()])], prepare_evidence(DATA))
    assert not rejected
    assert len(rows) == 1 and rows[0]['hypothesis_status'] == 'UNRESOLVED'
    assert len(rows[0]['origins']) == 4


def test_different_values_for_same_target_survive_as_distinct_candidates():
    rows, _ = merge_candidates([result('a', [candidate(total=5)]),
                                result('b', [candidate(total=6)])], prepare_evidence(DATA))
    assert len(rows) == 2
    assert rows[0]['shared_target_group'] == rows[1]['shared_target_group']
    assert rows[0]['id'] in rows[1]['competing_or_related_candidate_ids']


@pytest.mark.parametrize('field', ['evidence', 'contrary_evidence', 'requirement_quote', 'priority', 'goal'])
def test_invented_quotes_cannot_enter_queue(field):
    row = candidate()
    if field == 'requirement_quote':
        row[field] = 'SECRET reviewer assertion'
    elif field == 'priority':
        row['trial_priority']['source_quotes'][0]['quote'] = 'SECRET reviewer assertion'
    elif field == 'goal':
        row['trial_priority']['goal_impact']['requirement_quote'] = 'SECRET reviewer assertion'
    else:
        row[field] = ['SECRET reviewer assertion']
    rows, rejected = merge_candidates([result('a', [row])], prepare_evidence(DATA))
    assert not rows and len(rejected) == 1


def test_malformed_priority_quotes_reject_only_that_candidate():
    row = candidate()
    row['trial_priority']['source_quotes'] = None
    rows, rejected = merge_candidates([result('a', [row, candidate(total=6)])], prepare_evidence(DATA))
    assert len(rows) == 1 and rows[0]['alternative_value'] == 6
    assert len(rejected) == 1


def test_emphasis_quote_is_anchored_to_original_before_existing_queue_checks():
    source = 'Saved **total**: 4. Sum of source entries: 5.'
    data = deepcopy(DATA)
    data['events'][0]['stdout'] = source
    row = candidate()
    original = deepcopy(row)
    rows, rejected = merge_candidates([result('a', [row])], prepare_evidence(data))
    assert not rejected and len(rows) == 1
    assert row == original
    assert rows[0]['evidence'] == [source]
    assert rows[0]['trial_priority']['source_quotes'][0]['quote'] == source
    assert rows[0]['quote_format_repairs']
    from mam.attribution import candidate_validation_queue, _source_contains_quote
    queue = candidate_validation_queue({'candidate_hypotheses': rows}, [], data=data)
    assert queue[0]['priority_assessment']['verified_source_quotes'][0]['quote'] == source
    # Legacy matching and prompts retain their old behavior.
    assert not _source_contains_quote(source, original['evidence'][0])


def test_equal_numeric_formats_anchor_to_exact_original_measurement():
    from mam.expert_attribution import _anchor_expert_quote
    from mam.attribution import candidate_validation_queue

    source = 'Measured vertical_gap_emu: 182880 EMU; boxes are separate.'
    quote = 'Measured vertical_gap_emu: 182880.0 EMU; boxes are separate.'
    assert _anchor_expert_quote(source, quote) == source
    assert _anchor_expert_quote(source, quote.replace('182880.0', '182881.0')) is None

    data = {'instruction': 'Keep the text boxes visible without blocking each other.',
            'events': [{'kind': 'program', 'iters': 3, 'stdout': source}]}
    requirement = 'Keep the text boxes visible without blocking each other.'
    row = candidate()
    row.update(
        statement='The measured gap may be too small for robust separation.',
        mechanism='A narrow box gap may reduce visible separation.',
        target_field='slide.body_text_gap',
        requirement_quote=requirement,
        evidence=[quote],
        contrary_evidence=[],
        expected_decision_change='Compare a bounded increase to the gap.',
        unresolved_facts=['Whether a slightly larger gap improves the render.'],
        validation_plan={'action': 'Increase only the gap and render a comparison.',
                          'supports_if': 'The text is visibly better separated.',
                          'refutes_if': 'The change does not improve the presentation.'})
    row['trial_priority'].update(
        goal_impact={'kind': 'explicit_presentation', 'requirement_quote': requirement,
                     'reason': 'The task calls for visible, nonblocking text.'},
        source_quotes=[{'source_kind': 'observed_source', 'quote': quote}],
        intervention='Increase only the text-box gap.')
    rows, rejected = merge_candidates([result('derivation', [row])], prepare_evidence(data))
    assert not rejected and len(rows) == 1
    assert rows[0]['evidence'] == [source]
    assert rows[0]['quote_format_repairs']
    queue = candidate_validation_queue({'candidate_hypotheses': rows}, [], data=data)
    assert len(queue) == 1


def test_task_designated_source_can_ground_requirement_and_priority_link():
    from mam.attribution import candidate_validation_queue
    instruction = 'Please optimize each slide using its speaker notes.'
    criterion = 'Keep the two text boxes visible without blocking each other.'
    observation = 'Measured body-box edge gap: 0.20 in.'
    data = {'instruction': instruction,
            'events': [{'kind': 'program', 'iters': 2,
                        'stdout': f'SLIDE NOTE: {criterion}\n{observation}'}]}
    row = candidate()
    row.update(requirement_quote=criterion, evidence=[observation],
               target_field='slide.body_box_gap')
    row['trial_priority'].update(
        goal_impact={'kind': 'explicit_presentation', 'requirement_quote': criterion,
                     'reason': 'The task directs the analysis to the slide notes.'},
        source_quotes=[{'source_kind': 'task_requirement', 'quote': instruction},
                       {'source_kind': 'observed_source', 'quote': observation}],
        evidence_link={'kind': 'direct_property',
                       'requested_property': 'separation between text boxes',
                       'observed_property': '0.20-inch edge gap',
                       'criterion_source_kind': 'task_referenced_source',
                       'criterion_quote': criterion,
                       'source_designation_quote': instruction,
                       'observation_quote': observation,
                       'relation_reason': 'The proposed edit changes the named text-box separation.'})
    rows, rejected = merge_candidates([result('derivation', [row])], prepare_evidence(data))
    assert not rejected and len(rows) == 1
    queue = candidate_validation_queue({'candidate_hypotheses': rows}, [], data=data)
    assert queue[0]['priority_assessment']['goal_tier'] == 1
    assert queue[0]['priority_assessment']['requirement_relation_tier'] == 0


@pytest.mark.parametrize('source,quote,accepted', [
    ('A **reported result** remains uncertain.', 'A reported result remains uncertain.', True),
    ('A __reported result__ remains uncertain.', 'A reported result remains uncertain.', True),
    ('A reported result remains uncertain.', 'A **reported result** remains uncertain.', True),
    ('Saved **total**:\n 4.', 'Saved total: 4.', True),
    ('A **reported result** remains uncertain.', 'A reported result is certain.', False),
    ('Saved **total**: 4.', 'Saved total: 5.', False),
    ('A **not approved** result.', 'A approved result.', False),
    ('A **reported result** remains uncertain.', 'A reported result remains uncertain!', False),
    ('A **reported result remains uncertain.', 'A reported result remains uncertain.', False),
    ('Use `**literal**` exactly.', 'Use `literal` exactly.', False),
    ('Use ```**literal**``` exactly.', 'Use ```literal``` exactly.', False),
    ('Compute 2**3**4.', 'Compute 234.', False),
    ('An identifier foo__bar__baz.', 'An identifier foobarbaz.', False),
])
def test_new_quote_anchor_tolerates_formatting_without_fuzzy_evidence(source, quote, accepted):
    from mam.expert_attribution import _anchor_expert_quote
    span = _anchor_expert_quote(source, quote)
    assert (span is not None) is accepted
    if span is not None:
        assert span in source


def test_explicit_reader_report_moves_to_fallible_context_not_primary_fact():
    data = deepcopy(DATA)
    data['events'].append({'kind': 'look', 'iters': 5,
                           'source_observation': 'A **different interpretation** remains possible.'})
    row = candidate(status='SUPPORTED')
    row['trial_priority']['source_quotes'].append({
        'source_kind': 'observed_source', 'quote': 'A different interpretation remains possible.'})
    raw = deepcopy(row)
    rows, rejected = merge_candidates([result('a', [row])], prepare_evidence(data))
    assert not rejected and len(rows) == 1 and row == raw
    accepted = rows[0]
    assert accepted['hypothesis_status'] == 'UNRESOLVED'
    assert accepted['reported_observations'][0]['fallible'] is True
    assert accepted['reported_observations'][0]['primary_fact'] is False
    assert accepted['reported_observations'][0]['source_quote'] == data['events'][-1]['source_observation']
    assert len(accepted['trial_priority']['source_quotes']) == 1
    assert accepted['evidence'] == candidate()['evidence']


@pytest.mark.parametrize('bad_quote', ['A fabricated interpretation.', None, 4])
def test_missing_or_malformed_quote_is_not_dropped_as_report_context(bad_quote):
    row = candidate()
    row['trial_priority']['source_quotes'].append({'source_kind': 'observed_source', 'quote': bad_quote})
    rows, rejected = merge_candidates([result('a', [row])], prepare_evidence(DATA))
    assert not rows and rejected


def test_reader_report_alone_cannot_supply_required_primary_evidence():
    data = deepcopy(DATA)
    data['events'].append({'kind': 'look', 'iters': 5, 'source_observation': 'Only a reader estimate.'})
    row = candidate()
    row['evidence'] = ['Only a reader estimate.']
    rows, rejected = merge_candidates([result('a', [row])], prepare_evidence(data))
    assert not rows and 'observation_not_anchored' in rejected[0]['reasons']


def test_independent_text_edit_survives_image_trial_waiting_for_readback(tmp_path):
    image = tmp_path / 'submitted.png'
    image.write_bytes(b'archived image bytes')
    data = deepcopy(DATA)
    data['events'].append({'kind': 'look', 'iters': 5, 'image_paths': [str(image)]})
    text = candidate()
    image_trial = candidate()
    image_trial.update(id='image', target_field='figure caption', evidence=[],
                       image_evidence=[{'image_path': str(image), 'location': 'caption',
                                        'quote': 'A proposed image reading.'}])
    image_trial['trial_priority']['source_quotes'] = [
        {'source_kind': 'task_requirement', 'quote': 'Save the computed total'}]
    raw = result('compatibility', [text, image_trial])
    rows, rejected = merge_candidates([raw], prepare_evidence(data))
    assert len(rows) == 1 and not rejected
    pending = raw['pending_candidates']
    assert len(pending) == 1 and pending[0]['execution_eligible'] is False
    assert pending[0]['status'] == 'needs_source_readback'
    image_source = pending[0]['candidate']['image_evidence'][0]
    assert image_source['source_link_verified'] is True
    assert image_source['transcription_verified'] is False
    assert image_source['primary_fact'] is False
    assert image_source['event_index'] == 2
    assert rows[0]['evidence'] == text['evidence']


@pytest.mark.parametrize('problem', ['unattached', 'changed', 'invented_primary', 'missing_location'])
def test_image_metadata_cannot_bypass_source_or_primary_quote_guards(tmp_path, problem):
    image = tmp_path / 'submitted.png'
    image.write_bytes(b'original image')
    other = tmp_path / 'other.png'
    other.write_bytes(b'another image')
    data = deepcopy(DATA)
    data['events'].append({'kind': 'look', 'iters': 5, 'image_paths': [str(image)]})
    packet = prepare_evidence(data)
    row = candidate()
    row['image_evidence'] = [{'image_path': str(image), 'location': 'caption',
                              'quote': 'An unverified reading.'}]
    if problem == 'unattached':
        row['image_evidence'][0]['image_path'] = str(other)
    elif problem == 'changed':
        image.write_bytes(b'changed after request')
    elif problem == 'invented_primary':
        row['evidence'].append('A fabricated primary observation.')
    else:
        del row['image_evidence'][0]['location']
    raw = result('compatibility', [row])
    rows, rejected = merge_candidates([raw], packet)
    assert not rows and len(rejected) == 1 and not raw['pending_candidates']


def test_bad_image_candidate_does_not_reject_an_independent_text_candidate(tmp_path):
    text = candidate()
    image_trial = candidate()
    image_trial.update(id='image', image_evidence=[{
        'image_path': str(tmp_path / 'not_attached.png'), 'location': 'caption', 'quote': 'Unverified.'}])
    rows, rejected = merge_candidates([result('compatibility', [text, image_trial])],
                                      prepare_evidence(DATA))
    assert len(rows) == 1 and len(rejected) == 1
    assert rows[0]['evidence'] == text['evidence']
    assert 'image_not_attached' in rejected[0]['reasons']


def test_optional_empty_image_evidence_does_not_reject_a_text_candidate():
    row = candidate()
    row['image_evidence'] = []
    rows, rejected = merge_candidates([result('compatibility', [row])], prepare_evidence(DATA))
    assert len(rows) == 1 and not rejected


def test_unclassified_reader_judgment_is_not_eligible_report_context():
    data = deepcopy(DATA)
    data['events'].append({'kind': 'look', 'iters': 5, 'observation': 'A reviewer judgment.'})
    row = candidate()
    row['trial_priority']['source_quotes'].append({
        'source_kind': 'observed_source', 'quote': 'A reviewer judgment.'})
    rows, rejected = merge_candidates([result('a', [row])], prepare_evidence(data))
    assert not rows and rejected


def test_stable_ids_and_trial_history_exclude_already_executed_candidate(tmp_path):
    m = adapter(tmp_path, lambda req, timeout, root: result(req['expert_id'], [candidate()]))
    _, _, queue = m.analyze(DATA)
    data = deepcopy(DATA)
    data['candidate_validation_history'] = [{'trial_id': 'actual-trial',
        'candidate_id': queue[0]['id'], 'statement': queue[0]['statement'], 'validation_performed': True}]
    _, attribution, later = m.analyze(data)
    assert not later
    assert attribution['validation_history_exclusions'][0]['candidate_id'] == queue[0]['id']


def test_new_mode_uses_existing_router_without_rewriting_hypothesis(tmp_path):
    m = adapter(tmp_path, lambda req, timeout, root: result(req['expert_id'], [candidate()]))
    m.classify_candidate_hypothesis = Mock(return_value={'layer': 'skill'})
    routed, attribution = m.route_attribution('unchanged old router', DATA)
    assert routed['layer'] == 'skill'
    packet, received, queue = m.classify_candidate_hypothesis.call_args.args
    assert received is attribution
    assert queue[0]['alternative_value'] == 5
    assert 'SECRET' not in json.dumps(packet)


def test_one_failed_expert_is_visible_and_all_failed_is_an_error(tmp_path):
    def partial(req, timeout, root):
        if req['expert_id'] == 'execution':
            return {'expert_id': 'execution', 'status': 'timeout', 'usage': []}
        return result(req['expert_id'], [candidate()])
    m = adapter(tmp_path / 'partial', partial)
    _, attribution, queue = m.analyze(DATA)
    assert queue and attribution['expert_analysis']['coverage_complete'] is False
    assert m.budget.summary()['token_usage_complete'] is False
    m = adapter(tmp_path / 'failed', lambda req, timeout, root: {
        'expert_id': req['expert_id'], 'status': 'error', 'usage': []})
    with pytest.raises(RuntimeError, match='No attribution expert completed'):
        m.analyze(DATA)


def test_compact_comparison_uses_one_call_and_all_four_directions(tmp_path):
    seen = []
    def worker(req, timeout, root):
        seen.append(req)
        return result(req['expert_id'], [])
    m = adapter(tmp_path, worker, mode='compact_single')
    m.analyze(DATA)
    assert len(seen) == 1 and m.budget.calls == 1
    for name in EXPERTS:
        assert (Path(__file__).parents[1] / 'mam' / 'expert_prompts' / (name + '.md')).read_text() in seen[0]['system']


def test_real_worker_processes_are_independent_and_timeouts_are_recorded(tmp_path, monkeypatch):
    fixture = tmp_path / 'echo_worker.py'
    fixture.write_text('import json,sys,os,time\nr=json.load(sys.stdin)\n'
                       'time.sleep(r.get("sleep",0))\n'
                       'json.dump({"expert_id":r["expert_id"],"status":"completed",'
                       '"pid":os.getpid(),"usage":[],"output":{}},sys.stdout)\n')
    popen = subprocess.Popen
    def local_process(command, **kwargs):
        return popen([sys.executable, str(fixture)], **kwargs)
    monkeypatch.setattr('mam.expert_attribution.subprocess.Popen', local_process)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda name: _run_worker(
            {'expert_id': name, 'data': DATA, 'system': 'test'}, 3, tmp_path / name), EXPERTS))
    assert len({r['pid'] for r in results}) == 4
    assert all(r['status'] == 'completed' for r in results)
    timed = _run_worker({'expert_id': 'slow', 'data': DATA, 'system': '', 'sleep': 30},
                        0.1, tmp_path / 'slow')
    assert timed['status'] == 'timeout' and timed['process_seconds'] < 5


def test_new_prompts_remain_generic_and_shorter_than_legacy():
    import re
    for name in (*EXPERTS, *OPTIONAL_EXPERTS, 'compact_single'):
        prompt = expert_prompt(name)
        # The compatibility specialist also requests compact diagnostic records.
        limit = 14000 if name in ('compact_single', 'compatibility') else 11500
        assert len(prompt) < limit
        assert len(prompt) < 53678  # The captured legacy prompt remains unchanged and longer.
        assert not re.search(r'\b(?:T\d{3}|task_\d{3})\b', prompt)
        assert '景德' not in prompt and 'BudgetWise' not in prompt


@pytest.mark.parametrize('values', [
    {'attribution_mode': 'typo'}, {'attribution_expert_timeout': 0},
    {'attribution_mode': 'parallel_experts', 'attribution_compatibility_expert_enabled': 'yes'},
    {'attribution_compatibility_expert_enabled': True},
    {'attribution_mode': 'compact_single', 'attribution_compatibility_expert_enabled': True}])
def test_invalid_new_mode_settings_fail_early(tmp_path, values):
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError):
        MAMConfig.load(path)


def test_fifth_expert_profile_is_opt_in():
    assert MAMConfig.load().attribution_compatibility_expert_enabled is False
    assert MAMConfig.load('config/osworld/mam.parallel_experts.json').attribution_compatibility_expert_enabled is False
    settings = MAMConfig.load('config/osworld/mam.parallel_experts_compatibility.json')
    assert settings.attribution_mode == 'parallel_experts'
    assert settings.attribution_compatibility_expert_enabled is True
