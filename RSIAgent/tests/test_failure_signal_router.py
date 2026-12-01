from copy import deepcopy

import pytest

from mam.contextual_evidence_graph import make_source_bundle
from mam.failure_signal_router import (prepare_signal_input, validate_signals,
    decide_route, start_recovery, transition_recovery)


def fixture():
    # Neutral task, not a historical route/answer fixture.
    assets = {
        'initial': dict(role='initial_asset', sha256='a' * 64,
                        observed_text='Reference requires readable entries.', path='template.txt'),
        'final': dict(role='final_artifact', sha256='b' * 64,
                      observed_text='Saved table contains entries.', path='submitted.txt'),
        'history': dict(role='tool_observation', sha256='c' * 64,
                        observed_text='Saved table was reopened.', path='iter_01/trace.txt')}
    bundle = make_source_bundle('anonymous', 'run', 'Complete the supplied table.', assets)
    context = dict(run_id='run', materials=[dict(source_id='initial', summary={}),
        dict(source_id='final', summary={})], history_steps=[dict(iteration=1, sentence='已保存并回读。',
            status='SUMMARY_WITH_BOUND_LOCATIONS', evidence=[dict(source_id='history', quote='Saved table was reopened.')])])
    packet, _ = prepare_signal_input(bundle, context, 1)
    return bundle, context, packet


def row(value, *sources, missing=()):
    quotes = dict(task_instruction='Complete the supplied table.',
        initial='Reference requires readable entries.', final='Saved table contains entries.',
        history='Saved table was reopened.')
    return dict(value=value, reason='仅根据本次给定范围判断。', facts=[dict(claim='原始记录。',
        refs=[dict(source_id=s, quote=quotes[s]) for s in sources])] if sources else [],
        missing_facts=list(missing), alternative_readings=[])


def proposal(c=True, p=False, u=False):
    return dict(checkability=row(c, 'task_instruction', 'final'),
        process_anomaly=row(p, 'history', 'task_instruction'),
        unresolved_uncertainty=row(u, 'task_instruction', missing=['规则适用条件。'] if u else []))


@pytest.mark.parametrize('c,p,u,route', [
    (True, False, False, 'Inspection'),
    (True, True, False, 'AMA'),
    (True, False, True, 'AMA'),
    (False, False, False, 'AMA'),
    (True, None, False, 'AMA'),
    (True, False, None, 'AMA')])
def test_priority_and_unknown_fallback(c, p, u, route):
    b, _, packet = fixture()
    signals, errors = validate_signals(proposal(c, p, u), b, packet)
    assert not errors
    decision = decide_route(signals)
    assert decision['route'] == route
    assert decision['task_failure_proven'] is False
    assert decision['automatic_repair_authorized'] is False


def test_bad_quote_does_not_become_absence_of_anomaly():
    b, _, packet = fixture()
    raw = proposal()
    raw['process_anomaly']['facts'][0]['refs'][0]['quote'] = 'Invented observation'
    signals, errors = validate_signals(raw, b, packet)
    assert errors and signals['process_anomaly']['value'] is None
    assert decide_route(signals)['route'] == 'AMA'


def test_unseen_but_real_quote_is_rejected():
    b, _, packet = fixture()
    packet['documents'] = [d for d in packet['documents'] if d['source_id'] != 'history']
    signals, errors = validate_signals(proposal(), b, packet)
    assert errors and signals['process_anomaly']['value'] is None


def test_quote_validation_does_not_claim_semantic_validation():
    b, _, packet = fixture()
    raw = proposal(p=True)
    signals, errors = validate_signals(raw, b, packet)
    assert not errors
    assert signals['process_anomaly']['semantic_judgment_verified'] is False
    assert decide_route(signals)['route'] == 'AMA'


def test_post_cutoff_and_cross_run_are_rejected():
    b, context, _ = fixture()
    context['history_steps'][0]['iteration'] = 2
    with pytest.raises(ValueError, match='Post-cutoff'):
        prepare_signal_input(b, context, 1)
    context['history_steps'][0]['iteration'] = 1
    context['run_id'] = 'another-run'
    with pytest.raises(ValueError, match='Cross-run'):
        prepare_signal_input(b, context, 1)


def test_incomplete_history_prevents_false_process_signal():
    b, context, _ = fixture()
    packet, _ = prepare_signal_input(b, context, 2)
    signals, errors = validate_signals(proposal(), b, packet)
    assert errors and signals['process_anomaly']['value'] is None


def test_unknown_is_not_zero_and_models_cannot_supply_route():
    b, _, packet = fixture()
    raw = proposal()
    raw['process_anomaly']['value'] = 0
    signals, errors = validate_signals(raw, b, packet)
    assert errors and signals['process_anomaly']['value'] is None
    raw = proposal()
    raw['route'] = 'Inspection'
    signals, errors = validate_signals(raw, b, packet)
    assert errors and decide_route(signals)['route'] == 'AMA'


def test_changed_source_or_evaluation_file_is_rejected():
    b, context, _ = fixture()
    changed = deepcopy(b)
    changed['sources']['initial']['observed_text'] = 'Changed'
    with pytest.raises(ValueError, match='Changed source'):
        prepare_signal_input(changed, context, 1)
    b['sources']['initial']['path'] = '/assets/gt_answers.txt'
    with pytest.raises(ValueError, match='not allowed'):
        prepare_signal_input(b, context, 1)


def test_only_one_cross_route_switch_and_defer_remains_possible():
    b, _, packet = fixture()
    state = start_recovery(dict(route='Inspection'))
    refs = [dict(source_id='task_instruction', quote='Complete the supplied table.')]
    switched = transition_recovery(state, 'AMA', '关键要求仍不能确定。',
        source_refs=refs, bundle=b, packet=packet)
    assert state['switches'] == 0 and switched['switches'] == 1
    with pytest.raises(ValueError, match='already been used'):
        transition_recovery(switched, 'Inspection', '再次切换。', source_refs=refs, bundle=b, packet=packet)
    deferred = transition_recovery(switched, 'Defer', '没有安全的验证方案。',
        source_refs=refs, bundle=b, packet=packet)
    assert deferred['status'] == 'DEFERRED'


def test_replay_cli_keeps_model_choice_outside_rule_engine(tmp_path):
    import json
    from tools.route_failure_signals import run
    b, context, _ = fixture()
    for name, value in [('bundle', b), ('context', context), ('signals', proposal())]:
        (tmp_path / (name + '.json')).write_text(json.dumps(value))
    result = run(tmp_path / 'bundle.json', tmp_path / 'context.json', tmp_path / 'output',
                 1, signals_path=tmp_path / 'signals.json')
    assert result['model_calls'] == 0 and result['route'] == 'Inspection'
    assert json.loads((tmp_path / 'output/model_input.json').read_text()).get('task_id') is None
