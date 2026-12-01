from types import SimpleNamespace
import json

import pytest

from mam.debug_comparison import (current_router_prompt, prefix_events, prefix_dispatch,
                                  quote_audit, validate_finish, JsonToolChannel)


def test_prefix_does_not_read_future_or_score(tmp_path):
    first = tmp_path / 'iter_01'
    first.mkdir()
    (first / 'program.py').write_text('print("actual")')
    (first / 'trace.txt').write_text('actual')
    (first / 'verify2.json').write_text(json.dumps({'verdict': 'wrong', 'findings': 'actual problem'}))
    future = tmp_path / 'iter_02'
    future.mkdir()
    (future / 'program.py').symlink_to(tmp_path / 'missing_future')
    (future / 'trace.txt').write_text('future secret')
    (tmp_path / 'result.json').write_text('not valid JSON; must not be read')
    events = prefix_events(tmp_path, 1)
    assert [e['kind'] for e in events] == ['program', 'verification']
    assert events[0]['iters'] == events[1]['iters']
    assert events[0]['event_id'] != events[1]['event_id']
    assert 'future secret' not in json.dumps(events)


def test_live_prompt_is_reused():
    assert 'reusable_layer' in current_router_prompt()


def test_missing_evidence_does_not_become_confirmed_error():
    result = dict(root_error_step=0, taxonomy_tag='UNKNOWN', confidence=.2,
                  evidence='No pixels', evidence_quotes=[], correction='Observe', per_step_summaries=[])
    validate_finish(result, [dict(kind='look')], set())
    result['taxonomy_tag'] = 'P1'
    with pytest.raises(ValueError):
        validate_finish(result, [dict(kind='look')], set())


def test_claimed_root_and_summary_must_be_inspected():
    result = dict(root_error_step=1, taxonomy_tag='R10', confidence=.8,
                  evidence='actual problem', evidence_quotes=['actual problem'],
                  correction='repair', per_step_summaries=[])
    with pytest.raises(ValueError):
        validate_finish(result, [{}], set())
    validate_finish(result, [{}], {1})
    result['per_step_summaries'] = [dict(step_num=2)]
    with pytest.raises(ValueError):
        validate_finish(result, [{}], {1})


def test_dispatch_is_prefix_only_and_restored():
    original = object()
    cua = SimpleNamespace(agent=SimpleNamespace(dispatch_tool=original))
    channel = SimpleNamespace(inspected=set())
    events = [dict(event_id='E0001', kind='look', observation='textual description')]
    with prefix_dispatch(cua, channel, events):
        blocks, _ = cua.agent.dispatch_tool('get_step_details', {'step_num': 1}, {}, None)
        assert 'not available' in blocks[0]['text']
        assert channel.inspected == {1}
        with pytest.raises(ValueError):
            cua.agent.dispatch_tool('load_trajectory', {'path': '/other'}, {}, None)
        with pytest.raises(ValueError):
            cua.agent.dispatch_tool('get_step_details', {'step_num': 2}, {}, None)
    assert cua.agent.dispatch_tool is original


def test_quote_binding_is_not_semantic_correctness():
    assert quote_audit(['real raw evidence', 'invented observation'],
                       [dict(stdout='real raw evidence')]) == [
        dict(quote='real raw evidence', present=True),
        dict(quote='invented observation', present=False)]


def test_transport_rejects_tools_outside_frozen_inspection(tmp_path):
    model = SimpleNamespace(config=SimpleNamespace(),
        budget=SimpleNamespace(calls=0),
        chat=lambda *a, **k: json.dumps(dict(tool_calls=[dict(name='shell', input={})])))
    channel = JsonToolChannel(model, SimpleNamespace(TextBlock=lambda **k: k), tmp_path, [{}])
    with pytest.raises(ValueError, match='Invalid offline tool'):
        channel.create(system='test', tools=[dict(name='get_step_details')],
                       messages=[dict(role='user', content='test')])
