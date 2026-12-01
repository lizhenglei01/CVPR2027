import asyncio
from copy import deepcopy
import json

import pytest

from llm.relay_output import OutputRecorder, RelayOutputLimitExceeded, attach_output_recorder
from tools.probe_compatibility_after_mapping import restrict_checks, expand_compact_reviews


def test_scope_changes_obligations_without_removing_sources_or_mutating_input():
    request = {'system': 'Original review.', 'compatibility_review_items': [
        {'item_id': 'submission', 'required_check_ids': ['C1', 'C9']},
        {'item_id': 'table', 'required_check_ids': ['C7']}],
        'data': {'instruction': 'Original task.', 'events': [{'stdout': 'Saved content.'}],
                 'content_units': [{'unit_id': 'title', 'content': 'A title.'}],
                 'check_assignments': [{'unit_ids': ['title'], 'check_ids': ['C2', 'C9']}]}}
    before = deepcopy(request)
    scoped = restrict_checks(request, 'C9')
    assert request == before
    assert scoped['data']['events'] == before['data']['events']
    assert scoped['data']['content_units'] == before['data']['content_units']
    assert scoped['data']['instruction'] == before['data']['instruction']
    assert scoped['compatibility_review_items'] == [
        {'item_id': 'submission', 'required_check_ids': ['C9']}]
    assert scoped['data']['check_assignments'] == [{'unit_ids': ['title'], 'check_ids': ['C9']}]


def test_compact_expansion_preserves_model_values_and_does_not_fill_missing_answers():
    raw = {'review_requirement_quote': 'Original task.', 'candidate_hypotheses': [{'id': 'H1'}],
           'symbol_reviews': [{'location': 'Cover', 'quote': 'A → B', 'alternative': 'A then B',
                               'decision': 'retained', 'reason': 'Same order.', 'candidate_id': 'H1'},
                              {'location': 'Page 2', 'decision': 'needs_observation',
                               'reason': 'Unreadable symbol.'}]}
    before = deepcopy(raw)
    rows = expand_compact_reviews(raw)['comparison_records']
    assert raw == before
    assert rows[0]['observed_quote'] == 'A → B' and rows[0]['alternative'] == 'A then B'
    assert rows[0]['decision'] == 'retained' and rows[0]['candidate_id'] == 'H1'
    assert rows[0]['requirement_quote'] == 'Original task.'
    assert rows[1]['observed_quote'] is None and rows[1]['alternative'] is None


def test_character_limit_preserves_stream_then_fails_instead_of_returning_partial_json(tmp_path):
    path = tmp_path / 'stream.jsonl'
    recorder = OutputRecorder(path, char_limit=4)
    recorder.observe('out', {'method': 'turn/start', 'params': {}})
    def delta(text):
        return {'method': 'item/agentMessage/delta',
                'params': {'itemId': 'one', 'threadId': 'thread', 'turnId': 'turn', 'delta': text}}
    recorder.observe('in', delta('中文ab'))
    with pytest.raises(RelayOutputLimitExceeded):
        recorder.observe('in', delta('c'))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert ''.join(r.get('delta', '') for r in rows) == '中文abc'
    assert rows[-1]['event'] == 'output_limit_exceeded' and rows[-1]['complete'] is False
    assert not any(r['event'] == 'turn/completed' for r in rows)


def test_completed_text_without_deltas_is_checked_but_not_double_counted(tmp_path):
    recorder = OutputRecorder(tmp_path / 'stream.jsonl', char_limit=5)
    event = {'method': 'item/completed',
             'params': {'item': {'type': 'agentMessage', 'id': 'one', 'text': '12345'}}}
    recorder.observe('in', event)
    recorder.observe('in', event)
    assert recorder.characters == 5
    event['params']['item']['text'] = '123456'
    with pytest.raises(RelayOutputLimitExceeded):
        recorder.observe('in', event)


def test_output_limit_does_not_trigger_transport_retry(tmp_path):
    from llm.codex_relay import _load_backend_class
    backend = _load_backend_class()(workspace=tmp_path, run_id='limit-test')
    attach_output_recorder(backend, tmp_path / 'stream.jsonl', char_limit=2)
    backend._ensure_server = lambda _: None
    backend._ensure_role_thread = lambda *_: 'thread'
    backend._request = lambda *_: {'turn': {'id': 'turn'}}
    calls = []
    def read(*_):
        calls.append(True)
        backend._log_protocol('in', {'method': 'item/agentMessage/delta',
                                     'params': {'itemId': 'one', 'delta': 'abc'}})
    backend._read_turn = read
    with pytest.raises(RelayOutputLimitExceeded):
        asyncio.run(backend.request(role='expert', prompt='Original task.'))
    assert len(calls) == 1


def test_exact_substring_edit_preserves_surrounding_text_and_rejects_ambiguity(tmp_path):
    from zipfile import ZipFile
    from xml.etree import ElementTree as ET
    from tools.evaluate_t093_expert_proposals_offline import replace_ppt_text, NS
    path = tmp_path / 'presentation.pptx'
    xml = ('<p:sld xmlns:p="' + NS['p'] + '" xmlns:a="' + NS['a'] + '">'
           '<a:t>Prefix left-right suffix</a:t></p:sld>')
    with ZipFile(path, 'w') as z:
        z.writestr('ppt/slides/slide1.xml', xml)
        z.writestr('unrelated.txt', 'Preserved')
    replace_ppt_text(path, 'left-right', 'left right')
    with ZipFile(path) as z:
        node = ET.fromstring(z.read('ppt/slides/slide1.xml'))
        assert node.find('a:t', NS).text == 'Prefix left right suffix'
        assert z.read('unrelated.txt') == b'Preserved'
    before = path.read_bytes()
    with pytest.raises(ValueError):
        replace_ppt_text(path, 'i', 'j')
    assert path.read_bytes() == before
