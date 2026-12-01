from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from mam.request_text_budget import evidence_quotes, fit_request_text, text_size


def test_small_request_and_images_are_unchanged():
    messages = [{'role': 'system', 'content': 'instructions'}, {'role': 'user', 'content': [
        {'type': 'text', 'text': 'source observation'},
        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + 'a' * 1100000}}]}]
    original = deepcopy(messages)
    result, report = fit_request_text(messages)
    assert result == original == messages
    assert report['compacted'] is False


def test_oversized_observation_retains_selected_middle_quote_and_provenance():
    quote = 'independent observation in the middle'
    observation = 'START\n' + 'x' * 900000 + quote + 'y' * 900000 + '\nEND'
    messages = [{'role': 'system', 'content': 'unchanged instructions'},
                {'role': 'user', 'content': [{'type': 'text', 'text': observation}]}]
    result, report = fit_request_text(messages, quotes=[quote])
    text = result[1]['content'][0]['text']
    assert text_size(result) <= 700000
    assert quote in text and text.startswith('START') and text.endswith('END')
    assert 'omitted from model input' in text
    assert result[0] == messages[0]
    assert len(messages[1]['content'][0]['text']) == len(observation)
    assert report['omissions'][0]['original_chars'] == len(observation)
    assert len(report['omissions'][0]['original_sha256']) == 64


def test_combined_observations_fit_without_dropping_event_blocks():
    messages = [{'role': 'user', 'content': [
        {'type': 'text', 'text': f'event {i}: ' + 'z' * 90000} for i in range(30)]}]
    result, report = fit_request_text(messages)
    assert len(result[0]['content']) == 30
    assert all(block['text'].startswith(f'event {i}:')
               for i, block in enumerate(result[0]['content']))
    assert text_size(result) <= 700000 and report['compacted']


def test_quote_in_json_encoded_stdout_remains_available():
    quote = 'source says "approved"\nwith a reason'
    text = json.dumps({'stdout': 'x' * 800000 + quote + 'y' * 800000})
    view, _ = fit_request_text([{'role':'user','content':text}], quotes=[quote])
    assert json.dumps(quote)[1:-1] in view[0]['content']


def test_system_instruction_overflow_is_not_silently_clipped():
    with pytest.raises(ValueError, match='system instructions'):
        fit_request_text([{'role': 'system', 'content': 'x' * 800000}])


def test_diagnosis_quote_collection_does_not_treat_interpretation_as_source():
    assert evidence_quotes({'reason': 'not a quote', 'evidence': ['observed'],
                            'selected_hypothesis': {'contrary_evidence': ['counter']}}) == [
                                'observed', 'counter']


def test_skill_model_archives_original_and_sends_only_bounded_view(tmp_path):
    from mam.adapters import SkillRecordingModel
    calls = []
    def chat(messages, **kwargs):
        calls.append(messages)
        return '{}'
    quote = 'original observed fact'
    messages = [{'role':'system','content':'instructions'}, {'role':'user',
        'content':'a'*800000 + quote + 'b'*800000}]
    model = SkillRecordingModel(SimpleNamespace(chat=chat), tmp_path, 'analyzer',
                                preserve_quotes=[quote])
    assert model.chat(messages) == '{}'
    assert len(calls) == 1 and text_size(calls[0]) <= 700000
    assert quote in calls[0][1]['content']
    assert json.loads((tmp_path/'analyzer_full_request.json').read_text())['messages'] == messages
    assert json.loads((tmp_path/'analyzer_request.json').read_text())['messages'] == calls[0]
    assert json.loads((tmp_path/'analyzer_request_packing.json').read_text())['compacted']
