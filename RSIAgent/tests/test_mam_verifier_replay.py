"""Offline replay must preserve evidence and never fabricate an Actor repair."""
import json
from pathlib import Path
from unittest.mock import patch

from config.settings import Config
from mam.replay import replay_case
from mam.types import MAMConfig
from mam.verifier_replay import historical_inspection, terminal_report


def test_controller_replay_preserves_verifier_unknown_without_intervention(tmp_path):
    path = tmp_path / 'input.jsonl'
    alignment = {'verdict': 'unverified', 'requirements': [{
        'status': 'UNKNOWN', 'instruction_quote': 'Set the title in bold.',
        'target': 'title paragraph', 'property': 'effective bold',
        'reason': 'Only a global unused style was observed.',
        'next_check': 'Inspect effective formatting of the title runs.', 'evidence': [],
    }]}
    events = [
        {'kind': 'program', 'iters': 1, 'remaining': 29,
         'code': 'read title', 'stdout': 'Title exists'},
        {'kind': 'verification', 'iters': 2, 'remaining': 28,
         'verdict': 'unverified', 'findings': 'Missing target evidence',
         'requirement_evidence': alignment},
    ]
    path.write_text(''.join(json.dumps({'event': e}) + '\n' for e in events))
    with patch('mam.adapters.ModelAdapter.json', side_effect=AssertionError('Unexpected model')):
        result = replay_case({'name': 'synthetic', 'instruction': 'Set the title in bold.',
                              'events': str(path)}, tmp_path / 'replay',
                             MAMConfig(trigger_policy='event', evidence_aware_verifier=True),
                             Config(), controller_feedback=True)
    assert result['prefix_events'] == 2
    assert result['structured_verification_events'] == 1
    decision = result['controller_decisions'][0]
    assert decision['decision']['action'] == 'CONTINUE'
    assert decision['decision']['feedback'] == ''
    assert decision['feedback_delivered_to_actor'] is False
    assert result['actual_additional_model_calls'] == 0
    assert result['gui_actions'] == 0


def test_historical_inspection_excludes_prior_terminal_report(tmp_path):
    directory = tmp_path / 'iter_02'
    directory.mkdir()
    history = [
        {'role': 'user', 'content': 'Original task'},
        {'role': 'assistant', 'content': json.dumps({'program': {'lang': 'bash', 'code': 'read'}})},
        {'role': 'user', 'content': 'actual target evidence'},
        {'role': 'assistant', 'content': json.dumps({'program': {
            'lang': 'verifier-report', 'code': 'VERDICT: PASS\nold conclusion'}})},
    ]
    (directory / 'verify2.json').write_text(json.dumps({'verdict': 'pass', 'transcript': history}))
    _, prefix, observations = historical_inspection(tmp_path, 2)
    assert len(prefix) == 3
    assert observations == ['actual target evidence']
    assert 'old conclusion' not in json.dumps(prefix)


def test_unexecuted_program_cannot_be_a_terminal_verdict():
    import pytest
    raw = json.dumps({'program': {'lang': 'bash', 'code': 'echo VERDICT: PASS'}})
    with pytest.raises(ValueError):
        terminal_report(raw)
