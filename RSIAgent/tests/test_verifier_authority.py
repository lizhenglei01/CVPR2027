"""Only the original Verifier can decide task verdicts, including under MAM."""
import json
from unittest.mock import patch

import pytest

from config.settings import Config
from core.loop import run_attempt
from core.trace import ArtifactSink
from core.verifier import Findings, verify_independent
from mam.smoke import FakeVM
from mam.verifier_policy import MARKER


@pytest.mark.parametrize('verdict', ['pass', 'wrong', 'unverified'])
@pytest.mark.parametrize('notes', [
    'No structured notes',
    MARKER + '{malformed',
    MARKER + json.dumps({'requirements': [{
        'status': 'UNKNOWN', 'evidence': [{'quote': 'not in current observations'}]}],
        'uncovered_requirements': []}),
    MARKER + json.dumps({'requirements': [{
        'status': 'VIOLATED', 'reason': 'Optional notes contradict the verdict'}],
        'uncovered_requirements': []}),
])
def test_live_verdict_and_saved_report_survive_missing_or_unmatched_notes(tmp_path, verdict, notes):
    raw = Findings(notes)
    raw.items = (('original requirement', 'met', 'original observation'),)
    raw.doubts = 'original caveat'

    def inspect(instruction, vm, config, sink, turn_no, **kwargs):
        sink.save_verify2(turn_no, verdict, raw, [])
        return verdict, raw

    with patch('core.verifier._verify_independent', side_effect=inspect), \
            patch('mam.verifier_policy.assess_report', side_effect=AssertionError('Extra audit')):
        returned, findings = verify_independent(
            'Original task', FakeVM(), Config(verifier_requirement_evidence=True),
            ArtifactSink(str(tmp_path)), 1)
    assert returned == verdict
    assert str(findings) == str(raw)
    assert findings.items == raw.items
    assert findings.doubts == raw.doubts
    saved = json.loads((tmp_path / 'iter_01/verify2.json').read_text())
    assert saved['verdict'] == verdict
    assert saved['findings'] == str(raw)
    assert saved['requirement_evidence']['verdict'] == verdict


@pytest.mark.parametrize('action', ['RETRY', 'STOP', 'EVOLVE_SKILL'])
def test_online_observer_cannot_reject_verifier_pass(tmp_path, action):
    cfg = Config(model='scripted', max_iters=4, independent_verify=True,
                 verifier_requirement_evidence=True, history_keep_pairs=0,
                 split_done_gate=False, done_witness_gates=False,
                 strict_one_action=False, wall_clock_secs=3600)
    done = json.dumps({'done': {'checks': [
        {'desc': 'Saved', 'probe': 'test -e /tmp/title && echo PASS'}]}})

    def observer(event):
        return {'action': action, 'feedback': 'observer rejects task completion'} \
            if event['kind'] == 'verification' else {'action': 'CONTINUE'}

    replies = [json.dumps({'program': {'lang': 'bash', 'code': 'save-title'}}), done]
    with patch('core.loop.chat', side_effect=replies), \
            patch('core.loop.verify_independent', return_value=('pass', Findings('Complete'))):
        result, _ = run_attempt('Original task', FakeVM(), cfg,
                                ArtifactSink(str(tmp_path)), event_handler=observer)
    assert result.status == 'done'
    assert result.inspections[-1][1] == 'pass'


@pytest.mark.parametrize('action', ['RETRY', 'STOP', 'EVOLVE_SKILL'])
def test_online_observer_cannot_replace_verifier_uncertainty_feedback(tmp_path, action):
    cfg = Config(model='scripted', max_iters=4, independent_verify=True,
                 verifier_requirement_evidence=True, history_keep_pairs=0,
                 split_done_gate=False, done_witness_gates=False,
                 strict_one_action=False, wall_clock_secs=3600)
    done = json.dumps({'done': {'checks': [
        {'desc': 'Saved', 'probe': 'test -e /tmp/title && echo PASS'}]}})
    replies = iter([json.dumps({'program': {'lang': 'bash', 'code': 'save-title'}}),
                    done, done])
    actor_requests, observed_verdicts = [], []

    def actor(_model, _system, user, **_kwargs):
        actor_requests.append(user)
        return next(replies)

    def observer(event):
        if event['kind'] == 'verification':
            observed_verdicts.append(event['verdict'])
            return {'action': action, 'feedback': 'observer demands another review'}
        return {'action': 'CONTINUE'}

    with patch('core.loop.chat', side_effect=actor), \
            patch('core.loop.verify_independent', side_effect=[
                ('unverified', Findings('Verifier needs to inspect the saved title')),
                ('pass', Findings('Complete'))]):
        result, _ = run_attempt('Original task', FakeVM(), cfg,
                                ArtifactSink(str(tmp_path)), event_handler=observer)
    assert result.status == 'done'
    assert observed_verdicts == ['unverified', 'pass']
    assert any('Verifier needs to inspect the saved title' in user for user in actor_requests)
    assert all('observer demands another review' not in user for user in actor_requests)
