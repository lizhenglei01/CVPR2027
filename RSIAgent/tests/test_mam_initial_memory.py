"""Startup knowledge is shared context, not diagnosis or evidence of evolution."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from config.settings import Config
from core.loop import run_attempt
from core.trace import ArtifactSink
from core.verifier import Findings
from mam.controller import Controller
from mam.memory_library import index_memories
from mam.smoke import FakeInstaller, FakeVM
from mam.types import MAMConfig


def library(tmp_path):
    root = tmp_path / 'library'
    entry = root / 'funding'
    entry.mkdir(parents=True)
    text = ('Fixed-standard exchange funding uses approved duration and ratings. '
            'Check the actual project requirements; approval is not proof of payment.')
    (entry / 'MEMORY.txt').write_text(text)
    (entry / 'metadata.json').write_text(json.dumps({
        'name': 'Exchange funding', 'description': 'Allowance calculation knowledge',
        'applicability': 'Exchange grant forms', 'origin': 'test_fixture'}))
    return root, entry / 'MEMORY.txt', text


def controller(tmp_path, roots, *, accepted=True, offline=False, **options):
    vm = FakeVM()
    c = Controller('Complete an exchange funding form', vm, Config(model='test'),
                   tmp_path / 'run', MAMConfig(memory_library_roots=roots, **options),
                   offline_validation_only=offline)
    calls = []

    class Review:
        def json(self, system, data, role):
            assert role == 'mam_initial_memory_retrieval'
            c.budget.charge_call()
            calls.append(data)
            candidate = data['candidates'][0]
            return dict(accepted=accepted, candidate_path=candidate['path'],
                        memory_evidence=[candidate['text']], reason='Domain match')

    c.model = Review()
    c.installer = FakeInstaller(vm, c.store)
    return c, calls


def start(c):
    return c(dict(kind='attempt_start', iters=0, remaining=100))


def test_startup_memory_reaches_both_roles_without_becoming_evolution(tmp_path):
    root, source, text = library(tmp_path)
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    c, calls = controller(tmp_path, [str(root)])
    reply = start(c)
    memory = c.store.active()['memory']
    assert text in reply['feedback'] and memory['version'] in reply['feedback']
    assert text in c.verifier_memory_context()
    assert memory['receipt']['verified']
    assert c.pending is None
    assert len(calls) == 1 and c.budget.initial_memory_reuses == 1
    assert c.budget.initial_memory_deliveries == {'actor': 0, 'verifier': 0}
    for _ in range(2):
        c(dict(kind='actor_request', iters=1, user=reply['feedback']))
        c(dict(kind='verifier_request', iters=2, context=c.verifier_memory_context()))
    assert c.budget.initial_memory_deliveries == {'actor': 1, 'verifier': 1}
    assert (c.budget.diagnoses, c.budget.evolutions, c.budget.candidates_generated,
            c.budget.candidate_activations, c.budget.candidate_context_deliveries,
            c.budget.behavior_confirmations) == (0, 0, 0, 0, 0, 0)
    assert start(c)['feedback'] == reply['feedback'] and len(calls) == 1
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    rows = [json.loads(line) for line in (c.store.root / 'events.jsonl').read_text().splitlines()]
    loaded = next(r for r in rows if r['kind'] == 'initial_memory_loaded')
    assert loaded['behavior_confirmed'] is False
    assert loaded['new_content_generated'] is False
    # A PASS remains the original Verifier's decision; it does not certify this Memory.
    assert c(dict(kind='verification', iters=3, remaining=100, verdict='pass',
                  findings='Complete'))['action'] == 'CONTINUE'
    assert len(calls) == 1 and c.budget.behavior_confirmations == 0


@pytest.mark.parametrize('options', [{}, {'memory_enabled': False}])
def test_no_library_or_disabled_memory_does_not_call_model(tmp_path, options):
    roots = [str(library(tmp_path)[0])] if options else []
    c, calls = controller(tmp_path, roots, **options)
    assert start(c)['feedback'] == ''
    assert not calls and c.store.active()['memory'] is None


def test_rejected_match_is_not_installed_or_exposed(tmp_path):
    root, _, _ = library(tmp_path)
    c, calls = controller(tmp_path, [str(root)], accepted=False)
    assert start(c)['feedback'] == ''
    assert not c.verifier_memory_context()
    assert len(calls) == 1 and not c.installer.vm.components
    assert c.budget.initial_memory_reuses == 0


@pytest.mark.parametrize('bad_review', [
    {'accepted': True, 'candidate_path': '/unlisted/MEMORY.txt', 'memory_evidence': ['fabricated']},
    {'accepted': True, 'candidate_path': 'SELECTED', 'memory_evidence': ['not in the actual memory']},
    {'accepted': 'true', 'candidate_path': 'SELECTED', 'memory_evidence': ['BODY']},
])
def test_unknown_selection_or_ungrounded_review_cannot_load(tmp_path, bad_review):
    root, source, text = library(tmp_path)
    c, _ = controller(tmp_path, [str(root)])
    value = {k: str(source) if v == 'SELECTED' else [text] if v == ['BODY'] else v
             for k, v in bad_review.items()}
    with patch.object(c.model, 'json', return_value=value):
        assert start(c)['feedback'] == ''
    assert c.store.active()['memory'] is None


def test_offline_validation_never_installs_or_activates(tmp_path):
    root, _, _ = library(tmp_path)
    c, calls = controller(tmp_path, [str(root)], offline=True)
    with patch.object(c.installer, 'install', side_effect=AssertionError('No VM writes offline')):
        assert start(c)['feedback'] == ''
    assert len(calls) == 1 and c.store.active()['memory'] is None
    assert c.budget.initial_memory_reuses == 0


def test_index_is_read_only_deduplicates_and_rejects_symlink_escape(tmp_path):
    root, source, _ = library(tmp_path)
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'MEMORY.txt').write_text('Outside the configured library')
    (root / 'escape').symlink_to(outside, target_is_directory=True)
    rows = index_memories([str(root), str(root)])
    assert len(rows) == 1 and rows[0].path == str(source)
    assert rows[0].sha256 == hashlib.sha256(source.read_bytes()).hexdigest()


def test_library_paths_resolve_relative_to_config_and_old_config_stays_off(tmp_path):
    cfg = tmp_path / 'settings.json'
    cfg.write_text(json.dumps({'memory_library_roots': ['library']}))
    assert MAMConfig.load(cfg).memory_library_roots == [str(tmp_path / 'library')]
    assert MAMConfig.load().memory_library_roots == []
    cfg.write_text(json.dumps({'memory_library_roots': 'library'}))
    with pytest.raises(ValueError, match='memory_library_roots'):
        MAMConfig.load(cfg)


@pytest.mark.parametrize('requirement_notes', [False, True])
def test_existing_loop_sends_startup_memory_in_first_actor_and_verifier_requests(tmp_path, requirement_notes):
    root, _, text = library(tmp_path)
    c, calls = controller(tmp_path, [str(root)])
    cfg = Config(model='scripted', max_iters=5, independent_verify=True,
                 verifier_requirement_evidence=requirement_notes, history_keep_pairs=0,
                 split_done_gate=False, done_witness_gates=False,
                 strict_one_action=False, wall_clock_secs=3600)
    replies = iter([
        json.dumps({'program': {'lang': 'bash', 'code': 'save-form'}}),
        json.dumps({'done': {'checks': [
            {'desc': 'Saved form', 'probe': 'test -e /tmp/title && echo PASS'}]}})])
    actor_requests, verifier_contexts = [], []

    def actor(_model, _system, user, **kwargs):
        actor_requests.append(user)
        return next(replies)

    def verifier(*args, **kwargs):
        verifier_contexts.append(kwargs['context'])
        return 'pass', Findings('Current output is supported.')

    with patch('core.loop.chat', side_effect=actor), \
            patch('core.loop.verify_independent', side_effect=verifier):
        result, _ = run_attempt(c.instruction, c.installer.vm, cfg,
                                ArtifactSink(str(tmp_path / 'trace')), event_handler=c)
    assert result.status == 'done'
    assert text in actor_requests[0] and text in verifier_contexts[0]
    assert len(calls) == 1 and c.budget.diagnoses == 0
    assert c.budget.initial_memory_deliveries == {'actor': 1, 'verifier': 1}
