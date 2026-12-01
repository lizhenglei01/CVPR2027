"""Persistent uncertainty allows learning without becoming a failure verdict."""
import json
from unittest.mock import patch

import pytest

from config.settings import Config
from core.loop import run_attempt
from core.trace import ArtifactSink
from core.verifier import Findings, verify_independent
from mam.controller import Controller
from mam.smoke import FakeInstaller, FakeVM, MEMORY
from mam.types import MAMConfig
from mam.verifier_policy import MARKER, current_observations


TASK = 'Fill and save the form using the supplied source documents.'
DOUBT = 'The meaning of the form field remains unresolved.'


def report(step, target='form field', prop='meaning', **extra):
    return dict(kind='verification', iters=step, remaining=100,
                verdict='unverified', findings=DOUBT,
                requirement_evidence={'requirements': [dict(
                    status='UNKNOWN', instruction_quote=TASK, issue_id='same-id',
                    target=target, property=prop)]}, **extra)


def make_controller(tmp_path, layer='none', related=True, accepted=True, **config):
    vm = FakeVM()
    c = Controller(TASK, vm, Config(), tmp_path,
                   MAMConfig(trigger_policy='event', evidence_aware_verifier=True, **config))
    calls = []

    class Model:
        def json(self, system, data, role):
            c.budget.charge_call()
            calls.append((role, data))
            if role == 'mam_router':
                return dict(layer=layer, confidence=.95, reason='Examine the premise used to interpret the form.',
                            evidence=[DOUBT], prediction='Explain the field using the source context.',
                            same_unresolved_claim=True, supplement_addresses_claim=related)
            if role == 'mam_memory':
                source = next((event.get('stdout') for event in data['events']
                               if isinstance(event.get('stdout'), str)
                               and len(event['stdout']) >= 8), None)
                if source is None:
                    source = next((text for event in data['events']
                                   for text in event.get('investigation_observations', [])
                                   if isinstance(text, str) and len(text) >= 8))
                return dict(MEMORY, source_basis=[source])
            assert role == 'mam_gate'
            return dict(accepted=accepted, grounded=True, reusable=True,
                        constraints_preserved=True, reason='Reusable guidance.')

    c.model = c.memory.model = Model()
    c.installer = FakeInstaller(vm, c.store)
    return c, calls


def supplement(c, step=2, **extra):
    return c(dict(kind='program', iters=step, remaining=100,
                  code='read_source()', stdout='Source document describes the form purpose.',
                  exit_code=0, **extra))


@pytest.mark.parametrize('source', ['actor', 'verifier'])
def test_second_uncertainty_with_observed_investigation_diagnoses_without_failed_repairs(tmp_path, source):
    c, calls = make_controller(tmp_path)
    assert c(report(1))['action'] == 'CONTINUE'
    assert not calls
    extra = {}
    if source == 'actor':
        supplement(c)
    else:
        extra['investigation_observations'] = ['Source document describes the form purpose.']
    assert c(report(3, **extra))['action'] == 'CONTINUE'
    assert [role for role, _ in calls] == ['mam_router']
    assert c.budget.completed_diagnoses == 1
    assert c.budget.evolutions == 0
    assert c.progress.ledger.raw_wrong_count == 0
    assert all(row['failed_repairs'] == 0 for row in c.progress.ledger.goals.values())
    assert calls[0][1]['uncertainty_review'][0]['previous_report']['verdict'] == 'unverified'


@pytest.mark.parametrize('extra', [{}, {'exit_code': 1}, {'infra_fail': True}, {'stdout': ''}])
def test_empty_repeated_or_failed_investigation_does_not_trigger(tmp_path, extra):
    c, calls = make_controller(tmp_path)
    # The same observation already existed before the first report.
    supplement(c, step=0)
    c(report(1))
    data = dict(kind='program', iters=2, remaining=100, code='read_source_again()',
                stdout='Source document describes the form purpose.', exit_code=0)
    data.update(extra)
    c(data)
    c(report(3))
    c(report(4))
    assert not calls


@pytest.mark.parametrize('target,prop', [('other form', 'meaning'), ('form field', 'format')])
def test_reused_issue_id_cannot_merge_different_objects_or_properties(tmp_path, target, prop):
    c, calls = make_controller(tmp_path)
    c(report(1))
    supplement(c)
    c(report(3, target=target, prop=prop))
    assert not calls


def test_router_must_confirm_supplement_relevance_before_memory_learning(tmp_path):
    c, calls = make_controller(tmp_path, layer='memory', related=False)
    c(report(1))
    supplement(c)
    c(report(3))
    assert [role for role, _ in calls] == ['mam_router']
    assert c.budget.evolutions == 0
    assert c.store.active()['memory'] is None


def test_unsupported_memory_hypothesis_defers_without_installing(tmp_path):
    c, calls = make_controller(tmp_path, layer='memory')
    original = c.model.json

    def abstaining_json(system, data, role):
        if role == 'mam_memory':
            calls.append((role, data))
            from mam.adapters import InsufficientMemoryEvidence
            raise InsufficientMemoryEvidence('No source-grounded knowledge correction')
        return original(system, data, role)

    c.model.json = abstaining_json
    c(report(1))
    supplement(c)
    c(report(3))
    assert [role for role, _ in calls] == ['mam_router', 'mam_memory']
    assert c.store.active()['memory'] is None
    events = [json.loads(line) for line in (c.store.root / 'events.jsonl').read_text().splitlines()]
    assert any(row['kind'] == 'memory_candidate_deferred' for row in events)


@pytest.mark.parametrize('accepted', [True, False])
def test_uncertainty_memory_uses_existing_gate_and_keeps_verdict(tmp_path, accepted):
    c, calls = make_controller(tmp_path, layer='memory', accepted=accepted)
    c(report(1))
    supplement(c)
    event = report(3)
    assert c(event) == dict(action='CONTINUE', reason='', feedback='')
    assert event['verdict'] == 'unverified'
    assert [role for role, _ in calls] == ['mam_router', 'mam_memory', 'mam_gate']
    active = c.store.active()['memory']
    assert bool(active) is accepted
    if accepted:
        assert active['version'] in c.feedback()
        assert active['version'] in c.verification_context()
        assert active['version'] in c.verifier_memory_context()
        # Uncertainty is not a failure warranting rollback of an activated memory.
        c(report(4))
        assert c.store.active()['memory']['version'] == active['version']


def test_free_form_rephrasing_is_compared_by_existing_router(tmp_path):
    c, calls = make_controller(tmp_path)
    first = report(1)
    first.pop('requirement_evidence')
    c(first)
    supplement(c)
    second = report(3)
    second.pop('requirement_evidence')
    second['findings'] = 'The source interpretation is still uncertain.'
    c(second)
    assert [role for role, _ in calls] == ['mam_router']
    assert calls[0][1]['uncertainty_review'][0]['previous_report']['findings'] == DOUBT


def test_real_loop_delivers_activated_memory_to_both_roles_without_overriding_reports(tmp_path):
    c, calls = make_controller(tmp_path / 'mam', layer='memory')
    cfg = Config(model='scripted', max_iters=15, independent_verify=True,
                 verifier_requirement_evidence=True, verifier_unverified_evidence=True,
                 verifier_continuity=True, history_keep_pairs=0,
                 split_done_gate=False, done_witness_gates=False,
                 strict_one_action=False, wall_clock_secs=3600)
    done = json.dumps({'done': {'checks': [
        {'desc': 'Saved form', 'probe': 'test -e /tmp/title && echo PASS'}]}})
    replies = iter([json.dumps({'program': {'lang': 'bash', 'code': 'save-form'}}),
                    done, json.dumps({'program': {'lang': 'bash', 'code': 'read-source'}}),
                    done, done])
    actor_requests, verifier_contexts = [], []

    def actor(_model, _system, user, **kwargs):
        actor_requests.append(user)
        return next(replies)

    def verifier(*args, **kwargs):
        verifier_contexts.append(kwargs['context'])
        if len(verifier_contexts) <= 2:
            event = report(len(verifier_contexts))
            findings = Findings(DOUBT)
            findings.requirement_evidence = event['requirement_evidence']
            findings.investigation_observations = [
                f'Captured source observation {len(verifier_contexts)}']
            return 'unverified', findings
        return 'pass', Findings('Current field is supported by the sources.')

    with patch('core.loop.chat', side_effect=actor), \
            patch('core.loop.verify_independent', side_effect=verifier):
        result, _ = run_attempt(TASK, c.installer.vm, cfg, ArtifactSink(str(tmp_path)),
                                event_handler=c)
    assert result.status == 'done'
    assert [v for _, v in result.inspections if v in {'pass', 'unverified'}] == [
        'unverified', 'unverified', 'pass']
    version = c.store.active()['memory']['version']
    assert version not in verifier_contexts[0] and version not in verifier_contexts[1]
    assert version in verifier_contexts[2] and version in actor_requests[-1]
    logged = [json.loads(line) for line in (c.store.root / 'events.jsonl').read_text().splitlines()]
    assert any(row['kind'] == 'verifier_context_loaded' for row in logged)
    assert c.budget.completed_diagnoses == 1


def test_original_verifier_observations_are_carried_and_saved_without_rejudgment(tmp_path):
    session = [{'role': 'assistant', 'content': '{"probes":["old probe"]}'},
               {'role': 'user', 'content': 'Old inspection output'}]
    text = MARKER + json.dumps(report(1)['requirement_evidence'])

    def inspect(_task, _vm, _cfg, sink, turn, **kwargs):
        kwargs['session'].extend([
            {'role': 'assistant', 'content': '{"probes":["read new source"]}'},
            {'role': 'user', 'content': 'Current observed source content'}])
        findings = Findings(text)
        sink.save_verify2(turn, 'unverified', findings, list(kwargs['session']))
        return 'unverified', findings

    with patch('core.verifier._verify_independent', side_effect=inspect):
        verdict, findings = verify_independent(TASK, FakeVM(),
            Config(verifier_requirement_evidence=True), ArtifactSink(str(tmp_path)),
            1, session=session)
    assert verdict == 'unverified' and str(findings) == text
    assert findings.investigation_observations == ['Current observed source content']
    saved = json.loads((tmp_path / 'iter_01/verify2.json').read_text())
    assert saved['investigation_observations'] == findings.investigation_observations


def test_verifier_runtime_counters_are_not_new_investigation_evidence():
    from core.actor import trace_message
    from env.vm import Trace

    def history(seconds, remaining, exit_code=0):
        return [{'role': 'assistant', 'content': json.dumps({
            'program': {'lang': 'bash', 'code': 'read-source'}})},
            {'role': 'user', 'content': trace_message(
                Trace(stdout='Same source content', exit_code=exit_code, secs=seconds),
                turns_left=remaining)}]

    first = current_observations(history(1, 50), payload_only=True)
    second = current_observations(history(5, 40), payload_only=True)
    assert first == second == ['Same source content']
    assert not current_observations(history(5, 40, exit_code=1), payload_only=True)


def test_repeated_actor_image_with_new_budget_counter_does_not_trigger(tmp_path):
    from core.actor import look_message
    c, calls = make_controller(tmp_path)
    for step, remaining in [(0, 100), (2, 98)]:
        c(dict(kind='look', iters=step, remaining=remaining, path='/source.png',
               observation=look_message('/source.png', 'Read the source', turns_left=remaining),
               images=[b'same captured pixels']))
        c(report(step + 1))
    assert not calls


@pytest.mark.parametrize('layer,accepted,loaded', [
    ('none', True, False), ('memory', False, False), ('memory', True, True)])
def test_supplied_memory_is_only_reused_after_natural_route_and_gate(tmp_path, layer, accepted, loaded):
    source = tmp_path / 'domain_memory.txt'
    source.write_text('Domain knowledge supplied for conditional reuse.')
    c, calls = make_controller(tmp_path / 'run', layer=layer, accepted=accepted,
                               memory_candidate_path=str(source))
    c(dict(kind='attempt_start', iters=0, remaining=100))
    assert not c.feedback() and not c.verifier_memory_context()
    c(report(1))
    assert not calls and c.store.active()['memory'] is None
    supplement(c)
    c(report(3))
    assert bool(c.store.active()['memory']) is loaded
    assert [role for role, _ in calls] == (['mam_router', 'mam_gate']
                                         if layer == 'memory' else ['mam_router'])
    assert c.budget.evolutions == c.budget.candidates_generated == 0
    if loaded:
        assert source.read_text() in c.feedback()
        assert source.read_text() in c.verifier_memory_context()
